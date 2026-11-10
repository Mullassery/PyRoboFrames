"""MCAP roboreco-v1 → LeRobot v3.0 converter (ECOSYSTEM Phase 3, Tasks 3.1/3.2).

Reads recordings written by ``pyrobosimulator`` ``backend/src/services/recorder.py``
(channels ``/roboreco/session``, ``/roboreco/world/state``, ``/roboreco/gt/*``,
``/roboreco/sensors/*``, ``/events``) and writes a LeRobot v3.0 dataset:

- ``observation.state``          pose (xyz + quaternion xyzw) + linear velocity
- ``action``                     teleport delta (``p[t] - p[t-1]``, first frame zero)
- ``observation.images.<cam>``   camera RGB (MP4 video when ffmpeg is available,
                                 else an ``rgb``-dtype parquet column)
- ``annotations.gt.<ent>``       2-D bbox ``[x1, y1, x2, y2]`` (NaN = not visible)
- ``annotations.obj3d.<ent>``    3-D ground-truth position
- ``observation.timestamp_ns``   nanosecond sim timestamps (int64)

Provenance is mirrored into ``meta/info.json`` as ``dataset_provenance_sync``
(``schema_version / scenario_id / seed / producer / data_origin``). Episode
boundaries follow scenario restarts (sim-time going backwards).
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .lerobot import _feature_stats

_NANO = 1_000_000_000


def _camera_key(sensor_name: str, robot: Optional[str]) -> str:
    """``unit01/main_t250`` -> ``main``; also handles underscore-separated names."""
    if "/" in sensor_name:
        return sensor_name.rsplit("/", 1)[-1]
    name = sensor_name
    if robot and name.startswith(f"{robot}_"):
        name = name[len(robot) + 1 :]
    return re.sub(r"_t\d+$", "", name)


def _provenance_sync(compact: Dict[str, Any]) -> Dict[str, Any]:
    """Non-null subset of the provenance-v1 block mirrored into ``meta/info.json``."""
    producer = compact.get("producer") or {}
    out = {
        "schema_version": compact.get("schema_version", "provenance-v1"),
        "scenario_id": compact.get("scenario_id"),
        "seed": compact.get("seed"),
        "producer": {
            "name": producer.get("repo") or producer.get("name"),
            "version": producer.get("version"),
        },
    }
    if compact.get("data_origin"):
        out["data_origin"] = compact["data_origin"]
    if compact.get("sim_config"):
        out["sim_config"] = compact["sim_config"]
    return out


def _jpeg_pixels(payload: Dict[str, Any]) -> np.ndarray:
    from io import BytesIO

    from PIL import Image

    raw = base64.b64decode(payload["data"])
    return np.asarray(Image.open(BytesIO(raw)).convert("RGB"), dtype=np.uint8)


class _Session:
    """Parsed roboreco-v1 MCAP: context rows, aligned on (scenario_id, sim_time)."""

    def __init__(self, mcap_path: str, robot: Optional[str] = None):
        from mcap.reader import make_reader

        self.robot = robot
        self.provenance: Dict[str, Any] = {}
        self.worldstates: List[Dict[str, Any]] = []
        self.sensor_names: List[str] = []
        gt_frames: List[tuple[str, Dict[str, Any]]] = []
        sensor_by: Dict[str, Dict[tuple, Dict[str, Any]]] = {}

        with open(mcap_path, "rb") as fh:
            for _schema, channel, message in make_reader(fh).iter_messages():
                topic = channel.topic
                if not topic.startswith("/robore"):
                    continue
                env = json.loads(message.data)
                if topic == "/roboreco/session":
                    self.provenance = env.get("provenance", {})
                elif topic == "/roboreco/world/state":
                    self.worldstates.append(env)
                elif topic.startswith("/roboreco/gt/"):
                    rec_robot = topic.rsplit("/", 1)[-1]
                    gt_frames.append((rec_robot, env))
                    if self.robot is None:
                        self.robot = rec_robot
                elif topic.startswith("/roboreco/sensors/"):
                    sensor = topic[len("/roboreco/sensors/") :]
                    if sensor not in self.sensor_names:
                        self.sensor_names.append(sensor)
                    sensor_by.setdefault(sensor, {})[self._key(env)] = env.get("data") or {}
                # /events deliberately ignored

        if not self.worldstates:
            raise ValueError(f"no roboreco worldstate frames in {mcap_path}")

        gt_by_key: Dict[tuple, Dict[str, Any]] = {}
        for gt_name, env in gt_frames:
            gt_by_key.setdefault(self._key(env), {})[gt_name] = env.get("data") or {}

        self.frames: List[Dict[str, Any]] = []
        prev_t = math.inf
        for ws_env in self.worldstates:
            t = float(ws_env.get("sim_time_s", 0.0))
            self.frames.append(
                {
                    "worldstate": ws_env.get("data") or {},
                    "gt": gt_by_key.get(self._key(ws_env), {}),
                    "sensors": {
                        name: sensor_by.get(name, {}).get(self._key(ws_env), {})
                        for name in self.sensor_names
                    },
                    "new_episode": t < prev_t,
                }
            )
            prev_t = t

    @staticmethod
    def _key(env: Dict[str, Any]) -> tuple:
        # scenario restarts stay distinguishable through the provenance block
        scenario = env.get("provenance", {}).get("scenario_id") or env.get("scenario_id")
        return (scenario, float(env.get("sim_time_s", 0.0)))


def convert_roboreco_mcap(
    mcap_path: str,
    out_dir: str,
    robot: Optional[str] = None,
    fps: float = 30.0,
    images_as_video: bool | str = "auto",
) -> Dict[str, Any]:
    """Convert a roboreco-v1 MCAP recording to a LeRobot v3.0 dataset directory.

    Args:
        mcap_path: input roboreco-v1 recording (from pyrobosimulator).
        out_dir:   output LeRobot dataset directory (created if missing).
        robot:     primary robot name; inferred from ``/roboreco/gt/*`` when None.
        fps:       dataset frame rate (default 30 Hz).
        images_as_video: True = encode MP4 video features; False = store raw RGB
            as an ``rgb`` parquet feature. ``"auto"`` = video when ffmpeg on PATH.

    Returns:
        Report dict: ``path, frames, episodes, robot, features, images_mode, provenance``.
    """
    import shutil

    session = _Session(mcap_path, robot=robot)
    if session.robot is None:
        raise ValueError("no robot (neither requested nor /roboreco/gt/* channel)")
    frames = session.frames
    n = len(frames)
    os.makedirs(out_dir, exist_ok=True)

    # --- entity bookkeeping (manifest order preserved from worldstate rows) ---
    ent_ids: List[str] = []
    ent_type: Dict[str, str] = {}
    name_to_eid: Dict[str, str] = {}
    for row in frames:
        for block in row["worldstate"].get("entities", []):
            eid = block.get("entity_id")
            if eid and eid not in ent_type:
                ent_type[eid] = block.get("entity_type", "")
                ent_ids.append(eid)
                if block.get("name"):
                    name_to_eid[block["name"]] = eid
    primary_eid = next((e for e in ent_ids if ent_type[e] == "robot"), None)

    # --- features ---
    state = np.full((n, 10), np.nan, np.float32)
    action = np.zeros((n, 3), np.float32)
    obj3d = {eid: np.full((n, 3), np.nan, np.float32) for eid in ent_ids}
    gt_rows: Dict[tuple, np.ndarray] = {}  # (camera_key, eid) -> [n,4]
    timestamps = np.zeros(n, np.int64)
    rgb_cams: Dict[str, List[np.ndarray]] = {}

    for i, row in enumerate(frames):
        ws = row["worldstate"]
        timestamps[i] = int(float(ws.get("sim_time_s", 0.0)) * _NANO)
        for block in ws.get("entities", []):
            eid = block.get("entity_id")
            pose = block.get("pose") or {}
            vel = (block.get("dynamic") or {}).get("linear_velocity") or [np.nan] * 3
            if pose.get("position") is not None:
                obj3d[eid][i] = np.asarray(pose["position"], np.float32)
            if eid == primary_eid:
                state[i] = np.concatenate(
                    [
                        np.asarray(pose.get("position") or [np.nan] * 3, np.float32),
                        np.asarray(pose.get("quaternion_xyzw") or [np.nan] * 4, np.float32),
                        np.asarray(vel, np.float32),
                    ]
                )
        for gt_name, record in (row["gt"] or {}).items():
            eid = name_to_eid.get(gt_name)
            obj3d_entry = obj3d.get(eid)
            if obj3d_entry is not None:
                pos = record.get("position3d")
                if pos:
                    obj3d_entry[i] = np.asarray(pos, np.float32)
            for cam_key, box in (record.get("bbox2d") or {}).items():
                tgt = gt_rows.setdefault(
                    (cam_key, eid), np.full((n, 4), np.nan, np.float32)
                )
                if isinstance(box, (list, tuple)) and len(box) == 4:
                    tgt[i] = np.asarray(box, np.float32)
        for sensor_name, data_row in (row["sensors"] or {}).items():
            rgb = data_row.get("rgb")
            if rgb:
                cam = _camera_key(sensor_name, session.robot)
                rgb_cams.setdefault(cam, []).append(_jpeg_pixels(rgb))

    if primary_eid and n > 1:
        action[1:] = np.diff(obj3d[primary_eid], axis=0)

    # feature key: `annotations.gt.<ent_uuid>` when the recording has a single
    # camera view; `annotations.gt.<cam_key>.<ent_uuid>` otherwise (cam_key =
    # "<recording robot uuid>/<sensor_id>" from the recorder).
    cam_views = sorted({cam for cam, _e in gt_rows})
    gt_bbox: Dict[str, np.ndarray] = {
        (_e if len(cam_views) <= 1 else f"{_cam}.{_e}"): arr
        for (_cam, _e), arr in gt_rows.items()
    }

    features = ["observation.state", "action", "observation.timestamp_ns"]
    for eid in ent_ids:
        features.append(f"annotations.obj3d.{eid}")
    for key in gt_bbox:
        features.append(f"annotations.gt.{key}")
    for cam in rgb_cams:
        features.append(f"observation.images.{cam}")

    images_mode, n_episodes = _write_dataset(
        out_dir=out_dir,
        n=n,
        state=state,
        action=action,
        obj3d=obj3d,
        ent_ids=ent_ids,
        gt_bbox=gt_bbox,
        rgb_cams=rgb_cams,
        timestamps=timestamps,
        fps=fps,
        new_episode=[row["new_episode"] for row in frames],
        images_as_video=images_as_video,
        provenance_sync=_provenance_sync(session.provenance),
    )

    return {
        "path": str(out_dir),
        "frames": n,
        "episodes": n_episodes,
        "robot": session.robot,
        "features": features,
        "images_mode": images_mode,
        "provenance": _provenance_sync(session.provenance),
    }


def _split_episodes(new_episode: List[bool]) -> List[int]:
    """Frame counts per episode; boundaries where sim-time goes backwards."""
    lengths: List[int] = []
    run = 0
    for flag in new_episode:
        if flag and run:
            lengths.append(run)
            run = 1
        else:
            run += 1
    if run:
        lengths.append(run)
    return lengths or [len(new_episode)]


def _write_dataset(
    out_dir: str,
    n: int,
    state: np.ndarray,
    action: np.ndarray,
    obj3d: Dict[str, np.ndarray],
    ent_ids: List[str],
    gt_bbox: Dict[str, np.ndarray],
    rgb_cams: Dict[str, List[np.ndarray]],
    timestamps: np.ndarray,
    fps: float,
    new_episode: List[bool],
    images_as_video: bool | str,
    provenance_sync: Dict[str, Any],
) -> tuple[str, int]:
    """Write the LeRobot v3.0 layout (data + episodes + info + stats)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(out_dir)
    (out / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    episode_lengths = _split_episodes(new_episode)
    total = len(new_episode)

    # ---- camera images: video vs raw-rgb fallback -------------------------
    if images_as_video == "auto":
        images_as_video = bool(shutil.which("ffmpeg"))
    images_mode = "video" if images_as_video else "rgb"
    image_meta: Dict[str, dict] = {}
    for cam, frames in rgb_cams.items():
        if images_mode == "video":
            from .lerobot import encode_video_frames, VIDEO_PATH

            rel = VIDEO_PATH.format(video_key=cam, chunk_index=0, file_index=0)
            vid = out / rel
            vid.parent.mkdir(parents=True, exist_ok=True)
            encode_video_frames(
                np.stack(frames), str(vid), fps=fps, codec="h264"
            )
            image_meta[cam] = {"rel": rel, "dtype": "video", "shape": [frames[0].shape[0], frames[0].shape[1], 3]}
        else:
            flat = np.stack(frames).reshape(len(frames), -1)
            image_meta[cam] = {"rel": "data/chunk-000/file-000.parquet", "dtype": "rgb", "shape": [frames[0].shape[0], frames[0].shape[1], 3]}
            image_meta[cam]["flat"] = flat

    # ---- data parquet ----------------------------------------------------
    arrays: Dict[str, np.ndarray] = {"observation.state": state, "action": action}
    for eid in ent_ids:
        arrays[f"annotations.obj3d.{eid}"] = obj3d[eid]
    for key, arr in gt_bbox.items():
        arrays[f"annotations.gt.{key}"] = arr

    columns: Dict[str, pa.Array] = {}
    for name, arr in arrays.items():
        values = pa.array(arr.reshape(-1), type=pa.float32())
        columns[name] = pa.FixedSizeListArray.from_arrays(values, arr.shape[1])
    columns["observation.timestamp_ns"] = pa.FixedSizeListArray.from_arrays(
        pa.array(timestamps.astype(np.int64)), 1
    )
    for cam, meta in image_meta.items():
        if images_mode == "rgb":
            flat = meta.pop("flat")
            values = pa.array(flat.reshape(-1), type=pa.uint8())
            columns[f"observation.images.{cam}"] = pa.FixedSizeListArray.from_arrays(
                values, flat.shape[1]
            )
    table = pa.table(columns)
    pq.write_table(table, out / "data" / "chunk-000" / "file-000.parquet")

    # ---- episodes parquet -------------------------------------------------
    starts, idx = [], 0
    for length in episode_lengths:
        starts.append(idx)
        idx += length
    ends = [s + l for s, l in zip(starts, episode_lengths)]
    ep_cols: Dict[str, pa.Array] = {
        "episode_index": pa.array(range(len(episode_lengths)), pa.int64()),
        "length": pa.array(episode_lengths, pa.int64()),
        "dataset_from_index": pa.array(starts, pa.int64()),
        "dataset_to_index": pa.array(ends, pa.int64()),
        "data/chunk_index": pa.array([0] * len(episode_lengths), pa.int64()),
        "data/file_index": pa.array([0] * len(episode_lengths), pa.int64()),
    }
    if images_mode == "video":
        for cam in image_meta:
            ep_cols[f"videos/{cam}/chunk_index"] = pa.array(
                [0] * len(episode_lengths), pa.int64()
            )
            ep_cols[f"videos/{cam}/file_index"] = pa.array(
                [0] * len(episode_lengths), pa.int64()
            )
            ep_cols[f"videos/{cam}/from_timestamp"] = pa.array(
                [s / fps for s in starts], pa.float64()
            )
            ep_cols[f"videos/{cam}/to_timestamp"] = pa.array(
                [e / fps for e in ends], pa.float64()
            )
    pq.write_table(
        pa.table(ep_cols),
        out / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )

    # ---- info.json ----------------------------------------------------------
    info: Dict[str, Any] = {
        "codebase_version": "v3.0",
        "fps": fps,
        "total_episodes": len(episode_lengths),
        "total_frames": total,
        "chunks_size": 1000,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {},
    }
    info["features"]["observation.state"] = {"dtype": "float32", "shape": [10]}
    info["features"]["action"] = {"dtype": "float32", "shape": [3]}
    info["features"]["observation.timestamp_ns"] = {"dtype": "int64", "shape": [1]}
    for eid in ent_ids:
        info["features"][f"annotations.obj3d.{eid}"] = {"dtype": "float32", "shape": [3]}
    for key in gt_bbox:
        info["features"][f"annotations.gt.{key}"] = {"dtype": "float32", "shape": [4]}
    for cam, meta in (image_meta.items() if images_mode == "rgb" else ()):
        info["features"][f"observation.images.{cam}"] = {
            "dtype": "rgb",
            "shape": meta["shape"],
        }
    info["dataset_provenance_sync"] = provenance_sync
    with open(out / "meta" / "info.json", "w") as fh:
        json.dump(info, fh, indent=2)

    # ---- stats.json (float32 tabular features only) --------------------------
    stats = {name: _feature_stats(arr) for name, arr in arrays.items()}
    with open(out / "meta" / "stats.json", "w") as fh:
        json.dump(stats, fh, indent=2)

    return images_mode, len(episode_lengths)


class RoboRecoLoader:
    """Read a directory produced by :func:`convert_roboreco_mcap`.

    Follows the :class:`pyroboframes._format_registry.DatasetLoader` interface
    (``load_episode / load_frame / get_episode_count / get_metadata``); also
    exposes the roboreco provenance synced into ``meta/info.json``.
    """

    def __init__(self, path: str):
        import pyarrow.parquet as pq

        self.path = Path(path)
        self._info = json.loads(
            (self.path / "meta" / "info.json").read_text()
        )
        self._data = pq.read_table(
            self.path / "data" / "chunk-000" / "file-000.parquet"
        )
        self._episodes = pq.read_table(
            self.path
            / "meta"
            / "episodes"
            / "chunk-000"
            / "file-000.parquet"
        )

    # ---- metadata ---------------------------------------------------------

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "format": "roboreco-mcap",
            "path": str(self.path),
            "fps": self._info.get("fps"),
            "features": list(self._info.get("features", {})),
            "provenance": self._info.get("dataset_provenance_sync", {}),
        }

    def get_episode_count(self) -> int:
        return self._info.get("total_episodes", 0)

    # ---- episode / frame access ---------------------------------------------

    def _slice(self, episode_id: int) -> range:
        from_idx = self._episodes.column("dataset_from_index")[episode_id].as_py()
        to_idx = self._episodes.column("dataset_to_index")[episode_id].as_py()
        return range(from_idx, to_idx)

    def _flat_rows(self) -> Dict[str, np.ndarray]:
        rows: Dict[str, np.ndarray] = {}
        for name in self._data.column_names:
            col = self._data.column(name).combine_chunks()
            if hasattr(col, "flatten"):
                values = col.flatten().to_numpy(zero_copy_only=False)
            else:  # scalar array (should not happen in roboreco datasets)
                values = col.to_numpy(zero_copy_only=False)
            rows[name] = values.reshape(len(self._data), -1)
        return rows

    def load_episode(self, episode_id: int) -> Dict[str, Any]:
        rows = self._flat_rows()
        sel = list(self._slice(episode_id))
        return {name: arr[sel] for name, arr in rows.items()}

    def load_frame(self, episode_id: int, frame_idx: int) -> Dict[str, Any]:
        idx = list(self._slice(episode_id))[frame_idx]
        rows = self._flat_rows()
        return {name: arr[idx] for name, arr in rows.items()}
