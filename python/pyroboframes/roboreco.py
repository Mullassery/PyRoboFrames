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
- ``observation.timestamp_ns``   nanosecond sim timestamps (int64); the
                                 recording's clock anchor is copied into
                                 ``meta/info.json`` as ``recording_clock``
                                 (wall time = ``epoch_anchor_ns`` + this)
- ``observation.image_age_s.<cam>`` seconds since the held camera frame was
                                 captured (NaN before the camera's first frame)

- ``observation.imu.<sensor>``   accelerometer xyz, gyroscope xyz, quaternion xyzw
- ``observation.gps.<sensor>``   latitude, longitude, altitude, circular error (m)
- ``observation.depth.<sensor>`` / ``observation.thermal.<sensor>``
                                 float32 image in metres / degrees Celsius,
                                 stored flat; ``shape`` in ``meta/info.json``

IMU, GPS, depth and thermal are sampled and held like cameras (NaN before the
first reading). LiDAR scans have no fixed size, so they stay in the recording;
the report lists them under ``skipped_sensors``.

Cameras run at their own rate (e.g. 30 Hz on a 500 Hz physics loop): each row
holds the camera's most recent frame (sample-and-hold), and ``image_age_s``
says how old it is. When several robots carry the same sensor name, camera
keys become ``<robot>.<sensor>`` so they never collide.

The primary robot is the first ``entity_type == "robot"`` entity in the world
state (not whichever ground-truth channel happened to be written first), so
recordings without ``/roboreco/gt/*`` (e.g. state-only runs) still convert.

The full provenance-v1 block is mirrored into ``meta/info.json`` as
``dataset_provenance_sync`` unchanged (``producer.repo``, ``git_commit``,
``world_id`` ... all kept). Episode boundaries follow scenario restarts
(sim-time going backwards).
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
from bisect import bisect_right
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


def _provenance_sync(block: Dict[str, Any]) -> Dict[str, Any]:
    """The provenance-v1 block mirrored into ``meta/info.json``, unchanged.

    Contract fields pass through as written by the producer; only
    ``schema_version`` is defaulted. ``producer.name`` is added as an alias of
    ``producer.repo`` for readers of the earlier compact form.
    """
    out = json.loads(json.dumps(block or {}))  # deep copy, JSON-safe
    out.setdefault("schema_version", "provenance-v1")
    producer = out.get("producer")
    if isinstance(producer, dict) and producer.get("repo") and "name" not in producer:
        producer["name"] = producer["repo"]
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
        self.clock: Dict[str, Any] = {}
        self.worldstates: List[Dict[str, Any]] = []
        self.sensor_names: List[str] = []
        gt_frames: List[tuple[int, str, Dict[str, Any]]] = []
        sensor_frames: List[tuple[int, str, Dict[str, Any]]] = []
        state_log_times: List[int] = []

        with open(mcap_path, "rb") as fh:
            for _schema, channel, message in make_reader(fh).iter_messages():
                topic = channel.topic
                if not topic.startswith("/robore"):
                    continue
                env = json.loads(message.data)
                if topic == "/roboreco/session":
                    self.provenance = env.get("provenance", {})
                    self.clock = env.get("clock") or {}
                elif topic == "/roboreco/world/state":
                    self.worldstates.append(env)
                    state_log_times.append(message.log_time)
                elif topic.startswith("/roboreco/gt/"):
                    gt_frames.append((message.log_time, topic.rsplit("/", 1)[-1], env))
                elif topic.startswith("/roboreco/sensors/"):
                    sensor = topic[len("/roboreco/sensors/") :]
                    if sensor not in self.sensor_names:
                        self.sensor_names.append(sensor)
                    sensor_frames.append((message.log_time, sensor, env))
                # /events deliberately ignored

        if not self.worldstates:
            raise ValueError(f"no roboreco worldstate frames in {mcap_path}")
        self.robots: List[str] = []
        for ws_env in self.worldstates:
            for block in (ws_env.get("data") or {}).get("entities", []):
                name = block.get("name")
                if block.get("entity_type") == "robot" and name and name not in self.robots:
                    self.robots.append(name)
        if self.robot is None and self.robots:
            self.robot = self.robots[0]

        # Simulation time starts over with each restart, so a message is matched
        # to a world state within its own episode.
        sim_times = [float(env.get("sim_time_s", 0.0)) for env in self.worldstates]
        restarts = [
            state_log_times[i] for i in range(1, len(sim_times)) if sim_times[i] < sim_times[i - 1]
        ]

        def key(log_time: int, env: Dict[str, Any]) -> tuple:
            return (bisect_right(restarts, log_time), *self._key(env))

        gt_by_key: Dict[tuple, Dict[str, Any]] = {}
        for log_time, gt_name, env in gt_frames:
            gt_by_key.setdefault(key(log_time, env), {})[gt_name] = env.get("data") or {}
        sensors_by_key: Dict[tuple, Dict[str, Any]] = {}
        for log_time, sensor, env in sensor_frames:
            sensors_by_key.setdefault(key(log_time, env), {})[sensor] = env.get("data") or {}

        self.frames: List[Dict[str, Any]] = []
        prev_t = math.inf
        for ws_env, t, log_time in zip(self.worldstates, sim_times, state_log_times):
            row_key = key(log_time, ws_env)
            self.frames.append(
                {
                    "worldstate": ws_env.get("data") or {},
                    "gt": gt_by_key.get(row_key, {}),
                    "sensors": sensors_by_key.get(row_key, {}),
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
    fps: Optional[float] = None,
    images_as_video: bool | str = "auto",
) -> Dict[str, Any]:
    """Convert a roboreco-v1 MCAP recording to a LeRobot v3.0 dataset directory.

    Args:
        mcap_path: input roboreco-v1 recording (from pyrobosimulator).
        out_dir:   output LeRobot dataset directory (created if missing).
        robot:     primary robot name; inferred from ``/roboreco/gt/*`` when None.
        fps:       dataset frame rate; default derives it from the world-state
                   step (median sim-time delta), so it matches the timestamps.
        images_as_video: True = encode MP4 video features; False = store raw RGB
            as an ``rgb`` parquet feature. ``"auto"`` = video when ffmpeg is on
            PATH and every camera has even width/height (an H.264 requirement),
            else raw RGB. True with an odd-sized camera raises ``ValueError``.

    Returns:
        Report dict: ``path, frames, episodes, robot, features, images_mode,
        skipped_sensors, provenance``.
    """
    import shutil

    session = _Session(mcap_path, robot=robot)
    if session.robot is None:
        raise ValueError("no robot (none requested and no robot entity in the world state)")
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
    primary_eid = name_to_eid.get(session.robot) or next(
        (e for e in ent_ids if ent_type[e] == "robot"), None
    )
    eid_to_name = {eid: name for name, eid in name_to_eid.items()}
    # camera feature keys: bare sensor id unless two robots share it
    cam_keys = _camera_keys(session.sensor_names, session.robot)

    # --- features ---
    state = np.full((n, 10), np.nan, np.float32)
    action = np.zeros((n, 3), np.float32)
    obj3d = {eid: np.full((n, 3), np.nan, np.float32) for eid in ent_ids}
    gt_rows: Dict[tuple, np.ndarray] = {}  # (camera_key, eid) -> [n,4]
    timestamps = np.zeros(n, np.int64)
    rgb_cams: Dict[str, List[Optional[np.ndarray]]] = {}
    image_age = {cam: np.full((n, 1), np.nan, np.float32) for cam in set(cam_keys.values())}
    held: Dict[str, tuple] = {}  # cam -> (capture sim_time_s, pixels)

    for i, row in enumerate(frames):
        ws = row["worldstate"]
        # rounded like the recorder's log time, so both name the same instant
        timestamps[i] = round(float(ws.get("sim_time_s", 0.0)) * _NANO)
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
            if eid is None:
                continue
            obj3d_entry = obj3d.get(eid)
            if obj3d_entry is not None:
                pos = record.get("position3d")
                if pos:
                    obj3d_entry[i] = np.asarray(pos, np.float32)
            for cam_key, box in (record.get("bbox2d") or {}).items():
                cam_key = _gt_view_key(cam_key, eid_to_name, cam_keys)
                tgt = gt_rows.setdefault(
                    (cam_key, eid), np.full((n, 4), np.nan, np.float32)
                )
                if isinstance(box, (list, tuple)) and len(box) == 4:
                    tgt[i] = np.asarray(box, np.float32)
        t_now = float(ws.get("sim_time_s", 0.0))
        if row["new_episode"]:
            held.clear()  # never carry a frame across a scenario restart
        for sensor_name in session.sensor_names:
            cam = cam_keys[sensor_name]
            rgb = (row["sensors"].get(sensor_name) or {}).get("rgb")
            if rgb:
                held[cam] = (t_now, _jpeg_pixels(rgb))
            if cam in held:
                image_age[cam][i, 0] = t_now - held[cam][0]
            rgb_cams.setdefault(cam, []).append(held[cam][1] if cam in held else None)

    if primary_eid and n > 1:
        action[1:] = np.diff(obj3d[primary_eid], axis=0)
        # a restart teleports the robot: that jump is not an action
        action[[i for i, row in enumerate(frames) if row["new_episode"]]] = 0.0

    readings, skipped_sensors = _numeric_sensors(session, cam_keys)

    # feature key: `annotations.gt.<ent_uuid>` when the recording has a single
    # camera view; `annotations.gt.<cam>.<ent_uuid>` otherwise, where <cam> is
    # the same key as the matching `observation.images.<cam>` feature.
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
    # cameras that never produced a frame carry no image feature
    rgb_cams = {cam: rows for cam, rows in rgb_cams.items() if any(r is not None for r in rows)}
    for cam, rows in rgb_cams.items():
        first = next(r for r in rows if r is not None)
        rgb_cams[cam] = [r if r is not None else np.zeros_like(first) for r in rows]
    image_age = {cam: arr for cam, arr in image_age.items() if cam in rgb_cams}
    for cam in rgb_cams:
        features.append(f"observation.images.{cam}")
        features.append(f"observation.image_age_s.{cam}")
    features.extend(readings)
    if fps is None:
        fps = _derive_fps(timestamps)

    images_mode, n_episodes = _write_dataset(
        out_dir=out_dir,
        n=n,
        state=state,
        action=action,
        obj3d=obj3d,
        ent_ids=ent_ids,
        gt_bbox=gt_bbox,
        rgb_cams=rgb_cams,
        image_age=image_age,
        readings=readings,
        robot_type=f"sim:{session.robot}",
        timestamps=timestamps,
        fps=fps,
        new_episode=[row["new_episode"] for row in frames],
        images_as_video=images_as_video,
        provenance_sync=_provenance_sync(session.provenance),
        recording_clock=session.clock,
    )

    return {
        "path": str(out_dir),
        "frames": n,
        "episodes": n_episodes,
        "robot": session.robot,
        "features": features,
        "images_mode": images_mode,
        "skipped_sensors": skipped_sensors,
        "provenance": _provenance_sync(session.provenance),
    }


def _sensor_reading(data: Dict[str, Any]) -> Optional[tuple]:
    """``(feature group, values, shape)`` of a non-camera reading, or None."""
    if "accel" in data and "gyro" in data:
        quat = data.get("quaternion_xyzw") or [np.nan] * 4
        values = [*data["accel"], *data["gyro"], *quat]
        return "imu", np.asarray(values, np.float32), [10]
    if "lat" in data and "lon" in data:
        values = [data["lat"], data["lon"], data.get("alt", np.nan), data.get("cep_m", np.nan)]
        # float32 is only good to about a metre in degrees
        return "gps", np.asarray(values, np.float64), [4]
    for group in ("depth", "thermal"):
        image = data.get(group)
        if isinstance(image, dict) and image.get("encoding") == "32FC1":
            pixels = np.frombuffer(base64.b64decode(image["data"]), "<f4").astype(np.float32)
            return group, pixels, [int(image["height"]), int(image["width"])]
    return None


def _numeric_sensors(
    session: "_Session", keys: Dict[str, str]
) -> tuple[Dict[str, tuple], List[str]]:
    """Sample-and-hold columns for IMU, GPS, depth and thermal sensors.

    Returns ``{feature: ([N, D] array, shape)}`` and the sensors that sent data
    this converter has no feature for.
    """
    n = len(session.frames)
    columns: Dict[str, tuple] = {}
    skipped: List[str] = []
    for name in session.sensor_names:
        held: Optional[np.ndarray] = None
        for i, row in enumerate(session.frames):
            data = row["sensors"].get(name) or {}
            if row["new_episode"]:
                held = None
            reading = _sensor_reading(data)
            if reading is not None:
                group, held, shape = reading
                feature = f"observation.{group}.{keys[name]}"
                if feature not in columns:
                    columns[feature] = (np.full((n, held.size), np.nan, held.dtype), shape)
            elif data and "rgb" not in data and name not in skipped:
                skipped.append(name)
            if held is not None:
                columns[feature][0][i] = held
    return columns, skipped


def _camera_keys(sensor_names: List[str], primary_robot: Optional[str]) -> Dict[str, str]:
    """Map ``/roboreco/sensors/<name>`` suffixes to unique camera feature keys.

    ``robot_1/rgb_front`` -> ``rgb_front`` when no other robot has an
    ``rgb_front``; otherwise ``robot_1.rgb_front`` (never merge two cameras).
    """
    short = {name: _camera_key(name, primary_robot) for name in sensor_names}
    counts: Dict[str, int] = {}
    for key in short.values():
        counts[key] = counts.get(key, 0) + 1
    out = {}
    for name, key in short.items():
        if counts[key] > 1:
            robot = name.rsplit("/", 1)[0] if "/" in name else name
            out[name] = f"{robot.replace('/', '.')}.{key}"
        else:
            out[name] = key
    return out


def _gt_view_key(view: str, eid_to_name: Dict[str, str], cam_keys: Dict[str, str]) -> str:
    """GT view ``<robot entity_id>/<sensor_id>`` -> the matching camera key."""
    robot_eid, _, sensor = view.rpartition("/")
    robot_name = eid_to_name.get(robot_eid)
    if robot_name is not None:
        key = cam_keys.get(f"{robot_name}/{sensor}")
        if key is not None:
            return key
        return f"{robot_name}.{sensor}" if any(
            v.endswith(f".{sensor}") for v in cam_keys.values()
        ) else sensor
    return view.replace("/", ".")


def _derive_fps(timestamps_ns: np.ndarray) -> float:
    """Frame rate matching the recorded step (median positive sim-time delta)."""
    if len(timestamps_ns) < 2:
        return 30.0
    dt = np.diff(timestamps_ns.astype(np.int64))
    dt = dt[dt > 0]
    if dt.size == 0:
        return 30.0
    return float(round(_NANO / float(np.median(dt)), 6))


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
    image_age: Dict[str, np.ndarray],
    readings: Dict[str, tuple],
    robot_type: str,
    timestamps: np.ndarray,
    fps: float,
    new_episode: List[bool],
    images_as_video: bool | str,
    provenance_sync: Dict[str, Any],
    recording_clock: Optional[Dict[str, Any]] = None,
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
    # H.264 needs even width/height; an odd-sized camera would make ffmpeg
    # fail, and padding would silently change the declared image shape.
    odd = sorted(
        cam for cam, frames in rgb_cams.items()
        if frames[0].shape[0] % 2 or frames[0].shape[1] % 2
    )
    if images_as_video == "auto":
        images_as_video = bool(shutil.which("ffmpeg")) and not odd
    elif images_as_video and odd:
        raise ValueError(
            f"cameras {odd} have odd width/height; H.264 video needs even "
            "dimensions (use images_as_video=False or 'auto' for raw RGB)"
        )
    images_mode = "video" if images_as_video else "rgb"
    image_meta: Dict[str, dict] = {}
    for cam, frames in rgb_cams.items():
        if images_mode == "video":
            from .lerobot import encode_video_frames, VIDEO_PATH

            # LeRobot names videos after the whole feature, not just the camera
            rel = VIDEO_PATH.format(video_key=f"observation.images.{cam}", chunk_index=0, file_index=0)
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
    for cam, arr in image_age.items():
        arrays[f"observation.image_age_s.{cam}"] = arr

    columns: Dict[str, pa.Array] = {}
    for name, arr in arrays.items():
        values = pa.array(arr.reshape(-1), type=pa.float32())
        columns[name] = pa.FixedSizeListArray.from_arrays(values, arr.shape[1])
    for name, (arr, _shape) in readings.items():
        columns[name] = pa.FixedSizeListArray.from_arrays(pa.array(arr.reshape(-1)), arr.shape[1])
    # the index columns every LeRobot v3.0 dataset has
    in_episode = np.concatenate([np.arange(length) for length in episode_lengths])
    columns["timestamp"] = pa.array((in_episode / fps).astype(np.float32))
    columns["frame_index"] = pa.array(in_episode.astype(np.int64))
    columns["episode_index"] = pa.array(
        np.repeat(np.arange(len(episode_lengths)), episode_lengths).astype(np.int64)
    )
    columns["index"] = pa.array(np.arange(total, dtype=np.int64))
    columns["task_index"] = pa.array(np.zeros(total, dtype=np.int64))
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
        for camera in image_meta:
            cam = f"observation.images.{camera}"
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
        "robot_type": robot_type,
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
    for cam in image_age:
        info["features"][f"observation.image_age_s.{cam}"] = {"dtype": "float32", "shape": [1]}
    for name, (arr, shape) in readings.items():
        info["features"][name] = {"dtype": str(arr.dtype), "shape": shape}
    info["features"]["timestamp"] = {"dtype": "float32", "shape": [1]}
    for name in ("frame_index", "episode_index", "index", "task_index"):
        info["features"][name] = {"dtype": "int64", "shape": [1]}
    for cam, meta in image_meta.items():
        info["features"][f"observation.images.{cam}"] = {
            "dtype": "rgb" if images_mode == "rgb" else "video",
            "shape": meta["shape"],
        }
    info["dataset_provenance_sync"] = provenance_sync
    if recording_clock:
        # observation.timestamp_ns is sim time; wall time of a row is
        # epoch_anchor_ns + observation.timestamp_ns (recording log-time clock)
        info["recording_clock"] = recording_clock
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
            else:  # scalar column (timestamp and the index columns)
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
