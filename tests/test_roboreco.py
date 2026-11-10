"""MCAP roboreco-v1 → LeRobot v3.0 conversion (ECOSYSTEM Phase 3, Tasks 3.1/3.2).

The test fixture authors a 3-step roboreco-v1 MCAP using the exact envelope/channel
conventions of ``pyrobosimulator`` ``backend/src/services/recorder.py``:

- ``/roboreco/session``  -> provenance-v1 block (written once, ts 0)
- ``/roboreco/world/state`` -> ``{provenance, sim_time_s, data: worldstate}``
- ``/roboreco/gt/<robot>``  -> ``{provenance, sim_time_s, data: gt-block}`` with
  ``position3d / quaternion_xyzw / bbox2d / sim_time_s`` keyed by entity uuid
- ``/roboreco/sensors/<name>`` -> ``{provenance, sim_time_s, sensor_id, sensor_type,
  data: {rgb: {data: b64-jpeg, width, height, encoding, frame_id}, calibration}}``
- ``/events`` -> event envelopes (converter ignores them)

The converter maps these to a LeRobot v3.0 dataset: ``observation.state``
(pose7+vel3 for the primary robot), ``action`` (teleport delta), camera features
``observation.images.<cam>``, and annotation features ``annotations.gt.<ent>``
(bbox 4f32, NaN when that entity is not visible in the camera) +
``annotations.obj3d.<ent>`` (position 3f32) + ``observation.timestamp_ns``.
Provenance is mirrored into ``meta/info.json`` as ``dataset_provenance_sync``.
"""

from __future__ import annotations

import base64
import io
import json

import numpy as np
import pytest

import pyroboframes as prf

mcap_writer = pytest.importorskip("mcap.writer")

ROBOT = "unit01"
CAM = "main"
SENSOR = f"{ROBOT}/{CAM}"  # recorder-style sensor path (robot_1/rgb_front)
EID_ROBOT = "ent:11111111-2222-3333-4444-555555555555"
EID_CRATE = "ent:aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
PROV = {
    "schema_version": "provenance-v1",
    "scenario_id": "scn-fixture",
    "scenario_version": "1",
    "world_id": "wld-fixture",
    "seed": 12345,
    "data_origin": "simulation",
    "producer": {"repo": "pyrobosimulator", "version": "0.12.6", "git_commit": None},
    "sim_config": {"timestep_s": 0.01, "physics": "mujoco-3.x", "profile_sha256": "x"},
    "robot_id": None,
    "sensor_id": None,
    "model_version": None,
    "observation_ts_us": None,
    "confidence": None,
}
IMG_W, IMG_H = 4, 3
BBOX_KEY = f"{EID_ROBOT}/{CAM}"

# Per-step kinematics for the robot entity.
POSITIONS = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.1]]
QUAT = [0.0, 0.0, 0.0, 1.0]
VELS = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 5.0, 1.0]]
CRATE_POS = [2.0, 1.5, 0.2]
CAM_POS = [1.0, 1.0, 1.0]
# bbox2d in worldstate GT convention: {entity_uuid: <classification> or None}.
GT_BBOX = {EID_ROBOT: [1, 2, 3, 4], EID_CRATE: None}
SIM_TIMES = [0.01, 0.02, 0.03]


def _steps() -> list[int]:
    return [1_000_000_000 + int(t * 1e9) for t in SIM_TIMES]


def _sim_ns() -> list[int]:
    return [int(t * 1e9) for t in SIM_TIMES]


def _entity(entity_id: str, name: str, etype: str, pos, vel=None) -> dict:
    dyn = (
        {"linear_velocity": vel, "state": "moving"}
        if vel is not None
        else {"linear_velocity": [0, 0, 0], "state": "static"}
    )
    return {
        "entity_id": entity_id,
        "name": name,
        "entity_type": etype,
        "pose": {"position": pos, "quaternion_xyzw": QUAT, "frame": "world"},
        "visual_ref": {"kind": "none", "ref": None, "color_rgba": None},
        "dynamic": dyn,
    }


def _jpeg_b64(step: int) -> str:
    """Deterministic tiny JPEG: solid per-step color (survives JPEG roundtrip)."""
    from PIL import Image

    img = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    img[..., 0] = [0, 128, 255][step]
    img[..., 1] = [100, 150, 200][step]
    img[..., 2] = 200
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _write_mcap(path: str, scenarios: int = 1) -> None:
    with open(path, "wb") as fh:
        w = mcap_writer.Writer(fh)
        w.start()

        def chan(topic: str) -> int:
            sid = w.register_schema(
                name=topic.rsplit("/", 1)[-1],
                encoding="jsonschema",
                data=b'{"type":"object"}',
            )
            return w.register_channel(topic, "json", sid)

        chans = {t: chan(t) for t in ("/roboreco/session", "/roboreco/world/state", f"/roboreco/gt/unit01", f"/roboreco/gt/crate", f"/roboreco/sensors/{ROBOT}/{CAM}", "/events")}

        w.add_message(chans["/roboreco/session"], 0, json.dumps({"provenance": dict(PROV)}).encode(), 0)

        for s in range(scenarios):
            # distinct log_time per scenario restart; sim_time_s itself restarts
            log_off = s * 1_000_000_000_000
            for step, (sim_t, ts) in enumerate(zip(SIM_TIMES, _steps())):
                ts += log_off
                ws = {
                    "schema_version": "worldstate-v1",
                    "scenario_id": PROV["scenario_id"],
                    "world_id": PROV["world_id"],
                    "sim_time_s": sim_t,
                    "seq": step,
                    "clock_domain": "sim",
                    "frame": "world",
                    "entities": [
                        _entity(EID_ROBOT, ROBOT, "robot", POSITIONS[step], VELS[step]),
                        _entity(EID_CRATE, "crate", "static", CRATE_POS),
                    ],
                    "events": [],
                }
                w.add_message(
                    chans["/roboreco/world/state"], ts, json.dumps({"provenance": dict(PROV), "sim_time_s": sim_t, "data": ws}).encode(), ts
                )

                # one gt message per entity per step (record_scenario.py call site)
                gt = [
                    ("unit01", EID_ROBOT, {"position3d": POSITIONS[step], "quaternion_xyzw": QUAT, "bbox2d": {BBOX_KEY: (list(GT_BBOX[EID_ROBOT]) if step < 2 else None)}, "sim_time_s": sim_t}),
                    ("crate", EID_CRATE, {"position3d": CRATE_POS, "quaternion_xyzw": QUAT, "bbox2d": {BBOX_KEY: None}, "sim_time_s": sim_t}),
                ]
                for ent_name, _eid, block in gt:
                    w.add_message(
                        chans[f"/roboreco/gt/{ent_name}"], ts, json.dumps({"provenance": dict(PROV), "sim_time_s": sim_t, "data": block}).encode(), ts
                    )

                rgb = {"data": _jpeg_b64(step), "width": IMG_W, "height": IMG_H, "encoding": "jpeg", "frame_id": SENSOR}
                sensor_payload = {"provenance": dict(PROV), "sim_time_s": sim_t, "sensor_id": SENSOR, "sensor_type": "rgb", "robot_id": ROBOT, "frame_id": SENSOR, "calibration": None, "data": {"rgb": rgb}}
                w.add_message(
                    chans[f"/roboreco/sensors/{ROBOT}/{CAM}"], ts, json.dumps(sensor_payload).encode(), ts
                )
        w.finish()


def _converted(tmp_path, scenarios: int = 1):
    out = tmp_path / "ds"
    report = prf.convert_roboreco_mcap(str(tmp_path / "mcap.mcap"), str(out))
    return report, out


@pytest.fixture
def ds(tmp_path) -> tuple[dict, "prf.RoboRecoLoader"]:
    """Converted directory + report (built from a 3-step fixture)."""
    _write_mcap(str(tmp_path / "mcap.mcap"))
    return _converted(tmp_path)


# ---------------- Task 3.1 ----------------


def test_convert_writes_lerobot_features(ds):
    report, out = ds
    assert report["frames"] == 3
    assert report["episodes"] == 1
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["codebase_version"] == "v3.0"
    assert set(info["features"]) >= {
        "observation.state",
        "action",
        "observation.timestamp_ns",
        f"annotations.gt.{EID_ROBOT}",
        f"annotations.gt.{EID_CRATE}",
        f"annotations.obj3d.{EID_ROBOT}",
        f"annotations.obj3d.{EID_CRATE}",
    }


def test_state_and_action_feature_values(ds):
    """State = pose (x y z + q xyzw) + linear velocity; action = teleport delta."""
    _, out = ds

    table = __import__("pyarrow.parquet", fromlist=["pa"]).read_table(
        out / "data" / "chunk-000" / "file-000.parquet"
    )
    state = np.array(table.column("observation.state").to_pylist(), dtype=np.float32)
    assert state.shape == (3, 10)
    np.testing.assert_allclose(state[:, 0:3], POSITIONS)
    np.testing.assert_allclose(state[:, 3:7], [QUAT] * 3)
    np.testing.assert_allclose(state[:, 7:10], VELS)

    action = np.array(table.column("action").to_pylist(), dtype=np.float32)
    assert action.shape == (3, 3)
    np.testing.assert_allclose(action[0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(action[1], POSITIONS[1], atol=1e-6)
    np.testing.assert_allclose(action[2], np.diff(POSITIONS, axis=0)[1], atol=1e-6)


def test_robot_name_inferred_from_gt_channel(ds):
    """No explicit robot argument -> primary robot taken from /roboreco/gt/*."""
    _, out = ds
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["features"]["observation.state"]["shape"] == [10]


def test_annotation_values(ds):
    _, out = ds
    table = __import__("pyarrow.parquet", fromlist=["pa"]).read_table(
        out / "data" / "chunk-000" / "file-000.parquet"
    )
    gt = np.array(table.column(f"annotations.gt.{EID_ROBOT}").to_pylist(), np.float32)
    assert gt.shape == (3, 4)
    np.testing.assert_allclose(gt[:2], [[1, 2, 3, 4], [1, 2, 3, 4]])
    assert np.all(np.isnan(gt[2])), "projected-out frame must be NaN-padded"

    gt_crate = np.array(table.column(f"annotations.gt.{EID_CRATE}").to_pylist(), np.float32)
    assert np.all(np.isnan(gt_crate)), "static crate never visible in the camera"

    for eid, expected in ((EID_ROBOT, POSITIONS), (EID_CRATE, [CRATE_POS] * 3)):
        obj3d = np.array(table.column(f"annotations.obj3d.{eid}").to_pylist(), np.float32)
        assert obj3d.shape == (3, 3)
        np.testing.assert_allclose(obj3d, expected)


def test_observation_timestamp_ns(ds):
    _, out = ds
    table = __import__("pyarrow.parquet", fromlist=["pa"]).read_table(
        out / "data" / "chunk-000" / "file-000.parquet"
    )
    ts = table.column("observation.timestamp_ns").to_numpy()
    np.testing.assert_array_equal(ts, _sim_ns())


def test_info_dataset_provenance_sync(ds):
    _, out = ds
    info = json.loads((out / "meta" / "info.json").read_text())
    prov = info["dataset_provenance_sync"]
    assert prov["schema_version"] == "provenance-v1"
    assert prov["scenario_id"] == "scn-fixture"
    assert prov["seed"] == 12345
    assert prov["producer"]["version"] == "0.12.6"
    assert prov["data_origin"] == "simulation"


def test_images_camera_feature(ds):
    report, out = ds
    info = json.loads((out / "meta" / "info.json").read_text())
    key = f"observation.images.{CAM}"
    assert key in info["features"]
    mode = report["images_mode"]
    import pyarrow.parquet as pq

    table = pq.read_table(out / "data" / "chunk-000" / "file-000.parquet")
    if mode == "video":
        assert info["features"][key]["shape"] == [IMG_H, IMG_W, 3]
        assert info["features"][key]["dtype"] == "video"
        assert (out / "videos" / CAM / "chunk-000" / "file-000.mp4").exists()
        return
    # parquet fallback: raw RGB stored flat; semantic shape in feature entry
    assert info["features"][key]["shape"] == [IMG_H, IMG_W, 3]
    assert info["features"][key]["dtype"] == "rgb"
    flat = np.array(table.column(key).to_pylist(), np.uint8).reshape(3, IMG_H, IMG_W, 3)
    assert flat[..., 2].mean() > 150  # blue channel ~200 survives JPEG
    # per-step R values differ (JPEG preserves the ordering of distinct blocks)
    vals = [float(v) for v in flat[:, 0, 0, 0]]
    assert vals == sorted(vals) and len(set(vals)) == 3


def test_scenarios_split_into_episodes(tmp_path):
    """Two sessions (scenario restart = sim_time reset) -> two episodes."""
    _write_mcap(str(tmp_path / "mcap.mcap"), scenarios=2)
    report, out = _converted(tmp_path)
    assert report["episodes"] == 2
    assert report["frames"] == 6
    eps = __import__("pyarrow.parquet", fromlist=["pa"]).read_table(
        out / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    )
    assert eps.column("length").to_pylist() == [3, 3]


def test_registry_registration():
    reg = prf.get_registry()
    assert "roboreco-mcap" in [
        getattr(spec, "name", "") for spec in reg.formats.values()
    ]


def test_format_registry_knows_roboreco(ds):
    # a directory converted from roboreco-v1 loads through the public API
    out = ds[1]
    loader = prf.load_dataset(str(out))
    assert loader is not None
    assert loader.get_metadata()["format"] == "roboreco-mcap"


def test_roboreco_loader_metadata(tmp_path):
    _write_mcap(str(tmp_path / "mcap.mcap"))
    report, out = _converted(tmp_path)
    loader = prf.RoboRecoLoader(str(out))
    meta = loader.get_metadata()
    assert meta["format"] == "roboreco-mcap"
    assert meta["provenance"]["scenario_id"] == "scn-fixture"
    assert loader.get_episode_count() == 1
    frame = loader.load_frame(0, 0)
    assert frame["observation.state"].shape == (10,)


# ---------------- Task 3.2: provenance metadata + RoboFrameDataset roundtrip ----------------

VIDEO_DTYPES = {
    "observation.images.main": [IMG_H, IMG_W, 3],
}


def test_dataset_provenance_metadata(tmp_path):
    """White-box: schema_version / seed / producer.version all survive."""
    _write_mcap(str(tmp_path / "mcap.mcap"))
    _, out = _converted(tmp_path)
    prov = json.loads((out / "meta" / "info.json").read_text())[
        "dataset_provenance_sync"
    ]
    assert prov["schema_version"] == "provenance-v1"
    assert prov["seed"] == 12345
    assert prov["producer"]["version"] == "0.12.6"
    assert prov["data_origin"] == "simulation"


def test_roundtrip_robodataset_shapes(tmp_path):
    """Batched loads expose [batch, dim] (and [batch, H, W, 3] in video mode)."""
    import shutil

    _write_mcap(str(tmp_path / "mcap.mcap"))
    report, out = _converted(tmp_path)

    ds = prf.RoboFrameDataset.from_path(str(out))
    assert ds.num_frames == 3
    assert ds.num_episodes == 1
    batch = next(iter(ds.loader(batch_size=3, shuffle=False)))
    assert tuple(batch["observation.state"].shape) == (3, 10)
    assert tuple(batch["action"].shape) == (3, 3)
    assert tuple(batch[f"annotations.obj3d.{EID_ROBOT}"].shape) == (3, 3)
    assert tuple(batch[f"annotations.gt.{EID_ROBOT}"].shape) == (3, 4)
    # teleported robot -> first action row is zero, later rows match deltas
    assert float(batch["action"][0].sum()) == 0.0

    if report["images_mode"] == "video":
        assert tuple(batch[f"observation.images.{CAM}"].shape) == (
            3,
            IMG_H,
            IMG_W,
            3,
        )
    else:
        # Parquet rgb fallback: the core reader ignores unknown dtypes; images
        # are recovered via RoboRecoLoader (see test_roboreco_loader_metadata).
        assert f"observation.images.{CAM}" not in batch
        loader = prf.RoboRecoLoader(str(out))
        frame = loader.load_frame(0, 0)
        assert frame[f"observation.images.{CAM}"].size == IMG_H * IMG_W * 3
