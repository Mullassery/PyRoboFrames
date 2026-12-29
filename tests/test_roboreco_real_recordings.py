"""roboreco-v1 conversion against recordings written by the real simulator.

Fixtures in ``tests/fixtures/roboreco/`` are produced by
``pyrobosimulator/examples/make_handoff_fixtures.py`` (not hand-authored), so
these tests catch drift between what the simulator writes and what this
converter assumes:

- cameras slower than the physics step (sample-and-hold + ``image_age_s``);
- two robots carrying the same sensor name (no merged camera features);
- an obstacle's ground truth written before the robots';
- recordings with world state only (no ground truth / sensors);
- provenance-v1 passed through unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import pyroboframes as prf

pytest.importorskip("mcap")
pa_pq = pytest.importorskip("pyarrow.parquet")

from pyroboframes.roboreco import convert_roboreco_mcap  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures" / "roboreco"
CAMS = ("robot_1.rgb_front", "robot_2.rgb_front")


@pytest.fixture(scope="module")
def two_robots(tmp_path_factory):
    out = tmp_path_factory.mktemp("two_robots")
    report = convert_roboreco_mcap(
        str(FIXTURES / "handoff_two_robots.mcap"), str(out), images_as_video=False
    )
    table = pa_pq.read_table(out / "data" / "chunk-000" / "file-000.parquet")
    info = json.loads((out / "meta" / "info.json").read_text())
    return report, table, info


def test_primary_robot_is_a_robot_not_first_gt_channel(two_robots):
    report, _, info = two_robots
    assert report["robot"] == "robot_1"
    assert info["robot_type"] == "sim:robot_1"


def test_cameras_with_same_name_stay_separate(two_robots):
    report, table, info = two_robots
    for cam in CAMS:
        assert f"observation.images.{cam}" in report["features"]
        assert info["features"][f"observation.images.{cam}"]["dtype"] == "rgb"
    shapes = {cam: info["features"][f"observation.images.{cam}"]["shape"] for cam in CAMS}
    assert shapes["robot_1.rgb_front"] == [120, 160, 3]
    assert shapes["robot_2.rgb_front"] == [96, 128, 3]
    assert "observation.images.rgb_front" not in report["features"]
    assert table.num_rows == report["frames"] == 60


def test_slow_camera_is_held_with_age(two_robots):
    _, table, info = two_robots
    dt = 1.0 / info["fps"]
    for cam in CAMS:
        age = np.array(table.column(f"observation.image_age_s.{cam}").to_pylist(), np.float64)[:, 0]
        assert not np.isnan(age).any()  # camera fires on the first step
        assert age.min() == pytest.approx(0.0)
        assert age.max() <= 1.0 / 30.0 + dt + 1e-9
        fresh = int(np.sum(np.isclose(age, 0.0)))
        assert fresh == 4  # 30 Hz camera over 0.12 s


def test_fps_matches_timestamps(two_robots):
    _, table, info = two_robots
    ts = np.array(table.column("observation.timestamp_ns").to_pylist()).ravel()
    assert info["fps"] == pytest.approx(1e9 / np.median(np.diff(ts)))
    assert info["fps"] == pytest.approx(500.0)


def test_gt_feature_keys_match_camera_keys(two_robots):
    report, table, _ = two_robots
    gt = [f for f in report["features"] if f.startswith("annotations.gt.")]
    assert gt and all(f.split(".")[2] + "." + f.split(".")[3] in CAMS for f in gt)
    box_cols = [f for f in gt if f.endswith(report_eid(table, "target_box"))]
    assert len(box_cols) == 2  # target visible from both robots' cameras
    for col in box_cols:
        assert not np.isnan(np.array(table.column(col).to_pylist(), np.float64)).any()


def report_eid(table, _name):
    # entity ids are uuid5(seed, name); the box is the only static entity, whose
    # obj3d column never moves
    for col in table.column_names:
        if col.startswith("annotations.obj3d."):
            v = np.array(table.column(col).to_pylist(), np.float64)
            if np.allclose(v, v[0]) and np.isclose(v[0][0], 7.0):
                return col[len("annotations.obj3d."):]
    raise AssertionError("target_box entity not found")


def test_provenance_passes_through_unchanged(two_robots):
    _, _, info = two_robots
    prov = info["dataset_provenance_sync"]
    assert prov["schema_version"] == "provenance-v1"
    assert prov["scenario_id"] == "handoff-fixture"
    assert prov["world_id"] == "flat-floor"
    assert prov["seed"] == 11
    assert prov["producer"]["repo"] == "pyrobosimulator"
    assert "git_commit" in prov["producer"]
    assert len(prov["sim_config"]["profile_sha256"]) == 64


def test_state_only_recording_converts(tmp_path):
    report = convert_roboreco_mcap(
        str(FIXTURES / "handoff_state_only.mcap"), str(tmp_path / "ds"), images_as_video=False
    )
    assert report["robot"] == "robot_1"
    assert report["frames"] == 20
    assert not any(f.startswith("observation.images.") for f in report["features"])
    assert not any(f.startswith("annotations.gt.") for f in report["features"])


def test_recording_clock_is_carried(two_robots):
    _, _, info = two_robots
    clock = info["recording_clock"]
    assert clock["epoch_anchor_ns"] == 1_767_225_600 * 1_000_000_000  # 2026-01-01Z
    assert clock["source"] == "manifest.start_time_utc"


@pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_video_mode_one_mp4_per_camera(tmp_path):
    import subprocess

    report = convert_roboreco_mcap(
        str(FIXTURES / "handoff_two_robots.mcap"), str(tmp_path / "v"), images_as_video=True
    )
    assert report["images_mode"] == "video"
    info = json.loads((tmp_path / "v" / "meta" / "info.json").read_text())
    for cam, (w, h) in {"robot_1.rgb_front": (160, 120), "robot_2.rgb_front": (128, 96)}.items():
        assert info["features"][f"observation.images.{cam}"]["dtype"] == "video"
        mp4 = tmp_path / "v" / "videos" / f"observation.images.{cam}" / "chunk-000" / "file-000.mp4"
        assert mp4.is_file()
        if __import__("shutil").which("ffprobe"):
            probe = json.loads(subprocess.run(
                ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                 "-show_entries", "stream=nb_read_frames,width,height", "-of", "json", str(mp4)],
                capture_output=True, text=True, check=True).stdout)["streams"][0]
            assert (probe["width"], probe["height"]) == (w, h)
            assert int(probe["nb_read_frames"]) == report["frames"]

    # the converted dataset opens in the package's own loader, pictures included
    ds = prf.RoboFrameDataset.from_path(str(tmp_path / "v"))
    assert sorted(ds.cameras) == [
        "observation.images.robot_1.rgb_front",
        "observation.images.robot_2.rgb_front",
    ]
    batch = next(iter(ds.loader(batch_size=2, shuffle=False, cameras=ds.cameras)))
    assert batch["observation.images.robot_1.rgb_front"].shape == (2, 120, 160, 3)


def test_odd_sized_camera_auto_falls_back_to_rgb(tmp_path):
    """H.264 needs even dimensions; 'auto' must not crash on a 4x3 camera."""
    from tests.test_roboreco import _write_mcap  # hand-written 4x3-pixel fixture

    _write_mcap(str(tmp_path / "odd.mcap"))
    report = convert_roboreco_mcap(str(tmp_path / "odd.mcap"), str(tmp_path / "ds"))
    assert report["images_mode"] == "rgb"
    if __import__("shutil").which("ffmpeg"):
        with pytest.raises(ValueError, match="even"):
            convert_roboreco_mcap(str(tmp_path / "odd.mcap"), str(tmp_path / "ds2"),
                                  images_as_video=True)
