"""Loaders, versioning, compression and helpers return what is really in the data."""

import json
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import pyroboframes as prf
from pyroboframes import hub, rlds, warnings as prf_warnings
from pyroboframes.compression import CompressionPipeline, DeltaEncoder
from pyroboframes.gpu_acceleration import GPUTransforms, OpticalFlowEstimator
from pyroboframes.lerobot import write_lerobot_dataset
from pyroboframes.versioning import DatasetVersion

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def _dataset(path, start, lengths, videos=None, **kwargs):
    n = sum(lengths)
    state = np.arange(start, start + 2 * n, dtype=np.float32).reshape(n, 2)
    write_lerobot_dataset(
        str(path), {"observation.state": state}, lengths, videos=videos, **kwargs
    )
    return state


# ---- LeRobot loader and versioning


def test_lerobot_loader_reads_the_rows_of_each_episode(tmp_path):
    state = _dataset(tmp_path / "d", 0, [3, 2], fps=20)
    loader = prf.load_dataset(str(tmp_path / "d"))
    assert loader.get_episode_count() == 2
    assert loader.get_metadata()["fps"] == 20
    np.testing.assert_array_equal(loader.load_episode(1)["observation.state"], state[3:])
    np.testing.assert_array_equal(loader.load_frame(0, 2)["observation.state"], state[2])
    with pytest.raises(IndexError):
        loader.load_episode(2)


def test_append_keeps_old_and_new_episodes(tmp_path):
    first = _dataset(tmp_path / "d", 0, [3, 2])
    second = _dataset(tmp_path / "new", 100, [4])
    third = _dataset(tmp_path / "newer", 500, [1, 2])
    versions = DatasetVersion(tmp_path / "d")
    v2 = versions.append(tmp_path / "new", tag="v2")
    v3 = versions.append(prf.RoboFrameDataset.from_path(str(tmp_path / "newer")), tag="v3")

    everything = np.concatenate([first, second, third])
    ds = prf.RoboFrameDataset.from_path(str(v3))
    assert (ds.num_episodes, ds.num_frames) == (5, 12)
    assert ds.validate().ok
    batch = next(iter(ds.loader(batch_size=12, shuffle=False)))
    np.testing.assert_array_equal(batch["observation.state"], everything)
    loader = prf.load_dataset(str(v3))
    np.testing.assert_array_equal(loader.load_episode(4)["observation.state"], third[1:])

    stats = json.loads((v3 / "meta" / "stats.json").read_text())["observation.state"]
    np.testing.assert_allclose(stats["mean"], everything.mean(axis=0), rtol=1e-6)
    np.testing.assert_allclose(stats["std"], everything.std(axis=0), rtol=1e-6)
    assert stats["count"] == 12

    assert prf.RoboFrameDataset.from_path(str(v2)).num_episodes == 3
    assert prf.RoboFrameDataset.from_path(str(tmp_path / "d")).num_episodes == 2
    assert versions.rollback("v2") and versions.get_version_path() == v2


def test_append_refuses_a_different_dataset_and_leaves_nothing(tmp_path):
    _dataset(tmp_path / "d", 0, [3])
    _dataset(tmp_path / "new", 0, [3], fps=10)
    with pytest.raises(ValueError, match="fps"):
        DatasetVersion(tmp_path / "d").append(tmp_path / "new", tag="v2")
    assert not (tmp_path / "d_v2").exists()


@needs_ffmpeg
def test_written_and_appended_video_is_decoded(tmp_path):
    key = "observation.images.cam"
    for name, level in (("d", 40), ("new", 200)):
        frames = np.full((3, 32, 48, 3), level, np.uint8)
        _dataset(tmp_path / name, 0, [3], videos={key: frames})
    path = DatasetVersion(tmp_path / "d").append(tmp_path / "new", tag="v2")
    ds = prf.RoboFrameDataset.from_path(str(path))
    assert ds.cameras == [key]
    images = np.asarray(next(iter(ds.loader(batch_size=6, shuffle=False, cameras=[key])))[key])
    assert images.shape == (6, 32, 48, 3)
    np.testing.assert_allclose(images.mean(axis=(1, 2, 3)), [40] * 3 + [200] * 3, atol=6)


# ---- hub


def test_partial_download_asks_for_the_named_episode_only(tmp_path, monkeypatch):
    hf = pytest.importorskip("huggingface_hub")
    key = "observation.images.cam"
    root = tmp_path / "repo"
    info = {
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
    }
    (root / "meta" / "episodes").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(info))
    pq.write_table(
        pa.table(
            {
                "episode_index": [0, 1],
                "data/chunk_index": [0, 0],
                "data/file_index": [0, 1],
                f"videos/{key}/chunk_index": [0, 0],
                f"videos/{key}/file_index": [0, 2],
            }
        ),
        root / "meta" / "episodes" / "e.parquet",
    )
    wanted = ["data/chunk-000/file-001.parquet", f"videos/{key}/chunk-000/file-002.mp4"]
    asked = []

    def snapshot(allow_patterns, **kwargs):
        asked.append(allow_patterns)
        for name in allow_patterns:
            if "*" not in name and "no_video" not in str(kwargs["repo_id"]):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).touch()
        return str(root)

    monkeypatch.setattr(hf, "snapshot_download", snapshot)
    with pytest.raises(FileNotFoundError):
        hub.download_lerobot_dataset("t/no_video", episodes=[1])
    assert hub.download_lerobot_dataset("t/d", episodes=[1]) == str(root)
    assert asked[-1] == wanted
    with pytest.raises(ValueError, match="no episodes"):
        hub.download_lerobot_dataset("t/d", episodes=[7])


# ---- RLDS


def _rlds():
    def step(i):
        return {
            "observation": {"image": np.full((32, 48, 3), 90, np.uint8), "q": np.ones(3) * i},
            "action": np.array([i], np.float32),
            "language_instruction": b"pick",
        }

    return rlds.RLDSDataset([{"steps": [step(i) for i in range(3)]}], "t")


def test_rlds_names_what_it_skips(tmp_path, monkeypatch):
    monkeypatch.setattr(rlds.shutil, "which", lambda _: None)
    report = _rlds().to_lerobot(str(tmp_path / "out"))
    assert set(report.skipped_keys) == {"observation.image", "language_instruction"}
    assert any("30 fps assumed" in w for w in report.warnings)
    assert prf.RoboFrameDataset.from_path(str(tmp_path / "out")).num_frames == 3


@needs_ffmpeg
def test_rlds_images_become_video(tmp_path):
    report = _rlds().to_lerobot(str(tmp_path / "out"), fps=5)
    assert report.skipped_keys == ["language_instruction"]
    ds = prf.RoboFrameDataset.from_path(str(tmp_path / "out"))
    assert ds.fps == 5
    image = np.asarray(next(iter(ds.loader(batch_size=3, cameras=ds.cameras)))["observation.image"])
    assert image.shape == (3, 32, 48, 3) and abs(image.mean() - 90) < 6


def test_rlds_dataframe_holds_the_steps():
    df = _rlds().to_robotics_dataframe(fps=10)
    np.testing.assert_array_equal(df["action"].column("data[0]"), [0, 1, 2])
    np.testing.assert_array_equal(df["action"].log_time, [0, 100_000_000, 200_000_000])


# ---- compression


@pytest.mark.parametrize("window", [1, 7, 64])
def test_delta_round_trip(window):
    rng = np.random.default_rng(0)
    ints = rng.integers(-(2**40), 2**40, (200, 3))
    floats = rng.normal(5, 1, (200, 3)).cumsum(axis=0).astype(np.float32)
    encoder = DeltaEncoder(window)
    np.testing.assert_array_equal(encoder.decode(*encoder.encode(ints)), ints)
    np.testing.assert_allclose(encoder.decode(*encoder.encode(floats)), floats, rtol=1e-5)
    unsigned = np.array([5, 1, 250, 0], np.uint8)
    np.testing.assert_array_equal(encoder.decode(*encoder.encode(unsigned))[:, 0], unsigned)


def test_quantized_error_is_within_the_documented_bound():
    values = np.sin(np.arange(500) / 20).astype(np.float32)
    pipeline = CompressionPipeline(DeltaEncoder(window=32), quantize=True)
    packed = pipeline.compress(values)
    assert packed["deltas"].nbytes == values.nbytes / 4
    restored = pipeline.decompress(packed)
    assert restored.shape == values.shape and restored.dtype == values.dtype
    bound = 32 * (packed["delta_max"] - packed["delta_min"]) / 255 / 2
    assert np.abs(restored - values).max() <= bound + 1e-5


# ---- images, motion, hardware


def _texture(size=160):
    from scipy import ndimage

    noise = np.random.default_rng(3).normal(size=(size, size))
    smooth = ndimage.gaussian_filter(noise, 3)
    return (255 * (smooth - smooth.min()) / np.ptp(smooth)).astype(np.float32)


@pytest.mark.parametrize("dx,dy", [(2, -1), (9, 6)])
def test_optical_flow_recovers_a_known_shift(dx, dy):
    pytest.importorskip("scipy")
    first = _texture()
    second = np.roll(first, (dy, dx), axis=(0, 1))
    flow = OpticalFlowEstimator.estimate_lucas_kanade(first, second, window_size=15)
    np.testing.assert_allclose(np.nanmedian(flow[40:-40, 40:-40], axis=(0, 1)), [dx, dy], atol=0.2)


def test_optical_flow_is_unknown_without_texture():
    pytest.importorskip("scipy")
    flat = np.full((64, 64), 100, np.uint8)
    assert np.isnan(OpticalFlowEstimator.estimate_lucas_kanade(flat, flat)).all()


def test_resize_rejects_an_unknown_interpolation():
    with pytest.raises(ValueError, match="interpolation"):
        GPUTransforms().resize(np.zeros((8, 8, 3), np.uint8), (4, 4), interpolation="cubicc")


def test_hardware_report_comes_from_ffmpeg(monkeypatch):
    import subprocess

    listing = "Hardware acceleration methods:\ncuda\nvaapi\n"
    monkeypatch.setattr(shutil, "which", lambda _: "/bin/ffmpeg")
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, listing, "")
    )
    found = prf_warnings.check_hardware_capabilities()
    assert (found["nvdec"], found["vaapi"], found["videotoolbox"]) == (True, True, False)
    monkeypatch.setattr(shutil, "which", lambda _: None)
    assert prf_warnings.check_hardware_capabilities()["hardware_video_decode"] is None


def test_stats_skip_missing_values_and_stay_valid_json(tmp_path):
    import json

    from pyroboframes.lerobot import _all_stats

    nan = float("nan")
    stats = _all_stats(
        {
            "box": np.array([[1.0, 2.0], [nan, nan], [3.0, 6.0]], np.float32),
            "never_seen": np.full((3, 2), nan, np.float32),
            "range": np.array([[1.0], [np.inf], [2.0]], np.float32),
        }
    )
    json.dumps(stats, allow_nan=False)
    assert stats["box"]["mean"] == [2.0, 4.0] and stats["box"]["count"] == 2
    assert stats["range"]["max"] == [2.0]
    assert "never_seen" not in stats
