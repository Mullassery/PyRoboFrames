"""LeRobot write-back: export tabular feature arrays as a `LeRobotDataset v3.0` directory.

This is the inverse of the reader: given per-feature arrays and episode boundaries, it writes the
v3.0 layout PyRoboFrames (and LeRobot) read — ``meta/info.json``, ``meta/episodes/*.parquet``,
``data/*.parquet`` (fixed-size ``float32`` lists), and ``meta/stats.json``. Round-trips through
:class:`pyroboframes.RoboFrameDataset`. Camera frames are encoded with ffmpeg.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"


def _choose_fps(asked: float | None, stated: float | None, warnings: list[str]) -> float:
    """The rate the caller asked for, else the one the file states, else 30 with a warning."""
    fps = asked if asked is not None else stated
    if fps is None:
        fps = 30.0
        warnings.append("The file states no step rate; 30 fps assumed. Pass fps to set it.")
    fps = float(fps)
    if not 0 < fps < float("inf"):
        raise ValueError(f"fps must be a positive number, got {fps}")
    return fps


def _all_stats(arrays: dict[str, np.ndarray]) -> dict[str, dict]:
    """Statistics per feature, for ``meta/stats.json``.

    Rows with NaN or infinity (a hidden box, no GPS fix yet) are not counted: one of them would
    turn every number into NaN, which JSON cannot hold. A feature with no other rows is left out.
    """
    stats = {}
    for name, arr in arrays.items():
        known = arr[np.isfinite(arr).reshape(len(arr), -1).all(axis=1)]
        if len(known):
            stats[name] = _feature_stats(known)
    return stats


def _feature_stats(arr: np.ndarray) -> dict:
    """Per-dimension mean/std/min/max + scalar count for a ``[N, D]`` feature."""
    return {
        "mean": arr.mean(axis=0).tolist(),
        "std": arr.std(axis=0).tolist(),
        "min": arr.min(axis=0).tolist(),
        "max": arr.max(axis=0).tolist(),
        "count": int(arr.shape[0]),
    }


_CODEC_TO_ENCODER = {
    "h264": "libx264",
    "hevc": "libx265",
    "av1": "libsvtav1",
}


def encode_video_frames(
    frames: np.ndarray,
    output_path: str,
    fps: float = 30.0,
    codec: str = "h264",
    crf: int = 23,
    profile: str | None = None,
) -> None:
    """Encode a ``[N, H, W, 3]`` uint8 array to an MP4 file using FFmpeg.

    Args:
        frames: Video frames as ``[N, H, W, 3]`` uint8 numpy array.
        output_path: Path to write the ``.mp4`` file.
        fps: Frame rate.
        codec: ``"h264"`` (default), ``"hevc"``, or ``"av1"``.
        crf: Constant Rate Factor quality (lower = better quality, larger file).
        profile: Codec profile (e.g. ``"main"`` for HEVC). ``None`` uses the encoder default.

    Raises:
        ValueError: If codec is not supported.
        RuntimeError: If ffmpeg is not on PATH or encoding fails.
    """
    import shutil
    import subprocess

    if codec not in _CODEC_TO_ENCODER:
        raise ValueError(
            f"codec must be one of {list(_CODEC_TO_ENCODER)}, got {codec!r}"
        )
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found on PATH; install ffmpeg to encode video")

    frames = np.asarray(frames, dtype=np.uint8)
    if frames.ndim != 4 or frames.shape[3] != 3:
        raise ValueError(f"frames must be [N, H, W, 3] uint8, got shape {frames.shape}")

    n, h, w, _ = frames.shape
    encoder = _CODEC_TO_ENCODER[codec]

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-c:v",
        encoder,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
    ]
    if profile:
        cmd += ["-profile:v", profile]
    cmd.append(output_path)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    proc = subprocess.run(
        cmd,
        input=frames.tobytes(),
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg encode failed (codec={codec}, crf={crf}):\n"
            + proc.stderr.decode(errors="replace")
        )


def write_lerobot_dataset(
    path: str,
    features: dict[str, np.ndarray],
    episode_lengths: list[int],
    fps: float = 30.0,
    robot_type: str | None = None,
    video_codec: str = "h264",
    video_profile: str | None = None,
    video_crf: int = 23,
    videos: dict[str, np.ndarray] | None = None,
) -> None:
    """Write a LeRobotDataset v3.0 at ``path``.

    ``features`` maps each feature name (e.g. ``observation.state``, ``action``) to a ``[N, D]``
    array; all features must share ``N``, the total frame count. ``episode_lengths`` partitions the
    ``N`` frames into episodes (in order) and must sum to ``N``.

    Args:
        video_codec: Video codec (``"h264"`` [default], ``"hevc"``, ``"av1"``).
        video_profile: Codec profile (e.g., ``"main"`` for HEVC). None = encoder default.
        video_crf: Constant Rate Factor quality. Lower = better quality, larger file (default 23).
        videos: ``{feature: [N, H, W, 3] uint8}`` camera frames, one per row. Needs ffmpeg.
    """
    if not features:
        raise ValueError("at least one feature is required")
    if video_codec not in _CODEC_TO_ENCODER:
        raise ValueError(
            f"video_codec must be one of {list(_CODEC_TO_ENCODER)}, got {video_codec!r}"
        )

    arrays = {name: np.asarray(v, dtype=np.float32) for name, v in features.items()}
    for name, arr in arrays.items():
        if arr.ndim != 2:
            raise ValueError(
                f"feature {name!r} must be 2-D [N, D], got shape {arr.shape}"
            )
    total = next(iter(arrays.values())).shape[0]
    if any(arr.shape[0] != total for arr in arrays.values()):
        raise ValueError("all features must have the same number of frames")
    if sum(episode_lengths) != total:
        raise ValueError(
            f"episode_lengths sum ({sum(episode_lengths)}) != total frames ({total})"
        )

    videos = videos or {}
    for name, frames in videos.items():
        if len(frames) != total:
            raise ValueError(f"video {name!r} has {len(frames)} frames, expected {total}")
        encode_video_frames(
            frames,
            os.path.join(path, VIDEO_PATH.format(video_key=name, chunk_index=0, file_index=0)),
            fps=fps,
            codec=video_codec,
            crf=video_crf,
            profile=video_profile,
        )

    os.makedirs(os.path.join(path, "meta", "episodes", "chunk-000"), exist_ok=True)
    os.makedirs(os.path.join(path, "data", "chunk-000"), exist_ok=True)

    _write_data(path, arrays)
    _write_episodes(path, episode_lengths, fps, list(videos))
    _write_info(
        path,
        arrays,
        episode_lengths,
        total,
        fps,
        robot_type,
        video_codec,
        video_profile,
        video_crf,
        {name: list(np.shape(frames)[1:]) for name, frames in videos.items()},
    )
    _write_stats(path, arrays)


def _write_data(path: str, arrays: dict[str, np.ndarray]) -> None:
    columns = {}
    for name, arr in arrays.items():
        dim = arr.shape[1]
        values = pa.array(arr.reshape(-1), type=pa.float32())
        columns[name] = pa.FixedSizeListArray.from_arrays(values, dim)
    table = pa.table(columns)
    pq.write_table(table, os.path.join(path, "data", "chunk-000", "file-000.parquet"))


def _write_episodes(
    path: str, episode_lengths: list[int], fps: float, video_keys: list[str]
) -> None:
    starts, idx = [], 0
    for length in episode_lengths:
        starts.append(idx)
        idx += length
    ends = [s + length for s, length in zip(starts, episode_lengths)]
    n = len(episode_lengths)
    columns = {
        "episode_index": pa.array(range(n), pa.int64()),
        "length": pa.array(episode_lengths, pa.int64()),
        "dataset_from_index": pa.array(starts, pa.int64()),
        "dataset_to_index": pa.array(ends, pa.int64()),
        "data/chunk_index": pa.array([0] * n, pa.int64()),
        "data/file_index": pa.array([0] * n, pa.int64()),
    }
    for key in video_keys:
        columns[f"videos/{key}/chunk_index"] = pa.array([0] * n, pa.int64())
        columns[f"videos/{key}/file_index"] = pa.array([0] * n, pa.int64())
        columns[f"videos/{key}/from_timestamp"] = pa.array([s / fps for s in starts], pa.float64())
        columns[f"videos/{key}/to_timestamp"] = pa.array([e / fps for e in ends], pa.float64())
    pq.write_table(
        pa.table(columns), os.path.join(path, "meta", "episodes", "chunk-000", "file-000.parquet")
    )


def _write_info(
    path: str,
    arrays: dict[str, np.ndarray],
    episode_lengths: list[int],
    total: int,
    fps: float,
    robot_type: str | None,
    video_codec: str = "h264",
    video_profile: str | None = None,
    video_crf: int = 23,
    video_shapes: dict[str, list[int]] | None = None,
) -> None:
    info = {
        "codebase_version": "v3.0",
        "robot_type": robot_type,
        "fps": fps,
        "total_episodes": len(episode_lengths),
        "total_frames": total,
        "chunks_size": 1000,
        "data_path": DATA_PATH,
        "video_path": VIDEO_PATH,
        "video_codec": video_codec,
        "video_crf": video_crf,
    }
    if video_profile:
        info["video_profile"] = video_profile
    info["features"] = {
        name: {"dtype": "float32", "shape": [arr.shape[1]]}
        for name, arr in arrays.items()
    }
    for name, shape in (video_shapes or {}).items():
        info["features"][name] = {"dtype": "video", "shape": shape}
    with open(os.path.join(path, "meta", "info.json"), "w") as fh:
        json.dump(info, fh, indent=2)


def _write_stats(path: str, arrays: dict[str, np.ndarray]) -> None:
    stats = _all_stats(arrays)
    with open(os.path.join(path, "meta", "stats.json"), "w") as fh:
        json.dump(stats, fh, indent=2)


def write_from_robotics_dataframe(
    dataframe,
    output_path: str,
    reference_topic: str,
    align_tolerance_s: float | None = None,
    fps: float = 30.0,
    robot_type: str | None = None,
    video_codec: str = "h264",
) -> None:
    """Write a RoboticsDataFrame (aligned to a reference topic) as LeRobot v3.0.

    This bridges sensor fusion → LeRobot export. The aligned frame is flattened to feature arrays
    and episode boundaries are inferred from the reference topic's time discontinuities.

    Args:
        dataframe: RoboticsDataFrame with multiple topics
        output_path: Output LeRobot v3.0 directory
        reference_topic: Topic to use for frame times (e.g. '/observation/images')
        align_tolerance_s: Max time difference (seconds) for alignment snapping. None = no tolerance
        fps: Frame rate for the dataset
        robot_type: Optional robot type string (stored in metadata)
        video_codec: Video codec for any video features ("h264", "hevc", "av1")
    """
    from .dataframe import AlignedFrame

    # Align all topics to the reference
    aligned = dataframe.align(reference_topic, tolerance=align_tolerance_s)

    # Extract log_time from reference for episode detection
    ref_frame = dataframe[reference_topic]
    ref_times = ref_frame.log_time

    # Detect episodes: time gaps indicate new episodes
    time_diffs = np.diff(ref_times)
    # Gap threshold: 2x the median frame interval
    median_dt = (
        np.median(time_diffs[time_diffs > 0])
        if np.any(time_diffs > 0)
        else 1_000_000_000
    )
    gap_threshold = median_dt * 2

    episode_boundaries = [0]
    for i, dt in enumerate(time_diffs):
        if dt > gap_threshold:
            episode_boundaries.append(i + 1)
    episode_boundaries.append(len(ref_times))

    # Convert to episode lengths
    episode_lengths = [
        episode_boundaries[i + 1] - episode_boundaries[i]
        for i in range(len(episode_boundaries) - 1)
    ]

    # Build feature dict from aligned frame
    features = {}
    for col in aligned.columns:
        arr = aligned[col]
        # Flatten/reshape to 2D if needed
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        features[col] = arr.astype(np.float32)

    write_lerobot_dataset(
        output_path,
        features=features,
        episode_lengths=episode_lengths,
        fps=fps,
        robot_type=robot_type,
        video_codec=video_codec,
    )
