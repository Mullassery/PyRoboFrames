"""RLDS (Robot Learning Dataset Sharing) reader for Open X-Embodiment datasets.

Reads RLDS/TFRecord datasets from HuggingFace / tensorflow_datasets and converts them
to LeRobot v3.0 Parquet layout compatible with PyRoboFrames.

```python
from pyroboframes.rlds import RLDSDataset, convert_rlds

# From tensorflow_datasets
ds = RLDSDataset.from_tfds("fractal20220817_data", split="train")
convert_rlds("fractal20220817_data", "/out/lerobot_dataset")

# From a local RLDS directory
ds = RLDSDataset.from_directory("/path/to/rlds")
df = ds.to_robotics_dataframe()
```
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

import numpy as np


@dataclass
class ConversionReport:
    """Summary of an RLDS → LeRobot conversion."""

    episodes_converted: int = 0
    features_extracted: list[str] = field(default_factory=list)
    skipped_keys: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"RLDS conversion: {self.episodes_converted} episodes",
            f"  Features: {self.features_extracted}",
        ]
        if self.skipped_keys:
            lines.append(f"  Skipped: {self.skipped_keys}")
        if self.warnings:
            for w in self.warnings:
                lines.append(f"  WARNING: {w}")
        return "\n".join(lines)


class RLDSDataset:
    """Reader for RLDS (Robot Learning Dataset Sharing) / Open X-Embodiment datasets.

    RLDS schema mapping:
    - ``steps[i].observation.*`` → feature columns (prefixed with ``observation.``)
    - ``steps[i].action`` → ``action`` column
    - ``steps[i].reward`` → ``reward`` column (if present)
    - Episode-level metadata is stored in stats

    Args:
        _dataset: Internal TFDS dataset object.
        _name: Dataset name for reporting.
    """

    def __init__(self, _dataset: Any, _name: str = "rlds") -> None:
        self._dataset = _dataset
        self._name = _name

    @classmethod
    def from_tfds(
        cls,
        name: str,
        split: str = "train",
        data_dir: Optional[str] = None,
    ) -> "RLDSDataset":
        """Load an RLDS dataset from tensorflow_datasets.

        Args:
            name: Dataset name (e.g. ``"fractal20220817_data"``).
            split: Dataset split (default: ``"train"``).
            data_dir: Local data directory override.

        Raises:
            ImportError: If ``tensorflow_datasets`` is not installed.
        """
        try:
            import tensorflow_datasets as tfds
        except ImportError as exc:
            raise ImportError(
                "tensorflow_datasets is required: pip install tensorflow_datasets"
            ) from exc

        kwargs: dict[str, Any] = {"split": split}
        if data_dir:
            kwargs["data_dir"] = data_dir
        dataset = tfds.load(name, **kwargs)
        return cls(dataset, name)

    @classmethod
    def from_directory(cls, path: str, split: str = "train") -> "RLDSDataset":
        """Load an RLDS dataset from a local directory of TFRecord files.

        Args:
            path: Directory containing RLDS TFRecord files.
            split: Dataset split name.
        """
        try:
            import tensorflow_datasets as tfds
        except ImportError as exc:
            raise ImportError(
                "tensorflow_datasets is required: pip install tensorflow_datasets"
            ) from exc

        builder = tfds.builder_from_directory(path)
        dataset = builder.as_dataset(split=split)
        return cls(dataset, os.path.basename(path))

    @property
    def feature_names(self) -> list[str]:
        """Return flat feature names from the RLDS step spec."""
        spec = self._dataset.element_spec
        steps = spec.get("steps", spec)
        # nested tf.data datasets wrap the per-step spec
        return list(_flatten_spec(getattr(steps, "element_spec", steps)))

    def to_robotics_dataframe(self, fps: float = 30.0) -> Any:
        """Load as a :class:`~pyroboframes.dataframe.RoboticsDataFrame`.

        Each feature becomes a topic with columns ``episode_index`` and
        ``data[0]``, ``data[1]``, ... Images are left out; use
        :meth:`to_lerobot` for those.

        Args:
            fps: Step rate. RLDS does not store one, so ``log_time`` is the step
                number divided by this.
        """
        import pyarrow as pa

        from .dataframe import RoboticsDataFrame, TopicFrame

        report = ConversionReport()
        arrays, _images, lengths = _collect(self._dataset, self._name, report)
        log_time = np.rint(np.arange(sum(lengths)) * 1e9 / fps).astype(np.int64)
        episode = np.repeat(np.arange(len(lengths)), lengths)
        frames = {}
        for key, values in arrays.items():
            columns = {"log_time": pa.array(log_time), "episode_index": pa.array(episode)}
            for d in range(values.shape[1]):
                columns[f"data[{d}]"] = pa.array(values[:, d])
            frames[key] = TopicFrame(key, pa.table(columns))
        return RoboticsDataFrame(
            frames, {"source": self._name, "assumed_fps": fps, "warnings": report.warnings}
        )

    def to_lerobot(
        self, out_dir: str, video_codec: str = "h264", fps: Optional[float] = None
    ) -> ConversionReport:
        """Convert to a LeRobot v3.0 dataset.

        Args:
            out_dir: Output directory.
            video_codec: Codec for image features (``"h264"`` default). Without
                ffmpeg the images are skipped and named in the report.
            fps: Step rate. RLDS does not store one: 30 is assumed, with a
                warning, when it is not given.
        """
        return _write_lerobot_layout(self._dataset, out_dir, self._name, video_codec, fps)


def _flatten_spec(spec: Any, prefix: str = "") -> dict[str, Any]:
    """Recursively flatten a TFDS FeatureSpec into {key: spec} dict."""
    result: dict[str, Any] = {}
    try:
        for key, val in spec.items():
            full_key = f"{prefix}.{key}" if prefix else key
            try:
                for sub_k, sub_v in val.items():
                    result[f"{full_key}.{sub_k}"] = sub_v
            except (AttributeError, TypeError):
                result[full_key] = val
    except (AttributeError, TypeError):
        pass
    return result


def _flatten_step(step: dict[str, Any], prefix: str = "") -> dict[str, np.ndarray]:
    """Flatten a single RLDS step dict into {key: array}, keeping each value's shape."""
    result: dict[str, np.ndarray] = {}
    for key, val in step.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(val, dict):
            result.update(_flatten_step(val, full_key))
        else:
            result[full_key] = np.asarray(val)
    return result


def _is_image(arr: np.ndarray) -> bool:
    return arr.dtype == np.uint8 and arr.ndim == 3 and arr.shape[2] == 3


def _collect(
    dataset: Any, name: str, report: ConversionReport
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[int]]:
    """``(numeric [N, D], images [N, H, W, 3], episode lengths)`` of a dataset.

    Features that cannot be kept are named in ``report``.
    """
    columns: dict[str, list[np.ndarray]] = {}
    episode_lengths: list[int] = []
    for episode in dataset:
        steps = [_flatten_step(step) for step in episode.get("steps", episode)]
        if not steps:
            continue
        episode_lengths.append(len(steps))
        for step in steps:
            for key, arr in step.items():
                columns.setdefault(key, []).append(arr)
    if not episode_lengths:
        raise ValueError(f"No valid episodes found in RLDS dataset {name!r}.")

    total = sum(episode_lengths)
    arrays: dict[str, np.ndarray] = {}
    images: dict[str, np.ndarray] = {}
    for key, values in columns.items():
        problem = None
        if values[0].dtype.kind not in "fiub":
            problem = f"{values[0].dtype} values are not numeric"
        elif len(values) != total:
            problem = f"present in {len(values)} of {total} steps"
        elif len({v.shape for v in values}) != 1:
            problem = "its shape changes between steps"
        elif _is_image(values[0]):
            images[key] = np.stack(values)
        else:
            arrays[key] = np.stack(values).astype(np.float32).reshape(total, -1)
        if problem:
            report.skipped_keys.append(key)
            report.warnings.append(f"Feature {key!r} skipped: {problem}")
    return arrays, images, episode_lengths


def _write_lerobot_layout(
    dataset: Any,
    out_dir: str,
    name: str,
    video_codec: str = "h264",
    fps: Optional[float] = None,
) -> ConversionReport:
    """Iterate an RLDS dataset and write a LeRobot v3.0 dataset."""
    from .lerobot import write_lerobot_dataset

    report = ConversionReport()
    arrays, images, episode_lengths = _collect(dataset, name, report)
    for key in list(images):
        height, width = images[key].shape[1:3]
        problem = None
        if shutil.which("ffmpeg") is None:
            problem = "ffmpeg is not on PATH to encode it"
        elif height % 2 or width % 2:
            problem = f"video needs an even size, got {width}x{height}"
        if problem:
            del images[key]
            report.skipped_keys.append(key)
            report.warnings.append(f"Image {key!r} skipped: {problem}")
    if not arrays:
        raise ValueError("No features could be extracted from the RLDS dataset.")
    if fps is None:
        fps = 30.0
        report.warnings.append("RLDS stores no step rate; 30 fps assumed. Pass fps= to set it.")

    write_lerobot_dataset(
        out_dir, arrays, episode_lengths, fps=fps, video_codec=video_codec, videos=images
    )
    report.features_extracted = [*arrays, *images]
    report.episodes_converted = len(episode_lengths)
    return report


def convert_rlds(
    name: str,
    out_dir: str,
    split: str = "train",
    data_dir: Optional[str] = None,
    fps: Optional[float] = None,
) -> ConversionReport:
    """Load an RLDS dataset from tensorflow_datasets and convert to LeRobot v3.0.

    Args:
        name: TFDS dataset name (e.g. ``"fractal20220817_data"``).
        out_dir: Output directory for the LeRobot dataset.
        split: Dataset split (default: ``"train"``).
        data_dir: Local TFDS data directory override.
        fps: Step rate, which RLDS does not store (30 assumed, with a warning).

    Returns:
        :class:`ConversionReport` summarising the conversion.
    """
    ds = RLDSDataset.from_tfds(name, split=split, data_dir=data_dir)
    return ds.to_lerobot(out_dir, fps=fps)
