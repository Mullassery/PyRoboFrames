"""
Format registry and loader for multiple robot learning dataset formats.

Supports:
- LeRobot v3.0 directories
- GR00T-compatible LeRobot v2.1 with ``meta/modality.json``
- RLDS (TF Records, Open X-Embodiment)
- HDF5 (hierarchical data)
- Custom formats via plugin system

This CRITICAL feature unblocks teams using non-LeRobot datasets.
"""

from typing import Dict, List, Optional, Callable, Any, Type
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import json
import logging

logger = logging.getLogger(__name__)


class DatasetFormat(Enum):
    """Supported dataset formats."""

    LEROBOT = "lerobot"
    GROOT = "gr00t"
    RLDS = "rlds"
    HDF5 = "hdf5"
    NETCDF = "netcdf"
    SIMREADY = "simready"
    USD = "usd"
    ROBORECO_MCAP = "roboreco-mcap"
    CUSTOM = "custom"


@dataclass
class FormatSpec:
    """Specification for a dataset format."""

    name: str
    format_enum: DatasetFormat
    file_extensions: List[str]
    loader_class: Type
    supports_streaming: bool
    supports_random_access: bool
    description: str


class DatasetLoader:
    """Base class for dataset loaders."""

    def __init__(self, path: str):
        self.path = Path(path)

    def load_episode(self, episode_id: int) -> Dict[str, Any]:
        """Load a single episode."""
        raise NotImplementedError

    def load_frame(self, episode_id: int, frame_idx: int) -> Dict[str, Any]:
        """Load a single frame."""
        raise NotImplementedError

    def get_episode_count(self) -> int:
        """Get total number of episodes."""
        raise NotImplementedError

    def get_metadata(self) -> Dict[str, Any]:
        """Get dataset metadata."""
        raise NotImplementedError


class LeRobotLoader(DatasetLoader):
    """Loader for LeRobot v3.0 directories: the columns stored in ``data/*.parquet``.

    Video features are listed in the metadata but not decoded here; use
    :meth:`RoboFrameDataset.loader` for images.
    """

    def __init__(self, path: str):
        import pyarrow as pa
        import pyarrow.parquet as pq

        super().__init__(path)
        info_path = self.path / "meta" / "info.json"
        if not info_path.is_file():
            raise FileNotFoundError(f"{self.path}: not a LeRobot v3.0 dataset (no meta/info.json)")
        self._info = json.loads(info_path.read_text())
        version = self._info.get("codebase_version")
        if version != "v3.0":
            raise ValueError(f"{self.path}: LeRobot {version} is not supported, expected v3.0")

        needed = [
            "episode_index",
            "dataset_from_index",
            "dataset_to_index",
            "data/chunk_index",
            "data/file_index",
        ]
        shards = sorted((self.path / "meta" / "episodes").rglob("*.parquet"))
        if not shards:
            raise FileNotFoundError(f"{self.path}: no episode index under meta/episodes")
        rows = pa.concat_tables([pq.read_table(p, columns=needed) for p in shards]).to_pylist()
        self._episodes = {row["episode_index"]: row for row in rows}
        # Frame indices count over the whole dataset, table rows over one file.
        self._file_start: Dict[tuple, int] = {}
        for row in rows:
            key = (row["data/chunk_index"], row["data/file_index"])
            start = row["dataset_from_index"]
            self._file_start[key] = min(start, self._file_start.get(key, start))
        self._open_file: tuple = (None, None)

    def _table(self, key: tuple) -> Any:
        import pyarrow.parquet as pq

        if self._open_file[0] != key:
            template = self._info.get(
                "data_path", "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
            )
            path = self.path / template.format(chunk_index=key[0], file_index=key[1])
            self._open_file = (key, pq.read_table(path))
        return self._open_file[1]

    def load_episode(self, episode_id: int) -> Dict[str, Any]:
        """``{column: array}`` with one row per frame of the episode."""
        if episode_id not in self._episodes:
            raise IndexError(f"{self.path}: no episode {episode_id}")
        episode = self._episodes[episode_id]
        key = (episode["data/chunk_index"], episode["data/file_index"])
        start = episode["dataset_from_index"]
        table = self._table(key).slice(
            start - self._file_start[key], episode["dataset_to_index"] - start
        )
        return {name: _to_numpy(table.column(name)) for name in table.column_names}

    def load_frame(self, episode_id: int, frame_idx: int) -> Dict[str, Any]:
        """``{column: value}`` for one frame of the episode."""
        return {name: values[frame_idx] for name, values in self.load_episode(episode_id).items()}

    def get_episode_count(self) -> int:
        """Number of episodes in the episode index."""
        return len(self._episodes)

    def get_metadata(self) -> Dict[str, Any]:
        """Dataset facts from ``meta/info.json``."""
        return {
            "format": "lerobot",
            "path": str(self.path),
            "description": "LeRobot v3.0",
            "fps": self._info.get("fps"),
            "robot_type": self._info.get("robot_type"),
            "total_frames": self._info.get("total_frames"),
            "features": list(self._info.get("features", {})),
        }


def _to_numpy(column: Any) -> Any:
    """Arrow column to NumPy: ``[N, D]`` for fixed-size vectors, else ``[N]``."""
    import numpy as np
    import pyarrow as pa

    kind = column.type
    if pa.types.is_fixed_size_list(kind):
        return np.asarray(column.combine_chunks().flatten()).reshape(-1, kind.list_size)
    if pa.types.is_list(kind) or pa.types.is_large_list(kind):
        rows = column.to_pylist()
        same = len({len(r) for r in rows if r is not None}) == 1 and None not in rows
        return np.array(rows) if same else np.array(rows, dtype=object)
    return column.to_numpy()


class RLDSLoader(DatasetLoader):
    """Loader for RLDS (TF Records) format."""

    def load_episode(self, episode_id: int) -> Dict[str, Any]:
        """Load RLDS episode from TF Records."""
        try:
            import tensorflow as tf
        except ImportError:
            raise ImportError(
                "RLDS support requires tensorflow. Install: pip install tensorflow"
            )

        # Read TF Record dataset
        raw_dataset = tf.data.TFRecordDataset(
            str(self.path / f"episode_{episode_id:06d}.tfrecord")
        )
        episode_data = {"frames": []}

        for raw_record in raw_dataset:
            example = tf.train.Example()
            example.ParseFromString(raw_record.numpy())
            frame = self._parse_tf_example(example)
            episode_data["frames"].append(frame)

        episode_data["episode_id"] = episode_id
        episode_data["n_frames"] = len(episode_data["frames"])
        return episode_data

    def load_frame(self, episode_id: int, frame_idx: int) -> Dict[str, Any]:
        """Load single frame from RLDS."""
        episode = self.load_episode(episode_id)
        if frame_idx >= len(episode["frames"]):
            raise IndexError(
                f"Frame {frame_idx} out of range (max {len(episode['frames'])-1})"
            )
        return episode["frames"][frame_idx]

    def get_episode_count(self) -> int:
        """Count RLDS episodes by finding TF Record files."""
        tfrecord_files = list(self.path.glob("episode_*.tfrecord"))
        return len(tfrecord_files)

    def get_metadata(self) -> Dict[str, Any]:
        """Get RLDS metadata."""
        return {
            "format": "rlds",
            "path": str(self.path),
            "description": "RLDS/Open X-Embodiment TF Records format",
            "n_episodes": self.get_episode_count(),
        }

    @staticmethod
    def _parse_tf_example(example: Any) -> Dict[str, Any]:
        """Parse TensorFlow Example proto."""
        feature_dict = example.features.feature
        parsed = {}
        for key, feature in feature_dict.items():
            if feature.HasField("int64_list"):
                parsed[key] = feature.int64_list.value
            elif feature.HasField("float_list"):
                parsed[key] = feature.float_list.value
            elif feature.HasField("bytes_list"):
                parsed[key] = feature.bytes_list.value
        return parsed


class SimReadyLoader(DatasetLoader):
    """Loader for NVIDIA SimReady/USD stages: what the stage contains.

    Convert the stage with :func:`pyroboframes.convert_simready` to read frames.
    """

    def _dataset(self) -> Any:
        from .simready import SimReadyDataset

        return SimReadyDataset.from_path(str(self.path))

    def load_episode(self, episode_id: int) -> Dict[str, Any]:
        """The stage's articulations, cameras, joints, frame rate and time range."""
        dataset = self._dataset()
        count = dataset.episode_count()
        if not 0 <= episode_id < count:
            raise IndexError(f"{self.path}: no episode {episode_id}, the stage has {count}")
        return {**dataset.inspect(), "episode_id": episode_id, "path": str(self.path)}

    def load_frame(self, episode_id: int, frame_idx: int) -> Dict[str, Any]:
        raise NotImplementedError(
            "USD stages are not read frame by frame; convert with convert_simready() first"
        )

    def get_episode_count(self) -> int:
        """Count SimReady/USD episodes."""
        return self._dataset().episode_count()

    def get_metadata(self) -> Dict[str, Any]:
        """Get SimReady/USD metadata."""
        info = self._dataset().inspect()
        return {
            "format": "simready",
            "path": str(self.path),
            "description": "NVIDIA SimReady/USD format",
            "simready_profile": info["simready_profile"],
            "articulations": len(info["articulations"]),
            "cameras": len(info["cameras"]),
        }


class HDF5Loader(DatasetLoader):
    """Loader for HDF5 hierarchical format."""

    def load_episode(self, episode_id: int) -> Dict[str, Any]:
        """Load HDF5 episode."""
        try:
            import h5py
        except ImportError:
            raise ImportError("HDF5 support requires h5py. Install: pip install h5py")

        with h5py.File(self.path, "r") as f:
            episode_key = f"episode_{episode_id:06d}"
            if episode_key not in f:
                raise KeyError(f"Episode {episode_key} not found in HDF5")

            episode_group = f[episode_key]
            episode_data = {}

            # Recursively load all datasets
            def load_dataset(name, obj):
                if isinstance(obj, h5py.Dataset):
                    episode_data[name] = obj[()].tolist()

            episode_group.visititems(load_dataset)
            episode_data["episode_id"] = episode_id
            return episode_data

    def load_frame(self, episode_id: int, frame_idx: int) -> Dict[str, Any]:
        """Load single frame from HDF5."""
        try:
            import h5py
        except ImportError:
            raise ImportError("HDF5 support requires h5py. Install: pip install h5py")

        with h5py.File(self.path, "r") as f:
            episode_key = f"episode_{episode_id:06d}"
            frame_path = f"{episode_key}/frame_{frame_idx:06d}"

            if frame_path not in f:
                raise KeyError(f"Frame {frame_path} not found in HDF5")

            frame_group = f[frame_path]
            frame_data = {}

            def load_dataset(name, obj):
                if isinstance(obj, h5py.Dataset):
                    frame_data[name] = obj[()].tolist()

            frame_group.visititems(load_dataset)
            return frame_data

    def get_episode_count(self) -> int:
        """Count HDF5 episodes."""
        try:
            import h5py
        except ImportError:
            raise ImportError("HDF5 support requires h5py. Install: pip install h5py")

        with h5py.File(self.path, "r") as f:
            episodes = [k for k in f.keys() if k.startswith("episode_")]
            return len(episodes)

    def get_metadata(self) -> Dict[str, Any]:
        """Get HDF5 metadata."""
        return {
            "format": "hdf5",
            "path": str(self.path),
            "description": "HDF5 hierarchical format",
            "n_episodes": self.get_episode_count(),
        }


class FormatRegistry:
    """
    Registry for dataset formats and their loaders.

    Allows plugging in custom format loaders.
    """

    def __init__(self):
        self.formats: Dict[DatasetFormat, FormatSpec] = {}
        self._register_builtin_formats()

    def _register_builtin_formats(self):
        """Register built-in formats."""
        from .gr00t import Gr00tLeRobotV2Loader

        self.register(
            DatasetFormat.LEROBOT,
            FormatSpec(
                name="LeRobot",
                format_enum=DatasetFormat.LEROBOT,
                file_extensions=[".jsonl", ".parquet"],
                loader_class=LeRobotLoader,
                supports_streaming=True,
                supports_random_access=False,
                description="LeRobot JSONL/Parquet format from HuggingFace",
            ),
        )

        self.register(
            DatasetFormat.GROOT,
            FormatSpec(
                name="GR00T",
                format_enum=DatasetFormat.GROOT,
                file_extensions=[".jsonl", ".parquet"],
                loader_class=Gr00tLeRobotV2Loader,
                supports_streaming=False,
                supports_random_access=True,
                description="GR00T-compatible LeRobot v2.1 dataset with modality.json",
            ),
        )

        self.register(
            DatasetFormat.RLDS,
            FormatSpec(
                name="RLDS",
                format_enum=DatasetFormat.RLDS,
                file_extensions=[".tfrecord"],
                loader_class=RLDSLoader,
                supports_streaming=True,
                supports_random_access=False,
                description="Open X-Embodiment RLDS TF Records format",
            ),
        )

        self.register(
            DatasetFormat.HDF5,
            FormatSpec(
                name="HDF5",
                format_enum=DatasetFormat.HDF5,
                file_extensions=[".h5", ".hdf5"],
                loader_class=HDF5Loader,
                supports_streaming=False,
                supports_random_access=True,
                description="Hierarchical HDF5 format",
            ),
        )

        # NVIDIA SimReady/USD support
        try:
            self.register(
                DatasetFormat.SIMREADY,
                FormatSpec(
                    name="SimReady",
                    format_enum=DatasetFormat.SIMREADY,
                    file_extensions=[".usd", ".usda", ".usdc", ".usdz"],
                    loader_class=SimReadyLoader,
                    supports_streaming=False,
                    supports_random_access=True,
                    description="NVIDIA SimReady/USD format for robotics simulation",
                ),
            )
            self.register(
                DatasetFormat.USD,
                FormatSpec(
                    name="USD",
                    format_enum=DatasetFormat.USD,
                    file_extensions=[".usd", ".usda", ".usdc", ".usdz"],
                    loader_class=SimReadyLoader,
                    supports_streaming=False,
                    supports_random_access=True,
                    description="OpenUSD format",
                ),
            )
        except Exception:
            pass  # Graceful degradation if not available

        # roboreco-v1 MCAP conversions (ECOSYSTEM Phase 3) — lazily import so
        # the mcap/pillow extras stay optional.
        try:
            from .roboreco import RoboRecoLoader

            self.register(
                DatasetFormat.ROBORECO_MCAP,
                FormatSpec(
                    name="roboreco-mcap",
                    format_enum=DatasetFormat.ROBORECO_MCAP,
                    file_extensions=[".mcap"],
                    loader_class=RoboRecoLoader,
                    supports_streaming=True,
                    supports_random_access=True,
                    description="roboreco-v1 MCAP recordings converted to LeRobot v3.0",
                ),
            )
        except ImportError:
            pass  # Graceful degradation if mcap/pillow extras are not installed

    def register(self, format_enum: DatasetFormat, spec: FormatSpec):
        """Register a format loader."""
        self.formats[format_enum] = spec
        logger.info(
            f"Registered format: {spec.name} ({', '.join(spec.file_extensions)})"
        )

    def register_custom(
        self,
        name: str,
        file_extensions: List[str],
        loader_class: Type,
        description: str = "",
    ):
        """Register a custom format loader."""
        spec = FormatSpec(
            name=name,
            format_enum=DatasetFormat.CUSTOM,
            file_extensions=file_extensions,
            loader_class=loader_class,
            supports_streaming=False,
            supports_random_access=False,
            description=description,
        )
        self.register(DatasetFormat.CUSTOM, spec)

    def get_loader(
        self, dataset_path: str, format_hint: Optional[str] = None
    ) -> DatasetLoader:
        """
        Get appropriate loader for dataset path.

        Args:
            dataset_path: Path to dataset
            format_hint: Optional format hint (LeRobot, RLDS, HDF5, etc.)

        Returns:
            Instantiated loader
        """
        path = Path(dataset_path)

        # Try format hint first
        if format_hint:
            for fmt, spec in self.formats.items():
                if spec.name.lower() == format_hint.lower():
                    logger.info(f"Using {spec.name} loader (hint)")
                    return spec.loader_class(dataset_path)

        if (path / "meta" / "modality.json").is_file():
            logger.info("Auto-detected GR00T format from meta/modality.json")
            return self.formats[DatasetFormat.GROOT].loader_class(str(path))

        # A LeRobot-style dir carrying roboreco provenance is a roboreco conversion.
        info_path = path / "meta" / "info.json"
        if info_path.is_file():
            try:
                info = json.loads(info_path.read_text())
                if "dataset_provenance_sync" in info:
                    logger.info("Auto-detected roboreco-mcap format from info.json")
                    return self.formats[DatasetFormat.ROBORECO_MCAP].loader_class(
                        str(path)
                    )
                if info.get("codebase_version") == "v3.0":
                    logger.info("Auto-detected LeRobot v3.0 from info.json")
                    return self.formats[DatasetFormat.LEROBOT].loader_class(str(path))
            except (ValueError, OSError):
                pass

        # Auto-detect by file extension
        for fmt, spec in self.formats.items():
            for ext in spec.file_extensions:
                if path.suffix == ext or any(p.suffix == ext for p in path.glob("*")):
                    logger.info(f"Auto-detected {spec.name} format from {path.suffix}")
                    return spec.loader_class(dataset_path)

        raise ValueError(
            f"Cannot determine dataset format for {dataset_path}. "
            f"Provide format_hint or use supported extensions: {self._all_extensions()}"
        )

    def list_formats(self) -> Dict[str, FormatSpec]:
        """List all registered formats."""
        return {spec.name: spec for spec in self.formats.values()}

    def _all_extensions(self) -> List[str]:
        """Get all supported file extensions."""
        exts = set()
        for spec in self.formats.values():
            exts.update(spec.file_extensions)
        return sorted(list(exts))


# Global registry instance
_registry: Optional[FormatRegistry] = None


def get_registry() -> FormatRegistry:
    """Get or create global format registry."""
    global _registry
    if _registry is None:
        _registry = FormatRegistry()
    return _registry


def load_dataset(dataset_path: str, format_hint: Optional[str] = None) -> DatasetLoader:
    """
    Load dataset with automatic or hinted format detection.

    Args:
        dataset_path: Path to dataset
        format_hint: Optional format (LeRobot, RLDS, HDF5)

    Returns:
        Loader instance ready to load episodes/frames

    Example:
        loader = load_dataset("/path/to/dataset", format_hint="HDF5")
        episode = loader.load_episode(0)
    """
    registry = get_registry()
    return registry.get_loader(dataset_path, format_hint)
