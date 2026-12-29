"""Dataset versioning: add episodes to a LeRobot v3.0 dataset as a new version.

Each version is a complete dataset directory next to the original, so any of them
opens with ``RoboFrameDataset.from_path`` and older ones are never modified.

```python
from pyroboframes.versioning import DatasetVersion

version = DatasetVersion("dataset/")
path = version.append("new_episodes/", tag="v2", description="100 new pick episodes")
ds = prf.RoboFrameDataset.from_path(path)       # dataset_v2/
```
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


class DatasetVersion:
    """Manage dataset versions and incremental updates."""

    METADATA_FILE = ".versions.json"

    def __init__(self, dataset_root: str | Path):
        """Initialize version manager for a dataset.

        Args:
            dataset_root: Root directory of the dataset
        """
        self.root = Path(dataset_root)
        self.metadata_path = self.root / self.METADATA_FILE
        self._metadata = self._load_metadata()

    def _load_metadata(self) -> dict[str, Any]:
        """Load version metadata if it exists."""
        if self.metadata_path.exists():
            with open(self.metadata_path) as f:
                return json.load(f)
        return {
            "versions": [],
            "current": None,
            "created": datetime.now().isoformat(),
        }

    def _save_metadata(self) -> None:
        """Save version metadata."""
        with open(self.metadata_path, "w") as f:
            json.dump(self._metadata, f, indent=2)

    def current_version(self) -> str | None:
        """Get the current version tag."""
        return self._metadata.get("current")

    def list_versions(self) -> list[dict[str, Any]]:
        """List all versions with metadata."""
        return self._metadata.get("versions", [])

    def append(
        self,
        new_episodes: Any,
        tag: str,
        description: str = "",
    ) -> Path:
        """Create a version holding the current one's episodes plus ``new_episodes``.

        Args:
            new_episodes: LeRobot v3.0 dataset (path or ``RoboFrameDataset``) with
                the same features, fps and tasks. Write a ``RoboticsDataFrame``
                with ``write_from_robotics_dataframe`` first.
            tag: Version tag (e.g., "v2", "v2.1")
            description: Human-readable description of changes

        Returns:
            Path to the new version's directory, ``<root>_<tag>``
        """
        source = new_episodes if isinstance(new_episodes, (str, Path)) else None
        if source is None:
            source = getattr(new_episodes, "path", None)
        if source is None or not (Path(source) / "meta" / "info.json").is_file():
            raise TypeError("new_episodes must be a LeRobot v3.0 dataset or the path of one")

        base = self.get_version_path()
        version_dir = self.root.parent / f"{self.root.name}_{tag}"
        if base is None:
            raise FileNotFoundError(f"no dataset at {self.root}")
        if version_dir.exists():
            raise FileExistsError(f"version {tag!r} already exists: {version_dir}")

        try:
            for item in ("meta", "data", "videos"):
                if (base / item).exists():
                    shutil.copytree(base / item, version_dir / item)
            added = _append_lerobot(version_dir, Path(source))
        except BaseException:
            shutil.rmtree(version_dir, ignore_errors=True)
            raise

        self._metadata["versions"].append(
            {
                "tag": tag,
                "created": datetime.now().isoformat(),
                "description": description,
                "episodes": added,
            }
        )
        self._metadata["current"] = tag
        self._save_metadata()
        shutil.copy2(self.metadata_path, version_dir / self.METADATA_FILE)
        return version_dir

    def rollback(self, tag: str) -> bool:
        """Make an earlier version current: the next ``append`` builds on it.

        No version is deleted; :meth:`get_version_path` returns its directory.

        Args:
            tag: Version tag to rollback to

        Returns:
            True if version exists
        """
        for v in self._metadata.get("versions", []):
            if v["tag"] == tag:
                self._metadata["current"] = tag
                self._save_metadata()
                return True
        return False

    def get_version_path(self, tag: str | None = None) -> Path | None:
        """Get the path to a specific version directory.

        Args:
            tag: Version tag (None = current)

        Returns:
            Path to version directory, or None if not found
        """
        if tag is None:
            tag = self.current_version()
        if tag is None:
            return self.root if self.root.exists() else None

        candidate = self.root.parent / f"{self.root.name}_{tag}"
        return candidate if candidate.exists() else None


def _append_lerobot(target: Path, source: Path) -> int:
    """Add the episodes of ``source`` to the LeRobot dataset at ``target``, in place.

    The source's files are kept as files of their own under the next free
    ``file_index``; only their indices are rewritten. Returns the episodes added.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    info = json.loads((target / "meta" / "info.json").read_text())
    new_info = json.loads((source / "meta" / "info.json").read_text())
    for name, meta in (("target", info), ("new", new_info)):
        if meta.get("codebase_version") != "v3.0":
            raise ValueError(f"the {name} dataset is not LeRobot v3.0")
    if info["fps"] != new_info["fps"]:
        raise ValueError(f"fps differs: {info['fps']} and {new_info['fps']}")

    def schema(meta: dict) -> dict:
        return {k: (f["dtype"], list(f["shape"])) for k, f in meta["features"].items()}

    if schema(info) != schema(new_info):
        ours, theirs = schema(info), schema(new_info)
        differing = sorted(k for k in {*ours, *theirs} if ours.get(k) != theirs.get(k))
        raise ValueError(f"features differ: {differing}")

    tasks = [root / "meta" / "tasks.parquet" for root in (target, source)]
    if any(t.exists() for t in tasks) and not (
        all(t.exists() for t in tasks) and pq.read_table(tasks[0]).equals(pq.read_table(tasks[1]))
    ):
        raise ValueError("the datasets have different task lists")

    episode_dir = target / "meta" / "episodes"
    old_rows = _episode_rows(episode_dir)
    new_shards = sorted((source / "meta" / "episodes").rglob("*.parquet"))
    if not old_rows or not new_shards:
        raise ValueError("a dataset has no episode index")
    frame_offset = max(r["dataset_to_index"] for r in old_rows)
    episode_offset = max(r["episode_index"] for r in old_rows) + 1

    file_maps: dict[str, dict[tuple, int]] = {}
    chunk = max(r["data/chunk_index"] for r in old_rows)

    def place(prefix: str, key: tuple, template_info: str, **fmt: Any) -> int:
        """Copy one source file under a free file index of ``chunk``; reuse if done."""
        done = file_maps.setdefault(prefix, {})
        if key not in done:
            old = new_info[template_info].format(chunk_index=key[0], file_index=key[1], **fmt)
            index = 0
            while True:
                new = info[template_info].format(chunk_index=chunk, file_index=index, **fmt)
                if not (target / new).exists():
                    break
                index += 1
            (target / new).parent.mkdir(parents=True, exist_ok=True)
            if prefix == "data":
                table = pq.read_table(source / old)
                for name, offset in (("index", frame_offset), ("episode_index", episode_offset)):
                    if name in table.column_names:
                        shifted = np.asarray(table.column(name)) + offset
                        at = table.column_names.index(name)
                        column = pa.array(shifted, table.schema.field(name).type)
                        table = table.set_column(at, table.schema.field(name), column)
                pq.write_table(table, target / new)
            else:
                shutil.copy2(source / old, target / new)
            done[key] = index
        return done[key]

    added = 0
    for shard in new_shards:
        table = pq.read_table(shard)
        rows = table.to_pylist()
        columns = {name: [r[name] for r in rows] for name in table.column_names}
        columns["episode_index"] = [v + episode_offset for v in columns["episode_index"]]
        for name in ("dataset_from_index", "dataset_to_index"):
            columns[name] = [v + frame_offset for v in columns[name]]
        for name in table.column_names:
            if not name.endswith("/chunk_index") or not name.startswith(("data/", "videos/")):
                continue
            prefix = name[: -len("/chunk_index")]
            keys = list(zip(columns[name], columns[f"{prefix}/file_index"]))
            if prefix == "data":
                placed = [place(prefix, key, "data_path") for key in keys]
            else:
                camera = prefix[len("videos/") :]
                placed = [place(prefix, key, "video_path", video_key=camera) for key in keys]
            columns[f"{prefix}/file_index"] = placed
            columns[name] = [chunk] * len(keys)
        shard_index = len(list(episode_dir.rglob("*.parquet")))
        out = episode_dir / "chunk-000" / f"file-{shard_index:03d}.parquet"
        while out.exists():
            shard_index += 1
            out = episode_dir / "chunk-000" / f"file-{shard_index:03d}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(columns, schema=table.schema), out)
        added += len(rows)

    rows = _episode_rows(episode_dir)
    info["total_episodes"] = len(rows)
    info["total_frames"] = max(r["dataset_to_index"] for r in rows)
    (target / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    _merge_stats(target / "meta" / "stats.json", source / "meta" / "stats.json")
    return added


def _episode_rows(directory: Path) -> list[dict]:
    import pyarrow.parquet as pq

    names = ["episode_index", "dataset_to_index", "data/chunk_index"]
    return [
        row
        for shard in sorted(directory.rglob("*.parquet"))
        for row in pq.read_table(shard, columns=names).to_pylist()
    ]


def _merge_stats(target: Path, source: Path) -> None:
    """Combine two ``stats.json`` files; features without full statistics in both are dropped."""
    if not target.exists():
        return
    ours = json.loads(target.read_text())
    theirs = json.loads(source.read_text()) if source.exists() else {}
    merged = {}
    for name, a in ours.items():
        b = theirs.get(name)
        needed = {"mean", "std", "min", "max", "count"}
        if b is None or not needed <= a.keys() or not needed <= b.keys():
            continue  # stale numbers would be worse than none
        na, nb = float(np.ravel(a["count"])[0]), float(np.ravel(b["count"])[0])
        ma, mb = np.asarray(a["mean"], float), np.asarray(b["mean"], float)
        mean = (na * ma + nb * mb) / (na + nb)
        var = (
            na * (np.asarray(a["std"], float) ** 2 + (ma - mean) ** 2)
            + nb * (np.asarray(b["std"], float) ** 2 + (mb - mean) ** 2)
        ) / (na + nb)
        merged[name] = {
            "mean": mean.tolist(),
            "std": np.sqrt(var).tolist(),
            "min": np.minimum(a["min"], b["min"]).tolist(),
            "max": np.maximum(a["max"], b["max"]).tolist(),
            "count": [int(na + nb)] if isinstance(a["count"], list) else int(na + nb),
        }
    target.write_text(json.dumps(merged, indent=2))


class DatasetManifest:
    """Lightweight manifest for dataset provenance and reproducibility."""

    def __init__(self, dataset_root: str | Path):
        """Initialize manifest for a dataset.

        Args:
            dataset_root: Root directory of the dataset
        """
        self.root = Path(dataset_root)
        self.manifest_file = self.root / "manifest.json"

    def create(
        self,
        name: str,
        description: str = "",
        source: str = "",
        records: int = 0,
        **metadata: Any,
    ) -> None:
        """Create a new dataset manifest.

        Args:
            name: Dataset name
            description: Dataset description
            source: Source of data (e.g., "LeRobot v3.0 download", "converter: MCAP")
            records: Total record count
            **metadata: Additional metadata fields
        """
        manifest = {
            "name": name,
            "description": description,
            "source": source,
            "records": records,
            "created": datetime.now().isoformat(),
            "metadata": metadata,
        }
        with open(self.manifest_file, "w") as f:
            json.dump(manifest, f, indent=2)

    def update(self, **fields: Any) -> None:
        """Update manifest fields."""
        if not self.manifest_file.exists():
            self.create("Dataset", **fields)
            return

        with open(self.manifest_file) as f:
            manifest = json.load(f)

        manifest.update(fields)
        manifest["updated"] = datetime.now().isoformat()

        with open(self.manifest_file, "w") as f:
            json.dump(manifest, f, indent=2)

    def load(self) -> dict[str, Any] | None:
        """Load manifest data."""
        if self.manifest_file.exists():
            with open(self.manifest_file) as f:
                return json.load(f)
        return None
