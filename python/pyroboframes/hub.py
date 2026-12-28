"""Hugging Face Hub interop: download a ``LeRobotDataset`` so it can be opened locally.

Downloads everything, or only the files that hold the episodes you name. Nothing is fetched
later: opening an episode that was not downloaded is an error.
"""

from __future__ import annotations

import json
from pathlib import Path


def download_lerobot_dataset(
    repo_id: str,
    local_dir: str | None = None,
    revision: str | None = None,
    episodes: list[int] | None = None,
) -> str:
    """Download a LeRobot dataset from the Hugging Face Hub and return its local path.

    Full download::

        import pyroboframes as prf
        local_path = prf.download_lerobot_dataset("lerobot/aloha_mobile_cabinet")
        ds = prf.RoboFrameDataset.from_path(local_path)

    Only some episodes (their data and video files, which may hold neighbours too)::

        local_path = prf.download_lerobot_dataset(
            "lerobot/aloha_mobile_cabinet", episodes=[0, 1]
        )
        loader = prf.RoboFrameDataset.from_path(local_path).loader(episodes=[0, 1])

    Args:
        repo_id: Hugging Face dataset repo (e.g., "lerobot/aloha_mobile_cabinet")
        local_dir: Download here instead of the Hugging Face cache
        revision: Git revision (default: the repo's default branch)
        episodes: Episode indices to download. None = full dataset.

    Returns:
        Local path to the dataset (can be opened with :class:`pyroboframes.RoboFrameDataset`).
        Requires the optional ``huggingface_hub`` package (``pip install huggingface_hub``).
    """
    try:
        from huggingface_hub import snapshot_download
    except (
        ImportError
    ) as exc:  # pragma: no cover - exercised only without the optional dep
        raise ImportError(
            "download_lerobot_dataset requires `huggingface_hub` "
            "(pip install huggingface_hub)"
        ) from exc

    if episodes is None:
        return snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=local_dir,
            revision=revision,
        )

    return _download_lerobot_partial(
        repo_id=repo_id,
        episodes=episodes,
        local_dir=local_dir,
        revision=revision,
    )


def _download_lerobot_partial(
    repo_id: str,
    episodes: list[int],
    local_dir: str | None = None,
    revision: str | None = None,
) -> str:
    """Download ``meta/`` plus the data and video files holding ``episodes``."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    def fetch(patterns: list[str]) -> Path:
        return Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision=revision,
                local_dir=local_dir,
                allow_patterns=patterns,
            )
        )

    root = fetch(["meta/*"])
    info = json.loads((root / "meta" / "info.json").read_text())
    rows: dict[int, dict] = {}
    for shard in sorted((root / "meta" / "episodes").rglob("*.parquet")):
        # episode tables also carry per-episode statistics, which are not needed here
        names = [
            c
            for c in pq.read_schema(shard).names
            if c == "episode_index" or c.endswith(("/chunk_index", "/file_index"))
        ]
        for row in pq.read_table(shard, columns=names).to_pylist():
            rows[row["episode_index"]] = row

    unknown = sorted(set(episodes) - set(rows))
    if unknown:
        raise ValueError(f"{repo_id!r} has no episodes {unknown}; it has {len(rows)}")

    files: set[str] = set()
    for episode in episodes:
        row = rows[episode]
        files.add(
            info["data_path"].format(
                chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
            )
        )
        for column in row:
            if column.startswith("videos/") and column.endswith("/chunk_index"):
                key = column[len("videos/") : -len("/chunk_index")]
                files.add(
                    info["video_path"].format(
                        video_key=key,
                        chunk_index=row[column],
                        file_index=row[f"videos/{key}/file_index"],
                    )
                )

    root = fetch(sorted(files))
    missing = [f for f in sorted(files) if not (root / f).is_file()]
    if missing:
        raise FileNotFoundError(f"{repo_id!r} lists these files but does not have them: {missing}")
    return str(root)


def from_huggingface_hub(
    repo_id: str,
    cache_dir: str | None = None,
    revision: str = "main",
    trust_remote_code: bool = False,
) -> object:
    """Download a robotics dataset from the Hugging Face Hub and open it.

    Args:
        repo_id: HF Hub repo (e.g., "lerobot/aloha_mobile_cabinet")
        cache_dir: Download here instead of the Hugging Face cache
        revision: Git revision (default: "main")
        trust_remote_code: Ignored. Code from the repository is never run.

    Returns:
        RoboFrameDataset for a LeRobot v3.0 repo (one with ``meta/info.json``), or
        RoboticsDataFrame for a repo of per-topic Parquet files as written by
        ``convert_mcap`` / ``RoboticsDataFrame.save``.
    """
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:
        raise ImportError(
            "from_huggingface_hub requires `huggingface_hub` "
            "(pip install huggingface_hub)"
        ) from exc

    try:
        info = HfApi().dataset_info(repo_id, revision=revision)
    except Exception as exc:
        raise ValueError(
            f"Could not find dataset {repo_id!r} on Hugging Face Hub: {exc}"
        ) from exc
    files = [sibling.rfilename for sibling in info.siblings or []]

    if "meta/info.json" in files:
        from . import RoboFrameDataset

        return RoboFrameDataset.from_path(
            download_lerobot_dataset(repo_id=repo_id, local_dir=cache_dir, revision=revision)
        )

    if any(f.endswith(".parquet") and "/" not in f for f in files):
        from . import RoboticsDataFrame

        return RoboticsDataFrame.from_converted(
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision=revision,
                local_dir=cache_dir,
                allow_patterns=["*.parquet", "*.json"],
            )
        )

    raise ValueError(
        f"Could not detect dataset format for {repo_id!r}. "
        "Expected meta/info.json (LeRobot) or per-topic Parquet files at the top level."
    )
