"""NetCDF dataset reader and converter for robot learning data.

Reads NetCDF files (common in scientific robotics, simulation, and ocean/climate-style datasets)
and converts them to LeRobot-compatible Parquet layout.

```python
from pyroboframes.netcdf import NetCDFDataset, convert_netcdf

ds = NetCDFDataset.from_path("simulation_data.nc")
print(ds.inspect())
df = ds.to_robotics_dataframe()

# With explicit episode boundaries
convert_netcdf("data.nc", "/out/lerobot", episode_breaks=[0, 500, 1200])
```
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .security import validate_dataset_path


@dataclass
class ConversionReport:
    """Summary of a NetCDF → LeRobot conversion."""

    episodes_converted: int = 0
    features_extracted: list[str] = field(default_factory=list)
    skipped_vars: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"NetCDF conversion: {self.episodes_converted} episodes",
            f"  Features: {self.features_extracted}",
        ]
        if self.skipped_vars:
            lines.append(f"  Skipped: {self.skipped_vars}")
        if self.warnings:
            for w in self.warnings:
                lines.append(f"  WARNING: {w}")
        return "\n".join(lines)


class NetCDFDataset:
    """Reader for NetCDF robot learning datasets.

    Episode boundaries are inferred from a ``done``/``terminal`` variable if present,
    from an explicit ``episode_breaks`` array, or the entire file is treated as one episode.

    Args:
        path: Path to the ``.nc`` / ``.netcdf`` file.
        time_dim: Name of the time dimension (default: ``"time"``).
        episode_breaks: Array of frame indices marking episode starts (0 is always included).
        base_dir: If given, restrict ``path`` to this directory (rejects ``..``/symlink
            escapes) — pass this whenever ``path`` comes from an untrusted source.
        secure: If True (and no ``base_dir``), resolve relative paths against the project
            root and reject paths outside it. Opt-in for backward compatibility; use this
            whenever ``path`` is untrusted.
        allow_outside_root: Escape hatch for ``secure=True`` that permits an absolute path
            outside the default project root. Ignored when ``base_dir`` is given.
    """

    def __init__(
        self,
        path: str,
        time_dim: str = "time",
        episode_breaks: Optional[np.ndarray] = None,
        base_dir: Optional[str] = None,
        *,
        secure: bool = False,
        allow_outside_root: bool = False,
    ) -> None:
        try:
            import xarray  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "xarray is required to read NetCDF files: pip install xarray netCDF4"
            ) from exc
        if base_dir is not None or secure:
            path = str(
                validate_dataset_path(
                    path,
                    base_dir=Path(base_dir) if base_dir is not None else None,
                    secure=secure,
                    allow_outside_root=allow_outside_root,
                )
            )
        self.path = path
        self.time_dim = time_dim
        self.episode_breaks = episode_breaks

    @classmethod
    def from_path(
        cls,
        path: str,
        time_dim: str = "time",
        episode_breaks: Optional[np.ndarray] = None,
        base_dir: Optional[str] = None,
        *,
        secure: bool = False,
        allow_outside_root: bool = False,
    ) -> "NetCDFDataset":
        """Open a NetCDF dataset.

        Args:
            path: Path to the file.
            time_dim: Name of the time dimension.
            episode_breaks: Frame indices where new episodes start.
            base_dir: If given, restrict ``path`` to this directory — pass this whenever
                ``path`` comes from an untrusted source.
            secure: If True (and no ``base_dir``), resolve relative paths against the
                project root and reject paths outside it.
            allow_outside_root: Escape hatch for ``secure=True`` that permits an absolute
                path outside the default project root.
        """
        if base_dir is not None or secure:
            path = str(
                validate_dataset_path(
                    path,
                    base_dir=Path(base_dir) if base_dir is not None else None,
                    secure=secure,
                    allow_outside_root=allow_outside_root,
                )
            )
        if not os.path.exists(path):
            raise FileNotFoundError(f"NetCDF file not found: {path!r}")
        import xarray as xr

        try:
            dataset = xr.open_dataset(path)
            dataset.close()
        except ImportError as exc:
            raise ImportError(
                "NetCDF support requires netCDF4 or h5netcdf: pip install netCDF4"
            ) from exc
        except Exception as exc:  # backend-specific corrupt-file errors
            raise ValueError(
                f"Invalid or unreadable NetCDF file {path!r}: {exc}"
            ) from exc
        return cls(
            path,
            time_dim=time_dim,
            episode_breaks=episode_breaks,
            secure=secure,
            allow_outside_root=allow_outside_root,
        )

    def inspect(self) -> dict[str, Any]:
        """Return variable names, shapes, dtypes, and dimension info."""
        import xarray as xr

        ds = xr.open_dataset(self.path)
        result: dict[str, Any] = {
            "path": self.path,
            "dimensions": dict(ds.dims),
            "variables": {},
        }
        for name, var in ds.data_vars.items():
            result["variables"][name] = {
                "dims": list(var.dims),
                "shape": list(var.shape),
                "dtype": str(var.dtype),
            }
        ds.close()
        return result

    def to_robotics_dataframe(self, fps: Optional[float] = None) -> Any:
        """Load as a :class:`~pyroboframes.dataframe.RoboticsDataFrame`.

        Each variable along the time dimension becomes a topic with columns
        ``episode_index`` and ``data[0]``, ``data[1]``, ...

        Args:
            fps: Step rate; ``log_time`` is the step number divided by it. If not
                given, it is taken from the time coordinate when that has real times,
                else 30 is assumed, with a warning.
        """
        from .dataframe import RoboticsDataFrame
        from .lerobot import _choose_fps

        report = ConversionReport()
        arrays, lengths, stated = _collect(
            self.path, self.time_dim, self.episode_breaks, report
        )
        fps = _choose_fps(fps, stated, report.warnings)
        return RoboticsDataFrame.from_arrays(
            arrays,
            lengths,
            fps,
            {
                "source": self.path,
                "fps": fps,
                "skipped": report.skipped_vars,
                "warnings": report.warnings,
            },
        )

    def to_lerobot(self, out_dir: str, fps: Optional[float] = None) -> ConversionReport:
        """Convert to LeRobot v3.0 layout.

        Args:
            out_dir: Output directory.
            fps: Step rate, as for :func:`convert_netcdf`.
        """
        return _write_lerobot_layout(
            self.path, out_dir, self.time_dim, self.episode_breaks, fps=fps
        )


def _infer_episode_breaks(
    ds: Any, time_dim: str, explicit_breaks: Optional[np.ndarray]
) -> list[int]:
    """Return sorted episode start indices (always includes 0)."""
    if explicit_breaks is not None:
        breaks = sorted(set([0] + list(map(int, explicit_breaks))))
        return breaks

    T = ds.dims.get(time_dim, 0)
    if T == 0:
        return [0]

    # Look for a 'done' or 'terminal' variable along the time dimension.
    for candidate in ("done", "terminal", "is_terminal", "episode_done"):
        if candidate in ds.data_vars and time_dim in ds[candidate].dims:
            done = ds[candidate].values.astype(bool)
            # Episode break at frame after each True (transition to new episode).
            breaks = [0] + [int(i + 1) for i in range(len(done) - 1) if done[i]]
            return sorted(set(breaks))

    # Single episode.
    return [0]


def _write_lerobot_layout(
    nc_path: str,
    out_dir: str,
    time_dim: str,
    episode_breaks: Optional[np.ndarray],
    base_dir: Optional[str] = None,
    *,
    secure: bool = False,
    allow_outside_root: bool = False,
    fps: Optional[float] = None,
) -> ConversionReport:
    """Convert a NetCDF file to LeRobot v3.0 Parquet layout."""
    from .lerobot import _choose_fps, write_lerobot_dataset

    if base_dir is not None or secure:
        nc_path = str(
            validate_dataset_path(
                nc_path,
                base_dir=Path(base_dir) if base_dir is not None else None,
                secure=secure,
                allow_outside_root=allow_outside_root,
            )
        )

    report = ConversionReport()
    arrays, episode_lengths, stated = _collect(nc_path, time_dim, episode_breaks, report)
    fps = _choose_fps(fps, stated, report.warnings)
    write_lerobot_dataset(out_dir, arrays, episode_lengths, fps=fps)
    report.episodes_converted = len(episode_lengths)
    return report


def _stated_fps(ds: Any, time_dim: str, episode_slices: list[tuple[int, int]]) -> Optional[float]:
    """Step rate from the time coordinate, if it holds dates, durations or seconds."""
    if time_dim not in ds.coords:
        return None
    times = ds[time_dim].values
    if times.dtype.kind in "mM":
        seconds = (times - times[0]) / np.timedelta64(1, "ns") / 1e9
    elif times.dtype.kind in "fiu" and str(ds[time_dim].attrs.get("units", "")).lower() in (
        "s",
        "sec",
        "second",
        "seconds",
    ):
        seconds = times.astype(np.float64)
    else:
        return None  # a bare number could be an index, milliseconds, anything
    # The jump from one episode to the next is not a step.
    steps = np.concatenate([np.diff(seconds[a:b]) for a, b in episode_slices])
    step = float(np.median(steps)) if len(steps) else 0.0
    return float(f"{1 / step:.6g}") if step > 0 else None


def _collect(
    nc_path: str,
    time_dim: str,
    episode_breaks: Optional[np.ndarray],
    report: ConversionReport,
) -> tuple[dict[str, np.ndarray], list[int], Optional[float]]:
    """Read the file: ``[N, D]`` arrays per variable, episode lengths and stated step rate."""
    import xarray as xr

    ds = xr.open_dataset(nc_path)
    T = ds.dims.get(time_dim, 0)
    if T == 0:
        ds.close()
        raise ValueError(f"No time dimension {time_dim!r} found or it is length 0.")

    breaks = _infer_episode_breaks(ds, time_dim, episode_breaks)
    # Add sentinel for last episode end.
    episode_slices = list(zip(breaks, breaks[1:] + [T]))

    # Extract numeric variables along the time dimension.
    arrays: dict[str, np.ndarray] = {}
    for name, var in ds.data_vars.items():
        if time_dim not in var.dims:
            report.skipped_vars.append(name)
            continue
        if var.dtype.kind not in ("f", "i", "u", "b"):
            report.skipped_vars.append(name)
            continue
        arr = var.values.astype(np.float32)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        elif arr.ndim > 2:
            arr = arr.reshape(T, -1)
        arrays[name] = arr
        report.features_extracted.append(name)
    stated = _stated_fps(ds, time_dim, episode_slices)
    ds.close()

    if not arrays:
        raise ValueError("No numeric variables along the time dimension found.")

    return arrays, [end - start for start, end in episode_slices], stated


def convert_netcdf(
    path: str,
    out_dir: str,
    *,
    time_dim: str = "time",
    episode_breaks: Optional[np.ndarray] = None,
    base_dir: Optional[str] = None,
    secure: bool = False,
    allow_outside_root: bool = False,
    fps: Optional[float] = None,
) -> ConversionReport:
    """Convert a NetCDF robot dataset to LeRobot v3.0 Parquet layout.

    Args:
        path: Path to the ``.nc`` input file.
        out_dir: Output directory (created if needed).
        time_dim: Name of the time dimension (default: ``"time"``).
        episode_breaks: Frame indices where new episodes begin. If None, auto-detected
            from a ``done``/``terminal`` variable or treated as a single episode.
        base_dir: If given, restrict ``path`` to this directory — pass this whenever
            ``path`` comes from an untrusted source.
        secure: If True (and no ``base_dir``), resolve relative paths against the project
            root and reject paths outside it.
        allow_outside_root: Escape hatch for ``secure=True`` that permits an absolute path
            outside the default project root.
        fps: Step rate. If not given, it is taken from the time coordinate when that has real times,
            else 30 is assumed, with a warning.

    Returns:
        :class:`ConversionReport` summarising the conversion.
    """
    return _write_lerobot_layout(
        path,
        out_dir,
        time_dim,
        episode_breaks,
        base_dir=base_dir,
        secure=secure,
        allow_outside_root=allow_outside_root,
        fps=fps,
    )
