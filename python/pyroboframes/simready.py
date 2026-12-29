"""SimReady/USD dataset reader and converter for robot learning data.

Reads NVIDIA SimReady assets from OpenUSD (Universal Scene Description) stages,
extracts robot/articulation data, camera observations, and actions, and converts
them to LeRobot v3.0 format.

SimReady assets follow NVIDIA's modular specification with Profiles (e.g.,
Prop-Robotics-Isaac, Robot-Body-Isaac) that define capabilities for different
simulation runtimes. This module leverages SimReady metadata when available
for more reliable parsing.

```python
from pyroboframes.simready import SimReadyDataset, convert_simready

# Inspect structure
ds = SimReadyDataset.from_path("/path/to/simready.usda")
print(ds.inspect())

# Convert to LeRobot format
convert_simready("/path/to/simready.usda", "/out/lerobot_dataset")
```

Requirements:
    OpenUSD (pxr) - install with: pip install usd-core
    For full SimReady support, assets should follow the SimReady spec.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .security import validate_dataset_path


@dataclass
class SimReadyConversionReport:
    """Summary of a SimReady/USD → LeRobot conversion."""

    episodes_converted: int = 0
    features_extracted: list[str] = field(default_factory=list)
    skipped_keys: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    simready_profile: Optional[str] = None
    artifacts_found: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"SimReady/USD conversion: {self.episodes_converted} episodes",
        ]
        if self.simready_profile:
            lines.append(f"  SimReady Profile: {self.simready_profile}")
        if self.artifacts_found:
            lines.append(f"  Artifacts found: {self.artifacts_found}")
        lines.append(f"  Features: {self.features_extracted}")
        if self.skipped_keys:
            lines.append(f"  Skipped: {self.skipped_keys}")
        if self.warnings:
            for w in self.warnings:
                lines.append(f"  WARNING: {w}")
        return "\n".join(lines)


class SimReadyDataset:
    """Reader for NVIDIA SimReady/USD robot learning datasets.

    Supports loading OpenUSD stages containing SimReady assets with:
    - Robot articulations (USDPhysics.ArticulationRootAPI)
    - Joint states and drives
    - Camera prims with render products
    - Action/command data if recorded
    - SimReady metadata and profile information

    Args:
        path: Path to USD file (.usd, .usda, .usdc, .usdz) or directory containing USD files.
        base_dir: If given, restrict ``path`` to this directory (rejects ``..``/symlink
            escapes) — pass this whenever ``path`` comes from an untrusted source.
        secure: If True (and no ``base_dir``), resolve relative paths against the project
            root and reject paths outside it.
        allow_outside_root: Escape hatch for ``secure=True`` that permits an absolute path
            outside the default project root.
        fps: Override FPS detection from stage metadata.
        episode_pattern: Pattern to identify episode data in stage.
    """

    def __init__(
        self,
        path: str,
        base_dir: Optional[str] = None,
        *,
        secure: bool = False,
        allow_outside_root: bool = False,
        fps: Optional[float] = None,
        episode_pattern: Optional[str] = None,
    ) -> None:
        try:
            from pxr import Usd, UsdGeom, UsdPhysics  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "OpenUSD (pxr) is required to read SimReady/USD files: "
                "pip install usd-core or install OpenUSD. "
                "See https://developer.nvidia.com/usd for installation."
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
        self.fps_override = fps
        self.episode_pattern = episode_pattern
        self._stage = None
        self._simready_metadata = {}
        self._detected_profile = None

    @classmethod
    def from_path(
        cls,
        path: str,
        base_dir: Optional[str] = None,
        *,
        secure: bool = False,
        allow_outside_root: bool = False,
        fps: Optional[float] = None,
        episode_pattern: Optional[str] = None,
    ) -> "SimReadyDataset":
        """Open a SimReady/USD dataset.

        Args:
            path: Path to USD file or directory.
            base_dir: If given, restrict ``path`` to this directory.
            secure: If True (and no ``base_dir``), resolve relative paths against the project root.
            allow_outside_root: Escape hatch for ``secure=True``.
            fps: Override FPS detection.
            episode_pattern: Pattern to identify episode data.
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
            raise FileNotFoundError(f"USD file or directory not found: {path!r}")
        
        # Validate USD can be opened
        from pxr import Usd
        if os.path.isfile(path):
            stage = Usd.Stage.Open(path)
            if not stage:
                raise ValueError(f"Failed to open USD stage: {path!r}")
        elif os.path.isdir(path):
            # Look for USD files in directory
            usd_files = []
            for ext in ['.usd', '.usda', '.usdc', '.usdz']:
                usd_files.extend(Path(path).glob(f'*{ext}'))
            if not usd_files:
                raise ValueError(f"No USD files found in directory: {path!r}")
            stage = Usd.Stage.Open(str(usd_files[0]))
            if not stage:
                raise ValueError(f"Failed to open USD stage from directory: {path!r}")
        
        ds = cls(
            path,
            secure=secure,
            allow_outside_root=allow_outside_root,
            fps=fps,
            episode_pattern=episode_pattern,
        )
        ds._extract_simready_metadata()
        return ds

    def _extract_simready_metadata(self):
        """Extract SimReady-specific metadata from the stage."""
        from pxr import Usd, Sdf
        
        if os.path.isfile(self.path):
            stage = Usd.Stage.Open(self.path)
        else:
            usd_files = []
            for ext in ['.usd', '.usda', '.usdc', '.usdz']:
                usd_files.extend(Path(self.path).glob(f'*{ext}'))
            stage = Usd.Stage.Open(str(usd_files[0]))
        
        self._stage = stage
        
        # Look for SimReady metadata on root or in custom data
        root_prim = stage.GetPseudoRoot()
        if root_prim.HasCustomDataKey('simready'):
            self._simready_metadata = root_prim.GetCustomDataByKey('simready')
        elif root_prim.HasCustomDataKey('SimReady'):
            self._simready_metadata = root_prim.GetCustomDataByKey('SimReady')
        
        # Check for profile information
        for prim in stage.Traverse():
            if prim.HasCustomDataKey('simready:profile'):
                self._detected_profile = prim.GetCustomDataByKey('simready:profile')
                break
            elif prim.HasCustomDataKey('profile'):
                val = prim.GetCustomDataByKey('profile')
                if isinstance(val, str) and 'robot' in val.lower():
                    self._detected_profile = val
                    break
        
        # Also check asset info
        if root_prim.HasAttribute('assetInfo'):
            asset_info = root_prim.GetAttribute('assetInfo').Get()
            if asset_info and isinstance(asset_info, dict):
                if 'simreadyProfile' in asset_info:
                    self._detected_profile = asset_info['simreadyProfile']

    def inspect(self) -> dict[str, Any]:
        """Return a tree of stage contents and SimReady-specific info."""
        from pxr import Usd, UsdGeom, UsdPhysics
        
        if self._stage is None:
            self._extract_simready_metadata()
        stage = self._stage
        
        # Find articulations
        articulations = []
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                articulations.append(str(prim.GetPath()))
        
        # Find cameras
        cameras = []
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Camera):
                cameras.append(str(prim.GetPath()))
        
        # Find joints
        joints = []
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.Joint):
                joints.append(str(prim.GetPath()))
        
        fps = _frame_rate(stage, self.fps_override)

        return {
            "path": self.path,
            "stage_id": stage.GetRootLayer().identifier,
            "fps": fps,
            "start_time_code": stage.GetStartTimeCode(),
            "end_time_code": stage.GetEndTimeCode(),
            "time_codes_in_range": _time_codes(stage),
            "simready_profile": self._detected_profile,
            "simready_metadata": self._simready_metadata,
            "articulations": articulations,
            "cameras": cameras,
            "joints": joints,
            "up_axis": UsdGeom.GetStageUpAxis(stage),
        }

    def episode_count(self) -> int:
        """Return the number of episodes in the dataset."""
        # For recorded sim data, episodes might be in different layers or have specific patterns
        if self._stage is None:
            self._extract_simready_metadata()
        
        # Try to detect episode structure
        # Could be multiple sublayers, or episode-specific prims
        if self.episode_pattern:
            count = 0
            for prim in self._stage.Traverse():
                if self.episode_pattern in str(prim.GetPath()):
                    # Count unique episodes
                    pass
            # Simplified: if time range suggests multiple episodes
        else:
            # Default to 1 episode if single stage
            return 1
        return 1

    def to_robotics_dataframe(self):
        """Load as a RoboticsDataFrame for quick analysis.

        Each feature becomes a topic with columns ``data[0]``, ``data[1]``, ...;
        ``log_time`` is nanoseconds since the first frame.
        """
        from .dataframe import RoboticsDataFrame

        report = SimReadyConversionReport()
        arrays, fps, n_frames = _extract_from_usd(self.path, report, self.fps_override)
        return RoboticsDataFrame.from_arrays(
            arrays,
            [n_frames],
            fps,
            {"source": self.path, "fps": fps, "warnings": report.warnings},
        )

    def to_lerobot(self, out_dir: str) -> SimReadyConversionReport:
        """Convert to LeRobot v3.0 layout in ``out_dir``."""
        return _write_lerobot_layout_from_usd(self.path, out_dir, self.fps_override)


def _time_codes(stage: Any) -> list[float]:
    """The stage's frames: every whole time code from start to end, or one for a static stage."""
    start, end = stage.GetStartTimeCode(), stage.GetEndTimeCode()
    if end <= start:
        return [float(start)]
    return [float(t) for t in range(int(start), int(end) + 1)]


def _frame_rate(stage: Any, override: Optional[float]) -> float:
    """Frames per second of :func:`_time_codes`.

    That is ``timeCodesPerSecond``, which says how long a time code lasts.
    ``framesPerSecond`` is only the playback rate; USD falls back to it, then to 24.
    """
    fps = float(stage.GetTimeCodesPerSecond() if override is None else override)
    if not 0 < fps < float("inf"):
        raise ValueError(f"fps must be a positive number, got {fps}")
    return fps


def _extract_from_usd(
    usd_path: str, report: SimReadyConversionReport, fps: Optional[float] = None
) -> tuple[dict[str, np.ndarray], float, int]:
    """Read what the stage recorded: arrays per feature, frame rate and number of frames."""
    from pxr import Usd, UsdGeom, UsdPhysics

    # Open stage
    if os.path.isfile(usd_path):
        stage = Usd.Stage.Open(usd_path)
    else:
        usd_files = []
        for ext in ['.usd', '.usda', '.usdc', '.usdz']:
            usd_files.extend(Path(usd_path).glob(f'*{ext}'))
        stage = Usd.Stage.Open(str(usd_files[0]))
    
    if not stage:
        raise ValueError(f"Failed to open USD stage: {usd_path}")
    
    # Detect profile
    ds = SimReadyDataset(usd_path)
    ds._extract_simready_metadata()
    report.simready_profile = ds._detected_profile
    
    if fps is None and not (
        stage.HasAuthoredMetadata("timeCodesPerSecond")
        or stage.HasAuthoredMetadata("framesPerSecond")
    ):
        report.warnings.append(
            f"The file does not state a frame rate; USD's default of "
            f"{stage.GetTimeCodesPerSecond():g} was used. Pass fps to set it."
        )
    fps = _frame_rate(stage, fps)

    time_range = _time_codes(stage)
    
    all_arrays: dict[str, list[np.ndarray]] = {}

    # Extract joint states from articulations
    robots = []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            # A fixed joint does not move, so it has no position to record.
            joint_prims = [
                d
                for d in Usd.PrimRange(prim)
                if d.IsA(UsdPhysics.Joint) and not d.IsA(UsdPhysics.FixedJoint)
            ]
            if joint_prims:
                robots.append((prim, joint_prims))

    for key, (prim, joint_prims) in zip(_state_keys([r for r, _ in robots]), robots):
        rows = [[_joint_position(j, t) for j in joint_prims] for t in time_range]
        missing = sorted(
            {
                str(j.GetPath())
                for row in rows
                for j, value in zip(joint_prims, row)
                if value is None
            }
        )
        if missing:
            # A zero here would be indistinguishable from a real reading.
            report.warnings.append(
                f"{prim.GetPath()}: no recorded joint state for {', '.join(missing)}; "
                f"{key} was not written for this articulation."
            )
        else:
            all_arrays[key] = [np.array(row, dtype=np.float32) for row in rows]

    # Extract camera observations
    camera_count = 0
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Camera):
            camera_count += 1
            camera_name = f"observation.images.camera{camera_count}"
            # USD stores the camera, not its rendered frames, so there are no
            # pixels to convert. Say so instead of emitting black images.
            report.warnings.append(
                f"{camera_name}: camera {prim.GetPath()} has no recorded frames; "
                "no image feature was written for it."
            )
            report.artifacts_found.append(str(prim.GetPath()))
    
    # If no data extracted, add warnings
    if not all_arrays:
        report.warnings.append(
            "No joint states or camera data extracted. "
            "Ensure the USD contains articulation data or recorded observations. "
            "For SimReady assets with recorded demonstrations, data may be in separate files."
        )
    
    # Stack arrays
    stacked_all: dict[str, np.ndarray] = {}
    for key, arrays_list in all_arrays.items():
        try:
            stacked_all[key] = np.stack(arrays_list, axis=0)
            report.features_extracted.append(key)
        except Exception as exc:
            report.skipped_keys.append(key)
            report.warnings.append(f"Failed to stack {key}: {exc}")
    
    if not stacked_all:
        raise ValueError(
            "No valid features extracted from USD stage. "
            "Check that the stage contains articulation or observation data. "
            + " ".join(report.warnings)
        )
    
    return stacked_all, fps, len(time_range)


def _write_lerobot_layout_from_usd(
    usd_path: str, out_dir: str, fps: Optional[float] = None
) -> SimReadyConversionReport:
    """Convert USD/SimReady stage to LeRobot format."""
    from .lerobot import write_lerobot_dataset

    report = SimReadyConversionReport()
    arrays, fps, n_frames = _extract_from_usd(usd_path, report, fps)
    os.makedirs(out_dir, exist_ok=True)
    write_lerobot_dataset(out_dir, arrays, [n_frames], fps=fps)
    report.episodes_converted = 1
    return report


def _state_keys(robots: list[Any]) -> list[str]:
    """Feature name for each robot's joint positions.

    A single robot is ``observation.state``. Several are told apart by prim name
    (``observation.state.robot_1``), or by full path if two share a name.
    """
    if len(robots) == 1:
        return ["observation.state"]
    names = [prim.GetName() for prim in robots]
    if len(set(names)) < len(names):
        names = [str(prim.GetPath()).strip("/").replace("/", ".") for prim in robots]
    return [f"observation.state.{name}" for name in names]


def _joint_position(joint_prim: Any, time_code: float) -> float | None:
    """Recorded position of a joint, or ``None`` if the USD holds no state for it.

    Reads ``PhysxSchema.JointStateAPI`` attributes by name, so PhysxSchema
    itself is not needed. Drive targets are commands, not measurements, and are
    deliberately not used as a substitute.
    """
    for axis in ("angular", "linear", "rotX", "rotY", "rotZ", "transX", "transY", "transZ"):
        attr = joint_prim.GetAttribute(f"state:{axis}:physics:position")
        if attr and attr.HasAuthoredValue():
            value = attr.Get(time_code)
            if value is not None:
                return float(value)
    return None


def convert_simready(
    usd_path: str,
    out_dir: str,
    base_dir: Optional[str] = None,
    *,
    secure: bool = False,
    allow_outside_root: bool = False,
    fps: Optional[float] = None,
) -> SimReadyConversionReport:
    """Convert a SimReady/USD file or directory to LeRobot v3.0 format.

    Joint positions become ``observation.state``. With several robots in the file, each
    gets its own feature named after it, such as ``observation.state.robot_1``.

    Args:
        usd_path: Path to USD file (.usd, .usda, .usdc, .usdz) or directory.
        out_dir: Output directory for the LeRobot dataset.
        base_dir: If given, restrict paths to this directory.
        secure: If True, apply path security validation.
        allow_outside_root: Escape hatch for secure mode.
        fps: Override FPS detection from stage.

    Returns:
        :class:`SimReadyConversionReport` summarising the conversion.
    """
    if base_dir is not None or secure:
        usd_path = str(
            validate_dataset_path(
                usd_path,
                base_dir=Path(base_dir) if base_dir is not None else None,
                secure=secure,
                allow_outside_root=allow_outside_root,
            )
        )
    
    ds = SimReadyDataset.from_path(usd_path, fps=fps)
    return ds.to_lerobot(out_dir)
