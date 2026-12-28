"""Warnings and degradation guidance for PyRoboFrames."""

import warnings
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class HardwareDecodeWarning(UserWarning):
    """Warning for hardware video decode issues."""

    pass


class PerformanceWarning(UserWarning):
    """Warning for performance degradation."""

    pass


def warn_hardware_decode_unavailable(reason: str) -> None:
    """
    Warn that hardware decode is unavailable, falling back to CPU.

    Args:
        reason: Why hardware decode is unavailable
    """
    message = (
        f"Hardware video decode unavailable ({reason}), falling back to CPU decode. "
        "This will be significantly slower. "
        "On macOS, ensure VideoToolbox is available. "
        "On Linux, ensure ffmpeg is installed with hardware support."
    )
    warnings.warn(message, HardwareDecodeWarning, stacklevel=2)
    logger.warning(f"Hardware decode fallback: {reason}")


def warn_mlx_performance(reason: str = "CPU fallback") -> None:
    """
    Warn about MLX performance degradation.

    Args:
        reason: Why MLX performance is degraded
    """
    message = (
        f"MLX performance degraded ({reason}). "
        "Consider using PyTorch or NumPy output instead. "
        "MLX is optimized for Apple Silicon; check hardware compatibility."
    )
    warnings.warn(message, PerformanceWarning, stacklevel=2)
    logger.warning(f"MLX performance warning: {reason}")


def warn_distributed_loading(reason: str = "experimental") -> None:
    """
    Warn about distributed loading limitations.

    Args:
        reason: Why distributed loading has limitations
    """
    message = (
        f"Distributed loading is {reason}. "
        "Performance may be unpredictable. "
        "For now, single-machine loading is recommended. "
        "Test thoroughly before using in production."
    )
    warnings.warn(message, PerformanceWarning, stacklevel=2)
    logger.warning(f"Distributed loading warning: {reason}")


def warn_temporal_window_edge_cases() -> None:
    """Warn about temporal window edge case handling."""
    message = (
        "Temporal window queries may miss frames at episode boundaries. "
        "Verify frame retrieval works correctly with your dataset. "
        "Edge frames (start/end of episodes) may have missing neighbors."
    )
    warnings.warn(message, PerformanceWarning, stacklevel=2)
    logger.warning("Temporal window edge case warning")


def check_hardware_capabilities() -> dict:
    """
    Ask the installed ``ffmpeg`` which hardware decoders it was built with.

    A listed method can still fail at run time, for example without a GPU
    driver, so treat this as "may work", not as proof.

    Returns:
        dict with ``platform``, ``ffmpeg`` (found on PATH) and one flag per
        method. The flags are None when there is no ffmpeg to ask.
    """
    import platform
    import shutil
    import subprocess

    capabilities: dict = {
        "platform": platform.system(),
        "ffmpeg": False,
        "hardware_video_decode": None,
        "videotoolbox": None,  # macOS
        "nvdec": None,  # NVIDIA
        "vaapi": None,  # Intel/AMD on Linux
    }

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return capabilities
    try:
        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-hwaccels"], capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.debug("could not run ffmpeg -hwaccels: %s", exc)
        return capabilities

    methods = {line.strip() for line in result.stdout.splitlines()[1:]}
    capabilities["ffmpeg"] = True
    capabilities["videotoolbox"] = "videotoolbox" in methods
    capabilities["nvdec"] = bool({"cuda", "nvdec"} & methods)
    capabilities["vaapi"] = "vaapi" in methods
    capabilities["hardware_video_decode"] = any(
        capabilities[k] for k in ("videotoolbox", "nvdec", "vaapi")
    )
    return capabilities
