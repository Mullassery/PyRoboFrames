"""Delta encoding and compression for state/action columns.

Slowly-varying signals such as joint positions have small differences from
step to step. Deltas alone are as large as the input: they save space once a
byte compressor (Parquet, zstd) runs over them, or with ``quantize=True``.

```python
from pyroboframes.compression import DeltaEncoder

encoder = DeltaEncoder(window=64)            # one absolute row every 64 steps
deltas, anchors = encoder.encode(states)     # [N, D] -> [N, D], [ceil(N/64), D]
states = encoder.decode(deltas, anchors)
```
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pyarrow as pa


class DeltaEncoder:
    """Row-to-row differences plus an absolute anchor row every ``window`` rows.

    Integers decode exactly. Floating-point values decode to within rounding,
    because each block restarts from its anchor and errors cannot build up.
    """

    def __init__(self, window: int = 64, scale: float = 1.0):
        """Initialize encoder.

        Args:
            window: Rows between anchors. Smaller is more accurate and larger.
            scale: Multiply deltas before storing them (as float32).
        """
        if scale == 0:
            raise ValueError("scale must not be zero")
        self.window = max(1, window)
        self.scale = float(scale)

    def encode(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Delta-encode values.

        Args:
            values: [N, D] or [N] array

        Returns:
            (deltas, anchors) where deltas=[N, D] and anchors=[ceil(N/window), D].
            Delta rows at an anchor are zero.
        """
        values = np.asarray(values)
        if values.ndim == 1:
            values = values.reshape(-1, 1)

        anchors = values[:: self.window].copy()
        deltas = np.zeros_like(values)
        deltas[1:] = values[1:] - values[:-1]
        deltas[:: self.window] = 0

        if self.scale != 1.0:
            deltas = (deltas * self.scale).astype(np.float32)

        return deltas, anchors

    def decode(self, deltas: np.ndarray, anchors: np.ndarray) -> np.ndarray:
        """Reconstruct values from deltas and anchors.

        Args:
            deltas: Encoded deltas [N, D]
            anchors: Anchor rows, encoded with the same ``window``

        Returns:
            Values [N, D] in the dtype of ``anchors``
        """
        expected = -(-len(deltas) // self.window)
        if len(anchors) != expected:
            raise ValueError(
                f"{len(deltas)} rows need {expected} anchors at window={self.window}, got {len(anchors)}"
            )
        if self.scale != 1.0:
            deltas = deltas / self.scale

        integer = np.issubdtype(anchors.dtype, np.integer)
        work = anchors.dtype if integer else np.float64
        values = np.empty(deltas.shape, dtype=work)
        for block, anchor in enumerate(anchors):
            rows = slice(block * self.window, (block + 1) * self.window)
            step = np.rint(deltas[rows]) if integer else deltas[rows]
            values[rows] = np.cumsum(step.astype(work), axis=0, dtype=work) + anchor.astype(work)
        return values.astype(anchors.dtype)


class SparseArray:
    """Sparse array representation for optional/masked sensors.

    Stores present values + indices, handling missing data gracefully.
    """

    def __init__(
        self, values: np.ndarray | None = None, mask: np.ndarray | None = None
    ):
        """Initialize sparse array.

        Args:
            values: Dense array [N, D]
            mask: Boolean mask [N, D] indicating valid entries
        """
        self.values = np.asarray(values) if values is not None else np.array([])
        self.mask = (
            np.asarray(mask)
            if mask is not None
            else np.ones_like(self.values, dtype=bool)
        )

    @staticmethod
    def from_dense(values: np.ndarray, sentinel: float = np.nan) -> SparseArray:
        """Create sparse array from dense values with sentinel values.

        Args:
            values: Dense array where sentinel indicates missing
            sentinel: Value indicating missing data (default: NaN)

        Returns:
            SparseArray with mask
        """
        if np.isnan(sentinel):
            mask = ~np.isnan(values)
        else:
            mask = values != sentinel
        return SparseArray(values, mask)

    def to_dense(self, fill_value: float = np.nan) -> np.ndarray:
        """Convert to dense array with fill value for missing data.

        Args:
            fill_value: Value to use for missing entries

        Returns:
            Dense array [N, D]
        """
        result = np.full_like(self.values, fill_value, dtype=np.float32)
        result[self.mask] = self.values[self.mask]
        return result

    def count_valid(self) -> int:
        """Count total valid entries."""
        return int(np.sum(self.mask))

    def coverage(self) -> float:
        """Fraction of valid entries (0-1)."""
        total = self.mask.size
        return float(np.sum(self.mask) / total) if total > 0 else 0.0


class CompressionPipeline:
    """Apply delta encoding + optional quantization for storage.

    ``quantize=True`` stores each delta in one byte (4x smaller than float32).
    It is lossy: a decoded value can be off by up to ``window`` half-steps of
    ``(delta_max - delta_min) / 255``.
    """

    def __init__(self, encoder: DeltaEncoder | None = None, quantize: bool = False):
        """Initialize pipeline.

        Args:
            encoder: DeltaEncoder instance (default: ``DeltaEncoder()``)
            quantize: Quantize deltas to 8 bits (lossy)
        """
        self.encoder = encoder or DeltaEncoder()
        self.quantize = quantize

    def compress(self, values: np.ndarray) -> dict[str, Any]:
        """Compress values using delta encoding + optional quantization.

        Args:
            values: [N, D] array

        Returns:
            Dict with 'deltas', 'anchors', 'dtype', 'shape'
        """
        deltas, anchors = self.encoder.encode(values)

        result = {
            "deltas": deltas,
            "anchors": anchors,
            "dtype": str(values.dtype),
            "shape": values.shape,
            "scale": self.encoder.scale,
        }

        if self.quantize:
            delta_min = float(deltas.min()) if deltas.size else 0.0
            delta_max = float(deltas.max()) if deltas.size else 0.0
            step = (delta_max - delta_min) / 255 or 1.0
            result["deltas"] = np.rint(
                (deltas.astype(np.float64) - delta_min) / step
            ).astype(np.uint8)
            result["delta_min"] = delta_min
            result["delta_max"] = delta_max
            result["quantized"] = True

        return result

    def decompress(self, compressed: dict[str, Any]) -> np.ndarray:
        """Decompress values.

        Args:
            compressed: Dict from compress()

        Returns:
            Reconstructed array with the original shape and dtype
        """
        deltas = compressed["deltas"]

        if compressed.get("quantized"):
            delta_min = compressed["delta_min"]
            step = (compressed["delta_max"] - delta_min) / 255
            deltas = deltas.astype(np.float64) * step + delta_min
            deltas[:: self.encoder.window] = 0  # anchor rows carry no delta

        values = self.encoder.decode(deltas, compressed["anchors"])
        return values.reshape(compressed["shape"]).astype(compressed["dtype"])
