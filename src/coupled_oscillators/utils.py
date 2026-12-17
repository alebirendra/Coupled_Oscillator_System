"""Small utilities shared by the package, tests, and command-line tools."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "Timer",
    "ensure_directory",
    "relative_error",
    "to_jsonable",
    "write_json",
]


class Timer:
    """Measure elapsed wall-clock time in seconds.

    Examples
    --------
    >>> with Timer() as timer:
    ...     pass
    >>> timer.elapsed >= 0.0
    True
    """

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.elapsed = time.perf_counter() - self._start

    @property
    def elapsed_ms(self) -> float:
        """Elapsed time in milliseconds."""
        return self.elapsed * 1.0e3


def ensure_directory(path: str | Path) -> Path:
    """Create a directory (and its parents) when needed and return its path."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def relative_error(approx: ArrayLike, exact: ArrayLike) -> NDArray[np.float64]:
    """Return element-wise ``|approx - exact| / max(|exact|, eps)``.

    For exact zero entries this reports the absolute error, which is the
    conventional and numerically safe fallback.
    """
    a = np.asarray(approx, dtype=float)
    e = np.asarray(exact, dtype=float)
    a, e = np.broadcast_arrays(a, e)
    denominator = np.maximum(np.abs(e), np.finfo(float).tiny)
    return np.abs(a - e) / denominator


def to_jsonable(value: Any) -> Any:
    """Recursively convert NumPy and Path objects to JSON-compatible values."""
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        if not np.isfinite(value):
            return None
        return value
    return value


def write_json(path: str | Path, payload: Any) -> Path:
    """Write ``payload`` as formatted JSON and return the written path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(to_jsonable(payload), handle, indent=2, sort_keys=False)
        handle.write("\n")
    return target
