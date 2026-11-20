"""L001 timestamp gaps and L002 non-monotonic / duplicate timestamps. Depends on: numpy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from demo_lint.types import FloatArray


@dataclass(frozen=True, slots=True)
class GapResult:
    n_gaps: int
    worst_gap_s: float  # largest diff(timestamp); 0.0 for episodes of < 2 frames
    first_gap_rows: tuple[int, ...]  # row index after which each of the first gaps occurs


@dataclass(frozen=True, slots=True)
class MonotonicResult:
    n_duplicates: int  # diff == 0
    n_backwards: int  # diff < 0
    first_bad_rows: tuple[int, ...]


def find_gaps(timestamps: FloatArray, fps: float, *, gap_factor: float = 1.5) -> GapResult:
    """Gaps where consecutive timestamps differ by more than gap_factor / fps.

    timestamps: (T,) seconds.
    """
    if timestamps.shape[0] < 2:
        return GapResult(0, 0.0, ())
    d = np.diff(timestamps.astype(np.float64))
    # float32 timestamps carry ~1e-6 s of rounding; keep the threshold strict but not fragile
    bad = np.flatnonzero(d > gap_factor / fps + 1e-6)
    return GapResult(int(bad.size), float(d.max()), tuple(int(i) for i in bad[:5]))


def find_non_monotonic(timestamps: FloatArray) -> MonotonicResult:
    """Duplicate (diff == 0) and backwards (diff < 0) steps in timestamps (seconds, shape (T,))."""
    if timestamps.shape[0] < 2:
        return MonotonicResult(0, 0, ())
    d = np.diff(timestamps.astype(np.float64))
    dup = d == 0.0
    back = d < 0.0
    bad = np.flatnonzero(dup | back)
    return MonotonicResult(int(dup.sum()), int(back.sum()), tuple(int(i) for i in bad[:5]))
