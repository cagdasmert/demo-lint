"""Non-finite values (L017): NaN or +/-Inf in any numeric column.

A single NaN in an action makes a normalized training batch NaN, so the episode is reported.
The other checks then run on a copy with the bad cells filled in by linear interpolation from
their finite neighbours, so one bad cell does not void every motion check of the episode.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from demo_lint.types import FloatArray


@dataclass(frozen=True, slots=True)
class NonFinite:
    feature: str
    cells: int  # non-finite cells
    rows: int  # rows with at least one non-finite cell
    first_row: int
    columns: tuple[int, ...]  # column indices (into the feature's second axis) affected
    nan: int  # of `cells`, how many are NaN (the rest are +/-Inf)


def find_nonfinite(numeric: Mapping[str, FloatArray]) -> list[NonFinite]:
    """Every feature with at least one NaN or Inf cell, in feature-name order."""
    out = []
    for name in sorted(numeric):
        x = np.asarray(numeric[name], dtype=np.float64)
        bad = ~np.isfinite(x)
        if not bad.any():
            continue
        bad2 = bad.reshape(bad.shape[0], -1)
        rows = np.flatnonzero(bad2.any(axis=1))
        out.append(
            NonFinite(
                feature=name,
                cells=int(bad.sum()),
                rows=int(rows.size),
                first_row=int(rows[0]),
                columns=tuple(int(c) for c in np.flatnonzero(bad2.any(axis=0))),
                nan=int(np.isnan(x).sum()),
            )
        )
    return out


def fill_nonfinite(x: FloatArray) -> FloatArray:
    """x with non-finite cells linearly interpolated per column (edges: nearest finite value).

    A column with no finite value becomes 0. x is (T,) or (T, D); finite input is returned
    as is (no copy).
    """
    arr = np.asarray(x, dtype=np.float64)
    if np.isfinite(arr).all():
        return arr
    flat = arr.reshape(arr.shape[0], -1).copy()
    t = np.arange(flat.shape[0], dtype=np.float64)
    for j in range(flat.shape[1]):
        ok = np.isfinite(flat[:, j])
        if ok.all():
            continue
        flat[:, j] = np.interp(t, t[ok], flat[ok, j]) if ok.any() else 0.0
    out: FloatArray = flat.reshape(arr.shape)
    return out


def finite_range(x: FloatArray, *, tail: float, stretch: float) -> FloatArray:
    """Per-column range of the finite values, robust to a few glitched rows.

    max - min of the finite values, unless that exceeds `stretch` times the spread between
    the `tail` and 1 - `tail` quantiles: then a few outlying rows (a spike) stretch it, and
    the quantile spread is used instead. Clean data keeps max - min, so thresholds measured
    against it stay valid. x: (T, D).
    """
    arr = np.asarray(x, dtype=np.float64).reshape(np.shape(x)[0], -1)
    out = np.zeros(arr.shape[1])
    for j in range(arr.shape[1]):
        col = arr[:, j]
        col = col[np.isfinite(col)]
        if col.size:
            lo, hi = np.quantile(col, [tail, 1.0 - tail])
            full = float(col.max() - col.min())
            out[j] = full if full <= stretch * (hi - lo) else hi - lo
    return out
