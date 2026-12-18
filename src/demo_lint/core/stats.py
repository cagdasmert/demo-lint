"""L013: recompute mean/std/min/max per feature and compare with meta/stats.json.

Depends on: numpy. Streaming: episodes are merged one at a time (Chan et al. parallel variance),
so memory is bounded by the largest episode, not the dataset.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from demo_lint.types import FloatArray

STAT_NAMES: tuple[str, ...] = ("mean", "std", "min", "max")


@dataclass(slots=True)
class RunningStats:
    """Count, mean, M2, min, max of a (T, D) or (T,) stream, merged batch by batch."""

    count: int = 0
    mean: FloatArray | None = None
    m2: FloatArray | None = None
    min: FloatArray | None = None
    max: FloatArray | None = None

    def update(self, x: FloatArray) -> None:
        """Merge a batch; x is (T,) or (T, D), rows are samples."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        n = x.shape[0]
        if n == 0:
            return
        b_mean = x.mean(axis=0)
        b_m2 = ((x - b_mean) ** 2).sum(axis=0)
        b_min = x.min(axis=0)
        b_max = x.max(axis=0)
        if self.mean is None or self.m2 is None or self.min is None or self.max is None:
            self.count, self.mean, self.m2, self.min, self.max = n, b_mean, b_m2, b_min, b_max
            return
        total = self.count + n
        delta = b_mean - self.mean
        self.mean = self.mean + delta * (n / total)
        self.m2 = self.m2 + b_m2 + delta**2 * (self.count * n / total)
        self.min = np.minimum(self.min, b_min)
        self.max = np.maximum(self.max, b_max)
        self.count = total

    def merge(self, other: RunningStats) -> None:
        if other.count == 0 or other.mean is None or other.m2 is None:
            return
        if other.min is None or other.max is None:
            return
        if self.mean is None or self.m2 is None or self.min is None or self.max is None:
            self.count, self.mean, self.m2 = other.count, other.mean, other.m2
            self.min, self.max = other.min, other.max
            return
        total = self.count + other.count
        delta = other.mean - self.mean
        self.mean = self.mean + delta * (other.count / total)
        self.m2 = self.m2 + other.m2 + delta**2 * (self.count * other.count / total)
        self.min = np.minimum(self.min, other.min)
        self.max = np.maximum(self.max, other.max)
        self.count = total

    def finalize(self) -> dict[str, FloatArray]:
        """Population statistics (ddof=0, as LeRobot computes them)."""
        if self.mean is None or self.m2 is None or self.min is None or self.max is None:
            return {}
        return {
            "mean": self.mean,
            "std": np.sqrt(np.maximum(self.m2 / self.count, 0.0)),
            "min": self.min,
            "max": self.max,
            "count": np.array([float(self.count)]),
        }


@dataclass(frozen=True, slots=True)
class StatMismatch:
    feature: str
    stat: str
    dim: int
    stored: float
    recomputed: float
    rel_diff: float


@dataclass(frozen=True, slots=True)
class StatsComparison:
    mismatches: tuple[StatMismatch, ...]
    worst_rel_diff: float
    compared: int  # number of (feature, stat, dim) values compared
    missing_features: tuple[str, ...] = field(default=())  # in data but not in stats.json
    count_mismatch: tuple[str, ...] = field(default=())  # features whose stored count differs


def compare_stats(
    stored: dict[str, dict[str, FloatArray]],
    recomputed: dict[str, dict[str, FloatArray]],
    *,
    rel_tol: float = 0.01,
) -> StatsComparison:
    """Compare stored stats with recomputed ones, per feature, stat and dimension.

    The relative difference of a value is |new - old| / max(|old|, 1e-3 * range, 1e-9), with
    range = recomputed max - min of that dimension, so means near zero do not blow up.
    """
    mismatches: list[StatMismatch] = []
    missing: list[str] = []
    count_bad: list[str] = []
    worst = 0.0
    compared = 0
    for feat, new in recomputed.items():
        old = stored.get(feat)
        if old is None:
            missing.append(feat)
            continue
        rng = np.asarray(new["max"], dtype=np.float64) - np.asarray(new["min"], dtype=np.float64)
        if (
            "count" in old
            and "count" in new
            and int(np.ravel(old["count"])[0]) != int(np.ravel(new["count"])[0])
        ):
            count_bad.append(feat)
        for stat in STAT_NAMES:
            if stat not in old or stat not in new:
                continue
            o = np.ravel(np.asarray(old[stat], dtype=np.float64))
            n = np.ravel(np.asarray(new[stat], dtype=np.float64))
            r = np.ravel(rng)
            if o.shape != n.shape:
                mismatches.append(StatMismatch(feat, stat, -1, float("nan"), float("nan"), np.inf))
                worst = np.inf
                continue
            denom = np.maximum(np.maximum(np.abs(o), 1e-3 * np.abs(r)), 1e-9)
            rel = np.abs(n - o) / denom
            compared += rel.size
            for d in np.flatnonzero(rel > rel_tol):
                mismatches.append(
                    StatMismatch(feat, stat, int(d), float(o[d]), float(n[d]), float(rel[d]))
                )
            if rel.size:
                worst = max(worst, float(rel.max()))
    mismatches.sort(key=lambda m: -m.rel_diff)
    return StatsComparison(tuple(mismatches), worst, compared, tuple(missing), tuple(count_bad))


QUANTILES = (("q01", 0.01), ("q10", 0.10), ("q50", 0.50), ("q90", 0.90), ("q99", 0.99))


def quantile_stats(x: FloatArray) -> dict[str, FloatArray]:
    """q01/q10/q50/q90/q99 per column of x (T, D) or (T,), under LeRobot's stats.json names
    (Pi0.5 normalizes state and action with q01/q99). Non-finite values are ignored."""
    a = np.asarray(x, dtype=np.float64)
    a = a[:, None] if a.ndim == 1 else a.reshape(a.shape[0], -1)
    out = {}
    for name, q in QUANTILES:
        out[name] = np.array(
            [
                float(np.quantile(col[np.isfinite(col)], q)) if np.isfinite(col).any() else np.nan
                for col in a.T
            ]
        )
    return out
