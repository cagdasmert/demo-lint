"""Action -> state tracking (L007): how far, and how well, the follower follows the command.

Per episode, the follower lag is the shift k maximizing the normalized cross-correlation of the
arm's action velocity with its state velocity (state(t) ~ action(t - k)), refined to a fraction
of a frame. The residual is the mean |state(t) - action(t - k)| in joint-range units, i.e. how
far the follower stays from the command once the lag is taken out.

The gripper is left out of both: grasping an object stops it short of the commanded closure by
design, which dominates its residual and says nothing about tracking.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from demo_lint.types import FloatArray, Tracking


@dataclass(frozen=True, slots=True)
class TrackingJudgement:
    lag_flag: bool
    residual_flag: bool
    lag_deviation: float  # lag minus the dataset's typical lag, frames
    residual_ratio: float  # worst joint's residual / that joint's typical residual
    residual_joint: int  # index into `columns` of that joint


def arm_columns(names: Sequence[str] | None, dims: int) -> list[int]:
    """Columns that are not the gripper (by name); all columns when names are unknown."""
    if not names or len(names) != dims:
        return list(range(dims))
    cols = [i for i, n in enumerate(names) if "gripper" not in n.lower()]
    return cols or list(range(dims))


def estimate_tracking(
    state: FloatArray,
    action: FloatArray,
    state_scale: FloatArray,
    action_scale: FloatArray,
    columns: Sequence[int],
    *,
    min_lag: int,
    max_lag: int,
    min_peak: float,
) -> Tracking | None:
    """Follower lag and residual of one episode, or None when it is too short to tell."""
    n = state.shape[0]
    if n < max(16, 2 * max_lag + 8) or action.shape[0] != n:
        return None
    cols = list(columns)
    s = state[:, cols] / np.where(state_scale[cols] > 0, state_scale[cols], 1.0)
    a = action[:, cols] / np.where(action_scale[cols] > 0, action_scale[cols], 1.0)
    vs, va = np.diff(s, axis=0), np.diff(a, axis=0)
    lags = np.arange(min_lag, max_lag + 1)
    curve = np.array([_ncc(va, vs, int(k)) for k in lags])
    i = int(np.argmax(curve))
    peak = float(curve[i])
    offset = 0.0
    on_edge = i in (0, curve.size - 1)
    if not on_edge:
        y0, y1, y2 = curve[i - 1], curve[i], curve[i + 1]
        den = y0 - 2.0 * y1 + y2
        if den < 0:
            offset = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
    k = int(lags[i])
    x, y = _overlap(a, s, k)
    residual = np.abs(y - x).mean(axis=0) if x.size else np.full(len(cols), np.nan)
    return Tracking(float(k + offset), peak, residual, peak >= min_peak and not on_edge)


def _overlap(a: FloatArray, s: FloatArray, k: int) -> tuple[FloatArray, FloatArray]:
    """(action(t - k), state(t)) over the rows where both exist."""
    n = min(a.shape[0], s.shape[0])
    if k >= 0:
        return a[: n - k], s[k:n]
    return a[-k:n], s[: n + k]


def _ncc(va: FloatArray, vs: FloatArray, k: int) -> float:
    x, y = _overlap(va, vs, k)
    if x.shape[0] < 8:
        return -1.0
    den = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / den) if den > 1e-12 else 0.0


def judge_tracking(
    t: Tracking,
    typical_lag: float,
    lag_spread: float,
    typical_residual: FloatArray,
    *,
    lag_floor: float,
    robust_z: float,
    residual_ratio: float,
    residual_floor: float,
) -> TrackingJudgement:
    """Flag a lag farther than max(lag_floor, robust_z * lag_spread) frames from the typical
    lag, and a joint whose residual is above residual_ratio x that joint's typical residual and
    above residual_floor range units."""
    dev = t.lag_frames - typical_lag
    safe = np.where(typical_residual > 0, typical_residual, np.inf)
    ratios = np.where(np.isfinite(t.residual), t.residual / safe, 0.0)
    j = int(np.argmax(ratios))
    return TrackingJudgement(
        lag_flag=abs(dev) > max(lag_floor, robust_z * lag_spread),
        residual_flag=bool(ratios[j] > residual_ratio and t.residual[j] > residual_floor),
        lag_deviation=dev,
        residual_ratio=float(ratios[j]),
        residual_joint=j,
    )
