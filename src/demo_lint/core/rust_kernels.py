"""Kernels backed by the Rust extension `demo_lint_core` (rust/). Import fails if it is absent.

Depends on: numpy, demo_lint_core. Adapts the extension's tuples to the reference dataclasses so
`checks.check_episode` cannot tell the backends apart (golden-tested in tests/test_golden.py).
"""

from __future__ import annotations

import demo_lint_core as _rs
import numpy as np

from demo_lint.core.checks import Kernels
from demo_lint.core.stillness import Freeze, IdleResult
from demo_lint.core.timestamps import GapResult, MonotonicResult
from demo_lint.types import FloatArray, GrayU8, LagEstimate


def _f64(x: FloatArray) -> FloatArray:
    return np.ascontiguousarray(x, dtype=np.float64)


def find_gaps(timestamps: FloatArray, fps: float, *, gap_factor: float = 1.5) -> GapResult:
    n, worst, rows = _rs.find_gaps(_f64(timestamps), fps, gap_factor)
    return GapResult(n, worst, tuple(rows))


def find_non_monotonic(timestamps: FloatArray) -> MonotonicResult:
    dup, back, rows = _rs.find_non_monotonic(_f64(timestamps))
    return MonotonicResult(dup, back, tuple(rows))


def video_motion_energy(frames: GrayU8) -> FloatArray:
    out: FloatArray = _rs.video_motion_energy(np.ascontiguousarray(frames, dtype=np.uint8))
    return out


def state_motion_energy(state: FloatArray, scale: FloatArray) -> FloatArray:
    out: FloatArray = _rs.state_motion_energy(_f64(state), _f64(scale))
    return out


def estimate_lag(
    es: FloatArray, ev: FloatArray, *, max_lag: int, min_peak: float = 0.3, tie_margin: float = 0.03
) -> LagEstimate:
    lag, peak, prom, conf, lags, curve = _rs.estimate_lag(
        _f64(es), _f64(ev), max_lag=max_lag, min_peak=min_peak, tie_margin=tie_margin
    )
    return LagEstimate(lag, peak, prom, conf, lags, curve)


def idle_head_tail(
    state: FloatArray,
    action: FloatArray | None,
    scale: FloatArray,
    *,
    action_scale: FloatArray | None = None,
    eps: float = 0.02,
) -> IdleResult:
    head, tail = _rs.idle_head_tail(
        _f64(state),
        None if action is None else _f64(action),
        _f64(scale),
        action_scale=None if action_scale is None else _f64(action_scale),
        eps=eps,
    )
    return IdleResult(head, tail)


def find_freezes(
    state: FloatArray,
    action: FloatArray | None,
    scale: FloatArray,
    *,
    min_frames: int,
    action_scale: FloatArray | None = None,
    state_tol: float = 1e-6,
    action_eps: float = 0.02,
    response_frames: int = 0,
) -> list[Freeze]:
    runs = _rs.find_freezes(
        _f64(state),
        None if action is None else _f64(action),
        _f64(scale),
        min_frames=min_frames,
        action_scale=None if action_scale is None else _f64(action_scale),
        state_tol=state_tol,
        action_eps=action_eps,
        response_frames=response_frames,
    )
    return [Freeze(s, n, t) for s, n, t in runs]


def rust_kernels() -> Kernels:
    """Kernels backed by demo_lint_core; same contracts as checks.python_kernels()."""
    return Kernels(
        name="rust",
        find_gaps=find_gaps,
        find_non_monotonic=find_non_monotonic,
        video_motion_energy=video_motion_energy,
        state_motion_energy=state_motion_energy,
        estimate_lag=estimate_lag,
        idle_head_tail=idle_head_tail,
        find_freezes=find_freezes,
    )
