"""L005 idle head/tail and L006 mid-episode freeze. Depends on: numpy.

Both work in units of joint range (`scale`, one value per joint) so thresholds are unit-free:
SO-101 joints in degrees and a gripper in 0..100 use the same eps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from demo_lint.types import FloatArray


@dataclass(frozen=True, slots=True)
class IdleResult:
    head_frames: int
    tail_frames: int


@dataclass(frozen=True, slots=True)
class Freeze:
    start_row: int
    n_frames: int
    action_travel: float  # max over joints of (max - min) of action within the run, range units


def _norm(x: FloatArray, scale: FloatArray) -> FloatArray:
    safe = np.where(scale > 0, scale, 1.0)
    out: FloatArray = x / safe
    return out


def _still_prefix(x: FloatArray, eps: float) -> int:
    """Length of the longest prefix of rows staying inside an eps-wide box per joint.

    x: (T, D).
    """
    if x.shape[0] == 0:
        return 0
    lo = np.minimum.accumulate(x, axis=0)
    hi = np.maximum.accumulate(x, axis=0)
    spread = (hi - lo).max(axis=1)
    out = np.flatnonzero(spread > eps)
    return int(out[0]) if out.size else int(x.shape[0])


def idle_head_tail(
    state: FloatArray,
    action: FloatArray | None,
    scale: FloatArray,
    *,
    action_scale: FloatArray | None = None,
    eps: float = 0.02,
) -> IdleResult:
    """Frames at the start/end during which neither state nor action moves more than eps.

    state: (T, D), action: (T, D') or None; scale: (D,) and action_scale: (D',) joint ranges
    (action_scale defaults to scale). A frame belongs to the idle head while every joint of state
    and action has stayed within an eps * range box since frame 0 (tail: mirrored).
    """
    parts = [_norm(state, scale)]
    if action is not None and action.shape[0] == state.shape[0]:
        parts.append(_norm(action, scale if action_scale is None else action_scale))
    x = np.concatenate(parts, axis=1)
    return IdleResult(_still_prefix(x, eps), _still_prefix(x[::-1], eps))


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
    """Mid-episode runs of >= min_frames rows where every state joint is constant (step-to-step
    change <= state_tol range units) while the action travels more than action_eps range units.

    Action travel is measured after a 5-row median filter, so single-frame leader glitches do not
    count as motion, and without the run's last `response_frames` rows: when the leader starts
    moving at the end of a pause, the follower needs a few frames to respond. Runs touching the
    first or last row are idle head/tail (L005), and idle periods (state and action both still)
    are not freezes. state, action: (T, D).
    """
    if action is None or state.shape[0] < min_frames or action.shape[0] != state.shape[0]:
        return []
    s = _norm(state, scale)
    a = _norm(action, scale if action_scale is None else action_scale)
    same = np.all(np.abs(np.diff(s, axis=0)) <= state_tol, axis=1)  # (T-1,)
    freezes: list[Freeze] = []
    t = 0
    n = same.size
    while t < n:
        if not same[t]:
            t += 1
            continue
        start = t
        while t < n and same[t]:
            t += 1
        rows = t - start + 1  # rows start..t are constant
        touches_edge = start == 0 or t == n  # head / tail: L005's domain, not a mid-episode freeze
        if rows >= min_frames and not touches_edge:
            end = max(start + 2, t + 1 - response_frames)
            seg = median_filter_rows(a[start:end], 5)
            travel = float((seg.max(axis=0) - seg.min(axis=0)).max())
            if travel > action_eps:
                freezes.append(Freeze(start, rows, travel))
    return freezes


def median_filter_rows(x: FloatArray, width: int) -> FloatArray:
    """Running median along axis 0 with an odd window, edges padded by repetition. x: (T, D)."""
    if x.shape[0] < width or width < 2:
        return x
    half = width // 2
    padded = np.concatenate([np.repeat(x[:1], half, axis=0), x, np.repeat(x[-1:], half, axis=0)])
    windows = np.lib.stride_tricks.sliding_window_view(padded, width, axis=0)  # (T, D, width)
    return np.asarray(np.median(windows, axis=-1), dtype=np.float64)
