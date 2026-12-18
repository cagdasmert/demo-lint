"""L005 idle head/tail, L006 mid-episode freeze, L015 frozen camera. Depends on: numpy.

Both work in units of joint range (`scale`, one value per joint) so thresholds are unit-free:
SO-101 joints in degrees and a gripper in 0..100 use the same eps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from demo_lint.types import FloatArray, GrayU8


@dataclass(frozen=True, slots=True)
class IdleResult:
    head_frames: int
    tail_frames: int


@dataclass(frozen=True, slots=True)
class Freeze:
    start_row: int
    n_frames: int
    action_travel: float  # max over joints of (max - min) of action within the run, range units


@dataclass(frozen=True, slots=True)
class VideoFreeze:
    start_frame: int
    n_frames: int  # frames showing the same picture
    travel: float  # max over joints of state or action travel during the run, range units


def span_motion_energy(frames: GrayU8, span: int) -> FloatArray:
    """mean |I_t - I_{t-span}| over pixels: how much the picture changed over `span` frames.

    frames: (N, H, W) uint8 -> (N - span,) float64 (empty if N <= span).
    """
    if span < 1 or frames.shape[0] <= span:
        return np.zeros(0)
    f = frames.astype(np.int16)
    out: FloatArray = np.abs(f[span:] - f[:-span]).mean(axis=(1, 2)).astype(np.float64)
    return out


REFERENCE_PIXELS = 640 * 480


def freeze_eps(eps: float, source_pixels: int) -> float:
    """`eps` (set for a 640x480 camera) for a camera of `source_pixels` pixels.

    Downscaling to 64x48 averages sensor noise and codec flicker over the pixels of each block,
    so both shrink like 1 / sqrt(pixels per block): a 160x120 camera's floor is 4x higher.
    """
    if source_pixels <= 0:
        return eps
    return eps * float(np.sqrt(REFERENCE_PIXELS / source_pixels))


def find_video_freezes(
    span_energy: FloatArray,
    span: int,
    state: FloatArray | None,
    scale: FloatArray,
    *,
    eps: float = 0.2,
    travel_eps: float = 0.05,
    action: FloatArray | None = None,
    action_scale: FloatArray | None = None,
) -> list[VideoFreeze]:
    """Stretches of >= span + 1 frames whose picture does not change while the arm moves.

    span_energy[t] = mean |I_{t+span} - I_t| (see `span_motion_energy`). The first and last
    picture of a window are compared, not neighbouring frames: lossy codecs make a frozen
    picture flicker slightly (a keyframe redraws it), and a camera that repeats every other
    frame has zero neighbour differences although its picture moves. A window is frozen when
    that difference is below `eps` gray levels while state or action travels more than
    `travel_eps` range units in it: a frozen picture of a still scene is still correct. Travel
    is measured on the inner rows only (span // 5 dropped at each end), so a camera running a
    few frames late does not read as frozen at the onset of motion; that is L004's finding.
    Frozen windows that overlap or touch are merged. state, action: (T, D) rows aligned with
    frames.
    """
    if state is None or span_energy.size == 0:
        return []
    moving = [_norm(state, scale)]
    if action is not None and action.shape[0] == state.shape[0]:
        moving.append(_norm(action, scale if action_scale is None else action_scale))
    n = min(span_energy.size, state.shape[0] - span)
    edge = span // 5
    spans: list[tuple[int, int, float]] = []  # (first frame, last frame, travel)
    for t in range(max(n, 0)):
        if span_energy[t] >= eps:
            continue
        hi = t + span + 1
        lo_r, hi_r = t + edge, hi - edge
        travel = max(
            float((m[lo_r:hi_r].max(axis=0) - m[lo_r:hi_r].min(axis=0)).max()) for m in moving
        )
        if travel <= travel_eps:
            continue
        if spans and t <= spans[-1][1] + 1:
            first, _, tr = spans[-1]
            spans[-1] = (first, hi - 1, max(tr, travel))
        else:
            spans.append((t, hi - 1, travel))
    return [VideoFreeze(a, b - a + 1, tr) for a, b, tr in spans]


def repeated_frame_rate(energy: FloatArray) -> float:
    """Fraction of consecutive frame pairs that decode identically (energy exactly 0).

    Exact, not below an eps: a near-static scene still has sensor noise, while a repeated frame
    (frame-rate conversion, a dropped frame filled by the recorder) decodes to the same pixels.
    """
    return float((energy <= 0.0).mean()) if energy.size else 0.0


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
