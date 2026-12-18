"""Action jumps (L018): a joint's commanded position leaps within one frame.

Teleoperation glitches (a dropped or corrupted packet from the leader arm, an encoder misread)
put one frame's action far from its neighbours. Normal fast motion spreads the same distance
over several frames. What counts as "far" is relative to the dataset: per joint, a step is a
jump when it exceeds `ratio` times the dataset's `quantile` step of that joint and `floor`
range units. The gripper, which legitimately snaps open and closed, gets its own scale.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from demo_lint.types import FloatArray


@dataclass(frozen=True, slots=True)
class Jump:
    row: int  # first frame of the event (the step goes from row to row + 1)
    joint: int
    step: float  # largest |step| of the event, range units
    threshold: float  # the joint's jump threshold, range units
    rows: int  # frames the event spans (2 for a single step, 3 for a spike that returns)


def action_steps(action: FloatArray, scale: FloatArray) -> FloatArray:
    """|a[t + 1] - a[t]| per joint in range units, (T - 1, D)."""
    safe = np.where(scale > 0, scale, 1.0)
    out: FloatArray = np.abs(np.diff(np.asarray(action, dtype=np.float64), axis=0)) / safe
    return out


def zero_padded_tail(action: FloatArray) -> bool:
    """True when the episode's last action row is exactly zero and the one before is not: end of
    episode padding (Open-X conversions do this), not a command. L018 leaves that step out."""
    a = np.asarray(action)
    return a.shape[0] >= 2 and not a[-1].any() and bool(a[-2].any())


def jump_thresholds(
    steps: Sequence[FloatArray], *, quantile: float, ratio: float, floor: float, min_steps: int
) -> FloatArray | None:
    """Per-joint threshold max(ratio * quantile step, floor), or None with < min_steps steps."""
    rows = [s for s in steps if s.size]
    if not rows or sum(s.shape[0] for s in rows) < min_steps:
        return None
    dims = rows[0].shape[1]
    allsteps = np.concatenate([s for s in rows if s.shape[1] == dims])
    q = np.quantile(allsteps, quantile, axis=0)
    out: FloatArray = np.maximum(ratio * q, floor)
    return out


def find_jumps(steps: FloatArray, thresholds: FloatArray, *, merge_gap: int = 1) -> list[Jump]:
    """Steps above the joint's threshold; steps of one joint at most `merge_gap` frames apart
    are one event (a spike up and back is two steps on consecutive frames)."""
    out: list[Jump] = []
    if steps.size == 0:
        return out
    for j in range(steps.shape[1]):
        hits = np.flatnonzero(steps[:, j] > thresholds[j])
        if hits.size == 0:
            continue
        start = prev = int(hits[0])
        for h in [*map(int, hits[1:]), None]:
            if h is not None and h - prev <= merge_gap:
                prev = h
                continue
            seg = steps[start : prev + 1, j]
            out.append(Jump(start, j, float(seg.max()), float(thresholds[j]), prev - start + 2))
            if h is not None:
                start = prev = h
    return sorted(out, key=lambda x: (x.row, x.joint))
