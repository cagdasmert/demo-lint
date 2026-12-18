"""Duplicate episodes (L016): the same demonstration stored twice.

Two signals, either is enough:

- motion: state and action rows (in joint-range units) match another episode's rows after a
  shift of up to `max_shift` frames, over most of both episodes. A copy re-saved with a few
  frames trimmed or with sensor noise still matches; two separate demos of the same task do not.
- video: a camera's segment overlaps another episode's segment of the same video file.

Episodes without motion are not compared: a robot resting in the same pose for two episodes
records identical rows, but that is not a copied demonstration (L005 covers idle episodes).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from demo_lint.types import FloatArray

SIGNATURE_POINTS = 64


@dataclass(frozen=True, slots=True)
class DuplicatePair:
    original: int  # lower episode index
    copy: int
    distance: float | None  # mean |diff| in range units over the overlap (None: video only)
    shift_frames: int  # copy row j matches original row j + shift_frames
    camera: str | None  # set when the two episodes share a video segment


def episode_motion(
    state: FloatArray | None,
    action: FloatArray | None,
    state_scale: FloatArray,
    action_scale: FloatArray | None,
    *,
    min_travel: float,
) -> FloatArray | None:
    """(T, D) state and action in joint-range units, or None if the episode barely moves."""
    if state is None or state.shape[0] < 2:
        return None
    parts = [state / np.where(state_scale > 0, state_scale, 1.0)]
    if action is not None and action_scale is not None and action.shape[0] == state.shape[0]:
        parts.append(action / np.where(action_scale > 0, action_scale, 1.0))
    x: FloatArray = np.concatenate(parts, axis=1)
    if float((x.max(axis=0) - x.min(axis=0)).max()) <= min_travel:
        return None
    return x


def _signature(x: FloatArray) -> FloatArray:
    """x resampled to SIGNATURE_POINTS rows: comparable across episode lengths."""
    src = np.arange(x.shape[0], dtype=np.float64)
    t = np.linspace(0.0, x.shape[0] - 1.0, SIGNATURE_POINTS)
    return np.stack([np.interp(t, src, x[:, j]) for j in range(x.shape[1])], axis=1)


def aligned_distance(
    a: FloatArray, b: FloatArray, *, max_shift: int, min_overlap: float
) -> tuple[float, int]:
    """Smallest mean |a[t + k] - b[t]| over shifts |k| <= max_shift whose overlap covers at
    least `min_overlap` of the longer episode. Returns (inf, 0) if no shift qualifies."""
    best, best_k = float("inf"), 0
    need = min_overlap * max(a.shape[0], b.shape[0])
    for k in range(-max_shift, max_shift + 1):
        a0, b0 = max(0, k), max(0, -k)
        n = min(a.shape[0] - a0, b.shape[0] - b0)
        if n <= 0 or n < need:
            continue
        d = float(np.abs(a[a0 : a0 + n] - b[b0 : b0 + n]).mean())
        if d < best:
            best, best_k = d, k
    return best, best_k


def find_motion_duplicates(
    motions: Mapping[int, FloatArray],
    *,
    eps: float,
    max_shift: int,
    min_overlap: float,
    prefilter: float = 0.1,
) -> list[DuplicatePair]:
    """Pairs of episodes whose rows match (see module doc). Each copy is paired with the
    lowest-indexed episode it matches, so a group of n copies yields n - 1 pairs."""
    dims = _dims(motions)
    eps_idx = sorted(i for i, x in motions.items() if x.shape[1] == dims)
    if len(eps_idx) < 2:
        return []
    sigs = np.stack([_signature(motions[i]) for i in eps_idx]).astype(np.float32)
    pairs: dict[int, DuplicatePair] = {}
    for a in range(len(eps_idx) - 1):
        # resampled signatures: a cheap filter. A copy trimmed by max_shift frames stays far
        # below `prefilter` (measured <= 0.073 at 15 frames on real data)
        coarse = np.abs(sigs[a + 1 :] - sigs[a]).mean(axis=(1, 2))
        for off in np.flatnonzero(coarse < prefilter):
            b = a + 1 + int(off)
            orig, copy = eps_idx[a], eps_idx[b]
            if copy in pairs:
                continue
            d, k = aligned_distance(
                motions[orig], motions[copy], max_shift=max_shift, min_overlap=min_overlap
            )
            if d < eps:
                pairs[copy] = DuplicatePair(orig, copy, d, k, None)
    return [pairs[c] for c in sorted(pairs)]


def _dims(motions: Mapping[int, FloatArray]) -> int:
    """Most common column count (state + action, or state alone where action is missing)."""
    if not motions:
        return 0
    counts: dict[int, int] = {}
    for x in motions.values():
        counts[x.shape[1]] = counts.get(x.shape[1], 0) + 1
    return max(counts, key=lambda d: counts[d])


def find_shared_segments(
    segments: Mapping[int, Sequence[tuple[str, str, float, float]]],
    *,
    min_overlap: float = 0.5,
) -> list[DuplicatePair]:
    """Episodes whose video segment (camera, file, from_s, to_s) overlaps another episode's
    segment of the same file by more than `min_overlap` of the shorter one."""
    by_key: dict[tuple[str, str], list[tuple[float, float, int]]] = {}
    for ep, segs in segments.items():
        for cam, path, t0, t1 in segs:
            by_key.setdefault((cam, path), []).append((t0, t1, ep))
    pairs: dict[int, DuplicatePair] = {}
    for (cam, _), spans in sorted(by_key.items()):
        spans.sort()
        for i, (a0, a1, ea) in enumerate(spans):
            for b0, b1, eb in spans[i + 1 :]:
                if b0 >= a1:
                    break
                shorter = min(a1 - a0, b1 - b0)
                if shorter <= 0 or (min(a1, b1) - b0) <= min_overlap * shorter:
                    continue
                orig, copy = min(ea, eb), max(ea, eb)
                if copy not in pairs or orig < pairs[copy].original:
                    pairs[copy] = DuplicatePair(orig, copy, None, 0, cam)
    return [pairs[c] for c in sorted(pairs)]


def merge_pairs(
    motion: Sequence[DuplicatePair], shared: Sequence[DuplicatePair]
) -> list[DuplicatePair]:
    """One pair per copy, pointing at the lowest-indexed episode of its duplicate group."""
    parent: dict[int, int] = {}

    def root(e: int) -> int:
        while parent.get(e, e) != e:
            e = parent[e]
        return e

    for p in [*motion, *shared]:
        ra, rb = root(p.original), root(p.copy)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    by_motion = {(p.original, p.copy): p for p in motion}
    camera = {e: p.camera for p in shared for e in (p.copy, p.original)}
    out = []
    for e in sorted({e for p in [*motion, *shared] for e in (p.original, p.copy)}):
        r = root(e)
        if r == e:
            continue
        m = by_motion.get((r, e))
        out.append(
            DuplicatePair(
                r,
                e,
                m.distance if m else None,
                m.shift_frames if m else 0,
                camera.get(e),
            )
        )
    return out
