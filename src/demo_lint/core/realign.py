"""Edge edits of an episode: undo a camera's systematic offset, or trim idle head/tail rows.

Depends on: numpy, demo_lint.types.

Both edits drop rows at the episode edges and move where each camera's video segment starts.
Trimming moves every camera with the data (sync unchanged); realigning moves one camera
relative to the data.

A lag of +k frames means the video shows the world k frames after `observation.state` does, so
the video frame for data row t is at video time t + k/fps: the segment's `from_timestamp` moves
by +k frames. Moves are whole frames because LeRobot decodes by exact timestamp (tolerance
1e-4 s). The rows at the episode edges that would then point outside the episode's own segment
(into the neighbouring episode, or past the file) are trimmed, and timestamps re-based to 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from demo_lint.types import FloatArray


@dataclass(frozen=True, slots=True)
class EpisodeEdit:
    episode_index: int
    head: int  # rows trimmed at the start
    tail: int  # rows trimmed at the end
    videos: dict[str, tuple[float, float]]  # camera -> new (from_timestamp, to_timestamp)
    skipped: str | None = None  # why the episode was left as it was

    @property
    def changed(self) -> bool:
        return self.skipped is None and (self.head > 0 or self.tail > 0 or bool(self.videos))


def round_shifts(offsets: dict[str, float], *, min_frames: int = 1) -> dict[str, int]:
    """Whole-frame shifts per camera; offsets that round below `min_frames` are left alone."""
    out = {cam: int(np.round(lag)) for cam, lag in offsets.items()}
    return {cam: k for cam, k in out.items() if abs(k) >= min_frames}


def plan_episode(
    episode_index: int,
    length: int,
    segments: dict[str, tuple[float, float]],
    shifts: dict[str, int],
    fps: float,
    *,
    min_rows: int = 2,
) -> EpisodeEdit:
    """Trim and new segment bounds for one episode.

    `segments` maps every camera to its current (from_s, to_s); cameras not in `shifts` move by
    0 frames but still follow the head trim, so all cameras stay aligned with the data.
    """
    if not shifts:
        return EpisodeEdit(episode_index, 0, 0, {})
    ks = {cam: shifts.get(cam, 0) for cam in segments}
    head = max(0, -min(ks.values(), default=0))
    tail = 0
    for cam, (f0, f1) in segments.items():
        n_video = int(round((f1 - f0) * fps))
        # last row read: video frame (length - 1 - tail + k + head - head) must be < n_video
        tail = max(tail, length + ks[cam] - n_video)
    tail = max(0, tail)
    if length - head - tail < min_rows:
        return EpisodeEdit(
            episode_index, 0, 0, {}, skipped=f"too short ({length} rows) to trim {head + tail}"
        )
    n = length - head - tail
    videos = {}
    for cam, (f0, _) in segments.items():
        start = f0 + (head + ks[cam]) / fps
        videos[cam] = (start, start + n / fps)
    return EpisodeEdit(episode_index, head, tail, videos)


def idle_cut(idle_frames: int, keep_frames: int) -> int:
    """Rows to cut from an idle edge so that `keep_frames` of stillness remain."""
    return max(0, idle_frames - keep_frames)


def plan_trim(
    episode_index: int,
    length: int,
    segments: dict[str, tuple[float, float]],
    head: int,
    tail: int,
    fps: float,
    *,
    min_rows: int = 2,
) -> EpisodeEdit:
    """Cut `head` and `tail` rows; every camera's segment moves with the data, so the
    camera/state alignment is exactly what it was."""
    if head <= 0 and tail <= 0:
        return EpisodeEdit(episode_index, 0, 0, {})
    head, tail = max(0, head), max(0, tail)
    n = length - head - tail
    if n < min_rows:
        return EpisodeEdit(
            episode_index, 0, 0, {}, skipped=f"only {max(n, 0)} row(s) would remain of {length}"
        )
    videos = {}
    for cam, (f0, _) in segments.items():
        start = f0 + head / fps
        videos[cam] = (start, start + n / fps)
    return EpisodeEdit(episode_index, head, tail, videos)


def trim_rows(
    cols: dict[str, FloatArray], head: int, tail: int, fps: float
) -> dict[str, FloatArray]:
    """Drop `head` and `tail` rows of every column; timestamps start at 0 again.

    `frame_index` and the global `index` are renumbered by the caller.
    """
    n = next(iter(cols.values())).shape[0]
    out = {k: v[head : n - tail].copy() for k, v in cols.items()}
    if head and "timestamp" in out:
        out["timestamp"] = out["timestamp"] - head / fps
    return out
