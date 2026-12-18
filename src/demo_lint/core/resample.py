"""Put asynchronous streams on one row clock (MCAP import): pure numpy.

The state stream is the clock: one row per state message. Every other stream (action, each
camera) contributes, for each row, its latest message at or before the row's time (zero-order
hold). Rows before a stream's first message take that first message and are counted, so the
import can report how much was filled in.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class Hold:
    picks: IntArray  # (rows,) index into the source stream (file order), non-decreasing
    before_first: int  # rows earlier than the stream's first message
    max_age_ns: int  # oldest message any row uses (row time - message time), rows after the first


def hold(src_t: IntArray, row_t: IntArray) -> Hold:
    """For each row time, the source message last received at or before it.

    src_t is in file order and may step backwards; the source is then treated as arriving in
    file order (an earlier-stamped late message counts from where it sits), so picks never
    decrease and the frames can be streamed once.
    """
    src = np.maximum.accumulate(np.asarray(src_t, dtype=np.int64))
    rows = np.maximum.accumulate(np.asarray(row_t, dtype=np.int64))
    idx = np.searchsorted(src, rows, side="right") - 1
    before = int((idx < 0).sum())
    idx = np.maximum(idx, 0)
    after = idx[before:]
    age = rows[before:] - src[after] if after.size else np.zeros(0, dtype=np.int64)
    return Hold(idx.astype(np.int64), before, int(age.max()) if age.size else 0)


def nominal_fps(t_ns: IntArray) -> float:
    """Whole-number rate of a stream from its median positive step (LeRobot stores an int fps)."""
    steps = np.diff(np.asarray(t_ns, dtype=np.int64))
    steps = steps[steps > 0]
    if steps.size == 0:
        raise ValueError("cannot tell the rate of a stream with fewer than two distinct times")
    return float(max(1, round(1e9 / float(np.median(steps)))))
