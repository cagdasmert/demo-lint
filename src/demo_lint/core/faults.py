"""Known-fault corruption of episode columns, with the checks each fault must trigger (FR-5).

Depends on: numpy. Pure: takes and returns per-episode column dicts; the pipeline handles files.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from demo_lint.errors import DemoLintError
from demo_lint.types import FloatArray, Thresholds

EPISODE_FAULTS = ("shift", "drop", "dup", "idle", "freeze", "camfreeze", "copy")
VIDEO_FAULTS = ("camfreeze",)  # episode faults applied to a video file, not to data rows
COPY_FAULTS = ("copy",)  # the episode is replaced by another episode (data and video)
DATASET_FAULTS = ("stale",)


@dataclass(frozen=True, slots=True)
class FaultSpec:
    kind: str
    param: float  # frames: shift/drop/dup/copy (copy: head frames trimmed); seconds:
    # idle/freeze/camfreeze; fraction: stale

    def label(self) -> str:
        unit = "s" if self.kind in ("idle", "freeze", "camfreeze") else ""
        return f"{self.kind}:{self.param:g}{unit}"


_SPEC = r"^(?P<kind>[a-z]+):(?P<val>-?[0-9.]+)(?P<unit>s|ms)?$"


def parse_faults(spec: str) -> list[FaultSpec]:
    """'shift:3,drop:2,idle:2s,freeze:0.8s,dup:2,camfreeze:1s,stale:0.2' -> FaultSpecs."""
    out = []
    for part in filter(None, (p.strip() for p in spec.split(","))):
        m = re.match(_SPEC, part)
        if not m or m["kind"] not in EPISODE_FAULTS + DATASET_FAULTS:
            raise DemoLintError(
                f"bad fault {part!r}; expected one of "
                f"{', '.join(EPISODE_FAULTS + DATASET_FAULTS)} as kind:value"
            )
        val = float(m["val"]) / (1000.0 if m["unit"] == "ms" else 1.0)
        out.append(FaultSpec(m["kind"], val))
    return out


def expected_checks(fault: FaultSpec, th: Thresholds) -> tuple[str, ...]:
    """Checks that must flag an episode (or the dataset) carrying this fault, given thresholds."""
    k, p = fault.kind, fault.param
    if k == "shift":
        return ("L004",) if abs(p) > th.desync_max_lag_frames else ()
    if k == "drop":
        return ("L001",) + (("L003",) if p > th.length_mismatch_frames else ())
    if k == "dup":
        return ("L002",) + (("L003",) if p > th.length_mismatch_frames else ())
    if k == "idle":
        return ("L005",) if p > th.idle_min_s else ()
    if k == "freeze":
        return ("L006",) if p > th.freeze_min_s else ()
    if k == "camfreeze":
        return ("L015",) if p > th.camera_freeze_min_s else ()
    if k == "copy":
        return ("L016",)
    if k == "stale":
        return ("L013",)
    raise DemoLintError(f"unknown fault {k}")


def allowed_checks(fault: FaultSpec) -> tuple[str, ...]:
    """Checks that may legitimately fire as a side effect of the fault (neither TP nor FP).

    shift: edge padding adds |k| still frames to the idle head/tail (L005).
    drop/dup: rows after the edit are misaligned with the video by n frames (L004).
    idle/freeze: the video still shows the motion that was overwritten in the data (L004).
    camfreeze: the frozen picture removes video motion from the correlation (L004).
    copy: the copy inherits whatever the original episode carries (every episode check).
    """
    if fault.kind in COPY_FAULTS:
        return ("L001", "L002", "L003", "L004", "L005", "L006", "L015")
    return {
        "shift": ("L005",),
        "drop": ("L004",),
        "dup": ("L004",),
        "idle": ("L004",),
        "freeze": ("L004",),
        "camfreeze": ("L004",),
    }.get(fault.kind, ())


def shift_rows(x: FloatArray, k: int) -> FloatArray:
    """x'(t) = x(t + k), edge-padded. k > 0 makes the signal lead (the video then lags it)."""
    if k == 0 or x.shape[0] == 0:
        return x.copy()
    if k > 0:
        return np.concatenate([x[k:], np.repeat(x[-1:], min(k, x.shape[0]), axis=0)])[: x.shape[0]]
    k = -k
    return np.concatenate([np.repeat(x[:1], min(k, x.shape[0]), axis=0), x[:-k]])[: x.shape[0]]


def video_freeze_rows(
    state: FloatArray, action: FloatArray | None, seconds: float, fps: float
) -> tuple[int, int]:
    """(first row, row count) of a camfreeze: where the arm moves most, mid-episode."""
    n = state.shape[0]
    m = max(2, min(n - 2, round(seconds * fps)))
    src = action if action is not None and action.shape[0] == n else state
    return _best_freeze_start(src, m), m


def _best_freeze_start(action: FloatArray, m: int) -> int:
    """Start row in the middle 60% of the episode where the action travels most over m rows."""
    n = action.shape[0]
    lo, hi = int(0.2 * n), max(int(0.2 * n), int(0.8 * n) - m)
    best, best_travel = lo, -1.0
    for p in range(lo, hi + 1):
        seg = action[p : p + m]
        travel = float((seg.max(axis=0) - seg.min(axis=0)).sum())
        if travel > best_travel:
            best, best_travel = p, travel
    return best


def apply_fault(
    cols: dict[str, FloatArray],
    fault: FaultSpec,
    *,
    fps: float,
    state_key: str,
    action_key: str | None,
) -> dict[str, FloatArray]:
    """Return a corrupted copy of one episode's columns (every array has T rows).

    Rows may be removed (drop) or inserted (dup); the caller renumbers `index`/`frame_index`.
    """
    out = {k: v.copy() for k, v in cols.items()}
    n = out["timestamp"].shape[0]
    motion = [k for k in (state_key, action_key) if k is not None and k in out]
    if fault.kind == "shift":
        for k in motion:
            out[k] = shift_rows(out[k], int(fault.param))
    elif fault.kind == "drop":
        m = int(fault.param)
        p = n // 2
        keep = np.r_[0:p, p + m : n]
        out = {k: v[keep] for k, v in out.items()}
    elif fault.kind == "dup":
        m = int(fault.param)
        p = n // 2
        idx = np.r_[0 : p + 1, np.full(m, p), p + 1 : n]
        out = {k: v[idx] for k, v in out.items()}
    elif fault.kind == "idle":
        m = min(n - 1, round(fault.param * fps))
        for k in motion:
            out[k][:m] = out[k][m]  # still until row m, then the original motion continues
    elif fault.kind == "freeze":
        m = min(n - 2, round(fault.param * fps))
        src = out[action_key] if action_key and action_key in out else out[state_key]
        p = _best_freeze_start(src, m)
        out[state_key][p : p + m] = out[state_key][p]
    elif fault.kind in VIDEO_FAULTS + COPY_FAULTS:
        pass  # the pipeline edits the video file or copies another episode
    else:
        raise DemoLintError(f"{fault.kind} is not an episode fault")
    return out
