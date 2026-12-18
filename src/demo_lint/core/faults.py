"""Known-fault corruption of episode columns, with the checks each fault must trigger (FR-5).

Depends on: numpy. Pure: takes and returns per-episode column dicts; the pipeline handles files.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from demo_lint.errors import DemoLintError
from demo_lint.types import FloatArray, Thresholds

EPISODE_FAULTS = (
    "shift",
    "drop",
    "dup",
    "idle",
    "freeze",
    "camfreeze",
    "copy",
    "nan",
    "jump",
    "lag",
    "bias",
)
ACTION_FAULTS = ("lag", "bias")  # need an action feature
VIDEO_FAULTS = ("camfreeze",)  # episode faults applied to a video file, not to data rows
COPY_FAULTS = ("copy",)  # the episode is replaced by another episode (data and video)
DATASET_FAULTS = ("stale",)


@dataclass(frozen=True, slots=True)
class FaultSpec:
    kind: str
    param: float  # frames: shift/drop/dup/copy (copy: head frames trimmed); seconds:
    # idle/freeze/camfreeze; fraction: stale; cells: nan; joint-range units: jump/bias;
    # frames: lag (the action is moved that many frames earlier, so the state lags it more)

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
    if k == "nan":
        return ("L017",) if p >= 1 else ()
    if k == "jump":  # the pipeline drops it when the spike is not above the joint's threshold
        return ("L018",)
    if k == "lag":
        return ("L007",) if abs(p) > th.tracking_lag_floor else ()
    if k == "bias":
        return ("L007",) if p >= 1.2 * th.tracking_residual_floor else ()
    if k == "stale":
        return ("L013",)
    raise DemoLintError(f"unknown fault {k}")


def allowed_checks(fault: FaultSpec) -> tuple[str, ...]:
    """Checks that may legitimately fire as a side effect of the fault (neither TP nor FP).

    shift: edge padding adds |k| still frames to the idle head/tail (L005).
    drop/dup: rows after the edit are misaligned with the video by n frames (L004), and the
    missing or repeated command breaks the follower's timing around the edit (L007); drop
    squeezes n frames of motion into one step (L018); dup lengthens the episode, which can
    tip a short episode without motion over the idle threshold (L005).
    idle/freeze: the video still shows the motion that was overwritten in the data (L004);
    a frozen state stops following the action, and the injected still head holds state and
    action at row m's values, which differ by the follower's lag (L007).
    camfreeze: the frozen picture removes video motion from the correlation (L004).
    copy: the copy inherits whatever the original episode carries (every episode check).
    nan: the interpolated gap can read as a short freeze or a step (L004-L007, L018).
    jump: a one-frame spike in the action is a burst of action motion (L004, L006), and can
    leave the joint's limits (L019).
    bias: the shifted action can leave the joints' limits (L019).
    lag: edge padding adds still action frames at the end (L005).
    """
    if fault.kind in COPY_FAULTS:
        return ("L001", "L002", "L003", "L004", "L005", "L006", "L007", "L015", "L019")
    return {
        "shift": ("L005",),
        "drop": ("L004", "L007", "L018"),
        "dup": ("L004", "L005", "L007"),
        "idle": ("L004", "L007"),
        "freeze": ("L004", "L007"),
        "camfreeze": ("L004",),
        "nan": ("L004", "L005", "L006", "L007", "L018"),
        "jump": ("L004", "L006", "L019"),
        "lag": ("L005",),
        "bias": ("L019",),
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


def _best_freeze_start(action: FloatArray, m: int, *, lo: int = 0, hi: int | None = None) -> int:
    """Start row in the middle 60% of the episode (and in [lo, hi]) where the action travels
    most over m rows."""
    n = action.shape[0]
    lo = max(lo, int(0.2 * n))
    hi = max(lo, min(int(0.8 * n) - m, n - m if hi is None else hi))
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
    joint: int = 0,
    joint_range: float = 1.0,
    action_scale: FloatArray | None = None,
) -> dict[str, FloatArray]:
    """Return a corrupted copy of one episode's columns (every array has T rows).

    Rows may be removed (drop) or inserted (dup); the caller renumbers `index`/`frame_index`.
    nan and jump hit action column `joint` (state if there is no action) mid-episode; jump
    moves one frame by param x `joint_range`, towards the middle of the joint's travel in
    the episode so the spike stays a plausible position. lag moves the action `param` frames
    earlier (edge-padded); bias adds param x `action_scale` to every action joint.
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
        # keep the frozen stretch off the state's still head and tail: joined to one, it would
        # be an idle head/tail (L005), not a mid-episode freeze
        head, tail = _still_rows(out[state_key]), _still_rows(out[state_key][::-1])
        p = _best_freeze_start(src, m, lo=head + 2, hi=n - tail - m - 2)
        out[state_key][p : p + m] = out[state_key][p]
    elif fault.kind in ("nan", "jump"):
        key = action_key if action_key and action_key in out else state_key
        x = out[key].reshape(n, -1)
        p = n // 2
        if fault.kind == "nan":
            x[p : p + max(1, int(fault.param)), joint] = np.nan
        else:
            mid = 0.5 * (x[:, joint].max() + x[:, joint].min())
            sign = 1.0 if x[p, joint] <= mid else -1.0
            x[p, joint] += sign * fault.param * joint_range
    elif fault.kind in ACTION_FAULTS:
        if not action_key or action_key not in out:
            raise DemoLintError(f"{fault.kind} needs an action feature")
        if fault.kind == "lag":
            out[action_key] = shift_rows(out[action_key], int(fault.param))
        else:
            a = out[action_key].reshape(n, -1)
            scale = np.ones(a.shape[1]) if action_scale is None else action_scale
            a += fault.param * scale
    elif fault.kind in VIDEO_FAULTS + COPY_FAULTS:
        pass  # the pipeline edits the video file or copies another episode
    else:
        raise DemoLintError(f"{fault.kind} is not an episode fault")
    return out


def _still_rows(x: FloatArray) -> int:
    """Number of leading rows identical to the first row. x: (T, D)."""
    moved = np.flatnonzero(np.any(x.reshape(x.shape[0], -1) != x[:1].reshape(1, -1), axis=1))
    return int(moved[0]) if moved.size else int(x.shape[0])
