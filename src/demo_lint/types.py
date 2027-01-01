"""Shared types. Depends on: numpy."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
"""Float64 array; the docstring of each user states its shape."""

GrayU8 = npt.NDArray[np.uint8]
"""(N, H, W) uint8 grayscale frames, 0..255, C-contiguous."""

DetailValue = float | int | str | bool | None


class Severity(StrEnum):
    INFO = "info"
    WARN = "warn"
    ERROR = "error"

    @property
    def rank(self) -> int:
        return {"info": 0, "warn": 1, "error": 2}[self.value]


class Verdict(StrEnum):
    """Outcome of one check on one episode (or on the dataset)."""

    PASS = "pass"
    FLAG = "flag"
    UNKNOWN = "unknown"  # not enough signal to judge; never counted as a pass
    SKIP = "skip"  # check not applicable (e.g. no video, no action feature)


# The fixed set of checks: id, severity, title, scope, and whether `fix` may drop by it.


@dataclass(frozen=True, slots=True)
class CheckSpec:
    id: str
    severity: Severity
    title: str
    scope: str  # "episode" or "dataset"
    droppable: bool  # `fix --drop` may remove episodes flagged by it


CHECKS: dict[str, CheckSpec] = {
    c.id: c
    for c in (
        CheckSpec("L001", Severity.ERROR, "Timestamp gaps", "episode", True),
        CheckSpec("L002", Severity.ERROR, "Non-monotonic / duplicate timestamps", "episode", True),
        CheckSpec("L003", Severity.ERROR, "Video / data length mismatch", "episode", True),
        CheckSpec("L004", Severity.ERROR, "Camera / state desync", "episode", True),
        CheckSpec("L005", Severity.WARN, "Idle head / tail", "episode", True),
        CheckSpec("L006", Severity.ERROR, "Mid-episode freeze", "episode", True),
        CheckSpec("L007", Severity.WARN, "Action-to-state tracking", "episode", True),
        CheckSpec("L015", Severity.ERROR, "Frozen camera", "episode", True),
        CheckSpec("L016", Severity.ERROR, "Duplicate episode", "episode", True),
        CheckSpec("L017", Severity.ERROR, "NaN / Inf values", "episode", True),
        CheckSpec("L018", Severity.WARN, "Action jump", "episode", True),
        CheckSpec("L019", Severity.WARN, "Outside URDF joint limits", "episode", True),
        CheckSpec("L013", Severity.ERROR, "Stale stats.json", "dataset", False),
        CheckSpec("L020", Severity.ERROR, "Policy compatibility", "dataset", False),
    )
}


@dataclass(frozen=True, slots=True)
class Finding:
    check: str
    severity: Severity
    message: str
    episode: int | None = None  # None: dataset-level finding
    camera: str | None = None
    details: dict[str, DetailValue] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Thresholds:
    """Every tunable threshold of every check, settable from `--config` ([thresholds])."""

    # L001: a gap is diff(timestamp) > gap_factor / fps
    gap_factor: float = 1.5
    # L003: flag when |decoded frames - parquet rows| > this
    length_mismatch_frames: int = 1
    # L004
    desync_max_lag_frames: float = 1.0
    desync_robust_z: float = 3.0
    desync_search_s: float = 0.5
    desync_min_peak: float = 0.3
    desync_tie_margin: float = 0.03  # near-equal NCC peaks: the one closest to zero lag wins
    # a peak farther from zero lag that beats a distinct closer peak by less than this is
    # ambiguous: `unknown`, not a flag (between tie_margin and this the reading could go either way)
    desync_ambiguity: float = 0.06
    # one episode is a small sample: flag it only when at least this share of its block-bootstrap
    # resamples also puts the lag past desync_max_lag_frames, else `unknown`
    desync_min_support: float = 0.8
    desync_mad_floor_frames: float = 0.25
    desync_min_confident: int = 5  # confident episodes needed before dataset statistics are used
    # an episode shorter than this many search windows (2 * search + 1 frames) is unknown: with
    # few samples per lag, noise alone gives NCC peaks of 0.5-0.75 (lerobot/xarm_lift_medium)
    desync_min_windows: float = 3.0
    # L005: idle = nothing (state or action) leaves an eps-box, in units of joint range
    idle_min_s: float = 1.0
    idle_eps: float = 0.02
    # L006: state bit-constant for > freeze_min_s while actions travel > freeze_action_eps
    freeze_min_s: float = 0.5
    freeze_state_tol: float = 1e-6  # in units of joint range
    freeze_action_eps: float = 0.02
    freeze_response_s: float = 0.2  # follower response time excluded from action travel
    # L015: a camera's picture unchanged for longer than camera_freeze_min_s (first vs last frame
    # of the window, 64x48 gray mean |diff| < camera_freeze_eps gray levels for a 640x480 camera,
    # scaled by sqrt(640*480 / pixels) for others) while state or action travel more than
    # camera_freeze_travel range units over the window's inner rows
    camera_freeze_min_s: float = 0.5
    camera_freeze_eps: float = 0.2
    camera_freeze_travel: float = 0.05
    # L016: state + action rows within duplicate_eps range units (mean |diff|) of an earlier
    # episode after a shift of up to duplicate_max_shift_s, over duplicate_min_overlap of the
    # longer episode; or a video segment shared with an earlier episode. Episodes moving less
    # than duplicate_min_travel are not compared.
    duplicate_eps: float = 0.01
    duplicate_max_shift_s: float = 0.5
    duplicate_min_overlap: float = 0.8
    duplicate_min_travel: float = 0.05
    # joint range for every range-unit threshold: max - min of the finite values, or the
    # spread between the scale_tail and 1 - scale_tail quantiles where max - min is more than
    # scale_stretch times that (a few glitched rows stretch it)
    scale_tail: float = 0.001
    scale_stretch: float = 1.25
    # L018: a one-frame action step above jump_ratio x the dataset's jump_quantile step of that
    # joint and above jump_min range units; judged only with >= jump_min_steps steps in all
    jump_quantile: float = 0.99
    jump_ratio: float = 6.0
    jump_min: float = 0.1
    jump_min_steps: int = 300
    # L007: follower lag = argmax NCC of action and state velocities over tracking_min_lag ..
    # tracking_max_lag frames; trusted when the peak is >= tracking_min_peak. An episode whose lag
    # is more than max(tracking_lag_floor, tracking_robust_z x 1.4826 MAD) frames from the
    # dataset median, or one of whose arm joints stays > tracking_residual_ratio x that joint's
    # median residual (and > tracking_residual_floor of its range) from the command, is flagged
    tracking_min_lag: int = -15
    tracking_max_lag: int = 30
    tracking_min_peak: float = 0.5
    tracking_lag_floor: float = 1.5
    tracking_robust_z: float = 5.0
    tracking_residual_ratio: float = 3.0
    tracking_residual_floor: float = 0.03
    tracking_min_confident: int = 5
    # L019: a frame beyond a URDF joint limit by more than joint_limit_tol_deg (revolute) or
    # joint_limit_tol_m (prismatic); a joint over its limit in at least joint_limit_systematic
    # of the episodes points at calibration or URDF zero/units rather than at the episodes
    joint_limit_tol_deg: float = 1.0
    joint_limit_tol_m: float = 0.002
    joint_limit_systematic: float = 0.25
    camera_repeat_info_rate: float = 0.05  # report a camera repeating this share of frames (info)
    # L013: relative difference between stats.json and recomputed stats
    stats_rel_tol: float = 0.01


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    name: str
    dtype: str
    shape: tuple[int, ...]
    names: tuple[str, ...] | None


@dataclass(frozen=True, slots=True)
class VideoSegment:
    """Where one episode lives inside a (multi-episode) video file."""

    path: Path
    from_s: float
    to_s: float
    codec: str | None


@dataclass(frozen=True, slots=True)
class EpisodeMeta:
    episode_index: int
    length: int
    tasks: tuple[str, ...]
    data_file: Path
    from_index: int  # global `index` of the first frame
    to_index: int  # exclusive
    videos: dict[str, VideoSegment]


@dataclass(frozen=True, slots=True)
class DatasetMeta:
    root: Path
    codebase_version: str
    robot_type: str | None
    fps: float
    features: dict[str, FeatureSpec]
    video_keys: tuple[str, ...]
    total_episodes: int
    total_frames: int
    stats: dict[str, dict[str, FloatArray]]  # feature -> stat -> array, as in meta/stats.json
    tasks: dict[int, str]
    episodes: tuple[EpisodeMeta, ...]

    @property
    def state_key(self) -> str | None:
        return "observation.state" if "observation.state" in self.features else None

    @property
    def action_key(self) -> str | None:
        return "action" if "action" in self.features else None


@dataclass(frozen=True, slots=True)
class EpisodeData:
    """Numeric parquet columns of one episode. Rows are frames, in file order."""

    episode_index: int
    timestamps: FloatArray  # (T,) seconds
    state: FloatArray | None  # (T, D)
    action: FloatArray | None  # (T, D)
    numeric: dict[str, FloatArray]  # every numeric feature, (T,) or (T, D), for stats


@dataclass(frozen=True, slots=True)
class VideoSignal:
    """What the checks need from one camera's segment of one episode."""

    camera: str
    n_frames: int
    energy: FloatArray  # (n_frames - 1,) mean |I_t - I_{t-1}| on 64x48 gray
    thumbnail_jpeg: bytes | None = None
    span_energy: FloatArray | None = None  # (n_frames - span,) mean |I_t - I_{t-span}| (L015)
    span: int = 0
    source_pixels: int = 0  # width * height of the camera video (0: unknown)


@dataclass(frozen=True, slots=True)
class Tracking:
    """Action -> state follower lag and residual of one episode (L007)."""

    lag_frames: float  # > 0: the state follows the action that many frames later
    peak: float  # NCC of the velocities at the lag, -1..1
    residual: FloatArray  # (len(columns),) mean |state - shifted action| per arm joint, range units
    confident: bool  # peak >= min_peak and the lag is not on the search boundary


@dataclass(frozen=True, slots=True)
class LagEstimate:
    """L004 cross-correlation result for one (episode, camera).

    `lag_frames` > 0 means the video lags the state: an event appears in the video that many
    frames after it appears in `observation.state`.
    """

    lag_frames: float
    peak: float  # normalized cross-correlation at the peak, -1..1
    prominence: float  # peak minus the best distinct competing peak (reported, not gated)
    confident: bool  # peak >= min_peak, not on the search boundary, not ambiguous
    lags: FloatArray  # (L,) integer lags searched, in frames
    curve: FloatArray  # (L,) NCC at each lag
    ambiguous: bool = False  # a distinct peak closer to zero lag is within desync_ambiguity
    resampled: FloatArray | None = None  # (R,) integer-frame lags of block-bootstrap resamples


@dataclass(frozen=True, slots=True)
class JointRange:
    """One joint's position limits as a URDF states them."""

    name: str
    kind: str  # "revolute" (radians) or "prismatic" (metres)
    lower: float
    upper: float


@dataclass(frozen=True, slots=True)
class JointLimitSpec:
    """URDF joint limits converted to one dataset's units (L019), per feature (state, action).

    lower/upper/tol: (D,) in data units, NaN for columns without a matched URDF joint.
    """

    units: str  # "deg" or "rad"
    lower: dict[str, FloatArray]
    upper: dict[str, FloatArray]
    tol: dict[str, FloatArray]
    names: dict[str, tuple[str, ...]]  # feature -> column names
    urdf_joints: dict[str, tuple[str | None, ...]]  # feature -> matched URDF joint per column
    source: str = ""  # where the limits come from: a URDF path or a built-in preset


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    episode_index: int
    length: int
    duration_s: float
    tasks: tuple[str, ...]
    verdicts: dict[str, Verdict]  # check id -> verdict (worst over cameras)
    findings: tuple[Finding, ...]
    lags: dict[str, LagEstimate]  # camera -> estimate
    video_frames: dict[str, int]  # camera -> decoded frames
    state_energy: FloatArray | None  # (T-1,) for sparklines
    video_energy: dict[str, FloatArray]  # camera -> (n_frames-1,)
    thumbnails: dict[str, bytes]  # camera -> JPEG bytes
    idle_head_s: float | None = None
    idle_tail_s: float | None = None
    motion: FloatArray | None = None  # (T, D) state + action in range units (L016); None: still
    action_steps: FloatArray | None = None  # (T - 1, D) |action step| in range units (L018)
    action_zero_tail: bool = False  # last action row is all zeros (padding; L018 skips that step)
    tracking: Tracking | None = None  # follower lag and residual (L007); None: not measurable


@dataclass(frozen=True, slots=True)
class DatasetSummary:
    source: str
    root: str
    codebase_version: str
    robot_type: str | None
    fps: float
    total_episodes: int
    total_frames: int
    cameras: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Report:
    dataset: DatasetSummary
    thresholds: Thresholds
    episodes: tuple[EpisodeResult, ...]
    dataset_findings: tuple[Finding, ...]
    dataset_verdicts: dict[str, Verdict]  # dataset-scope checks (L013) and L004 systematic offset
    elapsed_s: float
    backend: str
    workers: int

    @property
    def findings(self) -> tuple[Finding, ...]:
        eps = tuple(f for e in self.episodes for f in e.findings)
        return self.dataset_findings + eps

    def severity_counts(self) -> dict[str, int]:
        out = {s.value: 0 for s in Severity}
        for f in self.findings:
            out[f.severity.value] += 1
        return out

    def flagged_episodes(self, check: str) -> list[int]:
        return [e.episode_index for e in self.episodes if e.verdicts.get(check) == Verdict.FLAG]
