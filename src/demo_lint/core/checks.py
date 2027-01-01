"""Turn signals into verdicts and findings for checks L001-L006, L013 and L015.

Pure: takes arrays and metadata values, returns EpisodeResult / Finding. The numeric kernels are
passed in as a `Kernels` value so the Python reference and the Rust core run the same logic.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from demo_lint.core import (
    desync,
    duplicates,
    finite,
    jumps,
    limits,
    policies,
    stillness,
    timestamps,
    tracking,
)
from demo_lint.core.stats import StatsComparison, compare_stats
from demo_lint.types import (
    CHECKS,
    DatasetMeta,
    EpisodeData,
    EpisodeResult,
    Finding,
    FloatArray,
    GrayU8,
    JointLimitSpec,
    LagEstimate,
    Severity,
    Thresholds,
    Verdict,
    VideoSignal,
)


@dataclass(frozen=True, slots=True)
class Kernels:
    """The numeric functions the checks use. `PYTHON` is the reference implementation."""

    name: str
    find_gaps: Callable[..., timestamps.GapResult]
    find_non_monotonic: Callable[[FloatArray], timestamps.MonotonicResult]
    video_motion_energy: Callable[[GrayU8], FloatArray]
    state_motion_energy: Callable[[FloatArray, FloatArray], FloatArray]
    estimate_lag: Callable[..., LagEstimate]
    idle_head_tail: Callable[..., stillness.IdleResult]
    find_freezes: Callable[..., list[stillness.Freeze]]


def python_kernels() -> Kernels:
    """The reference implementation (this package's pure-numpy functions)."""
    return Kernels(
        name="python",
        find_gaps=timestamps.find_gaps,
        find_non_monotonic=timestamps.find_non_monotonic,
        video_motion_energy=desync.video_motion_energy,
        state_motion_energy=desync.state_motion_energy,
        estimate_lag=desync.estimate_lag,
        idle_head_tail=stillness.idle_head_tail,
        find_freezes=stillness.find_freezes,
    )


def _finding(check: str, message: str, **kw: object) -> Finding:
    return Finding(check=check, severity=CHECKS[check].severity, message=message, **kw)  # type: ignore[arg-type]


def worst(verdicts: Sequence[Verdict]) -> Verdict:
    order = [Verdict.FLAG, Verdict.UNKNOWN, Verdict.PASS, Verdict.SKIP]
    for v in order:
        if v in verdicts:
            return v
    return Verdict.SKIP


def check_episode(
    data: EpisodeData,
    videos: Sequence[VideoSignal],
    *,
    length: int,
    tasks: tuple[str, ...],
    fps: float,
    state_scale: FloatArray,
    action_scale: FloatArray | None,
    thresholds: Thresholds,
    kernels: Kernels | None = None,
    joint_limits: JointLimitSpec | None = None,
    arm_columns: Sequence[int] | None = None,
) -> EpisodeResult:
    """Per-episode checks. L004 is estimated here (lags) and judged later by `finalize_desync`."""
    kernels = kernels or python_kernels()
    ep = data.episode_index
    th = thresholds
    findings: list[Finding] = []
    verdicts: dict[str, Verdict] = {}

    # L019 joint limits, on the data as stored (non-finite cells are L017's)
    if joint_limits is None:
        verdicts["L019"] = Verdict.SKIP
    else:
        over = False
        for feat in joint_limits.lower:
            if feat not in data.numeric:
                continue
            x = data.numeric[feat].reshape(data.numeric[feat].shape[0], -1)
            for viol in limits.find_violations(
                x, joint_limits.lower[feat], joint_limits.upper[feat], joint_limits.tol[feat]
            ):
                over = True
                findings.append(_limit_finding(viol, feat, joint_limits, ep, fps))
        verdicts["L019"] = Verdict.FLAG if over else Verdict.PASS

    # L017 NaN / Inf; the other checks then see the bad cells interpolated
    nonfinite = finite.find_nonfinite(data.numeric)
    verdicts["L017"] = Verdict.FLAG if nonfinite else Verdict.PASS
    for nf in nonfinite:
        findings.append(_nonfinite_finding(nf, ep, fps))
    if nonfinite:
        data = dataclasses.replace(
            data,
            timestamps=finite.fill_nonfinite(data.timestamps),
            state=None if data.state is None else finite.fill_nonfinite(data.state),
            action=None if data.action is None else finite.fill_nonfinite(data.action),
        )
    ts = data.timestamps
    n_rows = int(ts.shape[0])

    # L001 timestamp gaps
    gaps = kernels.find_gaps(ts, fps, gap_factor=th.gap_factor)
    verdicts["L001"] = Verdict.FLAG if gaps.n_gaps else Verdict.PASS
    if gaps.n_gaps:
        findings.append(
            _finding(
                "L001",
                f"{gaps.n_gaps} timestamp gap(s), worst {gaps.worst_gap_s * 1e3:.0f} ms "
                f"(frame period {1e3 / fps:.1f} ms)",
                episode=ep,
                details={
                    "n_gaps": gaps.n_gaps,
                    "worst_gap_ms": round(gaps.worst_gap_s * 1e3, 2),
                    "first_rows": ",".join(map(str, gaps.first_gap_rows)),
                },
            )
        )

    # L002 non-monotonic / duplicate timestamps
    mono = kernels.find_non_monotonic(ts)
    bad = mono.n_duplicates + mono.n_backwards
    verdicts["L002"] = Verdict.FLAG if bad else Verdict.PASS
    if bad:
        findings.append(
            _finding(
                "L002",
                f"{mono.n_duplicates} duplicate and {mono.n_backwards} backwards timestamp step(s)",
                episode=ep,
                details={
                    "n_duplicates": mono.n_duplicates,
                    "n_backwards": mono.n_backwards,
                    "first_rows": ",".join(map(str, mono.first_bad_rows)),
                },
            )
        )

    # L003 video <-> data length
    l003: list[Verdict] = []
    for v in videos:
        diff = v.n_frames - n_rows
        if abs(diff) > th.length_mismatch_frames:
            l003.append(Verdict.FLAG)
            findings.append(
                _finding(
                    "L003",
                    f"{v.camera}: {v.n_frames} video frames vs {n_rows} data rows ({diff:+d})",
                    episode=ep,
                    camera=v.camera,
                    details={"video_frames": v.n_frames, "rows": n_rows, "diff": diff},
                )
            )
        else:
            l003.append(Verdict.PASS)
    verdicts["L003"] = worst(l003) if l003 else Verdict.SKIP

    # L004 lag estimates (judged at dataset level)
    lags: dict[str, LagEstimate] = {}
    state_energy: FloatArray | None = None
    if data.state is not None:
        state_energy = kernels.state_motion_energy(data.state, state_scale)
        max_lag = max(1, round(th.desync_search_s * fps))
        for v in videos:
            n = min(v.energy.size, state_energy.size)
            est = kernels.estimate_lag(
                state_energy[:n],
                v.energy[:n],
                max_lag=max_lag,
                min_peak=th.desync_min_peak,
                tie_margin=th.desync_tie_margin,
            )
            gap = desync.closer_rival_gap(est) if est.confident else None
            if gap is not None and gap < th.desync_ambiguity:
                est = dataclasses.replace(est, confident=False, ambiguous=True)
            if n < th.desync_min_windows * (2 * max_lag + 1):
                est = dataclasses.replace(est, confident=False)
            if est.confident:
                est = dataclasses.replace(
                    est,
                    resampled=desync.resample_lags(state_energy[:n], v.energy[:n], max_lag=max_lag),
                )
            lags[v.camera] = est
    verdicts["L004"] = Verdict.SKIP if not lags else Verdict.UNKNOWN

    # L005 idle head / tail, L006 mid-episode freeze
    idle_head_s = idle_tail_s = None
    if data.state is not None and n_rows > 0:
        idle = kernels.idle_head_tail(
            data.state, data.action, state_scale, action_scale=action_scale, eps=th.idle_eps
        )
        idle_head_s, idle_tail_s = idle.head_frames / fps, idle.tail_frames / fps
        long_head = idle_head_s > th.idle_min_s
        long_tail = idle_tail_s > th.idle_min_s
        whole = idle.head_frames >= n_rows
        verdicts["L005"] = Verdict.FLAG if (long_head or long_tail) else Verdict.PASS
        if long_head or long_tail:
            msg = (
                f"no motion in the whole episode ({n_rows / fps:.1f} s)"
                if whole
                else f"idle head {idle_head_s:.1f} s, tail {idle_tail_s:.1f} s "
                f"(> {th.idle_min_s:g} s)"
            )
            findings.append(
                _finding(
                    "L005",
                    msg,
                    episode=ep,
                    details={
                        "head_s": round(idle_head_s, 3),
                        "tail_s": round(idle_tail_s, 3),
                        "trim_head_frames": idle.head_frames if long_head else 0,
                        "trim_tail_frames": idle.tail_frames if long_tail else 0,
                    },
                )
            )
        min_frames = math.floor(th.freeze_min_s * fps) + 1  # strictly longer than freeze_min_s
        freezes = kernels.find_freezes(
            data.state,
            data.action,
            state_scale,
            min_frames=min_frames,
            action_scale=action_scale,
            state_tol=th.freeze_state_tol,
            action_eps=th.freeze_action_eps,
            response_frames=round(th.freeze_response_s * fps),
        )
        if data.action is None:
            verdicts["L006"] = Verdict.SKIP
        else:
            verdicts["L006"] = Verdict.FLAG if freezes else Verdict.PASS
        for fz in freezes:
            findings.append(
                _finding(
                    "L006",
                    f"state frozen for {fz.n_frames / fps:.2f} s from t={fz.start_row / fps:.2f} s "
                    f"while the action moved {fz.action_travel:.0%} of joint range",
                    episode=ep,
                    details={
                        "start_s": round(fz.start_row / fps, 3),
                        "duration_s": round(fz.n_frames / fps, 3),
                        "action_travel": round(fz.action_travel, 4),
                    },
                )
            )
    else:
        verdicts["L005"] = verdicts["L006"] = Verdict.SKIP

    # L015 frozen camera (plain numpy, the same for every backend)
    if data.state is None or not any(v.span_energy is not None for v in videos):
        verdicts["L015"] = Verdict.SKIP
    else:
        l015 = Verdict.PASS
        for v in videos:
            if v.span_energy is None:
                continue
            for vf in stillness.find_video_freezes(
                v.span_energy,
                v.span,
                data.state,
                state_scale,
                eps=stillness.freeze_eps(th.camera_freeze_eps, v.source_pixels),
                travel_eps=th.camera_freeze_travel,
                action=data.action,
                action_scale=action_scale,
            ):
                l015 = Verdict.FLAG
                findings.append(
                    _finding(
                        "L015",
                        f"{v.camera}: picture frozen for {vf.n_frames / fps:.2f} s from "
                        f"t={vf.start_frame / fps:.2f} s while the arm moved "
                        f"{vf.travel:.0%} of joint range",
                        episode=ep,
                        camera=v.camera,
                        details={
                            "start_s": round(vf.start_frame / fps, 3),
                            "duration_s": round(vf.n_frames / fps, 3),
                            "frozen_frames": vf.n_frames,
                            "travel": round(vf.travel, 4),
                        },
                    )
                )
        verdicts["L015"] = l015

    return EpisodeResult(
        episode_index=ep,
        length=length,
        duration_s=n_rows / fps,
        tasks=tasks,
        verdicts=verdicts,
        findings=tuple(findings),
        lags=lags,
        video_frames={v.camera: v.n_frames for v in videos},
        state_energy=state_energy,
        video_energy={v.camera: v.energy for v in videos},
        thumbnails={v.camera: v.thumbnail_jpeg for v in videos if v.thumbnail_jpeg},
        idle_head_s=idle_head_s,
        idle_tail_s=idle_tail_s,
        action_steps=None
        if data.action is None or action_scale is None
        else jumps.action_steps(data.action, action_scale)[
            : -1 if jumps.zero_padded_tail(data.action) else None
        ],
        action_zero_tail=data.action is not None and jumps.zero_padded_tail(data.action),
        tracking=None
        if data.action is None
        or data.state is None
        or action_scale is None
        or data.action.shape != data.state.shape
        else tracking.estimate_tracking(
            data.state,
            data.action,
            state_scale,
            action_scale,
            arm_columns if arm_columns is not None else range(data.state.shape[1]),
            min_lag=th.tracking_min_lag,
            max_lag=th.tracking_max_lag,
            min_peak=th.tracking_min_peak,
        ),
        motion=duplicates.episode_motion(
            data.state,
            data.action,
            state_scale,
            action_scale,
            min_travel=th.duplicate_min_travel,
        ),
    )


def finalize_desync(
    results: Sequence[EpisodeResult], *, fps: float, thresholds: Thresholds
) -> tuple[list[EpisodeResult], list[Finding]]:
    """Dataset-level L004: per-camera typical lag, systematic offset, per-episode flags."""
    th = thresholds
    cameras = sorted({c for r in results for c in r.lags})
    summaries: dict[str, desync.DatasetLagSummary] = {}
    dataset_findings: list[Finding] = []
    for cam in cameras:
        confident = [
            r.lags[cam].lag_frames for r in results if cam in r.lags and r.lags[cam].confident
        ]
        summaries[cam] = desync.summarize_lags(
            confident,
            max_lag_frames=th.desync_max_lag_frames,
            min_confident=th.desync_min_confident,
        )
        s = summaries[cam]
        if s.systematic:
            dataset_findings.append(
                _finding(
                    "L004",
                    f"{cam}: systematic offset, typical lag {s.mode_frames:+.2f} frames "
                    f"({s.mode_frames / fps * 1e3:+.0f} ms) over {s.n_confident} episodes. "
                    "`demo-lint realign` shifts it out; `fix` keeps episodes that only show it.",
                    camera=cam,
                    details={
                        "typical_lag_frames": round(s.mode_frames, 3),
                        "median_lag_frames": round(s.median_frames, 3),
                        "mad_frames": round(s.mad_frames, 3),
                        "n_confident": s.n_confident,
                        "systematic": True,
                    },
                )
            )
    out: list[EpisodeResult] = []
    for r in results:
        if not r.lags:
            out.append(r)
            continue
        per_cam: list[Verdict] = []
        new_findings = list(r.findings)
        for cam, est in r.lags.items():
            j = desync.judge_lag(
                est,
                summaries[cam],
                max_lag_frames=th.desync_max_lag_frames,
                robust_z=th.desync_robust_z,
                mad_floor_frames=th.desync_mad_floor_frames,
                min_confident=th.desync_min_confident,
                min_support=th.desync_min_support,
            )
            per_cam.append(
                Verdict.UNKNOWN if j.unknown else (Verdict.FLAG if j.flagged else Verdict.PASS)
            )
            if j.flagged:
                note = (
                    f", the camera's systematic offset ({summaries[cam].mode_frames:+.2f})"
                    if j.explained
                    else ""
                )
                new_findings.append(
                    _finding(
                        "L004",
                        f"{cam}: video lags state by {est.lag_frames:+.2f} frames "
                        f"({est.lag_frames / fps * 1e3:+.0f} ms){note}, peak {est.peak:.2f}",
                        episode=r.episode_index,
                        camera=cam,
                        details={
                            "lag_frames": round(est.lag_frames, 3),
                            "lag_ms": round(est.lag_frames / fps * 1e3, 1),
                            "deviation_frames": round(j.deviation_frames, 3),
                            "explained_by_systematic_offset": j.explained,
                            "robust_z": round(j.robust_z, 2),
                            "support": round(j.support, 3),
                            "peak": round(est.peak, 3),
                            "prominence": round(est.prominence, 3),
                        },
                    )
                )
        verdicts = dict(r.verdicts)
        verdicts["L004"] = worst(per_cam)
        out.append(dataclasses.replace(r, verdicts=verdicts, findings=tuple(new_findings)))
    return out, dataset_findings


def camera_freeze_span(fps: float, thresholds: Thresholds) -> int:
    """Frames between the compared pictures: a frozen run must last longer than min_s."""
    return max(1, math.floor(thresholds.camera_freeze_min_s * fps))


def camera_repeat_findings(
    results: Sequence[EpisodeResult], *, fps: float, thresholds: Thresholds
) -> list[Finding]:
    """Dataset-level info: cameras that repeat many single frames, i.e. deliver fewer distinct
    frames than the declared fps (e.g. a 25 fps sensor recorded at 30 fps repeats 1 in 6).
    Not a verdict: one repeated frame at a time does no harm L015 would catch."""
    out: list[Finding] = []
    cams = sorted({c for r in results for c in r.video_energy})
    for cam in cams:
        e = [r.video_energy[cam] for r in results if r.video_energy.get(cam) is not None]
        energy = np.concatenate(e) if e else np.zeros(0)
        rate = stillness.repeated_frame_rate(energy)
        if energy.size and rate >= thresholds.camera_repeat_info_rate:
            out.append(
                Finding(
                    check="L015",
                    severity=Severity.INFO,
                    message=f"{cam}: {rate:.1%} of frames repeat the previous one, so the camera "
                    f"delivers about {fps * (1 - rate):.1f} distinct frames/s of the declared "
                    f"{fps:g}",
                    camera=cam,
                    details={
                        "repeated_frame_rate": round(rate, 4),
                        "effective_fps": round(fps * (1 - rate), 2),
                    },
                )
            )
    return out


def check_stats(
    stored: dict[str, dict[str, FloatArray]],
    recomputed: dict[str, dict[str, FloatArray]],
    *,
    thresholds: Thresholds,
) -> tuple[Verdict, list[Finding], StatsComparison]:
    """L013: stored meta/stats.json vs statistics recomputed from the data."""
    if not stored:
        f = _finding("L013", "meta/stats.json is missing or empty")
        return Verdict.FLAG, [f], StatsComparison((), math.inf, 0)
    cmp = compare_stats(stored, recomputed, rel_tol=thresholds.stats_rel_tol)
    if not cmp.mismatches and not cmp.count_mismatch and not cmp.missing_features:
        return Verdict.PASS, [], cmp
    parts = []
    if cmp.mismatches:
        m = cmp.mismatches[0]
        parts.append(
            f"{len(cmp.mismatches)} value(s) off by > {thresholds.stats_rel_tol:.0%}; worst "
            f"{m.feature}.{m.stat}[{m.dim}] stored {m.stored:.4g} vs data {m.recomputed:.4g} "
            f"({m.rel_diff:.1%})"
        )
    if cmp.count_mismatch:
        parts.append(f"frame count differs for {', '.join(cmp.count_mismatch)}")
    if cmp.missing_features:
        parts.append(f"no stats for {', '.join(cmp.missing_features)}")
    finding = _finding(
        "L013",
        "; ".join(parts) + ". Recompute with `demo-lint fix --recompute-stats`.",
        details={
            "n_mismatches": len(cmp.mismatches),
            "worst_rel_diff": round(cmp.worst_rel_diff, 5)
            if np.isfinite(cmp.worst_rel_diff)
            else None,
            "count_mismatch": ",".join(cmp.count_mismatch),
            "missing": ",".join(cmp.missing_features),
        },
    )
    return Verdict.FLAG, [finding], cmp


def finalize_duplicates(
    results: Sequence[EpisodeResult],
    segments: Mapping[int, Sequence[tuple[str, str, float, float]]],
    *,
    fps: float,
    thresholds: Thresholds,
) -> list[EpisodeResult]:
    """L016: flag every copy of an earlier episode; the earliest of a group passes.

    segments: episode -> (camera, video file, from_s, to_s) for each camera. Episodes that
    barely move are `unknown` unless they share a video segment.
    """
    th = thresholds
    motions = {r.episode_index: r.motion for r in results if r.motion is not None}
    pairs = duplicates.merge_pairs(
        duplicates.find_motion_duplicates(
            motions,
            eps=th.duplicate_eps,
            max_shift=max(0, round(th.duplicate_max_shift_s * fps)),
            min_overlap=th.duplicate_min_overlap,
        ),
        duplicates.find_shared_segments(segments),
    )
    by_copy = {p.copy: p for p in pairs}
    out = []
    for r in results:
        verdicts = dict(r.verdicts)
        findings = list(r.findings)
        p = by_copy.get(r.episode_index)
        if p is not None:
            verdicts["L016"] = Verdict.FLAG
            findings.append(_duplicate_finding(p, fps))
        else:
            verdicts["L016"] = Verdict.PASS if r.motion is not None else Verdict.UNKNOWN
        out.append(dataclasses.replace(r, verdicts=verdicts, findings=tuple(findings), motion=None))
    return out


def _duplicate_finding(p: duplicates.DuplicatePair, fps: float) -> Finding:
    how = []
    if p.distance is not None:
        shift = (
            f", shifted {abs(p.shift_frames)} frame(s) ({abs(p.shift_frames) / fps:.2f} s)"
            if p.shift_frames
            else ""
        )
        how.append(f"state and action match within {p.distance * 100:.2f}% of joint range{shift}")
    if p.camera is not None:
        how.append(f"{p.camera} plays the same video segment")
    details: dict[str, Any] = {"original_episode": p.original, "shift_frames": p.shift_frames}
    if p.distance is not None:
        details["distance"] = round(p.distance, 5)
    return _finding(
        "L016",
        f"copy of episode {p.original}: " + "; ".join(how),
        episode=p.copy,
        camera=p.camera,
        details=details,
    )


def _nonfinite_finding(nf: finite.NonFinite, episode: int, fps: float) -> Finding:
    kind = "NaN" if nf.nan == nf.cells else ("Inf" if nf.nan == 0 else "NaN/Inf")
    cols = "" if nf.columns == (0,) else f" (columns {', '.join(map(str, nf.columns))})"
    return _finding(
        "L017",
        f"{nf.feature}: {nf.cells} {kind} value(s) in {nf.rows} row(s){cols}, "
        f"first at t={nf.first_row / fps:.2f} s",
        episode=episode,
        details={
            "feature": nf.feature,
            "cells": nf.cells,
            "rows": nf.rows,
            "nan": nf.nan,
            "columns": list(nf.columns),
            "start_s": round(nf.first_row / fps, 3),
            "duration_s": round(1 / fps, 3),
        },
    )


def finalize_jumps(
    results: Sequence[EpisodeResult],
    *,
    fps: float,
    thresholds: Thresholds,
    joint_names: Sequence[str] | None = None,
) -> tuple[list[EpisodeResult], list[Finding]]:
    """L018: per-joint jump thresholds from every episode's action steps, then per-episode flags.

    Episodes without action are `skip`; all are `unknown` when the dataset has too few steps
    to know what a normal step is. The step into a zero-padded last action row is left out and
    counted in an info note.
    """
    th = thresholds
    limits = jumps.jump_thresholds(
        [r.action_steps for r in results if r.action_steps is not None],
        quantile=th.jump_quantile,
        ratio=th.jump_ratio,
        floor=th.jump_min,
        min_steps=th.jump_min_steps,
    )
    out = []
    for r in results:
        verdicts = dict(r.verdicts)
        findings = list(r.findings)
        if r.action_steps is None:
            verdicts["L018"] = Verdict.SKIP
        elif limits is None or r.action_steps.shape[1] != limits.shape[0]:
            verdicts["L018"] = Verdict.UNKNOWN
        else:
            found = jumps.find_jumps(r.action_steps, limits)
            verdicts["L018"] = Verdict.FLAG if found else Verdict.PASS
            findings += [_jump_finding(j, r.episode_index, fps, joint_names) for j in found]
        out.append(
            dataclasses.replace(r, verdicts=verdicts, findings=tuple(findings), action_steps=None)
        )
    padded = [r.episode_index for r in results if r.action_zero_tail]
    notes = []
    if padded:
        notes.append(
            Finding(
                "L018",
                Severity.INFO,
                f"{len(padded)} of {len(results)} episodes end on an all-zero action row "
                "(padding, not a command); L018 leaves that last step out",
                details={"episodes": ",".join(map(str, padded[:50]))},
            )
        )
    return out, notes


def _jump_finding(
    j: jumps.Jump, episode: int, fps: float, joint_names: Sequence[str] | None
) -> Finding:
    name = (
        joint_names[j.joint] if joint_names and j.joint < len(joint_names) else f"joint {j.joint}"
    )
    shape = "spike" if j.rows > 2 else "step"
    return _finding(
        "L018",
        f"action {name}: {shape} of {j.step * 100:.0f}% of its range in one frame at "
        f"t={j.row / fps:.2f} s ({j.step / j.threshold:.1f}x the jump threshold "
        f"{j.threshold * 100:.0f}%)",
        episode=episode,
        details={
            "joint": j.joint,
            "joint_name": name,
            "step": round(j.step, 4),
            "threshold": round(j.threshold, 4),
            "start_s": round(j.row / fps, 3),
            "duration_s": round((j.rows - 1) / fps, 3),
        },
    )


def _limit_finding(
    v: limits.Violation, feat: str, spec: JointLimitSpec, episode: int, fps: float
) -> Finding:
    name = spec.names[feat][v.joint] if v.joint < len(spec.names[feat]) else f"joint {v.joint}"
    bound = (spec.lower if v.side == "lower" else spec.upper)[feat][v.joint]
    unit = "°" if spec.units == "deg" else ""
    return _finding(
        "L019",
        f"{feat} {name}: {v.rows} frame(s) {'below' if v.side == 'lower' else 'above'} the "
        f"URDF limit {bound:.1f}{unit}, by up to {v.excess:.1f}{unit}, first at "
        f"t={v.first_row / fps:.2f} s",
        episode=episode,
        details={
            "feature": feat,
            "joint": v.joint,
            "joint_name": name,
            "urdf_joint": spec.urdf_joints[feat][v.joint],
            "side": v.side,
            "limit": round(float(bound), 4),
            "excess": round(v.excess, 4),
            "frames": v.rows,
            "start_s": round(v.first_row / fps, 3),
            "duration_s": round(1 / fps, 3),
        },
    )


def joint_limit_findings(
    results: Sequence[EpisodeResult], spec: JointLimitSpec | None, thresholds: Thresholds
) -> list[Finding]:
    """Dataset-level L019: per joint and side, how many episodes go over and by how much.

    A joint over its limit in at least `joint_limit_systematic` of the episodes is more likely
    a calibration offset or a URDF/units mismatch than bad episodes, and is said so.
    """
    if spec is None:
        return []
    judged = [r for r in results if r.verdicts.get("L019") in (Verdict.PASS, Verdict.FLAG)]
    groups: dict[tuple[str, str, str], list[float]] = {}
    for r in results:
        for f in r.findings:
            if f.check != "L019" or f.episode is None:
                continue
            d = f.details
            key = (str(d["feature"]), str(d["joint_name"]), str(d["side"]))
            groups.setdefault(key, []).append(float(d["excess"]))  # type: ignore[arg-type]
    out = []
    unit = "°" if spec.units == "deg" else ""
    for (feat, name, side), excess in sorted(groups.items()):
        share = len(excess) / max(1, len(judged))
        systematic = share >= thresholds.joint_limit_systematic
        note = (
            "; that many points at the calibration zero, the units or the URDF not matching "
            "the robot rather than at the episodes"
            if systematic
            else ""
        )
        out.append(
            _finding(
                "L019",
                f"{feat} {name}: {side} limit exceeded in {len(excess)} of {len(judged)} "
                f"episodes, median excess {float(np.median(excess)):.1f}{unit}, worst "
                f"{max(excess):.1f}{unit}{note}",
                details={
                    "feature": feat,
                    "joint_name": name,
                    "side": side,
                    "episodes": len(excess),
                    "median_excess": round(float(np.median(excess)), 4),
                    "worst_excess": round(max(excess), 4),
                    "systematic": systematic,
                },
            )
        )
    return out


def finalize_tracking(
    results: Sequence[EpisodeResult],
    *,
    fps: float,
    thresholds: Thresholds,
    joint_names: Sequence[str] | None = None,
) -> tuple[list[EpisodeResult], list[Finding]]:
    """L007: the dataset's typical follower lag and per-joint residual, then per-episode flags.

    `skip` without action (or with action and state of different shape); `unknown` for an
    episode whose lag cannot be measured, or for all when fewer than tracking_min_confident
    episodes can. One info finding gives the typical lag.
    """
    th = thresholds
    conf = [r.tracking for r in results if r.tracking is not None and r.tracking.confident]
    enough = len(conf) >= th.tracking_min_confident
    out: list[EpisodeResult] = []
    notes: list[Finding] = []
    lag = spread = 0.0
    typical = np.zeros(0)
    if enough:
        lags = np.array([t.lag_frames for t in conf])
        lag = float(np.median(lags))
        spread = 1.4826 * float(np.median(np.abs(lags - lag)))
        typical = np.median(np.stack([t.residual for t in conf]), axis=0)
        notes.append(
            Finding(
                "L007",
                Severity.INFO,
                f"follower lag {lag:.2f} frames ({lag / fps * 1e3:.0f} ms) behind the action, "
                f"spread {spread:.2f} frames over {len(conf)} episodes",
                details={
                    "typical_lag_frames": round(lag, 3),
                    "typical_lag_ms": round(lag / fps * 1e3, 1),
                    "mad_frames": round(spread, 3),
                    "n_confident": len(conf),
                },
            )
        )
    for r in results:
        verdicts = dict(r.verdicts)
        findings = list(r.findings)
        t = r.tracking
        has_action = r.action_steps is not None or t is not None
        if t is None:
            verdicts["L007"] = Verdict.SKIP if not has_action else Verdict.UNKNOWN
        elif not enough or not t.confident or t.residual.shape != typical.shape:
            verdicts["L007"] = Verdict.UNKNOWN
        else:
            j = tracking.judge_tracking(
                t,
                lag,
                spread,
                typical,
                lag_floor=th.tracking_lag_floor,
                robust_z=th.tracking_robust_z,
                residual_ratio=th.tracking_residual_ratio,
                residual_floor=th.tracking_residual_floor,
            )
            verdicts["L007"] = Verdict.FLAG if (j.lag_flag or j.residual_flag) else Verdict.PASS
            base = {
                "lag_frames": round(t.lag_frames, 3),
                "typical_lag_frames": round(lag, 3),
                "peak": round(t.peak, 3),
                "start_s": 0.0,
                "duration_s": round(r.duration_s, 3),
            }
            if j.lag_flag:
                findings.append(
                    _finding(
                        "L007",
                        f"state follows the action {t.lag_frames:.1f} frames "
                        f"({t.lag_frames / fps * 1e3:.0f} ms) late; the dataset's typical lag is "
                        f"{lag:.1f} ({j.lag_deviation:+.1f} frames off)",
                        episode=r.episode_index,
                        details={**base, "kind": "lag"},
                    )
                )
            if j.residual_flag:
                name = _arm_name(j.residual_joint, joint_names, t.residual.shape[0])
                res = float(t.residual[j.residual_joint])
                findings.append(
                    _finding(
                        "L007",
                        f"{name}: state stays {res * 100:.1f} % of its range from the action "
                        f"after the lag, {j.residual_ratio:.1f}x the dataset's typical "
                        f"{float(typical[j.residual_joint]) * 100:.1f} %",
                        episode=r.episode_index,
                        details={
                            **base,
                            "kind": "residual",
                            "joint_name": name,
                            "residual": round(res, 4),
                            "residual_ratio": round(j.residual_ratio, 2),
                        },
                    )
                )
        out.append(
            dataclasses.replace(r, verdicts=verdicts, findings=tuple(findings), tracking=None)
        )
    return out, notes


def _arm_name(i: int, joint_names: Sequence[str] | None, n_arm: int) -> str:
    """Name of the i-th arm (non-gripper) joint."""
    if joint_names:
        arm = [n for n in joint_names if "gripper" not in n.lower()]
        if len(arm) == n_arm:
            return arm[i]
        if len(joint_names) == n_arm:
            return joint_names[i]
    return f"joint {i}"


def policy_findings(meta: DatasetMeta, requested: Sequence[str]) -> tuple[Verdict, list[Finding]]:
    """L020: every known policy is assessed; the requested ones are judged.

    Without a request the verdict is `skip` and one info finding lists which policies train on
    the dataset as it is. Requested policies get an error per blocking issue (verdict `flag`)
    and a warning per degrading one.
    """
    found = {name: policies.assess(spec, meta) for name, spec in policies.POLICIES.items()}
    ok = [policies.POLICIES[n].title for n, iss in found.items() if not _blocks(iss)]
    blocked = [
        f"{policies.POLICIES[n].title} ({_blocks(iss)[0].message})"
        for n, iss in found.items()
        if _blocks(iss)
    ]
    out = [
        Finding(
            "L020",
            Severity.INFO,
            f"trains as it is with: {', '.join(ok) or 'none'}"
            + (f"; blocked: {'; '.join(blocked)}" if blocked else ""),
            details={
                "compatible": ",".join(n for n, i in found.items() if not _blocks(i)),
                "blocked": ",".join(n for n, i in found.items() if _blocks(i)),
            },
        )
    ]
    if not requested:
        return Verdict.SKIP, out
    flag = False
    for name in requested:
        spec = policies.POLICIES[name]
        for issue in found[name]:
            block = issue.level == "block"
            flag |= block
            out.append(
                Finding(
                    "L020",
                    Severity.ERROR if block else Severity.WARN,
                    f"{spec.title}: {issue.message}",
                    details={"policy": name, "level": issue.level},
                )
            )
    return (Verdict.FLAG if flag else Verdict.PASS), out


def _blocks(issues: Sequence[policies.PolicyIssue]) -> list[policies.PolicyIssue]:
    return [i for i in issues if i.level == "block"]
