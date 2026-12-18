"""Compose io + core into the operations the CLI exposes: lint, inject, fix, score."""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import shutil
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq

from demo_lint.config import McapTopics, Settings
from demo_lint.core import (
    checks,
    finite,
    jumps,
    limits,
    policies,
    resample,
    stillness,
    synthetic,
    tracking,
)
from demo_lint.core import realign as realign_core
from demo_lint.core.checks import Kernels
from demo_lint.core.faults import (
    ACTION_FAULTS,
    COPY_FAULTS,
    DATASET_FAULTS,
    EPISODE_FAULTS,
    VIDEO_FAULTS,
    FaultSpec,
    allowed_checks,
    apply_fault,
    expected_checks,
    video_freeze_rows,
)
from demo_lint.core.stats import RunningStats, quantile_stats
from demo_lint.errors import DatasetFormatError, DemoLintError, MissingDependencyError
from demo_lint.io import v3_writer
from demo_lint.io.dataset import (
    BOOKKEEPING,
    V2_VERSIONS,
    column_to_numpy,
    iter_episode_data,
    load_meta,
    numeric_features,
)
from demo_lint.io.urdf import read_urdf_limits
from demo_lint.io.video import decode_gray_segment
from demo_lint.types import (
    CHECKS,
    DatasetMeta,
    DatasetSummary,
    EpisodeData,
    EpisodeMeta,
    EpisodeResult,
    Finding,
    FloatArray,
    JointLimitSpec,
    Report,
    Severity,
    Thresholds,
    Verdict,
    VideoSignal,
)

log = logging.getLogger(__name__)

ProgressFn = Callable[[int, int], None]


def resolve_kernels(backend: str) -> Kernels:
    """'python' -> reference kernels; 'rust' -> demo_lint_core (error if missing); 'auto'."""
    if backend == "python":
        return checks.python_kernels()
    try:
        from demo_lint.core.rust_kernels import rust_kernels
    except ImportError as exc:
        if backend == "rust":
            raise MissingDependencyError(
                "backend 'rust' needs the demo_lint_core extension: `uv pip install ./rust`"
            ) from exc
        return checks.python_kernels()
    return rust_kernels()


def recompute_stats(
    meta: DatasetMeta, *, include_bookkeeping: bool = False, quantiles: bool = False
) -> dict[str, dict[str, FloatArray]]:
    """Mean/std/min/max/count of every numeric feature, streamed episode by episode.

    quantiles: also q01..q99 of the non-bookkeeping features (they hold every value in memory;
    numeric columns are small). Written stats need them: without q01/q99 Pi0.5 cannot train.
    """
    feats = [f for f in numeric_features(meta) if include_bookkeeping or f not in BOOKKEEPING]
    running = {f: RunningStats() for f in feats}
    kept: dict[str, list[FloatArray]] = {f: [] for f in feats if f not in BOOKKEEPING}
    for d in iter_episode_data(meta):
        for f in feats:
            if f in d.numeric:
                running[f].update(d.numeric[f])
                if quantiles and f in kept:
                    kept[f].append(d.numeric[f].reshape(d.numeric[f].shape[0], -1))
    out = {f: r.finalize() for f, r in running.items() if r.count}
    for f, parts in kept.items():
        if parts and f in out:
            out[f] |= quantile_stats(np.concatenate(parts))
    return out


def joint_limit_spec(
    meta: DatasetMeta, settings: Settings
) -> tuple[JointLimitSpec | None, list[Finding]]:
    """L019 limits in the dataset's units, or None with an info finding saying why not."""
    th = settings.thresholds
    if settings.urdf is not None:
        joints = {j.name: j for j in read_urdf_limits(settings.urdf)}
        source = settings.urdf.name
    else:
        preset = limits.preset_for(meta.robot_type) if settings.robot == "auto" else settings.robot
        if preset is None or preset == "none":
            return None, []
        joints = {j.name: j for j in limits.PRESETS[preset]}
        how = f"robot_type {meta.robot_type!r}" if settings.robot == "auto" else "--robot"
        source = f"built-in {preset} limits ({limits.PRESET_SOURCE}; chosen from {how})"
    feats = [k for k in (meta.state_key, meta.action_key) if k is not None]
    notes: list[Finding] = []

    def info(message: str, **details: Any) -> Finding:
        return Finding("L019", Severity.INFO, message, details=details)

    names = {
        f: meta.features[f].names or tuple(f"{f}[{i}]" for i in range(meta.features[f].shape[0]))
        for f in feats
    }
    matched = {f: limits.match_joints(names[f], list(joints), settings.joint_map) for f in feats}
    if not any(u for f in feats for u in matched[f]):
        return None, [
            info(
                f"no state/action column matches a joint of {source} "
                f"({', '.join(joints)}); map them in the config's [urdf] joints table",
                source=source,
            )
        ]
    units = settings.joint_units
    if units == "auto":
        per_feat: dict[str, list[FloatArray]] = {f: [] for f in feats}
        for d in iter_episode_data(meta):
            for f in feats:
                if f in d.numeric:
                    per_feat[f].append(d.numeric[f].reshape(d.numeric[f].shape[0], -1))
        grip = {f: ["gripper" in n.lower() for n in names[f]] for f in feats}
        guesses = {limits.guess_units(per_feat[f], grip[f]) for f in feats if per_feat[f]}
        units = "range" if "range" in guesses else ("deg" if "deg" in guesses else "rad")
    if units == "range":
        return None, [
            info(
                "joint positions look like LeRobot's calibrated -100..100 range (values reach "
                "exactly +/-100), not angles: they cannot be compared with URDF limits. If they "
                "are degrees, pass --joint-units deg",
                units="range",
            )
        ]
    unmatched = sorted(
        {n for f in feats for n, u in zip(names[f], matched[f], strict=True) if u is None}
    )
    if unmatched:
        notes.append(
            info(f"no URDF joint for {', '.join(unmatched)}: not checked", columns=unmatched)
        )
    spec_lower: dict[str, FloatArray] = {}
    spec_upper: dict[str, FloatArray] = {}
    spec_tol: dict[str, FloatArray] = {}
    for f in feats:
        lo, hi, tol = (np.full(len(names[f]), np.nan) for _ in range(3))
        for i, u in enumerate(matched[f]):
            if u is None:
                continue
            j = joints[u]
            lo[i] = limits.to_data_units(j.lower, j.kind, units)
            hi[i] = limits.to_data_units(j.upper, j.kind, units)
            tol[i] = (
                th.joint_limit_tol_m
                if j.kind == "prismatic"
                else (
                    th.joint_limit_tol_deg
                    if units == "deg"
                    else math.radians(th.joint_limit_tol_deg)
                )
            )
        spec_lower[f], spec_upper[f], spec_tol[f] = lo, hi, tol
    spec = JointLimitSpec(
        units=units,
        lower=spec_lower,
        upper=spec_upper,
        tol=spec_tol,
        names={f: tuple(names[f]) for f in feats},
        urdf_joints={f: tuple(matched[f]) for f in feats},
        source=source,
    )
    notes.insert(
        0, info(f"joint limits from {source}, data in {units}", source=source, units=units)
    )
    return spec, notes


def motion_scales(meta: DatasetMeta, *, tail: float, stretch: float) -> dict[str, FloatArray]:
    """Per-joint range of state and action for range-unit thresholds (1.0 where a joint never
    moves): see `finite.finite_range`. Not max - min from stats.json: a NaN would make it NaN,
    and one glitched row (a spike, an Inf) would stretch the range and shrink every other
    episode's motion with it."""
    keys = [k for k in (meta.state_key, meta.action_key) if k is not None]
    rows: dict[str, list[FloatArray]] = {k: [] for k in keys}
    for d in iter_episode_data(meta):
        for k in keys:
            if k in d.numeric:
                rows[k].append(d.numeric[k].reshape(d.numeric[k].shape[0], -1))
    out = {}
    for k, parts in rows.items():
        if parts:
            spread = finite.finite_range(np.concatenate(parts), tail=tail, stretch=stretch)
            out[k] = np.where(spread > 1e-9, spread, 1.0)
    return out


def episode_signals(
    ep: EpisodeMeta, meta: DatasetMeta, *, thumbnails: bool, kernels: Kernels, span: int = 15
) -> list[VideoSignal]:
    """Decode every camera segment of one episode to motion energy, the `span`-frame picture
    change used by L015 (plain numpy for every backend), and an optional thumbnail."""
    out = []
    for cam in meta.video_keys:
        seg = decode_gray_segment(ep.videos[cam], meta.fps, thumbnail=thumbnails, threads=1)
        out.append(
            VideoSignal(
                camera=cam,
                n_frames=int(seg.frames.shape[0]),
                energy=kernels.video_motion_energy(seg.frames),
                thumbnail_jpeg=seg.thumbnail_jpeg,
                span_energy=stillness.span_motion_energy(seg.frames, span),
                span=span,
                source_pixels=seg.source_pixels,
            )
        )
    return out


def lint(
    root: Path,
    settings: Settings,
    *,
    source: str | None = None,
    episodes: list[int] | None = None,
    on_progress: ProgressFn | None = None,
) -> Report:
    """Run every P0 check on the dataset at `root`. Read-only."""
    t0 = time.perf_counter()
    meta = load_meta(root)
    kernels = resolve_kernels(settings.backend)
    th = settings.thresholds
    selected = [e for e in meta.episodes if episodes is None or e.episode_index in set(episodes)]

    recomputed = recompute_stats(meta)
    state_dims = meta.features[meta.state_key].shape[0] if meta.state_key else 0
    action_dims = meta.features[meta.action_key].shape[0] if meta.action_key else 0
    try:
        requested_policies = policies.parse_policies(settings.policies)
    except ValueError as exc:
        raise DemoLintError(str(exc)) from exc
    joint_limits, limit_notes = joint_limit_spec(meta, settings)
    arm_cols = (
        tracking.arm_columns(meta.features[meta.action_key].names, action_dims)
        if meta.action_key
        else None
    )
    scales = motion_scales(meta, tail=th.scale_tail, stretch=th.scale_stretch)
    state_scale = scales.get(meta.state_key or "", np.ones(state_dims))
    action_scale = scales.get(meta.action_key or "", np.ones(action_dims))
    span = checks.camera_freeze_span(meta.fps, th)

    def job(ep: EpisodeMeta, data: EpisodeData) -> EpisodeResult:
        videos = episode_signals(
            ep, meta, thumbnails=settings.thumbnails, kernels=kernels, span=span
        )
        return checks.check_episode(
            data,
            videos,
            length=ep.length,
            tasks=ep.tasks,
            fps=meta.fps,
            state_scale=state_scale,
            action_scale=action_scale if action_dims else None,
            thresholds=th,
            kernels=kernels,
            joint_limits=joint_limits,
            arm_columns=arm_cols,
        )

    workers = settings.resolved_workers()
    by_index = {e.episode_index: e for e in selected}
    results: list[EpisodeResult] = []
    pending: deque[Future[EpisodeResult]] = deque()
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for data in iter_episode_data(meta, selected):
            pending.append(pool.submit(job, by_index[data.episode_index], data))
            while len(pending) >= 2 * workers:  # bound in-flight episodes (NFR-4)
                results.append(pending.popleft().result())
                done += 1
                if on_progress:
                    on_progress(done, len(selected))
        while pending:
            results.append(pending.popleft().result())
            done += 1
            if on_progress:
                on_progress(done, len(selected))

    results.sort(key=lambda r: r.episode_index)
    results, dataset_findings = checks.finalize_desync(results, fps=meta.fps, thresholds=th)
    segments = {
        e.episode_index: [(cam, str(v.path), v.from_s, v.to_s) for cam, v in e.videos.items()]
        for e in selected
    }
    results = checks.finalize_duplicates(results, segments, fps=meta.fps, thresholds=th)
    action_names = meta.features[meta.action_key].names if meta.action_key else None
    results, tracking_notes = checks.finalize_tracking(
        results, fps=meta.fps, thresholds=th, joint_names=action_names
    )
    dataset_findings += tracking_notes
    results, jump_notes = checks.finalize_jumps(
        results, fps=meta.fps, thresholds=th, joint_names=action_names
    )
    dataset_findings += jump_notes
    dataset_findings += checks.camera_repeat_findings(results, fps=meta.fps, thresholds=th)
    dataset_findings += limit_notes
    dataset_findings += checks.joint_limit_findings(results, joint_limits, th)
    l013, stat_findings, _ = checks.check_stats(meta.stats, recomputed, thresholds=th)
    dataset_findings += stat_findings
    l020, policy_notes = checks.policy_findings(meta, requested_policies)
    dataset_findings += policy_notes
    dataset_verdicts = {
        "L013": l013,
        "L020": l020,
        "L004": Verdict.FLAG if any(f.check == "L004" for f in dataset_findings) else Verdict.PASS,
    }
    return Report(
        dataset=DatasetSummary(
            source=source or str(root),
            root=str(root),
            codebase_version=meta.codebase_version,
            robot_type=meta.robot_type,
            fps=meta.fps,
            total_episodes=meta.total_episodes,
            total_frames=meta.total_frames,
            cameras=meta.video_keys,
        ),
        thresholds=th,
        episodes=tuple(results),
        dataset_findings=tuple(dataset_findings),
        dataset_verdicts=dataset_verdicts,
        elapsed_s=time.perf_counter() - t0,
        backend=kernels.name,
        workers=workers,
    )


def recording_seconds(report: Report) -> float:
    return sum(e.duration_s for e in report.episodes)


def default_thresholds() -> Thresholds:
    return Thresholds()


# --------------------------------------------------------------------------------------------
# inject: write a corrupted copy with a ground-truth manifest (FR-5)
# --------------------------------------------------------------------------------------------

MANIFEST_NAME = "demo_lint_faults.json"


def inject(
    src: Path,
    out: Path,
    faults: list[FaultSpec],
    *,
    per_fault: int | None = None,
    fraction: float = 0.1,
    seed: int = 0,
    thresholds: Thresholds | None = None,
) -> dict[str, Any]:
    """Copy `src` to `out` and apply each episode fault to its own random set of episodes.

    Every fault gets `per_fault` episodes (default: `fraction` of the dataset, at least 1);
    sets are disjoint so each corrupted episode has exactly one known fault. Dataset faults
    (stale) are applied to meta/stats.json. stats.json is otherwise recomputed from the
    corrupted data so only `stale` makes L013 fire. Returns the manifest (also written to
    out/demo_lint_faults.json). The source is never modified.
    """
    th = thresholds or Thresholds()
    if out.exists() and any(out.iterdir()):
        raise DemoLintError(f"{out} exists and is not empty")
    if out.resolve() == src.resolve():
        raise DemoLintError("--out must differ from the source dataset")
    meta = load_meta(src)
    require_v3(meta, "inject")
    ep_faults = [f for f in faults if f.kind in EPISODE_FAULTS]
    ds_faults = [f for f in faults if f.kind in DATASET_FAULTS]
    n_eps = len(meta.episodes)
    k = per_fault if per_fault is not None else max(1, round(fraction * n_eps))
    if k * len(ep_faults) > n_eps:
        raise DemoLintError(
            f"{len(ep_faults)} faults x {k} episodes exceeds the {n_eps} episodes available"
        )
    rng = np.random.default_rng(seed)
    order = [int(i) for i in rng.permutation([e.episode_index for e in meta.episodes])]
    assignment: dict[int, FaultSpec] = {}
    for i, f in enumerate(ep_faults):
        for ep in order[i * k : (i + 1) * k]:
            assignment[ep] = f

    originals = _pick_originals(meta, assignment, rng)  # copy episode -> clean original
    joint, joint_range, jump_limit = (
        _jump_reference(meta, th)
        if any(f.kind in ("nan", "jump") for f in assignment.values())
        else (0, 1.0, 0.0)
    )
    source_cols = {a: _episode_columns(meta, a) for a in originals.values()}
    action_scale = (
        motion_scales(meta, tail=th.scale_tail, stretch=th.scale_stretch)[meta.action_key]
        if meta.action_key and any(f.kind == "bias" for f in assignment.values())
        else None
    )

    shutil.copytree(src, out, ignore=shutil.ignore_patterns(".cache", *EDIT_MANIFESTS))
    out_meta = load_meta(out)
    state_key = out_meta.state_key
    if state_key is None:
        raise DemoLintError("dataset has no observation.state; cannot inject faults")

    frozen_rows: dict[int, tuple[int, int]] = {}  # camfreeze episode -> (first row, rows)
    frozen_motion: dict[int, tuple[FloatArray, FloatArray | None]] = {}  # -> (state, action)

    def corrupt(ep: int, cols: dict[str, FloatArray]) -> dict[str, FloatArray] | None:
        if ep not in assignment:
            return None
        fault = assignment[ep]
        if fault.kind in COPY_FAULTS:
            if ep not in originals:
                return None
            return _copy_rows(source_cols[originals[ep]], ep, int(fault.param))
        if fault.kind in VIDEO_FAULTS:
            action = cols.get(meta.action_key) if meta.action_key else None
            frozen_rows[ep] = video_freeze_rows(cols[state_key], action, fault.param, meta.fps)
            frozen_motion[ep] = (cols[state_key], action)
            return None
        return apply_fault(
            cols,
            fault,
            fps=meta.fps,
            state_key=state_key,
            action_key=meta.action_key,
            joint=joint,
            joint_range=joint_range,
            action_scale=action_scale,
        )

    lengths, per_episode_cols = _rewrite_data(out_meta, corrupt)
    copied_videos: dict[int, dict[str, tuple[float, float]]] = {}
    copied_files: dict[int, dict[str, Path]] = {}
    for b, a in originals.items():
        trim = int(assignment[b].param) / meta.fps
        src_ep = meta.episodes[a]
        copied_videos[b] = {c: (v.from_s + trim, v.to_s) for c, v in src_ep.videos.items()}
        copied_files[b] = {c: v.path for c, v in src_ep.videos.items()}
    _rewrite_episode_meta(
        out_meta, lengths, per_episode_cols, videos=copied_videos, video_files=copied_files
    )
    frozen_camera = _freeze_cameras(out_meta, frozen_rows)
    final = load_meta(out)
    stats = recompute_stats(final, include_bookkeeping=True, quantiles=True)
    arm_moves = _arm_moves_while_frozen(final, frozen_rows, frozen_motion, th)
    for f in ds_faults:  # stale: stats as computed before the last `param` of episodes existed
        keep = final.episodes[: max(1, round(len(final.episodes) * (1 - f.param)))]
        subset = dataclasses.replace(final, episodes=keep)
        stats = recompute_stats(subset, include_bookkeeping=True, quantiles=True)
    merged = {k: v for k, v in meta.stats.items() if k not in stats}  # keep image stats
    merged.update(stats)
    v3_writer.write_stats(out, merged)
    info_path = out / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["total_frames"] = int(sum(lengths.values()))
    if frozen_camera:  # re-encoded with libx264
        info["features"][frozen_camera].setdefault("info", {})["video.codec"] = "h264"
    v3_writer.write_json(info_path, info)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "source": str(src),
        "seed": seed,
        "thresholds": dataclasses.asdict(th),
        "episodes": [
            {
                "episode": ep,
                "fault": f.kind,
                "param": f.param,
                "label": f.label(),
                "expected": list(expected_checks(f, th))
                if arm_moves.get(ep, True)
                and (f.kind not in COPY_FAULTS or ep in originals)
                and (f.kind != "jump" or (f.param >= JUMP_MARGIN * jump_limit and lengths[ep] >= 3))
                and (f.kind not in ACTION_FAULTS or lengths[ep] >= 2 * th.tracking_max_lag + 8)
                else [],
                "allowed": list(allowed_checks(f)),
            }
            | (
                {
                    "camera": frozen_camera,
                    "start_s": round(frozen_rows[ep][0] / meta.fps, 3),
                    "frozen_frames": frozen_rows[ep][1],
                    "arm_moves": arm_moves[ep],
                }
                if ep in frozen_rows
                else {}
            )
            | ({"original": originals[ep]} if ep in originals else {})
            | (
                {"joint": joint, "start_s": round(lengths[ep] // 2 / meta.fps, 3)}
                if f.kind in ("nan", "jump")
                else {}
            )
            | ({"jump_threshold": round(jump_limit, 4)} if f.kind == "jump" else {})
            for ep, f in sorted(assignment.items())
        ],
        "dataset": [
            {
                "fault": f.kind,
                "param": f.param,
                "label": f.label(),
                "expected": list(expected_checks(f, th)),
            }
            for f in ds_faults
        ],
    }
    v3_writer.write_json(out / MANIFEST_NAME, manifest)
    return manifest


EpisodeTransform = Callable[[int, dict[str, FloatArray]], dict[str, FloatArray] | None]


JUMP_MARGIN = 1.2  # a jump:x spike must clear the joint's threshold by this factor to count


def _jump_reference(meta: DatasetMeta, th: Thresholds) -> tuple[int, float, float]:
    """(joint, its range, its L018 threshold in range units) for nan/jump faults: the action
    joint with the lowest jump threshold in the clean source, where a spike is most visible."""
    key = meta.action_key or meta.state_key
    if key is None:
        return 0, 1.0, 0.0
    scale = motion_scales(meta, tail=th.scale_tail, stretch=th.scale_stretch)[key]
    steps = [
        jumps.action_steps(d.numeric[key].reshape(d.numeric[key].shape[0], -1), scale)
        for d in iter_episode_data(meta)
        if key in d.numeric
    ]
    limits = jumps.jump_thresholds(
        steps,
        quantile=th.jump_quantile,
        ratio=th.jump_ratio,
        floor=th.jump_min,
        min_steps=th.jump_min_steps,
    )
    if limits is None:
        return 0, float(scale[0]), float("inf")
    j = int(np.argmin(limits))
    return j, float(scale[j]), float(limits[j])


def _pick_originals(
    meta: DatasetMeta, assignment: dict[int, FaultSpec], rng: np.random.Generator
) -> dict[int, int]:
    """For each `copy` episode, a clean (unassigned) episode with a lower index to copy, so the
    copy is the later of the two as L016 reports it, and at least one second long once the
    copy's head is trimmed (a 1-frame stub copied is no demonstration). Each original is used
    once; a copy with no candidate left stays unchanged (and is not expected to be flagged)."""
    used: set[int] = set()
    out: dict[int, int] = {}
    for b in sorted(e for e, f in assignment.items() if f.kind in COPY_FAULTS):
        trim = int(assignment[b].param)
        pool = [
            e.episode_index
            for e in meta.episodes
            if e.episode_index < b
            and e.length >= trim + meta.fps
            and e.episode_index not in assignment
            and e.episode_index not in used
        ]
        if pool:
            a = int(rng.choice(pool))
            used.add(a)
            out[b] = a
    return out


def _episode_columns(meta: DatasetMeta, episode: int) -> dict[str, FloatArray]:
    """Every data column of one episode, as read from its parquet file."""
    ep = meta.episodes[episode]
    table = pq.read_table(ep.data_file)
    rows = np.flatnonzero(table.column("episode_index").to_numpy() == episode)
    return {n: column_to_numpy(table.column(n).take(pa.array(rows))) for n in table.column_names}


def _copy_rows(cols: dict[str, FloatArray], episode: int, trim: int) -> dict[str, FloatArray]:
    """`cols` of another episode as rows of `episode`, minus the first `trim` rows."""
    n = cols["timestamp"].shape[0]
    trim = max(0, min(trim, n - 2))
    out = {k: v[trim:].copy() for k, v in cols.items()}
    out["timestamp"] = out["timestamp"] - out["timestamp"][0]
    out["episode_index"] = np.full_like(out["episode_index"], episode)
    return out


def _arm_moves_while_frozen(
    meta: DatasetMeta,
    frozen_rows: dict[int, tuple[int, int]],
    motion: dict[int, tuple[FloatArray, FloatArray | None]],
    th: Thresholds,
) -> dict[int, bool]:
    """Whether L015 can see each camfreeze: it needs arm motion inside the frozen stretch.

    Episodes without motion where the injector put the freeze (a robot standing still for the
    whole episode) hold a frozen picture of a still scene, which is not a fault. The detector's
    own window rule decides, with a span energy of zero (a perfectly frozen picture).
    """
    if not frozen_rows or meta.state_key is None:
        return {}
    scales = motion_scales(meta, tail=th.scale_tail, stretch=th.scale_stretch)
    state_scale = scales[meta.state_key]
    action_scale = scales.get(meta.action_key) if meta.action_key is not None else None
    span = checks.camera_freeze_span(meta.fps, th)
    out = {}
    for ep, (start, rows) in frozen_rows.items():
        state, action = motion[ep]
        window = slice(start, start + rows)
        hits = stillness.find_video_freezes(
            np.zeros(max(rows - span, 0)),
            span,
            state[window],
            state_scale,
            eps=1.0,
            travel_eps=th.camera_freeze_travel,
            action=None if action is None else action[window],
            action_scale=action_scale,
        )
        out[ep] = bool(hits)
    return out


def _freeze_cameras(meta: DatasetMeta, frozen_rows: dict[int, tuple[int, int]]) -> str | None:
    """Freeze the first camera's picture over each episode's rows; returns that camera."""
    if not frozen_rows:
        return None
    if not meta.video_keys:
        raise DemoLintError("camfreeze needs a video feature; the dataset has none")
    cam = meta.video_keys[0]
    by_file: dict[Path, list[tuple[float, float]]] = {}
    for e in meta.episodes:
        if e.episode_index in frozen_rows:
            start, rows = frozen_rows[e.episode_index]
            seg = e.videos[cam]
            t0 = seg.from_s + start / meta.fps
            by_file.setdefault(seg.path, []).append((t0, t0 + rows / meta.fps))
    for path, windows in by_file.items():
        v3_writer.freeze_video_windows(path, windows, meta.fps)
    return cam


def _rewrite_data(
    meta: DatasetMeta, transform: EpisodeTransform
) -> tuple[dict[int, int], dict[int, dict[str, FloatArray]]]:
    """Rewrite every data file with `transform(episode, columns)` (None: episode unchanged);
    renumber frame_index and the global index. Returns lengths and the changed episodes."""
    dtypes = {k: f.dtype for k, f in meta.features.items()}
    by_file: dict[Path, list[EpisodeMeta]] = {}
    for e in meta.episodes:
        by_file.setdefault(e.data_file, []).append(e)
    lengths: dict[int, int] = {}
    changed: dict[int, dict[str, FloatArray]] = {}
    next_index = 0
    for path in sorted(by_file, key=lambda p: min(e.episode_index for e in by_file[p])):
        table = pq.read_table(path)
        ep_col = table.column("episode_index").to_numpy()
        pieces = []
        for e in sorted(by_file[path], key=lambda e: e.episode_index):
            rows = np.flatnonzero(ep_col == e.episode_index)
            cols = {
                n: column_to_numpy(table.column(n).take(pa.array(rows))) for n in table.column_names
            }
            new = transform(e.episode_index, cols)
            if new is not None:
                cols = new
                changed[e.episode_index] = cols
            t = cols["timestamp"].shape[0]
            cols["frame_index"] = np.arange(t, dtype=np.float64)
            cols["index"] = np.arange(next_index, next_index + t, dtype=np.float64)
            next_index += t
            lengths[e.episode_index] = t
            pieces.append(v3_writer.frames_table(cols, dtypes).select(table.column_names))
        v3_writer.write_parquet(path, pa.concat_tables(pieces))
    return lengths, changed


def _rewrite_episode_meta(
    meta: DatasetMeta,
    lengths: dict[int, int],
    changed: dict[int, dict[str, FloatArray]],
    videos: dict[int, dict[str, tuple[float, float]]] | None = None,
    video_files: dict[int, dict[str, Path]] | None = None,
) -> None:
    """Update length / dataset_from_index / dataset_to_index, numeric per-episode stats of
    changed episodes, (from `videos`: episode -> camera -> (from_s, to_s)) video segment
    bounds, and (from `video_files`: episode -> camera -> mp4 path) which video file each
    segment lives in, in every meta/episodes file."""
    files = sorted((meta.root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    start = 0
    starts: dict[int, int] = {}
    for ep in sorted(lengths):
        starts[ep] = start
        start += lengths[ep]
    for f in files:
        table = pq.read_table(f)
        eps = table.column("episode_index").to_pylist()
        updates: dict[str, list[Any]] = {
            "length": [lengths[e] for e in eps],
            "dataset_from_index": [starts[e] for e in eps],
            "dataset_to_index": [starts[e] + lengths[e] for e in eps],
        }
        for name in table.column_names:
            if not name.startswith("stats/"):
                continue
            _, feat, stat = name.split("/", 2)
            if not any(feat in cols for cols in changed.values()):
                continue
            values = table.column(name).to_pylist()
            for i, e in enumerate(eps):
                if e in changed and feat in changed[e]:
                    rs = RunningStats()
                    rs.update(changed[e][feat])
                    st = rs.finalize()
                    if stat in st:
                        v = st[stat]
                        values[i] = (
                            [int(x) for x in v] if stat == "count" else [float(x) for x in v]
                        )
            updates[name] = values
        for cam in meta.video_keys:
            for bound, col in (
                (0, f"videos/{cam}/from_timestamp"),
                (1, f"videos/{cam}/to_timestamp"),
            ):
                if not videos or col not in table.column_names:
                    continue
                vals = table.column(col).to_pylist()
                for i, e in enumerate(eps):
                    if e in videos and cam in videos[e]:
                        vals[i] = float(videos[e][cam][bound])
                updates[col] = vals
        for cam in meta.video_keys:
            for part, col in ((0, f"videos/{cam}/chunk_index"), (1, f"videos/{cam}/file_index")):
                if not video_files or col not in table.column_names:
                    continue
                vals = table.column(col).to_pylist()
                for i, e in enumerate(eps):
                    if e in video_files and cam in video_files[e]:
                        vals[i] = _chunk_file(video_files[e][cam])[part]
                updates[col] = vals
        for name, values in updates.items():
            i = table.column_names.index(name)
            table = table.set_column(i, name, pa.array(values, type=table.schema.field(name).type))
        v3_writer.write_parquet(f, table)


def _chunk_file(path: Path) -> tuple[int, int]:
    """.../chunk-001/file-002.mp4 -> (1, 2)."""
    try:
        return int(path.parent.name.split("-")[1]), int(path.stem.split("-")[1])
    except (IndexError, ValueError) as exc:
        raise DatasetFormatError(f"unexpected video path {path}") from exc


# --------------------------------------------------------------------------------------------
# realign: undo a camera's systematic offset instead of dropping its episodes
# --------------------------------------------------------------------------------------------

REALIGN_MANIFEST = "demo_lint_realign.json"
TRIM_MANIFEST = "demo_lint_trim.json"
EDIT_MANIFESTS = (MANIFEST_NAME, REALIGN_MANIFEST, TRIM_MANIFEST)


def offsets_from_report(data: dict[str, Any]) -> dict[str, float]:
    """camera -> typical lag (frames) of every camera report.json calls systematically offset."""
    out: dict[str, float] = {}
    for f in data["findings"]:
        d = f.get("details") or {}
        if f["check"] == "L004" and f.get("episode") is None and d.get("systematic"):
            out[str(f["camera"])] = float(d["typical_lag_frames"])
    return out


def plan_realign(
    meta: DatasetMeta, offsets: dict[str, float], *, min_frames: int = 1
) -> tuple[dict[str, int], dict[int, realign_core.EpisodeEdit]]:
    """Whole-frame shift per camera and the per-episode trims and segment bounds it implies."""
    unknown = sorted(set(offsets) - set(meta.video_keys))
    if unknown:
        raise DemoLintError(f"no such camera(s): {', '.join(unknown)}")
    shifts = realign_core.round_shifts(offsets, min_frames=min_frames)
    plans = {
        e.episode_index: realign_core.plan_episode(
            e.episode_index,
            e.length,
            {cam: (seg.from_s, seg.to_s) for cam, seg in e.videos.items()},
            shifts,
            meta.fps,
        )
        for e in meta.episodes
    }
    return shifts, plans


def require_v3(meta: DatasetMeta, command: str) -> None:
    """Editing commands write LeRobot v3.0 files in place of the source's; a v2 source cannot
    be edited that way. Raise with the way out."""
    if meta.codebase_version in V2_VERSIONS:
        raise DemoLintError(
            f"`demo-lint {command}` writes LeRobot v3.0 and needs a v3.0 source; {meta.root} is "
            f"{meta.codebase_version}. `check` and `review` read it as it is. To edit it, convert "
            "a copy first (LeRobot's converter works in place, takes v2.1 only, and pushes to the "
            "Hub unless told not to):\n"
            f"  cp -r {meta.root} <copy>\n"
            "  python -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id <owner/name> "
            "--root <copy> --push-to-hub=false\n"
            "It leaves the v2.1 files next to the copy, in <copy>_old."
        )


def _check_out(src: Path, out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise DemoLintError(f"{out} exists and is not empty")
    if out.resolve() == src.resolve():
        raise DemoLintError("--out must differ from the source dataset")


def _write_edge_edits(
    src: Path, meta: DatasetMeta, out: Path, plans: dict[int, realign_core.EpisodeEdit]
) -> int:
    """Copy `src` to `out` and apply the per-episode edge edits: drop rows, move video segment
    bounds, recompute index / per-episode stats / stats.json / total_frames. Video files are
    copied byte for byte. Returns the new total frame count."""
    shutil.copytree(src, out, ignore=shutil.ignore_patterns(".cache", *EDIT_MANIFESTS))
    out_meta = load_meta(out)

    def cut(ep: int, cols: dict[str, FloatArray]) -> dict[str, FloatArray] | None:
        p = plans.get(ep)
        if p is None or not p.changed or (p.head == 0 and p.tail == 0):
            return None
        return realign_core.trim_rows(cols, p.head, p.tail, meta.fps)

    lengths, changed = _rewrite_data(out_meta, cut)
    videos = {ep: p.videos for ep, p in plans.items() if p.changed}
    _rewrite_episode_meta(out_meta, lengths, changed, videos)
    final = load_meta(out)
    stats = recompute_stats(final, include_bookkeeping=True, quantiles=True)
    merged = {k: v for k, v in meta.stats.items() if k not in stats}  # keep image stats
    merged.update(stats)
    v3_writer.write_stats(out, merged)
    info_path = out / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["total_frames"] = int(sum(lengths.values()))
    v3_writer.write_json(info_path, info)
    return int(info["total_frames"])


def realign(
    src: Path, out: Path, offsets: dict[str, float], *, min_frames: int = 1
) -> dict[str, Any]:
    """Copy `src` to `out` with each camera in `offsets` (camera -> lag in frames, + = video
    late) moved by the nearest whole frame. Only metadata and data rows change: video files are
    copied byte for byte. Rows whose video frame would fall outside the episode are trimmed.
    Returns the manifest (also written to out/demo_lint_realign.json). The source is untouched.
    """
    _check_out(src, out)
    meta = load_meta(src)
    require_v3(meta, "realign")
    shifts, plans = plan_realign(meta, offsets, min_frames=min_frames)
    if not shifts:
        raise DemoLintError("no camera offset rounds to a whole frame; nothing to realign")
    total_frames = _write_edge_edits(src, meta, out, plans)

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "source": str(src),
        "fps": meta.fps,
        "cameras": {
            cam: {
                "measured_lag_frames": round(offsets[cam], 3),
                "shift_frames": k,
                "shift_ms": round(1e3 * k / meta.fps, 1),
                "residual_frames": round(offsets[cam] - k, 3),
            }
            for cam, k in shifts.items()
        },
        "frames_before": meta.total_frames,
        "frames_after": total_frames,
        "episodes": [
            {"episode": ep, "trim_head": p.head, "trim_tail": p.tail}
            for ep, p in sorted(plans.items())
            if p.changed
        ],
        "skipped": [
            {"episode": ep, "reason": p.skipped} for ep, p in sorted(plans.items()) if p.skipped
        ],
    }
    v3_writer.write_json(out / REALIGN_MANIFEST, manifest)
    return manifest


def idle_from_report(data: dict[str, Any]) -> dict[int, tuple[int, int]]:
    """episode -> (idle head, idle tail) frames over the L005 threshold, from report.json."""
    out: dict[int, tuple[int, int]] = {}
    for f in data["findings"]:
        if f["check"] == "L005" and f.get("episode") is not None:
            d = f.get("details") or {}
            out[int(f["episode"])] = (
                int(d.get("trim_head_frames") or 0),
                int(d.get("trim_tail_frames") or 0),
            )
    return out


def plan_idle_trim(
    meta: DatasetMeta, data: dict[str, Any], *, keep_s: float = 0.5
) -> dict[int, realign_core.EpisodeEdit]:
    """Per-episode trims that leave `keep_s` of stillness at each flagged idle edge.

    `data` must be the report of this very dataset: its episode lengths are checked.
    """
    if keep_s < 0:
        raise DemoLintError("keep_s must be >= 0")
    lengths = {int(e["episode_index"]): int(e["length"]) for e in data["episodes"]}
    stale = [
        e.episode_index for e in meta.episodes if lengths.get(e.episode_index, e.length) != e.length
    ]
    if stale:
        raise DemoLintError(
            f"the report does not match this dataset (episode lengths differ: {stale[:5]}); "
            "run `demo-lint check` on it first"
        )
    keep = round(keep_s * meta.fps)
    idle = idle_from_report(data)
    plans: dict[int, realign_core.EpisodeEdit] = {}
    for e in meta.episodes:
        if e.episode_index not in idle:
            continue
        h, t = idle[e.episode_index]
        plans[e.episode_index] = realign_core.plan_trim(
            e.episode_index,
            e.length,
            {cam: (seg.from_s, seg.to_s) for cam, seg in e.videos.items()},
            realign_core.idle_cut(h, keep),
            realign_core.idle_cut(t, keep),
            meta.fps,
            min_rows=max(2, 2 * keep),
        )
    return plans


def trim_idle(src: Path, out: Path, data: dict[str, Any], *, keep_s: float = 0.5) -> dict[str, Any]:
    """Copy `src` to `out` with each L005-flagged idle head/tail cut down to `keep_s` seconds.
    Every camera moves with the data, so sync is unchanged; video files are copied byte for
    byte. `data` is the report.json of `src`. Returns the manifest (also written to
    out/demo_lint_trim.json). The source is untouched."""
    _check_out(src, out)
    meta = load_meta(src)
    require_v3(meta, "trim")
    plans = plan_idle_trim(meta, data, keep_s=keep_s)
    if not any(p.changed for p in plans.values()):
        raise DemoLintError("no idle head or tail to trim")
    total_frames = _write_edge_edits(src, meta, out, plans)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "source": str(src),
        "fps": meta.fps,
        "keep_s": keep_s,
        "frames_before": meta.total_frames,
        "frames_after": total_frames,
        "episodes": [
            {"episode": ep, "trim_head": p.head, "trim_tail": p.tail}
            for ep, p in sorted(plans.items())
            if p.changed
        ],
        "skipped": [
            {"episode": ep, "reason": p.skipped} for ep, p in sorted(plans.items()) if p.skipped
        ],
    }
    v3_writer.write_json(out / TRIM_MANIFEST, manifest)
    return manifest


# --------------------------------------------------------------------------------------------
# score: precision / recall of a report against an injection manifest (AT-1)
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CheckScore:
    check: str
    tp: int
    fp: int
    fn: int
    excluded: int  # flagged or unknown already in the clean baseline: neither TP nor FP

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else float("nan")

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else float("nan")


def score(
    report: dict[str, Any], manifest: dict[str, Any], baseline: dict[str, Any] | None = None
) -> dict[str, CheckScore]:
    """Per-check TP/FP/FN of `report` (report.json dict of the corrupted dataset).

    Episodes the clean `baseline` report already flags for a check are excluded for that check:
    they are real defects of the source, not injected ones. So are episodes the baseline calls
    `unknown` for it (too little signal to judge, e.g. a 14-frame stub for L004): the check
    declared it cannot judge them, which is not a missed detection. Flags on episodes whose
    fault lists the check as `allowed` (a legitimate side effect) count neither way.
    """
    expected: dict[str, set[int]] = {}
    allowed: dict[str, set[int]] = {}
    for e in manifest["episodes"]:
        for c in e["expected"]:
            expected.setdefault(c, set()).add(int(e["episode"]))
        for c in e.get("allowed", []):
            allowed.setdefault(c, set()).add(int(e["episode"]))
    pre: dict[str, set[int]] = {}
    if baseline is not None:
        pre = {c: set(v) for c, v in baseline["summary"]["episodes_flagged"].items()}
        for e in baseline["episodes"]:
            for c, v in e["verdicts"].items():
                if v == "unknown":
                    pre.setdefault(c, set()).add(int(e["episode_index"]))
    out: dict[str, CheckScore] = {}
    for c, flagged_list in report["summary"]["episodes_flagged"].items():
        flagged = set(flagged_list) - pre.get(c, set()) - allowed.get(c, set())
        exp = expected.get(c, set()) - pre.get(c, set())
        out[c] = CheckScore(
            c,
            len(flagged & exp),
            len(flagged - exp),
            len(exp - flagged),
            len(pre.get(c, set())),
        )
    ds_expected = {c for f in manifest.get("dataset", []) for c in f["expected"]}
    for c, verdict in report["summary"]["dataset_verdicts"].items():
        if c != "L013":
            continue
        hit = verdict == "flag"
        base_hit = baseline is not None and baseline["summary"]["dataset_verdicts"].get(c) == "flag"
        if base_hit:
            out[c] = CheckScore(c, 0, 0, 0, 1)
            continue
        injected = c in ds_expected
        out[c] = CheckScore(
            c, int(hit and injected), int(hit and not injected), int(injected and not hit), 0
        )
    return out


# --------------------------------------------------------------------------------------------
# synthetic datasets for tests and benchmarks
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NewEpisode:
    """One episode for `write_v3_dataset`: state/action rows, their times, the task string."""

    state: FloatArray  # (T, D)
    action: FloatArray | None  # (T, Da)
    timestamps: FloatArray  # (T,) seconds from the episode start
    task: str


FrameSource = Callable[[int, str], Iterable[npt.NDArray[np.uint8]]]  # (episode, camera) -> RGB


def write_v3_dataset(
    root: Path,
    episodes: Sequence[NewEpisode],
    *,
    fps: float,
    cameras: dict[str, tuple[int, int]],  # feature key -> (width, height)
    frames: FrameSource,
    state_names: Sequence[str],
    action_names: Sequence[str] | None,
    robot_type: str | None,
    quantiles: bool = True,
) -> Path:
    """Write a LeRobot v3.0 dataset: one data file, one video file per camera (every episode
    concatenated, one video frame per row), metadata and stats (with quantiles; image stats from
    every 10th frame). `frames(e, cam)` must yield exactly one RGB frame per row of episode e."""
    d = len(state_names)
    features: dict[str, Any] = {
        "observation.state": {"dtype": "float32", "shape": [d], "names": list(state_names)},
    }
    if action_names is not None:
        features["action"] = {
            "dtype": "float32",
            "shape": [len(action_names)],
            "names": list(action_names),
        }
    for cam, (width, height) in cameras.items():
        features[cam] = {
            "dtype": "video",
            "shape": [height, width, 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.height": height,
                "video.width": width,
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "video.fps": int(fps),
                "video.channels": 3,
                "has_audio": False,
            },
        }
    for k, dt in (
        ("timestamp", "float32"),
        ("frame_index", "int64"),
        ("episode_index", "int64"),
        ("index", "int64"),
        ("task_index", "int64"),
    ):
        features[k] = {"dtype": dt, "shape": [1], "names": None}
    dtypes = {k: v["dtype"] for k, v in features.items()}
    task_ids = {t: i for i, t in enumerate(dict.fromkeys(e.task for e in episodes))}

    pieces, rows, start, t_video = [], [], 0, 0.0
    for i, e in enumerate(episodes):
        t = e.state.shape[0]
        cols = {
            "observation.state": e.state,
            "timestamp": np.asarray(e.timestamps, dtype=np.float64),
            "frame_index": np.arange(t, dtype=np.float64),
            "episode_index": np.full(t, float(i)),
            "index": np.arange(start, start + t, dtype=np.float64),
            "task_index": np.full(t, float(task_ids[e.task])),
        }
        if e.action is not None:
            cols["action"] = e.action
        pieces.append(v3_writer.frames_table(cols, dtypes))
        row: dict[str, Any] = {
            "episode_index": i,
            "tasks": [e.task],
            "length": t,
            "dataset_from_index": start,
            "dataset_to_index": start + t,
        }
        for cam in cameras:
            row[f"videos/{cam}/from_timestamp"] = t_video
            row[f"videos/{cam}/to_timestamp"] = t_video + t / fps
        rows.append(row)
        start += t
        t_video += t / fps
    data_path = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
    video_path = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    v3_writer.write_parquet(
        root / data_path.format(chunk_index=0, file_index=0), pa.concat_tables(pieces)
    )
    image_stats: dict[str, dict[str, FloatArray]] = {}
    for cam, (width, height) in cameras.items():
        sampler = _ImageStats()

        def all_frames(cam: str = cam, sampler: _ImageStats = sampler) -> Iterator[Any]:
            for i, e in enumerate(episodes):
                n = 0
                for f in frames(i, cam):
                    sampler.add(f)
                    n += 1
                    yield f
                if n != e.state.shape[0]:
                    raise DemoLintError(
                        f"episode {i} {cam}: {n} frames for {e.state.shape[0]} rows"
                    )

        v3_writer.encode_video(
            root / video_path.format(video_key=cam, chunk_index=0, file_index=0),
            all_frames(),
            fps=fps,
            width=width,
            height=height,
        )
        image_stats[cam] = sampler.finalize()
    meta_rows = []
    for row in rows:
        r = dict(row)
        r["meta/episodes/chunk_index"] = 0
        r["meta/episodes/file_index"] = 0
        meta_rows.append(r)
    v3_writer.write_parquet(
        root / "meta/episodes/chunk-000/file-000.parquet",
        v3_writer.episodes_meta_table(meta_rows, list(cameras)),
    )
    v3_writer.write_tasks(root, {i: t for t, i in task_ids.items()})
    info = {
        "codebase_version": "v3.0",
        "robot_type": robot_type,
        "total_episodes": len(episodes),
        "total_frames": start,
        "total_tasks": len(task_ids),
        "chunks_size": 1000,
        "fps": int(fps),
        "splits": {"train": f"0:{len(episodes)}"},
        "data_path": data_path,
        "video_path": video_path,
        "features": features,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 500,
    }
    v3_writer.write_json(root / "meta" / "info.json", info)
    stats = recompute_stats(load_meta(root), include_bookkeeping=True, quantiles=quantiles)
    stats.update(image_stats)
    v3_writer.write_stats(root, stats)
    return root


IMPORT_MANIFEST = "demo_lint_import.json"


def import_mcap(bags: Sequence[Path], out: Path, topics: McapTopics) -> dict[str, Any]:
    """Write ROS 2 bags (.mcap, one per episode, in the given order) as a LeRobot v3.0 dataset.

    Rows are the state messages, with their own times (relative to the episode's first), so gaps
    and steps backwards stay visible to L001/L002. Action and every camera hold their latest
    message at or before each row (core/resample.py); a camera that drops frames therefore
    repeats a picture (L015). Returns the manifest, also written to out/demo_lint_import.json.
    """
    from demo_lint.io import mcap_reader

    if not bags:
        raise DemoLintError("no .mcap files given")
    if out.exists() and any(out.iterdir()):
        raise DemoLintError(f"{out} exists and is not empty")
    episodes: list[NewEpisode] = []
    picks: dict[tuple[int, str], npt.NDArray[np.int64]] = {}
    sizes: dict[str, tuple[int, int]] = {}
    report: list[dict[str, Any]] = []
    state_names: tuple[str, ...] | None = None
    action_names: tuple[str, ...] | None = None
    fps = topics.fps
    for i, bag in enumerate(bags):
        st = mcap_reader.read_joint_stream(bag, topics.state, time=topics.time)
        if state_names is None:
            state_names = st.names
        elif st.names != state_names:
            raise DemoLintError(f"{bag}: state joints {st.names} differ from {state_names}")
        rate = resample.nominal_fps(st.t_ns)
        fps = fps or rate
        entry: dict[str, Any] = {
            "episode": i,
            "bag": str(bag),
            "rows": int(st.t_ns.size),
            "duration_s": round(float(st.t_ns.max() - st.t_ns.min()) / 1e9, 3),
            "state_rate_hz": rate,
            "time": "header" if st.header_time else "log",
        }
        action = None
        if topics.action:
            ac = mcap_reader.read_joint_stream(bag, topics.action, time=topics.time)
            values, names = ac.values, ac.names
            if set(state_names) <= set(names) and names != state_names:
                order = [names.index(n) for n in state_names]
                values, names = values[:, order], state_names
            if action_names is None:
                action_names = names
            elif names != action_names:
                raise DemoLintError(f"{bag}: action joints {names} differ from {action_names}")
            h = resample.hold(ac.t_ns, st.t_ns)
            action = values[h.picks]
            entry["action"] = _hold_report(h, ac.t_ns, ac.header_time)
        for name, topic in topics.cameras.items():
            key = f"observation.images.{name}"
            im = mcap_reader.read_image_stream(bag, topic, time=topics.time)
            if sizes.setdefault(key, (im.width, im.height)) != (im.width, im.height):
                raise DemoLintError(f"{bag} {topic}: {im.width}x{im.height}, not {sizes[key]}")
            h = resample.hold(im.t_ns, st.t_ns)
            picks[(i, key)] = h.picks
            entry[key] = _hold_report(h, im.t_ns, im.header_time)
        t = (st.t_ns - st.t_ns[0]).astype(np.float64) / 1e9
        episodes.append(NewEpisode(st.values, action, t, topics.task))
        report.append(entry)
    if state_names is None or fps is None:  # unreachable: bags is not empty
        raise DemoLintError("no state stream read")
    cams = {f"observation.images.{n}": t for n, t in topics.cameras.items()}
    write_v3_dataset(
        out,
        episodes,
        fps=fps,
        cameras=sizes,
        frames=lambda e, key: mcap_reader.iter_frames(bags[e], cams[key], picks[(e, key)].tolist()),
        state_names=state_names,
        action_names=action_names if topics.action else None,
        robot_type=topics.robot_type,
    )
    manifest = {
        "schema_version": 1,
        "fps": fps,
        "topics": dataclasses.asdict(topics),
        "episodes": report,
    }
    v3_writer.write_json(out / IMPORT_MANIFEST, manifest)
    return manifest


def _hold_report(h: resample.Hold, t_ns: npt.NDArray[np.int64], header: bool) -> dict[str, Any]:
    return {
        "messages": int(t_ns.size),
        "rate_hz": resample.nominal_fps(t_ns) if t_ns.size > 1 else None,
        "rows_before_first": h.before_first,
        "max_age_ms": round(h.max_age_ns / 1e6, 1),
        "time": "header" if header else "log",
    }


class _ImageStats:
    """Per-channel min/max/mean/std of every 10th frame, in [0, 1] as LeRobot stores them."""

    def __init__(self) -> None:
        self.seen = 0
        self.running = RunningStats()

    def add(self, frame: npt.NDArray[np.uint8]) -> None:
        if self.seen % 10 == 0:
            px = np.asarray(frame[::4, ::4], dtype=np.float64).reshape(-1, 3) / 255.0
            self.running.update(px)
        self.seen += 1

    def finalize(self) -> dict[str, FloatArray]:
        st = self.running.finalize()
        out: dict[str, FloatArray] = {
            k: np.asarray(v).reshape(3, 1, 1) for k, v in st.items() if k != "count"
        }
        out["count"] = np.array([float(self.seen)])
        return out


def make_synthetic_dataset(
    root: Path,
    *,
    n_episodes: int = 3,
    seconds: float = 4.0,
    fps: float = 30.0,
    cameras: tuple[str, ...] = ("observation.images.front",),
    width: int = 160,
    height: int = 120,
    seed: int = 0,
    task: str = "pick the cube",
) -> Path:
    """Write a small, clean, LeRobotDataset-v3-shaped dataset (one data + one video file per
    camera, all episodes concatenated) and return its root."""
    n = int(round(seconds * fps))
    eps = [
        synthetic.episode(n + (i % 3) * 7, fps, seed=seed + i, width=width, height=height)
        for i in range(n_episodes)
    ]
    names = list(synthetic.JOINT_NAMES)
    return write_v3_dataset(
        root,
        [NewEpisode(e.state, e.action, np.arange(e.state.shape[0]) / fps, task) for e in eps],
        fps=fps,
        cameras={cam: (width, height) for cam in cameras},
        frames=lambda i, _cam: (v3_writer.gray_to_rgb(f) for f in eps[i].frames),
        state_names=names,
        action_names=names,
        robot_type="synthetic_so101",
        quantiles=False,  # like most Hub datasets: Pi0.5 is blocked on it (L020)
    )


# --------------------------------------------------------------------------------------------
# fix: write a new dataset without the flagged episodes (FR-8)
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FixPlan:
    drop: dict[int, tuple[str, ...]]  # episode -> checks that flagged it
    keep: int


def plan_fix(report: Report, checks_to_drop: list[str]) -> FixPlan:
    """Episodes flagged by any of `checks_to_drop` in a fresh lint report."""
    flagged = {c: report.flagged_episodes(c) for c in checks_to_drop if c in CHECKS}
    findings = [(f.episode, f.check, f.details) for f in report.findings]
    return plan_fix_from_flags(
        flagged, len(report.episodes), checks_to_drop, keep=explained_desync(findings)
    )


def explained_desync(findings: list[tuple[int | None, str, dict[str, Any]]]) -> set[int]:
    """Episodes whose every L004 finding is explained by a camera's systematic offset: the
    PRD's "fix the recording setup, don't drop episodes". (episode, check, details) tuples."""
    seen: dict[int, bool] = {}
    for ep, check, details in findings:
        if ep is None or check != "L004":
            continue
        ok = bool(details.get("explained_by_systematic_offset"))
        seen[ep] = seen.get(ep, True) and ok
    return {ep for ep, ok in seen.items() if ok}


def plan_fix_from_flags(
    flagged: dict[str, list[int]],
    total_episodes: int,
    checks_to_drop: list[str],
    *,
    keep: set[int] | None = None,
) -> FixPlan:
    """Episodes flagged by any of `checks_to_drop` (episode-scope, droppable checks only), given
    check -> flagged episode indices (e.g. report.json's summary.episodes_flagged). Episodes in
    `keep` are not dropped for L004 (see `explained_desync`)."""
    bad = [c for c in checks_to_drop if c not in CHECKS or not CHECKS[c].droppable]
    if bad:
        ok = ", ".join(c for c in CHECKS if CHECKS[c].droppable)
        raise DemoLintError(f"cannot drop by {', '.join(bad)}; droppable checks: {ok}")
    keep = keep or set()
    drop: dict[int, list[str]] = {}
    for c in checks_to_drop:
        for ep in flagged.get(c, []):
            if c == "L004" and int(ep) in keep:
                continue
            drop.setdefault(int(ep), []).append(c)
    return FixPlan({k: tuple(v) for k, v in sorted(drop.items())}, total_episodes - len(drop))


def plan_fix_from_report(
    data: dict[str, Any], total_episodes: int, checks_to_drop: list[str]
) -> FixPlan:
    """`plan_fix` for a report.json already loaded as a dict."""
    findings = [(f["episode"], f["check"], f["details"]) for f in data["findings"]]
    return plan_fix_from_flags(
        data["summary"]["episodes_flagged"],
        total_episodes,
        checks_to_drop,
        keep=explained_desync(findings),
    )


def apply_decisions(plan: FixPlan, choices: dict[int, str], total_episodes: int) -> FixPlan:
    """A reviewer's verdicts override the automatic plan: "keep" rescues an episode the plan
    would drop, "drop" removes one it would keep (reason "review"). Undecided episodes follow
    the plan."""
    bad = sorted(ep for ep in choices if not 0 <= ep < total_episodes)
    if bad:
        raise DemoLintError(f"decisions name episodes not in the dataset: {bad[:10]}")
    drop = dict(plan.drop)
    for ep, choice in choices.items():
        if choice == "keep":
            drop.pop(ep, None)
        elif choice == "drop":
            drop[ep] = (*drop.get(ep, ()), "review")
        else:
            raise DemoLintError(f"episode {ep}: unknown decision {choice!r}")
    return FixPlan(dict(sorted(drop.items())), total_episodes - len(drop))


def fix(src: Path, out: Path, plan: FixPlan, *, recompute: bool) -> None:
    """Write `out` = `src` minus plan.drop, via LeRobot's tools. The source is never modified."""
    from demo_lint.io.lerobot_edit import write_without_episodes

    require_v3(load_meta(src), "fix")
    if plan.keep == 0:
        raise DemoLintError("every episode would be dropped; nothing to write")
    write_without_episodes(src, out, sorted(plan.drop), recompute_stats=recompute)
