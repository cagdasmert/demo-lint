"""Policy compatibility (L020): can LeRobot train a given policy on this dataset as it is?

The requirements are those of LeRobot 0.7.0's policy configs and processors, at their default
settings (lerobot/policies/*/configuration_*.py, lerobot/processor/normalize_processor.py):

- ACT and Diffusion need at least one camera or `observation.environment_state`; Diffusion also
  needs `observation.state` and every camera at the same shape.
- SmolVLA, Pi0 and Pi0.5 pad state and action to 32 dims (`max_state_dim`, `max_action_dim`);
  longer vectors are not truncated and break the input projection. They tokenize the task
  string of every sample, which raises when it is missing.
- Normalization: for a feature listed in stats.json, a missing statistic raises (mean/std for
  MEAN_STD, min/max for MIN_MAX, q01/q99 for Pi0.5's QUANTILES). A feature absent from
  stats.json is silently left unnormalized.
- Action chunks (ACT 100 steps, Diffusion horizon 64, the VLAs 50) that run past the episode
  end are padded and masked; an episode shorter than the chunk gives only padded samples.

Issues are "block" (training raises) or "degrade" (it trains, worse than it could).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from demo_lint.types import DatasetMeta

STATE = "observation.state"
ENV_STATE = "observation.environment_state"
ACTION = "action"
NORM_STATS = {"mean_std": ("mean", "std"), "min_max": ("min", "max"), "quantiles": ("q01", "q99")}


@dataclass(frozen=True, slots=True)
class PolicySpec:
    name: str
    title: str
    chunk: int  # action steps per training sample
    state_norm: str  # "mean_std" | "min_max" | "quantiles"
    action_norm: str
    visual_norm: str | None  # None: images are not normalized with dataset stats
    needs_camera_or_env: bool = False
    needs_state: bool = False
    same_image_shapes: bool = False
    max_dim: int | None = None  # state and action are padded to this
    needs_task: bool = False


POLICIES: dict[str, PolicySpec] = {
    p.name: p
    for p in (
        PolicySpec("act", "ACT", 100, "mean_std", "mean_std", "mean_std", needs_camera_or_env=True),
        PolicySpec(
            "diffusion",
            "Diffusion",
            64,
            "min_max",
            "min_max",
            "mean_std",
            needs_camera_or_env=True,
            needs_state=True,
            same_image_shapes=True,
        ),
        PolicySpec(
            "smolvla", "SmolVLA", 50, "mean_std", "mean_std", None, max_dim=32, needs_task=True
        ),
        PolicySpec("pi0", "Pi0", 50, "mean_std", "mean_std", None, max_dim=32, needs_task=True),
        PolicySpec(
            "pi05", "Pi0.5", 50, "quantiles", "quantiles", None, max_dim=32, needs_task=True
        ),
    )
}


@dataclass(frozen=True, slots=True)
class PolicyIssue:
    policy: str
    level: str  # "block" or "degrade"
    message: str


def parse_policies(spec: str) -> tuple[str, ...]:
    """'act,pi0' or 'all' -> policy names; raises ValueError on an unknown name."""
    names = [p.strip().lower() for p in spec.split(",") if p.strip()]
    if names == ["all"]:
        return tuple(POLICIES)
    bad = [n for n in names if n not in POLICIES]
    if bad:
        raise ValueError(f"unknown policy {', '.join(bad)}; known: {', '.join(POLICIES)}, all")
    return tuple(dict.fromkeys(names))


def assess(spec: PolicySpec, meta: DatasetMeta) -> list[PolicyIssue]:
    """Everything that stops or weakens training `spec` on `meta`, blocks first."""
    issues: list[PolicyIssue] = []

    def add(level: str, message: str) -> None:
        issues.append(PolicyIssue(spec.name, level, message))

    feats = meta.features
    cameras = list(meta.video_keys) + [
        k for k, f in feats.items() if f.dtype == "image" and k not in meta.video_keys
    ]
    if ACTION not in feats:
        add("block", "no `action` feature")
    if spec.needs_state and STATE not in feats:
        add("block", "no `observation.state` (required as the robot state input)")
    if spec.needs_camera_or_env and not cameras and ENV_STATE not in feats:
        add("block", "needs at least one camera or `observation.environment_state`")
    if spec.same_image_shapes and len({feats[c].shape for c in cameras}) > 1:
        shapes = ", ".join(
            f"{c.split('.')[-1]} {'x'.join(map(str, feats[c].shape))}" for c in cameras
        )
        add("block", f"cameras differ in shape ({shapes}); all must match")
    if spec.max_dim is not None:
        for key in (STATE, ACTION):
            if key in feats and _dim(feats[key].shape) > spec.max_dim:
                add(
                    "block",
                    f"`{key}` has {_dim(feats[key].shape)} dims; at most {spec.max_dim} fit "
                    "(longer vectors are not truncated)",
                )
    if spec.needs_task:
        missing = [e.episode_index for e in meta.episodes if not any(t.strip() for t in e.tasks)]
        if missing:
            add(
                "block",
                f"{len(missing)} episode(s) without a task string (e.g. {_few(missing)}); "
                "the language tokenizer raises on them",
            )
    norms = [(STATE, spec.state_norm), (ACTION, spec.action_norm)]
    if spec.visual_norm is not None:
        norms += [(c, spec.visual_norm) for c in cameras]
    for key, mode in norms:
        if key not in feats:
            continue
        need = NORM_STATS[mode]
        if key not in meta.stats:
            add("degrade", f"`{key}` has no entry in stats.json, so it is not normalized")
            continue
        lacking = [s for s in need if s not in meta.stats[key]]
        if lacking:
            add(
                "block",
                f"stats.json `{key}` lacks {'/'.join(lacking)}, which {mode} normalization "
                "needs"
                + (
                    " (LeRobot's augment_dataset_quantile_stats.py adds them)"
                    if mode == "quantiles"
                    else ""
                ),
            )
    lengths = [e.length for e in meta.episodes]
    short = [e.episode_index for e in meta.episodes if e.length < spec.chunk]
    if lengths and short:
        add(
            "degrade",
            f"{len(short)} of {len(lengths)} episodes are shorter than the {spec.chunk}-step "
            f"action chunk ({spec.chunk / meta.fps:.1f} s), so every sample from them is padded "
            f"(e.g. {_few(short)})",
        )
    issues.sort(key=lambda i: i.level != "block")
    return issues


def _dim(shape: tuple[int, ...]) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


def _few(ids: Sequence[int], k: int = 5) -> str:
    return ", ".join(map(str, ids[:k])) + (" ..." if len(ids) > k else "")
