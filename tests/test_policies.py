from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from demo_lint.config import Settings
from demo_lint.core.checks import policy_findings
from demo_lint.core.policies import POLICIES, assess, parse_policies
from demo_lint.core.stats import quantile_stats
from demo_lint.errors import DemoLintError
from demo_lint.io.dataset import load_meta
from demo_lint.pipeline import lint, recompute_stats
from demo_lint.types import DatasetMeta, FeatureSpec, Severity, Verdict


def _with_quantiles(meta: DatasetMeta) -> DatasetMeta:
    q = {k: dict(v) | {"q01": np.zeros(1), "q99": np.ones(1)} for k, v in meta.stats.items()}
    return dataclasses.replace(meta, stats=q)


def _levels(name: str, meta: DatasetMeta) -> list[tuple[str, str]]:
    return [(i.level, i.message) for i in assess(POLICIES[name], meta)]


def test_parse_policies() -> None:
    assert parse_policies("all") == tuple(POLICIES)
    assert parse_policies("pi0, act,pi0") == ("pi0", "act")
    assert parse_policies("") == ()
    with pytest.raises(ValueError, match="unknown policy"):
        parse_policies("act,gr00t")


def test_clean_synthetic_dataset_fits_every_policy_but_pi05(multi_dataset: Path) -> None:
    meta = load_meta(multi_dataset)
    for name in ("act", "diffusion", "smolvla", "pi0"):
        assert not [m for lvl, m in _levels(name, meta) if lvl == "block"], name
    blocks = [m for lvl, m in _levels("pi05", meta) if lvl == "block"]
    assert len(blocks) == 2 and all("q01/q99" in m for m in blocks)
    assert not [m for lvl, m in _levels("pi05", _with_quantiles(meta)) if lvl == "block"]


def test_blocking_issues(multi_dataset: Path) -> None:
    meta = _with_quantiles(load_meta(multi_dataset))
    feats = dict(meta.features)
    feats["observation.state"] = dataclasses.replace(feats["observation.state"], shape=(40,))
    wide = dataclasses.replace(meta, features=feats)
    assert any("40 dims" in m for lvl, m in _levels("pi0", wide) if lvl == "block")
    assert not [m for lvl, m in _levels("act", wide) if lvl == "block"]

    cams = dict(meta.features)
    cams["observation.images.wrist"] = FeatureSpec(
        "observation.images.wrist", "video", (240, 320, 3), None
    )
    mixed = dataclasses.replace(meta, features=cams)
    assert any("differ in shape" in m for lvl, m in _levels("diffusion", mixed) if lvl == "block")

    no_task = dataclasses.replace(
        meta, episodes=tuple(dataclasses.replace(e, tasks=()) for e in meta.episodes)
    )
    assert any("without a task" in m for lvl, m in _levels("smolvla", no_task) if lvl == "block")
    assert not [m for lvl, m in _levels("act", no_task) if lvl == "block"]

    blind = dataclasses.replace(
        meta,
        video_keys=(),
        features={k: f for k, f in meta.features.items() if f.dtype not in ("video", "image")},
    )
    assert any("camera" in m for lvl, m in _levels("act", blind) if lvl == "block")

    stats = {k: v for k, v in meta.stats.items() if k != "action"}
    stats["observation.state"] = {"mean": np.zeros(6)}  # std missing
    partial = dataclasses.replace(meta, stats=stats)
    found = _levels("act", partial)
    assert (
        "block",
        "stats.json `observation.state` lacks std, which mean_std normalization needs",
    ) in found
    assert any(lvl == "degrade" and "`action` has no entry" in m for lvl, m in found)


def test_short_episodes_degrade(multi_dataset: Path) -> None:
    meta = load_meta(multi_dataset)
    short = [m for lvl, m in _levels("act", meta) if lvl == "degrade" and "shorter" in m]
    long_enough = all(e.length >= 100 for e in meta.episodes)
    assert bool(short) != long_enough
    cut = dataclasses.replace(
        meta, episodes=tuple(dataclasses.replace(e, length=40) for e in meta.episodes)
    )
    assert any(
        "shorter than the 50-step" in m for lvl, m in _levels("pi0", cut) if lvl == "degrade"
    )


def test_verdict_and_severity(multi_dataset: Path) -> None:
    meta = load_meta(multi_dataset)
    verdict, found = policy_findings(meta, ())
    assert verdict == Verdict.SKIP and len(found) == 1 and found[0].severity == Severity.INFO
    assert "Pi0.5" in found[0].message and "ACT" in found[0].message
    verdict, found = policy_findings(meta, ("act",))
    assert verdict == Verdict.PASS and all(f.severity != Severity.ERROR for f in found)
    verdict, found = policy_findings(meta, ("pi05",))
    assert verdict == Verdict.FLAG
    assert sum(f.severity == Severity.ERROR for f in found) == 2


def test_lint_runs_the_gate(multi_dataset: Path) -> None:
    r = lint(multi_dataset, Settings.load(thumbnails=False, policies="act,pi05"))
    assert r.dataset_verdicts["L020"] == Verdict.FLAG
    with pytest.raises(DemoLintError, match="unknown policy"):
        lint(multi_dataset, Settings.load(thumbnails=False, policies="nope"))


def test_written_stats_carry_quantiles(multi_dataset: Path) -> None:
    q = quantile_stats(np.array([[0.0, np.nan], [1.0, 5.0], [2.0, 5.0]]))
    assert q["q50"].tolist() == [1.0, 5.0] and set(q) == {"q01", "q10", "q50", "q90", "q99"}
    stats = recompute_stats(load_meta(multi_dataset), quantiles=True)
    assert {"q01", "q99"} <= set(stats["action"]) and "q01" not in stats.get("index", {})
    meta = dataclasses.replace(load_meta(multi_dataset), stats=stats)
    assert not [m for lvl, m in _levels("pi05", meta) if lvl == "block"]
