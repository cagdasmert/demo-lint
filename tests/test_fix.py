"""AT-4: `fix` output loads with LeRobotDataset, holds exactly the kept episodes, has recomputed
stats, and the source is byte-identical afterwards. Needs the `fix` extra (lerobot)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from demo_lint.config import Settings
from demo_lint.core.faults import parse_faults
from demo_lint.io.dataset import iter_episode_data, load_meta
from demo_lint.pipeline import fix, inject, lint, plan_fix, recompute_stats

from .conftest import tree_hash


@pytest.mark.slow
def test_fix_drops_flagged_episodes_via_lerobot(multi_dataset: Path, tmp_path: Path) -> None:
    pytest.importorskip("lerobot.datasets.dataset_tools", reason="needs demo-lint[fix]")
    from demo_lint.io.lerobot_edit import load_with_lerobot

    corrupt = tmp_path / "corrupt"
    manifest = inject(
        multi_dataset,
        corrupt,
        parse_faults("drop:3,dup:2,freeze:1s,stale:0.25"),
        per_fault=2,
        seed=5,
    )
    before = tree_hash(corrupt)
    report = lint(corrupt, Settings.load(workers=4, thumbnails=False))
    plan = plan_fix(report, ["L001", "L002", "L003", "L006"])
    assert sorted(plan.drop) == sorted(e["episode"] for e in manifest["episodes"])

    out = tmp_path / "clean"
    fix(corrupt, out, plan, recompute=True)
    assert tree_hash(corrupt) == before  # NFR-3: source untouched

    assert load_with_lerobot(out) == 12 - len(plan.drop)
    src, dst = load_meta(corrupt), load_meta(out)
    kept = [e for e in src.episodes if e.episode_index not in plan.drop]
    src_data = {d.episode_index: d for d in iter_episode_data(src)}
    for k, d in zip(kept, iter_episode_data(dst), strict=True):
        assert d.state is not None
        np.testing.assert_array_equal(src_data[k.episode_index].state, d.state)
    rec = recompute_stats(dst)
    for feat in ("observation.state", "action"):
        for stat in ("mean", "std", "min", "max"):
            np.testing.assert_allclose(dst.stats[feat][stat], rec[feat][stat], rtol=1e-6)

    after = lint(out, Settings.load(workers=4, thumbnails=False))
    assert not [f for f in after.findings if f.check in ("L001", "L002", "L003", "L006", "L013")]
