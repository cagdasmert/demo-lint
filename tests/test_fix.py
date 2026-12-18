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


@pytest.mark.slow
def test_realigned_dataset_decodes_shifted_frames_in_lerobot(
    multi_dataset: Path, tmp_path: Path
) -> None:
    """LeRobot decodes by exact timestamp: realigned rows must land on frames, row j of a camera
    shifted by k must show the source's frame j + k, and no row may read another episode."""
    pytest.importorskip("lerobot.datasets.dataset_tools", reason="needs demo-lint[fix]")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from demo_lint.pipeline import realign

    cam = "observation.images.front"
    out = tmp_path / "realigned"
    realign(multi_dataset, out, {cam: 2.0})
    src = LeRobotDataset("local/src", root=multi_dataset)
    dst = LeRobotDataset("local/dst", root=out)
    assert dst.num_episodes == src.num_episodes
    assert dst.num_frames == src.num_frames - 2 * src.num_episodes
    for ep in range(dst.num_episodes):
        s0 = src.meta.episodes[ep]["dataset_from_index"]
        d0, d1 = (
            dst.meta.episodes[ep]["dataset_from_index"],
            dst.meta.episodes[ep]["dataset_to_index"],
        )
        for j in (0, d1 - d0 - 1):
            got, want, same = dst[d0 + j], src[s0 + j + 2], src[s0 + j]
            assert int(got["episode_index"]) == ep
            assert (got[cam] - want[cam]).abs().max().item() == 0.0
            wrist = "observation.images.wrist"
            assert (got[wrist] - same[wrist]).abs().max().item() == 0.0
            assert (got["observation.state"] - same["observation.state"]).abs().max().item() == 0.0


@pytest.mark.slow
def test_trimmed_dataset_decodes_the_same_frames_in_lerobot(
    multi_dataset: Path, tmp_path: Path
) -> None:
    """Trimmed row j shows exactly source row j + head on every camera, state and action."""
    pytest.importorskip("lerobot.datasets.dataset_tools", reason="needs demo-lint[fix]")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from demo_lint.io.json_report import report_to_dict
    from demo_lint.pipeline import trim_idle

    idle = tmp_path / "idle"
    inject(multi_dataset, idle, parse_faults("idle:2s"), per_fault=3, seed=4)
    data = report_to_dict(lint(idle, Settings.load(workers=4, thumbnails=False)))
    out = tmp_path / "trimmed"
    m = trim_idle(idle, out, data)
    src = LeRobotDataset("local/src", root=idle)
    dst = LeRobotDataset("local/dst", root=out)
    assert dst.num_frames == m["frames_after"]
    keys = [*src.meta.video_keys, "observation.state", "action"]
    for e in m["episodes"]:
        ep, h = e["episode"], e["trim_head"]
        s0 = src.meta.episodes[ep]["dataset_from_index"]
        d0 = dst.meta.episodes[ep]["dataset_from_index"]
        d1 = dst.meta.episodes[ep]["dataset_to_index"]
        for j in (0, d1 - d0 - 1):
            got, want = dst[d0 + j], src[s0 + j + h]
            assert int(got["episode_index"]) == ep
            for k in keys:
                assert (got[k] - want[k]).abs().max().item() == 0.0


@pytest.mark.slow
def test_injected_copy_decodes_the_original_in_lerobot(multi_dataset: Path, tmp_path: Path) -> None:
    """A copy:k episode's row j shows the original's row j + k on every camera, state, action."""
    pytest.importorskip("lerobot.datasets.dataset_tools", reason="needs demo-lint[fix]")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    out = tmp_path / "copied"
    m = inject(multi_dataset, out, parse_faults("copy:3"), per_fault=2, seed=5)
    src = LeRobotDataset("local/src", root=multi_dataset)
    dst = LeRobotDataset("local/dst", root=out)
    keys = [*src.meta.video_keys, "observation.state", "action"]
    for e in m["episodes"]:
        ep, a = e["episode"], e["original"]
        s0 = src.meta.episodes[a]["dataset_from_index"]
        d0 = dst.meta.episodes[ep]["dataset_from_index"]
        d1 = dst.meta.episodes[ep]["dataset_to_index"]
        assert d1 - d0 == src.meta.episodes[a]["length"] - 3
        for j in (0, d1 - d0 - 1):
            got, want = dst[d0 + j], src[s0 + j + 3]
            assert int(got["episode_index"]) == ep
            for k in keys:
                assert (got[k] - want[k]).abs().max().item() == 0.0
