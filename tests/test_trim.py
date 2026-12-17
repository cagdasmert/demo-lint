from __future__ import annotations

import json
from pathlib import Path

import pytest

from demo_lint.cli import main
from demo_lint.config import Settings
from demo_lint.core.faults import parse_faults
from demo_lint.core.realign import idle_cut, plan_trim
from demo_lint.errors import DemoLintError
from demo_lint.io.dataset import load_meta
from demo_lint.io.json_report import report_to_dict
from demo_lint.pipeline import TRIM_MANIFEST, idle_from_report, inject, lint, trim_idle
from demo_lint.types import Verdict

from .conftest import tree_hash

SETTINGS = Settings.load(workers=4, backend="python", thumbnails=False)
FPS = 30.0


def test_idle_cut_keeps_a_margin() -> None:
    assert idle_cut(60, 15) == 45
    assert idle_cut(10, 15) == 0


def test_trim_moves_every_camera_with_the_data() -> None:
    seg = {"a": (5.0, 5.0 + 100 / FPS), "b": (2.0, 2.0 + 100 / FPS)}
    p = plan_trim(0, 100, seg, 30, 10, FPS)
    assert (p.head, p.tail) == (30, 10)
    assert p.videos["a"] == pytest.approx((5.0 + 30 / FPS, 5.0 + 90 / FPS))
    assert p.videos["b"] == pytest.approx((2.0 + 30 / FPS, 2.0 + 90 / FPS))


def test_nothing_to_trim_and_all_idle_episodes_are_left_alone() -> None:
    seg = {"a": (0.0, 100 / FPS)}
    assert not plan_trim(0, 100, seg, 0, 0, FPS).changed
    p = plan_trim(0, 100, seg, 90, 10, FPS)
    assert p.skipped and not p.changed


def test_trim_idle_removes_l005_and_keeps_everything_else(
    multi_dataset: Path, tmp_path: Path
) -> None:
    idle = tmp_path / "idle"
    inject(multi_dataset, idle, parse_faults("idle:2s"), per_fault=3, seed=4)
    data = report_to_dict(lint(idle, SETTINGS))
    flagged = idle_from_report(data)
    assert len(flagged) >= 3

    src_hash = tree_hash(idle)
    out = tmp_path / "trimmed"
    m = trim_idle(idle, out, data, keep_s=0.5)
    assert tree_hash(idle) == src_hash, "the source must not change"
    assert (out / TRIM_MANIFEST).is_file()
    cut = sum(e["trim_head"] + e["trim_tail"] for e in m["episodes"])
    assert cut > 0 and m["frames_after"] == m["frames_before"] - cut
    for mp4 in idle.rglob("*.mp4"):
        assert (out / mp4.relative_to(idle)).read_bytes() == mp4.read_bytes()

    after = lint(out, SETTINGS)
    assert after.flagged_episodes("L005") == []
    assert after.flagged_episodes("L003") == []
    assert after.dataset_verdicts["L013"] == Verdict.PASS
    lengths = {e.episode_index: e.length for e in load_meta(out).episodes}
    for e in m["episodes"]:
        before = next(x for x in data["episodes"] if x["episode_index"] == e["episode"])
        assert lengths[e["episode"]] == before["length"] - e["trim_head"] - e["trim_tail"]


def test_trim_refuses_a_report_of_another_dataset(multi_dataset: Path, tmp_path: Path) -> None:
    idle = tmp_path / "idle"
    inject(multi_dataset, idle, parse_faults("idle:2s"), per_fault=2, seed=4)
    data = report_to_dict(lint(idle, SETTINGS))
    trimmed = tmp_path / "trimmed"
    trim_idle(idle, trimmed, data)
    with pytest.raises(DemoLintError, match="does not match"):
        trim_idle(trimmed, tmp_path / "again", data)


def test_cli_trim_dry_run_then_write(
    multi_dataset: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idle = tmp_path / "idle"
    inject(multi_dataset, idle, parse_faults("idle:2s"), per_fault=2, seed=4)
    report = tmp_path / "report.json"
    assert main(["check", str(idle), "--json", str(report), "--quiet", "--no-thumbnails"]) == 0
    out = tmp_path / "o"
    base = ["trim", str(idle), "--report", str(report), "--out", str(out), "--keep-s", "0.3"]
    assert main([*base, "--dry-run"]) == 0
    assert "episode(s) trimmed" in capsys.readouterr().out and not out.exists()
    assert main(base) == 0
    assert json.loads((out / TRIM_MANIFEST).read_text())["keep_s"] == 0.3
