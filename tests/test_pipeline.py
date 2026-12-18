from __future__ import annotations

import json
from pathlib import Path

import pytest

from demo_lint.cli import main
from demo_lint.config import Settings
from demo_lint.core.faults import parse_faults
from demo_lint.io.json_report import SCHEMA_VERSION, report_to_dict
from demo_lint.pipeline import MANIFEST_NAME, inject, lint, score
from demo_lint.types import Verdict

from .conftest import tree_hash

SETTINGS = Settings.load(workers=4, backend="python", thumbnails=False)


def test_clean_dataset_passes_everything(small_dataset: Path) -> None:
    r = lint(small_dataset, SETTINGS)
    # only L020's info line: which policies train on it (Pi0.5 lacks q01/q99 stats)
    assert [(f.check, f.severity.value) for f in r.findings] == [("L020", "info")]
    assert all(
        # L019 needs a URDF; L007 needs >= 5 episodes to know the typical follower lag
        v == {"L019": Verdict.SKIP, "L007": Verdict.UNKNOWN}.get(c, Verdict.PASS)
        for e in r.episodes
        for c, v in e.verdicts.items()
    )
    assert r.dataset_verdicts["L013"] == Verdict.PASS


def test_l001_flags_exactly_the_episode_with_a_3_frame_gap(
    small_dataset: Path, tmp_path: Path
) -> None:
    out = tmp_path / "gap"
    m = inject(small_dataset, out, parse_faults("drop:2"), per_fault=1, seed=3)
    r = lint(out, SETTINGS)
    target = m["episodes"][0]["episode"]
    assert r.flagged_episodes("L001") == [target]
    gap = next(f for f in r.findings if f.check == "L001")
    assert gap.details["worst_gap_ms"] == pytest.approx(100.0, abs=0.1)


def test_injected_faults_are_found_and_source_is_untouched(
    multi_dataset: Path, tmp_path: Path
) -> None:
    before = tree_hash(multi_dataset)
    out = tmp_path / "corrupt"
    manifest = inject(
        multi_dataset,
        out,
        parse_faults("shift:3,drop:2,dup:2,idle:2s,freeze:0.8s,stale:0.2"),
        per_fault=2,
        seed=0,
    )
    assert tree_hash(multi_dataset) == before  # NFR-3
    report = report_to_dict(lint(out, SETTINGS))
    baseline = report_to_dict(lint(multi_dataset, SETTINGS))
    scores = score(report, manifest, baseline)
    for check, sc in scores.items():
        assert sc.fp == 0 and sc.fn == 0, (check, sc)
    assert scores["L004"].tp == 2 and scores["L013"].tp == 1


def test_report_json_schema(small_dataset: Path) -> None:
    d = report_to_dict(lint(small_dataset, SETTINGS))
    assert d["schema_version"] == SCHEMA_VERSION
    assert set(d) == {
        "schema_version",
        "tool",
        "dataset",
        "thresholds",
        "summary",
        "findings",
        "episodes",
    }
    assert set(d["episodes"][0]["verdicts"]) == {
        "L001",
        "L002",
        "L003",
        "L004",
        "L005",
        "L006",
        "L007",
        "L015",
        "L016",
        "L017",
        "L018",
        "L019",
    }
    json.dumps(d)


def test_cli_fail_on_exit_codes(small_dataset: Path, tmp_path: Path) -> None:
    assert main(["check", str(small_dataset), "--fail-on", "error", "--quiet"]) == 0
    out = tmp_path / "bad"
    inject(small_dataset, out, parse_faults("dup:3"), per_fault=1)
    assert main(["check", str(out), "--fail-on", "error", "--quiet"]) == 1
    assert main(["check", str(out), "--quiet"]) == 0
    assert main(["check", str(tmp_path / "nope")]) == 2
    assert (out / MANIFEST_NAME).is_file()


def test_inject_refuses_to_overwrite(small_dataset: Path) -> None:
    from demo_lint.errors import DemoLintError

    with pytest.raises(DemoLintError):
        inject(small_dataset, small_dataset, parse_faults("drop:2"), per_fault=1)
