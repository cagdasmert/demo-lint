from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from demo_lint.cli import main
from demo_lint.config import Settings
from demo_lint.core.faults import parse_faults
from demo_lint.core.realign import plan_episode, round_shifts, trim_rows
from demo_lint.errors import DemoLintError
from demo_lint.io.dataset import load_meta
from demo_lint.io.json_report import report_to_dict
from demo_lint.pipeline import REALIGN_MANIFEST, inject, lint, offsets_from_report, realign
from demo_lint.types import Verdict

from .conftest import tree_hash

SETTINGS = Settings.load(workers=4, backend="python", thumbnails=False)
FPS = 30.0


def test_round_shifts_keeps_whole_frame_offsets_only() -> None:
    assert round_shifts({"a": 1.9, "b": 0.4, "c": -2.6}) == {"a": 2, "c": -3}


def test_late_video_moves_segment_start_and_trims_the_tail() -> None:
    seg = {"cam": (10.0, 10.0 + 100 / FPS), "other": (10.0, 10.0 + 100 / FPS)}
    p = plan_episode(0, 100, seg, {"cam": 2}, FPS)
    assert (p.head, p.tail) == (0, 2)
    assert p.videos["cam"][0] == pytest.approx(10.0 + 2 / FPS)
    assert p.videos["other"][0] == pytest.approx(10.0)
    # last row reads the segment's last frame, never the next episode's first
    last = p.videos["cam"][0] + (100 - p.tail - 1) / FPS
    assert last == pytest.approx(10.0 + 99 / FPS)


def test_early_video_trims_the_head_and_every_camera_follows() -> None:
    seg = {"cam": (0.0, 100 / FPS), "other": (0.0, 100 / FPS)}
    p = plan_episode(0, 100, seg, {"cam": -3}, FPS)
    assert (p.head, p.tail) == (3, 0)
    assert p.videos["cam"][0] == pytest.approx(0.0)
    assert p.videos["other"][0] == pytest.approx(3 / FPS)


def test_short_video_segment_trims_enough_rows() -> None:
    # one video frame fewer than data rows (an L003-sized mismatch) needs one more trimmed row
    p = plan_episode(0, 100, {"cam": (0.0, 99 / FPS)}, {"cam": 2}, FPS)
    assert p.tail == 3


def test_stub_episode_is_left_alone() -> None:
    p = plan_episode(4, 2, {"cam": (0.0, 2 / FPS)}, {"cam": 2}, FPS)
    assert p.skipped and not p.changed


def test_trim_rows_rebases_timestamps() -> None:
    cols = {"timestamp": np.arange(10) / FPS, "x": np.arange(10.0)}
    out = trim_rows(cols, 2, 3, FPS)
    assert out["x"].tolist() == [2.0, 3.0, 4.0, 5.0, 6.0]
    assert out["timestamp"][0] == pytest.approx(0.0)
    assert np.allclose(np.diff(out["timestamp"]), 1 / FPS)


def test_realign_removes_an_injected_systematic_lag(multi_dataset: Path, tmp_path: Path) -> None:
    lagged = tmp_path / "lagged"
    n_eps = len(load_meta(multi_dataset).episodes)
    inject(multi_dataset, lagged, parse_faults("shift:3"), per_fault=n_eps, seed=0)
    before = report_to_dict(lint(lagged, SETTINGS))
    offsets = offsets_from_report(before)
    assert set(offsets) == set(load_meta(lagged).video_keys)
    assert all(round(v) == 3 for v in offsets.values())

    src_hash = tree_hash(lagged)
    out = tmp_path / "realigned"
    manifest = realign(lagged, out, offsets)
    assert tree_hash(lagged) == src_hash, "the source must not change"
    assert {c["shift_frames"] for c in manifest["cameras"].values()} == {3}
    assert manifest["frames_after"] == manifest["frames_before"] - 3 * n_eps
    assert (out / REALIGN_MANIFEST).is_file()
    # video files are copied unchanged: only metadata moves
    for mp4 in lagged.rglob("*.mp4"):
        assert (out / mp4.relative_to(lagged)).read_bytes() == mp4.read_bytes()

    after = lint(out, SETTINGS)
    assert after.flagged_episodes("L004") == []
    assert after.flagged_episodes("L003") == []
    assert after.dataset_verdicts["L013"] == Verdict.PASS
    lags = [est.lag_frames for e in after.episodes for est in e.lags.values() if est.confident]
    assert lags and max(abs(x) for x in lags) <= 1.0


def test_realign_refuses_unknown_camera(small_dataset: Path, tmp_path: Path) -> None:
    with pytest.raises(DemoLintError):
        realign(small_dataset, tmp_path / "o", {"observation.images.nope": 2.0})


def test_cli_realign_dry_run_with_manual_offset(
    small_dataset: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "o"
    args = ["realign", str(small_dataset), "--out", str(out), "--offset", "front=2", "--dry-run"]
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "shift +2 frames" in text and "tail 2 per episode" in text
    assert not out.exists()
    assert main(["realign", str(small_dataset), "--out", str(out), "--offset", "front=2"]) == 0
    m = json.loads((out / REALIGN_MANIFEST).read_text())
    assert m["cameras"]["observation.images.front"]["shift_frames"] == 2
    assert main(["realign", str(small_dataset), "--out", str(out), "--offset", "rear=2"]) == 2
