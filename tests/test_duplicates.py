from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from demo_lint.config import Settings
from demo_lint.core.duplicates import (
    DuplicatePair,
    aligned_distance,
    episode_motion,
    find_motion_duplicates,
    find_shared_segments,
    merge_pairs,
)
from demo_lint.core.faults import parse_faults
from demo_lint.io.json_report import report_to_dict
from demo_lint.pipeline import inject, lint, score

from .conftest import tree_hash


def _demo(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)[:, None]
    phase = rng.uniform(0, 2 * np.pi, size=(1, 6))
    return 0.5 + 0.4 * np.sin(2 * np.pi * t * rng.uniform(0.5, 1.5, size=(1, 6)) + phase)


def test_copy_matches_after_trim_and_noise_but_other_demos_do_not() -> None:
    a = _demo(300, 1)
    copy = a[7:] + np.random.default_rng(0).normal(0, 0.002, a[7:].shape)
    d, k = aligned_distance(a, copy, max_shift=15, min_overlap=0.8)
    assert d < 0.005 and k == 7
    other, _ = aligned_distance(a, _demo(300, 2), max_shift=15, min_overlap=0.8)
    assert other > 0.05


def test_short_overlap_does_not_count() -> None:
    a = _demo(300, 1)
    d, _ = aligned_distance(a, a[:200], max_shift=15, min_overlap=0.8)
    assert d == float("inf")


def test_motion_duplicates_point_copies_at_the_earliest_episode() -> None:
    a = _demo(200, 1)
    motions = {0: _demo(200, 5), 3: a, 7: a[2:].copy(), 9: a.copy(), 12: _demo(220, 6)}
    pairs = find_motion_duplicates(motions, eps=0.01, max_shift=15, min_overlap=0.8)
    assert [(p.original, p.copy) for p in pairs] == [(3, 7), (3, 9)]
    assert pairs[0].shift_frames == 2 and pairs[1].distance == 0.0


def test_still_episodes_are_not_compared() -> None:
    rest = np.tile(np.array([[0.1, 0.2, 0.3]]), (50, 1))
    scale = np.ones(3)
    assert episode_motion(rest, None, scale, None, min_travel=0.05) is None
    assert episode_motion(_demo(50, 1)[:, :3], None, scale, None, min_travel=0.05) is not None


def test_shared_video_segments() -> None:
    segs = {
        0: [("front", "f0.mp4", 0.0, 10.0)],
        1: [("front", "f0.mp4", 10.0, 20.0)],  # adjacent, not shared
        4: [("front", "f0.mp4", 0.2, 10.0)],  # same segment, 0.2 s trimmed
        5: [("front", "f1.mp4", 0.0, 10.0)],  # other file
    }
    pairs = find_shared_segments(segs)
    assert [(p.original, p.copy, p.camera) for p in pairs] == [(0, 4, "front")]


def test_merge_joins_motion_and_video_into_one_group() -> None:
    motion = [DuplicatePair(2, 6, 0.001, 0, None)]
    shared = [DuplicatePair(1, 2, None, 0, "front")]
    out = merge_pairs(motion, shared)
    assert [(p.original, p.copy) for p in out] == [(1, 2), (1, 6)]
    assert out[0].camera == "front" and out[1].distance is None


def test_injected_copies_are_found_exactly(multi_dataset: Path, tmp_path: Path) -> None:
    before = tree_hash(multi_dataset)
    out = tmp_path / "copied"
    m = inject(multi_dataset, out, parse_faults("copy:0,copy:4"), per_fault=2, seed=3)
    assert tree_hash(multi_dataset) == before
    entries = [e for e in m["episodes"] if e["fault"] == "copy"]
    assert all(e["original"] < e["episode"] for e in entries)
    report = lint(out, Settings.load(thumbnails=False))
    flagged = set(report.flagged_episodes("L016"))
    assert flagged == {e["episode"] for e in entries}
    by_ep = {e.episode_index: e for e in report.episodes}
    for e in entries:
        (f,) = [f for f in by_ep[e["episode"]].findings if f.check == "L016"]
        assert f.details["original_episode"] == e["original"]
        assert "state and action match" in f.message and "same video segment" in f.message
    baseline = report_to_dict(lint(multi_dataset, Settings.load(thumbnails=False)))
    sc = score(report_to_dict(report), m, baseline)
    assert (sc["L016"].tp, sc["L016"].fp, sc["L016"].fn) == (4, 0, 0)
    saved = json.loads((out / "demo_lint_faults.json").read_text())
    assert saved["episodes"] == m["episodes"]
