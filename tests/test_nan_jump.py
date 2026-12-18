from __future__ import annotations

from pathlib import Path

import numpy as np

from demo_lint.config import Settings
from demo_lint.core.faults import parse_faults
from demo_lint.core.finite import fill_nonfinite, find_nonfinite, finite_range
from demo_lint.core.jumps import action_steps, find_jumps, jump_thresholds, zero_padded_tail
from demo_lint.io.json_report import report_to_dict
from demo_lint.pipeline import inject, lint, score

from .conftest import tree_hash


def test_nonfinite_cells_are_counted_per_feature() -> None:
    a = np.zeros((10, 3))
    a[4, 1] = np.nan
    a[5, 1] = np.inf
    ts = np.arange(10.0)
    out = find_nonfinite({"action": a, "timestamp": ts})
    assert len(out) == 1
    nf = out[0]
    assert (nf.feature, nf.cells, nf.rows, nf.first_row, nf.columns, nf.nan) == (
        "action",
        2,
        2,
        4,
        (1,),
        1,
    )


def test_fill_interpolates_and_keeps_finite_input() -> None:
    x = np.array([[0.0, 1.0], [np.nan, 1.0], [2.0, np.inf], [3.0, 3.0]])
    y = fill_nonfinite(x)
    assert np.allclose(y, [[0, 1], [1, 1], [2, 2], [3, 3]])
    clean = np.ones((3, 2))
    assert fill_nonfinite(clean) is clean or np.array_equal(fill_nonfinite(clean), clean)
    assert np.array_equal(fill_nonfinite(np.full((3, 1), np.nan)), np.zeros((3, 1)))


def test_finite_range_ignores_a_spike_and_inf_but_keeps_max_min_on_clean_data() -> None:
    x = np.linspace(0, 1, 5000)[:, None]
    assert float(finite_range(x, tail=0.001, stretch=1.25)[0]) == 1.0  # max - min
    x[100, 0] = 50.0
    x[200, 0] = np.inf
    assert abs(float(finite_range(x, tail=0.001, stretch=1.25)[0]) - 1.0) < 0.01


def test_spike_is_one_event_and_fast_motion_is_not_a_jump() -> None:
    t = np.linspace(0, 1, 300)
    a = np.stack([np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)], axis=1)
    scale = np.full(2, 2.0)
    steps = action_steps(a, scale)
    limits = jump_thresholds([steps], quantile=0.99, ratio=6.0, floor=0.1, min_steps=100)
    assert limits is not None
    assert find_jumps(steps, limits) == []
    a[150, 1] += 0.8  # 40% of the range for one frame, then back
    found = find_jumps(action_steps(a, scale), limits)
    assert [(j.row, j.joint, j.rows) for j in found] == [(149, 1, 3)]
    assert 0.39 < found[0].step < 0.41


def test_zero_padded_last_row_is_padding_not_a_jump() -> None:
    # Open-X style: small delta actions, last row zero-filled (lerobot/tokyo_u_lsmo)
    a = np.full((50, 3), 0.002)
    a[-1] = 0.0
    assert zero_padded_tail(a)
    assert not zero_padded_tail(np.zeros((5, 3)))  # all-zero episode: not padding of a command
    b = a.copy()
    b[-1, 0] = 0.001
    assert not zero_padded_tail(b)  # one joint nonzero: a real command


def test_too_few_steps_cannot_set_a_threshold() -> None:
    steps = np.zeros((50, 2))
    assert jump_thresholds([steps], quantile=0.99, ratio=6, floor=0.1, min_steps=300) is None


def test_injected_nan_and_jumps_are_found_exactly(multi_dataset: Path, tmp_path: Path) -> None:
    before = tree_hash(multi_dataset)
    out = tmp_path / "glitched"
    m = inject(multi_dataset, out, parse_faults("nan:3,jump:0.6"), per_fault=3, seed=8)
    assert tree_hash(multi_dataset) == before
    settings = Settings.load(thumbnails=False)
    report = lint(out, settings)
    nan_eps = {e["episode"] for e in m["episodes"] if e["fault"] == "nan"}
    jump_eps = {e["episode"] for e in m["episodes"] if e["fault"] == "jump"}
    assert all(e["expected"] == ["L018"] for e in m["episodes"] if e["fault"] == "jump")
    assert set(report.flagged_episodes("L017")) == nan_eps
    assert set(report.flagged_episodes("L018")) == jump_eps
    by_ep = {e.episode_index: e for e in report.episodes}
    for e in m["episodes"]:
        check = "L017" if e["fault"] == "nan" else "L018"
        (f,) = [f for f in by_ep[e["episode"]].findings if f.check == check]
        assert abs(float(f.details["start_s"]) - e["start_s"]) <= 1.5 / 30
    baseline = report_to_dict(lint(multi_dataset, settings))
    sc = score(report_to_dict(report), m, baseline)
    for c in ("L017", "L018"):
        assert (sc[c].tp, sc[c].fp, sc[c].fn) == (3, 0, 0)
