from __future__ import annotations

import numpy as np

from demo_lint.core.timestamps import find_gaps, find_non_monotonic


def test_clean_timestamps_have_no_gaps() -> None:
    ts = np.arange(100) / 30.0
    assert find_gaps(ts, 30.0).n_gaps == 0
    assert find_non_monotonic(ts).n_duplicates == 0


def test_three_frame_gap_is_found_where_it_is() -> None:
    ts = np.delete(np.arange(100) / 30.0, [50, 51])  # 3-frame gap after row 49
    r = find_gaps(ts, 30.0)
    assert r.n_gaps == 1
    assert r.first_gap_rows == (49,)
    assert abs(r.worst_gap_s - 3 / 30) < 1e-9


def test_gap_threshold_is_strict() -> None:
    ts = np.array([0.0, 1 / 30, 1 / 30 + 1.5 / 30])  # exactly 1.5 periods: not a gap
    assert find_gaps(ts, 30.0).n_gaps == 0


def test_float32_rounding_is_not_a_gap() -> None:
    ts = (np.arange(10_000) / 30.0).astype(np.float32).astype(np.float64)
    assert find_gaps(ts, 30.0).n_gaps == 0
    assert find_non_monotonic(ts).n_duplicates == 0


def test_duplicates_and_backwards() -> None:
    ts = np.array([0.0, 0.1, 0.1, 0.2, 0.15, 0.3])
    r = find_non_monotonic(ts)
    assert (r.n_duplicates, r.n_backwards) == (1, 1)
    assert r.first_bad_rows == (1, 3)
