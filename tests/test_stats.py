from __future__ import annotations

import numpy as np

from demo_lint.core.stats import RunningStats, compare_stats


def test_running_stats_match_numpy() -> None:
    rng = np.random.default_rng(0)
    parts = [rng.normal(5, 2, (int(n), 3)) for n in rng.integers(1, 200, 20)]
    rs = RunningStats()
    for p in parts:
        rs.update(p)
    x = np.concatenate(parts)
    st = rs.finalize()
    np.testing.assert_allclose(st["mean"], x.mean(0), rtol=1e-12)
    np.testing.assert_allclose(st["std"], x.std(0), rtol=1e-10)
    np.testing.assert_array_equal(st["min"], x.min(0))
    assert st["count"][0] == x.shape[0]


def test_merge_equals_update() -> None:
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=(50, 2)), rng.normal(3, size=(70, 2))
    r1, r2, r3 = RunningStats(), RunningStats(), RunningStats()
    r1.update(a)
    r1.update(b)
    r2.update(a)
    r3.update(b)
    r2.merge(r3)
    np.testing.assert_allclose(r1.finalize()["std"], r2.finalize()["std"])


def test_compare_stats_tolerance_and_count() -> None:
    new = {
        "x": {
            "mean": np.array([10.0, 0.0]),
            "std": np.array([1.0, 1.0]),
            "min": np.array([0.0, -5.0]),
            "max": np.array([20.0, 5.0]),
            "count": np.array([100.0]),
        }
    }
    same = {"x": {k: v * 1.005 if k == "mean" else v for k, v in new["x"].items()}}
    assert not compare_stats(same, new).mismatches
    off = {"x": {k: v * 1.05 if k == "mean" else v for k, v in new["x"].items()}}
    m = compare_stats(off, new).mismatches
    assert [(x.stat, x.dim) for x in m] == [("mean", 0)]  # mean 0.0 * 1.05 is still 0.0
    stale = {"x": dict(new["x"], count=np.array([90.0]))}
    assert compare_stats(stale, new).count_mismatch == ("x",)
