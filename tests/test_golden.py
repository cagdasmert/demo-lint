"""AT-2 / NFR-2: the Rust kernels agree with the Python reference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from demo_lint.config import Settings
from demo_lint.core import checks
from demo_lint.core.faults import parse_faults
from demo_lint.pipeline import inject, lint

rk = pytest.importorskip("demo_lint.core.rust_kernels", reason="demo_lint_core not built")
PY, RS = checks.python_kernels(), rk.rust_kernels()


def _signals(seed: int, n: int = 300) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    base = np.convolve(rng.random(n + 40) ** 4, np.ones(9) / 9, "same")[:n]
    return base + 0.01 * rng.random(n), np.roll(base, seed % 7 - 3) + 0.05 * rng.random(n)


@pytest.mark.parametrize("seed", range(40))
def test_lag_kernel_matches(seed: int) -> None:
    es, ev = _signals(seed)
    a = PY.estimate_lag(es, ev, max_lag=15)
    b = RS.estimate_lag(es, ev, max_lag=15)
    assert abs(a.lag_frames - b.lag_frames) < 1e-9
    assert abs(a.peak - b.peak) < 1e-9 and abs(a.prominence - b.prominence) < 1e-9
    assert a.confident == b.confident
    np.testing.assert_allclose(a.curve, b.curve, atol=1e-12)


def test_small_kernels_match() -> None:
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 255, (20, 48, 64), dtype=np.uint8)
    np.testing.assert_allclose(PY.video_motion_energy(frames), RS.video_motion_energy(frames))
    q = np.cumsum(rng.normal(size=(50, 6)), axis=0)
    sc = np.array([1.0, 2, 0, 4, 5, 6])
    np.testing.assert_allclose(PY.state_motion_energy(q, sc), RS.state_motion_energy(q, sc))
    ts = np.array([0, 0.1, 0.1, 0.5, 0.4, 0.6])
    assert PY.find_gaps(ts, 10.0) == RS.find_gaps(ts, 10.0)
    assert PY.find_non_monotonic(ts) == RS.find_non_monotonic(ts)
    hold = np.concatenate([np.zeros((30, 6)), q, np.zeros((25, 6)) + q[-1]])
    assert PY.idle_head_tail(hold, hold, sc, eps=0.02) == RS.idle_head_tail(
        hold, hold, sc, eps=0.02
    )
    s = hold.copy()
    s[40:70] = s[40]
    kw = dict(min_frames=16, response_frames=6)
    assert PY.find_freezes(s, hold, sc, **kw) == RS.find_freezes(s, hold, sc, **kw)  # type: ignore[arg-type]


def test_pipeline_backends_agree_on_injected_set(multi_dataset: Path, tmp_path: Path) -> None:
    out = tmp_path / "golden"
    inject(
        multi_dataset,
        out,
        parse_faults("shift:3,drop:2,dup:2,idle:2s,freeze:0.8s,stale:0.2"),
        per_fault=2,
        seed=11,
    )
    a = lint(out, Settings.load(backend="python", thumbnails=False, workers=4))
    b = lint(out, Settings.load(backend="rust", thumbnails=False, workers=4))
    assert b.backend == "rust"
    for ea, eb in zip(a.episodes, b.episodes, strict=True):
        assert ea.verdicts == eb.verdicts
        for cam in ea.lags:
            assert abs(ea.lags[cam].lag_frames - eb.lags[cam].lag_frames) < 0.1
    assert [f.message for f in a.findings] == [f.message for f in b.findings]
