from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from demo_lint.core.desync import (
    estimate_lag,
    judge_lag,
    state_motion_energy,
    summarize_lags,
    video_motion_energy,
)
from demo_lint.core.faults import shift_rows
from demo_lint.types import LagEstimate


def _energy(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bursts = np.zeros(n)
    for c in rng.integers(10, n - 10, 12):
        bursts += np.exp(-0.5 * ((np.arange(n) - c) / rng.uniform(2, 6)) ** 2)
    return bursts + 0.02 * rng.random(n)


@pytest.mark.parametrize("k", [-4, -2, 0, 2, 3, 5])
def test_integer_lag_recovered_with_sign(k: int) -> None:
    e = _energy(400, 0)
    es = e
    ev = shift_rows(e[:, None], -k)[:, 0]  # video energy happens k frames after state energy
    est = estimate_lag(es, ev, max_lag=15)
    assert est.confident
    assert abs(est.lag_frames - k) < 0.1


def _bumps(s: np.ndarray) -> np.ndarray:
    slow = np.maximum(0, np.sin(2 * np.pi * 0.11 * s + 1)) ** 2
    return np.maximum(0, np.sin(2 * np.pi * 0.37 * s)) ** 3 + 0.5 * slow


def test_subframe_lag_by_interpolation() -> None:
    t = np.arange(600) / 30.0
    est = estimate_lag(_bumps(t), _bumps(t - 1.5 / 30.0), max_lag=15)
    assert abs(est.lag_frames - 1.5) < 0.25


def test_no_motion_is_unknown_not_pass() -> None:
    rng = np.random.default_rng(3)
    est = estimate_lag(rng.random(300), rng.random(300), max_lag=15)
    assert not est.confident


def test_motion_energy_shapes() -> None:
    frames = np.zeros((5, 48, 64), np.uint8)
    frames[3] = 10
    ev = video_motion_energy(frames)
    np.testing.assert_allclose(ev, [0, 0, 10, 10])
    q = np.cumsum(np.ones((6, 2)), axis=0)
    np.testing.assert_allclose(state_motion_energy(q, np.array([1.0, 1.0])), np.sqrt(2))


def test_a_few_late_episodes_do_not_make_the_offset_systematic() -> None:
    # a camera ~1 frame late plus 4 shifted episodes: median 1.15, half still within 1 frame
    lags = [0.0, 0.3, 0.5, 0.7, 0.9, 1.0, 1.3, 1.5, 4.0, 4.2, 4.4, 4.5]
    s = summarize_lags(lags, max_lag_frames=1.0, min_confident=5)
    assert s.median_frames > 1.0 and not s.systematic
    assert s.mode_frames < 1.5  # the late cluster does not become the typical lag


def _est(lag: float) -> LagEstimate:
    return LagEstimate(lag, 0.8, 0.5, True, np.zeros(1), np.zeros(1))


KW = dict(max_lag_frames=1.0, robust_z=3.0, mad_floor_frames=0.25, min_confident=5)


def test_systematic_offset_flags_but_explains() -> None:
    s = summarize_lags([5.0, 5.1, 4.9, 5.2, 4.8, 5.0], max_lag_frames=1.0, min_confident=5)
    assert s.systematic and abs(s.mode_frames - 5.0) < 0.1
    j = judge_lag(_est(5.1), s, **KW)  # type: ignore[arg-type]
    assert j.flagged and j.explained  # off by 5 frames, like every other episode
    j = judge_lag(_est(8.0), s, **KW)  # type: ignore[arg-type]
    assert j.flagged and not j.explained  # worse than the camera's usual offset


def test_verdict_does_not_depend_on_other_episodes() -> None:
    a = summarize_lags([0.1, 0.2, -0.1, 0.3, 0.0, 0.2], max_lag_frames=1.0, min_confident=5)
    b = summarize_lags([0.1, 0.2, -0.1, 0.3, 3.0, 3.2], max_lag_frames=1.0, min_confident=5)
    for lag in (0.9, -0.95, 1.2):
        ja = judge_lag(_est(lag), a, **KW)  # type: ignore[arg-type]
        jb = judge_lag(_est(lag), b, **KW)  # type: ignore[arg-type]
        assert ja.flagged == jb.flagged == (abs(lag) > 1.0)


def _two_peak_estimate(near: float, far: float) -> LagEstimate:
    """NCC curve over -15..15 with a peak at 0 (height near) and one at +9 (height far)."""
    lags = np.arange(-15, 16, dtype=np.float64)
    curve = (
        0.1 + near * np.exp(-0.5 * (lags / 1.5) ** 2) + far * np.exp(-0.5 * ((lags - 9) / 1.5) ** 2)
    )
    i = int(np.argmax(curve))
    return LagEstimate(float(lags[i]), float(curve[i]), 0.0, True, lags, curve)


def test_closer_rival_gap_measures_the_lead_over_a_peak_nearer_zero() -> None:
    from demo_lint.core.desync import closer_rival_gap

    est = _two_peak_estimate(0.45, 0.49)
    assert est.lag_frames == 9.0
    gap = closer_rival_gap(est)
    assert gap is not None and 0.03 < gap < 0.05
    assert closer_rival_gap(_two_peak_estimate(0.0, 0.6)) is None  # one peak only
    near_wins = _two_peak_estimate(0.6, 0.3)
    assert near_wins.lag_frames == 0.0 and closer_rival_gap(near_wins) is None


def _noisy_pair(shift: int, noise: float, seed: int, n: int = 240) -> tuple[np.ndarray, np.ndarray]:
    """Slow motion energy and a copy `shift` frames late, with independent noise."""
    rng = np.random.default_rng(seed)
    base = np.convolve(rng.normal(size=n + 40), np.hanning(21), mode="same")
    es = base[20 : 20 + n] + noise * rng.normal(size=n)
    ev = base[20 - shift : 20 - shift + n] + noise * rng.normal(size=n)
    return es, ev


def test_resampled_lags_are_tight_for_a_clear_shift_and_deterministic() -> None:
    from demo_lint.core.desync import lag_support, resample_lags

    es, ev = _noisy_pair(4, 0.2, seed=1)
    boot = resample_lags(es, ev, max_lag=15)
    assert boot.shape == (200,)
    assert np.array_equal(boot, resample_lags(es, ev, max_lag=15))
    est = dataclasses.replace(estimate_lag(es, ev, max_lag=15), resampled=boot)
    assert lag_support(est, reference=0.0, max_lag_frames=1.0) > 0.95
    assert lag_support(est, reference=4.0, max_lag_frames=1.0) < 0.2


def test_a_lag_most_resamples_do_not_repeat_is_unknown_not_a_flag() -> None:
    summary = summarize_lags([0.1, 0.0, -0.1, 0.2, 0.1, 0.0], max_lag_frames=1.0, min_confident=5)
    half = np.array([0.0] * 100 + [3.0] * 100)
    weak = dataclasses.replace(_est(2.5), resampled=half)
    j = judge_lag(weak, summary, **KW, min_support=0.8)  # type: ignore[arg-type]
    assert j.unknown and not j.flagged and j.support == 0.5
    strong = dataclasses.replace(_est(2.5), resampled=np.full(200, 3.0))
    j = judge_lag(strong, summary, **KW, min_support=0.8)  # type: ignore[arg-type]
    assert j.flagged and j.support == 1.0


def test_a_systematic_offset_needs_no_support_from_the_single_episode() -> None:
    summary = summarize_lags([2.5, 2.4, 2.6, 2.5, 2.3, 2.7], max_lag_frames=1.0, min_confident=5)
    est = dataclasses.replace(_est(2.5), resampled=np.array([0.0] * 100 + [3.0] * 100))
    j = judge_lag(est, summary, **KW, min_support=0.8)  # type: ignore[arg-type]
    assert j.flagged and j.explained
