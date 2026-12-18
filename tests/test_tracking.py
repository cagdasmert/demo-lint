from __future__ import annotations

from pathlib import Path

import numpy as np

from demo_lint.config import Settings
from demo_lint.core.faults import FaultSpec, apply_fault, expected_checks
from demo_lint.core.tracking import arm_columns, estimate_tracking, judge_tracking
from demo_lint.pipeline import inject, lint
from demo_lint.types import Thresholds

TH = Thresholds()


def _follower(n: int = 300, lag: int = 4, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Smooth random action (T, 3); the state is the action `lag` frames later plus noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n + lag)
    action = np.stack(
        [np.sin(t / (9 + 3 * j) + rng.uniform(0, 6)) * (30 + 10 * j) for j in range(3)], axis=1
    )
    state = action[:n] + rng.normal(0, 0.2, (n, 3))
    return state, action[lag:]


def _estimate(state: np.ndarray, action: np.ndarray):  # type: ignore[no-untyped-def]
    scale = np.full(state.shape[1], 100.0)
    return estimate_tracking(
        state, action, scale, scale, [0, 1, 2], min_lag=-15, max_lag=30, min_peak=0.5
    )


def test_follower_lag_and_residual_are_measured() -> None:
    state, action = _follower(lag=4)
    t = _estimate(state, action)
    assert t is not None and t.confident
    assert abs(t.lag_frames - 4) < 0.3
    assert t.residual.shape == (3,) and float(t.residual.max()) < 0.01


def test_too_short_or_still_episodes() -> None:
    state, action = _follower(n=40)
    assert _estimate(state, action) is None
    still = np.zeros((200, 3))
    t = _estimate(still, still)
    assert t is not None and not t.confident


def test_judgement_flags_lag_and_residual() -> None:
    state, action = _follower(lag=4)
    late = _estimate(state, np.concatenate([action[3:], np.repeat(action[-1:], 3, 0)]))
    biased = _estimate(state, action + np.array([0.0, 8.0, 0.0]))
    assert late is not None and biased is not None
    typical = np.full(3, 0.003)
    kw = {"lag_floor": 1.5, "robust_z": 5.0, "residual_ratio": 3.0, "residual_floor": 0.03}
    j = judge_tracking(late, 4.0, 0.1, typical, **kw)
    assert j.lag_flag and abs(j.lag_deviation - 3) < 0.3 and not j.residual_flag
    j = judge_tracking(biased, 4.0, 0.1, typical, **kw)
    assert j.residual_flag and j.residual_joint == 1 and not j.lag_flag


def test_arm_columns_leave_out_the_gripper() -> None:
    assert arm_columns(["a.pos", "b.pos", "gripper.pos"], 3) == [0, 1]
    assert arm_columns(None, 2) == [0, 1]


def test_lag_and_bias_faults() -> None:
    state, action = _follower()
    cols = {"timestamp": np.arange(300) / 30.0, "s": state, "a": action}
    lagged = apply_fault(cols, FaultSpec("lag", 3), fps=30, state_key="s", action_key="a")
    np.testing.assert_array_equal(lagged["a"][:-3], action[3:])
    np.testing.assert_array_equal(lagged["s"], state)
    scale = np.array([10.0, 20.0, 30.0])
    biased = apply_fault(
        cols, FaultSpec("bias", 0.1), fps=30, state_key="s", action_key="a", action_scale=scale
    )
    np.testing.assert_allclose(biased["a"] - action, np.broadcast_to(scale * 0.1, action.shape))
    assert expected_checks(FaultSpec("lag", 1), TH) == ()
    assert expected_checks(FaultSpec("lag", 3), TH) == ("L007",)
    assert expected_checks(FaultSpec("bias", 0.1), TH) == ("L007",)


def test_injected_lag_and_bias_are_flagged(multi_dataset: Path, tmp_path: Path) -> None:
    settings = Settings.load(thumbnails=False)
    clean = lint(multi_dataset, settings)
    assert not clean.flagged_episodes("L007")
    assert any(f.check == "L007" and "follower lag" in f.message for f in clean.dataset_findings)
    out = tmp_path / "tracking"
    m = inject(multi_dataset, out, [FaultSpec("lag", 5), FaultSpec("bias", 0.15)], per_fault=1)
    r = lint(out, settings)
    want = {e["episode"] for e in m["episodes"] if "L007" in e["expected"]}
    assert want and set(r.flagged_episodes("L007")) == want
    kinds = {f.details["kind"] for e in r.episodes for f in e.findings if f.check == "L007"}
    assert kinds == {"lag", "residual"}
