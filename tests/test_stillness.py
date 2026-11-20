from __future__ import annotations

import numpy as np

from demo_lint.core.stillness import find_freezes, idle_head_tail

SCALE = np.ones(2) * 100.0


def _ramp(n: int) -> np.ndarray:
    return np.stack([np.linspace(0, 50, n), np.linspace(10, 60, n)], axis=1)


def test_idle_head_and_tail() -> None:
    q = np.concatenate([np.zeros((45, 2)), _ramp(60), np.full((20, 2), 50.0) + [0, 10]])
    r = idle_head_tail(q, q.copy(), SCALE, eps=0.02)
    assert 45 <= r.head_frames <= 47
    assert 20 <= r.tail_frames <= 24  # the ramp's last frames are within eps of its end


def test_jitter_below_eps_is_still_idle() -> None:
    rng = np.random.default_rng(0)
    q = np.concatenate([rng.normal(0, 0.3, (60, 2)), _ramp(60)])
    assert idle_head_tail(q, None, SCALE, eps=0.02).head_frames >= 55


def test_freeze_while_action_moves() -> None:
    a = _ramp(120)
    s = a.copy()
    s[40:70] = s[40]
    f = find_freezes(s, a, SCALE, min_frames=16)
    assert len(f) == 1 and f[0].start_row == 40 and f[0].n_frames == 30


def test_pause_is_not_a_freeze() -> None:
    a = _ramp(120)
    a[40:70] = a[40]
    assert find_freezes(a.copy(), a, SCALE, min_frames=16) == []


def test_action_spike_and_follower_response_are_not_a_freeze() -> None:
    a = np.zeros((120, 2)) + 20.0
    a[:10] = np.linspace(0, 20, 10)[:, None]  # some motion first, so the pause is mid-episode
    a[50] += 30.0  # one-frame leader glitch
    a[94:] = np.linspace(20, 40, 26)[:, None]  # leader starts moving at row 94 ...
    s = a.copy()
    s[94:] = 20.0
    s[98:] = np.linspace(20, 38, 22)[:, None]  # ... follower responds 4 frames later
    s[50] = 20.0
    assert find_freezes(s, a, SCALE, min_frames=16, response_frames=6) == []
    assert find_freezes(s, a, SCALE, min_frames=16, response_frames=0) != []
