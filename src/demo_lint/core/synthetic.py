"""Synthetic teleoperation episodes: smooth joint trajectories with pauses, and a rendered video
of a planar arm driven by those joints, so video motion tracks state motion by construction.

Depends on: numpy. Used for test fixtures and the injected-corruption benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from demo_lint.types import FloatArray, GrayU8

JOINT_NAMES = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)


@dataclass(frozen=True, slots=True)
class SyntheticEpisode:
    state: FloatArray  # (T, 6) follower joints, degrees (gripper 0..100)
    action: FloatArray  # (T, 6) leader joints; the follower tracks it with a 2-frame delay
    frames: GrayU8  # (T, H, W)


def trajectory(n: int, fps: float, rng: np.random.Generator, *, idle_s: float = 0.3) -> FloatArray:
    """(n, 6) leader trajectory: a few smooth point-to-point moves separated by short pauses."""
    lo = np.array([-60.0, -90.0, 10.0, 30.0, -90.0, 0.0])
    hi = np.array([60.0, 0.0, 95.0, 95.0, -20.0, 60.0])
    q = np.empty((n, 6))
    t = 0
    cur = rng.uniform(lo, hi)
    head = int(idle_s * fps)
    q[: min(head, n)] = cur
    t = head
    while t < n:
        move = int(rng.uniform(0.6, 1.4) * fps)
        pause = int(rng.uniform(0.1, 0.4) * fps)
        nxt = rng.uniform(lo, hi)
        s = np.linspace(0.0, 1.0, move)
        ease = (1 - np.cos(np.pi * s)) / 2  # smooth start/stop
        seg = cur + (nxt - cur) * ease[:, None]
        take = min(move, n - t)
        q[t : t + take] = seg[:take]
        t += take
        take = min(pause, n - t)
        q[t : t + take] = nxt
        t += take
        cur = nxt
    tail = int(idle_s * fps)
    if tail and n > tail:
        q[-tail:] = q[-tail - 1]
    return q


def follower(
    action: FloatArray, *, delay: int = 2, noise: float = 0.05, seed: int = 0
) -> FloatArray:
    """Follower state: the leader delayed by `delay` frames, quantized like a servo encoder."""
    rng = np.random.default_rng(seed)
    st = (
        np.concatenate([np.repeat(action[:1], delay, axis=0), action[:-delay]]) if delay else action
    )
    st = st + rng.normal(0.0, noise, st.shape)
    tick = 360.0 / 4096.0
    return np.round(st / tick) * tick


def render(state: FloatArray, *, width: int = 160, height: int = 120, seed: int = 0) -> GrayU8:
    """Render a 3-link planar arm (pan shifts the base, lift/elbow/wrist bend links, gripper
    opens a pair of fingers) on a fixed textured background. state: (T, 6) -> (T, H, W) uint8."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    bg = (90 + 25 * rng.random((height // 8 + 1, width // 8 + 1))).repeat(8, 0).repeat(8, 1)
    bg = bg[:height, :width].astype(np.float32)
    frames = np.empty((state.shape[0], height, width), dtype=np.uint8)
    links = np.array([0.30, 0.25, 0.12]) * height
    for t, q in enumerate(state):
        img = bg.copy()
        base = np.array([width / 2 + q[0] / 60.0 * width * 0.25, height * 0.9])
        ang = np.deg2rad(-90.0 + np.cumsum([q[1] + 45.0, q[2] - 50.0, q[3] - 60.0]))
        pts = [base]
        for length, a in zip(links, ang, strict=True):
            pts.append(pts[-1] + length * np.array([np.cos(a), np.sin(a)]))
        for p0, p1 in zip(pts[:-1], pts[1:], strict=True):
            for s in np.linspace(0, 1, 8):
                c = p0 + (p1 - p0) * s
                img[(xx - c[0]) ** 2 + (yy - c[1]) ** 2 < 16] = 230
        tip = pts[-1]
        spread = 2 + q[5] / 100.0 * 8
        roll = np.deg2rad(q[4])
        for sgn in (-1, 1):
            c = tip + sgn * spread * np.array([np.cos(roll), np.sin(roll)])
            img[(xx - c[0]) ** 2 + (yy - c[1]) ** 2 < 6] = 30
        frames[t] = np.clip(img + rng.normal(0, 1.5, img.shape), 0, 255).astype(np.uint8)
    return frames


def episode(
    n: int, fps: float, *, seed: int, width: int = 160, height: int = 120
) -> SyntheticEpisode:
    rng = np.random.default_rng(seed)
    action = trajectory(n, fps, rng)
    state = follower(action, seed=seed)
    return SyntheticEpisode(state, action, render(state, width=width, height=height, seed=seed))
