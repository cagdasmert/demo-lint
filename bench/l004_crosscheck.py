"""Cross-check L004 with a second lag measurement that shares no signal with it.

L004 correlates HOW MUCH the robot moves with HOW MUCH the picture changes. This script instead
reads WHERE the robot is: a regression predicts the joint positions from single frames, trained
and tested on different episodes. A picture taken L frames late shows the pose of L frames ago,
so the error of pose(image[t]) against state[t - k] is smallest at k = L.

    uv run python bench/l004_crosscheck.py DATASET_ROOT [...] --out out/crosscheck.json

Controls:
- `self`: the images are replaced by a noisy nonlinear function of state[t], so the true lag is
  0 under each dataset's real motion. Any other answer is bias of this method.
- `shifted`: the camera is delayed by a different, random 0-4 frames in every episode, which the
  per-episode estimate has to recover.
- a simulated dataset (aloha_sim), where camera and state are rendered from the same instant.

Criteria, fixed before the first run:
- the method is usable on a camera if its held-out R2 >= 0.5 and |self lag| <= 0.25 frames;
- L004's typical lag is confirmed if both methods agree within 0.5 frames;
- an L004 episode flag is confirmed if this method also puts the lag past 1 frame on the same
  side, contradicted if it puts it within 0.5 frames of zero or on the other side, and
  inconclusive in between.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from demo_lint.config import Settings
from demo_lint.core import desync
from demo_lint.io.dataset import iter_episode_data, load_meta
from demo_lint.io.video import decode_gray_segment
from demo_lint.pipeline import lint

K = 10  # lags searched: -K..K frames
FOLDS = 5
N_PCA, N_RFF, RIDGE = 64, 1200, 1e-3
MIN_R2 = 0.5


def image_features(frames: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """(N, H, W) gray -> PCA -> random Fourier features (an RBF-kernel regression). Uses no state,
    so fitting it on all episodes leaks nothing about the lag."""
    x = frames.reshape(len(frames), -1).astype(np.float32) / 255.0
    sub = x[rng.permutation(len(x))[:4000]]
    mean = sub.mean(0)
    _, _, vt = np.linalg.svd(sub - mean, full_matrices=False)
    return rff((x - mean) @ vt[:N_PCA].T, rng)


def rff(z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    a, b = (z[rng.integers(0, len(z), 2000)] for _ in range(2))
    sigma = np.median(np.linalg.norm(a - b, axis=1)) + 1e-9
    w = rng.normal(size=(z.shape[1], N_RFF)) / sigma
    phase = rng.uniform(0, 2 * np.pi, N_RFF)
    feats = np.cos(z @ w + phase) * np.sqrt(2.0 / N_RFF)
    assert np.isfinite(feats).all()
    return np.hstack([feats, np.ones((len(z), 1))])


def highpass(x: np.ndarray, win: int) -> np.ndarray:
    """x minus its centred moving mean over `win` samples, along axis 0."""
    half = win // 2
    c = np.concatenate([np.zeros((1, *x.shape[1:])), np.cumsum(x, axis=0)])
    i = np.arange(len(x))
    lo, hi = np.maximum(i - half, 0), np.minimum(i + half + 1, len(x))
    return x - (c[hi] - c[lo]) / (hi - lo).reshape(-1, *[1] * (x.ndim - 1))


def vertex(err: np.ndarray) -> float:
    """Sub-frame lag of the smallest error; nan on the search boundary."""
    i = int(np.argmin(err))
    if i in (0, err.size - 1):
        return float("nan")
    den = err[i - 1] - 2 * err[i] + err[i + 1]
    return i - K + (0.5 * (err[i - 1] - err[i + 1]) / den if den > 0 else 0.0)


def pose_lags(
    feats: list[np.ndarray], states: list[np.ndarray], fps: float, seed: int = 0
) -> dict[str, Any]:
    """Dataset lag (with a bootstrap CI over episodes) and per-episode lags.

    feats[e]: (T, F) image features, states[e]: (T, D). Every lag uses the same rows t in
    [K, T - K), so the errors are comparable across lags."""
    rng = np.random.default_rng(seed)
    n = len(feats)
    sd = np.concatenate(states).std(0)
    dims = sd > 1e-6
    mu = np.concatenate(states).mean(0)
    q = [((s - mu) / np.where(dims, sd, 1))[:, dims] for s in states]
    d = q[0].shape[1]
    x = [f[K : len(f) - K] for f in feats]
    # (rows, lags, dims): the state k frames before each picture
    y = [np.stack([s[K - k : len(s) - K - k] for k in range(-K, K + 1)], 1) for s in q]
    fold = rng.permutation(n) % FOLDS
    err = np.zeros((n, 2 * K + 1, d))  # dataset curve: one model per lag
    preds: list[np.ndarray] = [np.empty(0)] * n  # predictions of every lag's model
    for f in range(FOLDS):
        tr = [i for i in range(n) if fold[i] != f]
        gram = sum(x[i].T @ x[i] for i in tr)
        rhs = sum(x[i].T @ y[i].reshape(len(y[i]), -1) for i in tr)
        assert np.isfinite(gram).all() and np.isfinite(rhs).all()
        rows = sum(len(x[i]) for i in tr)
        w = np.linalg.solve(gram + RIDGE * rows / N_RFF * np.eye(len(gram)), rhs)
        for i in np.flatnonzero(fold == f):
            preds[i] = (x[i] @ w).reshape(y[i].shape)
            err[i] = ((preds[i] - y[i]) ** 2).mean(0)
    weight = np.array([len(a) for a in x], float)
    mse = np.average(err, axis=0, weights=weight)  # (lags, dims), in units of joint variance
    r2 = 1 - mse.min(0)
    use = r2 >= MIN_R2
    win = round(fps)  # slow prediction error says nothing about timing: compare 1 s high-passed
    if not use.any():
        return {"r2": float(r2.max()), "lag": None}
    hp = [highpass(a[:, :, use], win) for a in preds]
    hy = [highpass(a[:, :, use], win) for a in y]
    # per episode and lag: <pred, state>, |pred|^2, |state|^2; sums pool them over episodes
    dot = np.stack([
        [(a * b).sum((0, 2)), (a * a).sum((0, 2)), (b * b).sum((0, 2))]
        for a, b in zip(hp, hy, strict=True)
    ])  # fmt: skip

    def mismatch(rows: np.ndarray) -> np.ndarray:
        ab, aa, bb = dot[rows].sum(0)
        return 1 - ab / np.sqrt(aa * bb + 1e-12)

    curve = mismatch(np.arange(n))
    lag = vertex(curve)
    boot = [vertex(mismatch(rng.integers(0, n, n))) for _ in range(500)]
    # per episode: read poses with the best dataset model, trained on other episodes. Its
    # predictions estimate state[t - best], so the episode's own minimum is its own lag.
    episodes = []
    best = int(np.argmin(curve))
    for a, b in zip(hp, hy, strict=True):
        m = a[:, best : best + 1]
        den = np.sqrt((m * m).sum() * (b * b).sum((0, 2)) + 1e-12)
        episodes.append(vertex(1 - (m * b).sum((0, 2)) / den))
    return {
        "r2": float(r2[use].mean()),
        "joints": f"{int(use.sum())}/{d}",
        "lag": lag,
        "ci": [float(v) for v in np.nanpercentile(boot, [2.5, 97.5])],
        "episodes": episodes,
    }


def check_camera(frames: list[np.ndarray], states: list[np.ndarray], fps: float) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    cuts = np.cumsum([len(f) for f in frames])[:-1]
    feats = np.split(image_features(np.concatenate(frames), rng), cuts)
    pose = pose_lags(feats, states, fps)

    # control 1: pictures with a known lag of 0
    allq = np.concatenate(states)
    z = (allq - allq.mean(0)) / np.where(allq.std(0) > 1e-6, allq.std(0), 1)
    mix = np.tanh(z @ rng.normal(size=(z.shape[1], N_PCA)) / 2)
    mix += 0.3 * rng.normal(size=mix.shape)
    self_lag = pose_lags(list(np.split(rff(mix, rng), cuts)), states, fps)

    # control 2: a different extra delay per episode
    extra = rng.integers(0, 5, len(feats))
    delayed = [f[: len(f) - s] for f, s in zip(feats, extra, strict=True)]
    shifted = pose_lags(delayed, [s[e:] for s, e in zip(states, extra, strict=True)], fps)

    return {"pose": pose, "self": self_lag, "shifted": shifted, "extra": extra.tolist()}


def summarize(name: str, cam: str, r: dict[str, Any]) -> dict[str, Any]:
    pose, l4 = r["pose"], np.array(r["l004"])
    out: dict[str, Any] = {"dataset": name, "camera": cam, "r2": pose["r2"]}
    ok = l4[np.isfinite(l4)]
    out["l004_typical"] = desync.lag_mode(ok) if ok.size else None
    if pose["lag"] is None:
        return out | {"usable": False}
    self_lag = r["self"]["lag"]
    out |= {"joints": pose["joints"], "pose_lag": pose["lag"], "ci": pose["ci"], "self": self_lag}
    out["usable"] = self_lag is not None and bool(abs(self_lag) <= 0.25)
    ep = np.array(pose["episodes"])
    if r["shifted"]["lag"] is not None:
        got = np.array(r["shifted"]["episodes"]) - ep
        fin = np.isfinite(got)
        out["shift_mae"] = float(np.abs(got - np.array(r["extra"]))[fin].mean())
    both = np.isfinite(l4) & np.isfinite(ep)
    out["episode_abs_diff_median"] = float(np.median(np.abs(l4 - ep)[both])) if both.any() else None
    same = ep * np.sign(l4)
    past = np.isfinite(l4) & (np.abs(l4) > 1)  # every lag past 1 frame, before any other rule
    for key, sel in {"past_1": past, "flag": np.array(r["l004_flag"])}.items():
        sel = sel & np.isfinite(l4)
        out[key] = {
            "n": int(sel.sum()),
            "confirmed": int((sel & (same > 1)).sum()),
            "contradicted": int((sel & (same < 0.5)).sum()),
        }
    return out


def main() -> None:
    # numpy 2.x on macOS (Accelerate) warns falsely in matmul; finiteness is asserted instead
    np.seterr(divide="ignore", over="ignore", invalid="ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    settings = Settings.load(thumbnails=False)
    rows, raw = [], {}
    for root in args.datasets:
        meta = load_meta(root)
        results = {e.episode_index: e for e in lint(root, settings).episodes}
        data = list(iter_episode_data(meta))
        for cam in meta.video_keys:
            frames, states, lags, flags = [], [], [], []
            for em, d in zip(meta.episodes, data, strict=True):
                g = decode_gray_segment(em.videos[cam], meta.fps).frames
                n = min(len(g), len(d.state))
                if n >= 4 * K + 8:
                    frames.append(g[:n])
                    states.append(d.state[:n])
                    res = results[em.episode_index]
                    est = res.lags[cam]
                    lags.append(est.lag_frames if est.confident else float("nan"))
                    flags.append(any(f.check == "L004" and f.camera == cam for f in res.findings))
            r = check_camera(frames, states, meta.fps) | {"l004": lags, "l004_flag": flags}
            rows.append(summarize(root.name, cam, r))
            raw[f"{root.name}/{cam}"] = r
            print(json.dumps(rows[-1]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": rows, "raw": raw}))


if __name__ == "__main__":
    main()
