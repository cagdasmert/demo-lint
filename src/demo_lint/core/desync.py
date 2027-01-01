"""L004 camera <-> state desync by cross-correlating motion energy.

Depends on: numpy. This is the Python reference ("oracle") implementation; the Rust core in
rust/ implements the same arithmetic and is golden-tested against it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from demo_lint.types import FloatArray, GrayU8, LagEstimate


def video_motion_energy(frames: GrayU8) -> FloatArray:
    """E_v(t) = mean |I_t - I_{t-1}| over pixels. frames: (N, H, W) uint8 -> (N-1,) float64."""
    if frames.shape[0] < 2:
        return np.zeros(0)
    f = frames.astype(np.int16)
    out: FloatArray = np.abs(np.diff(f, axis=0)).mean(axis=(1, 2)).astype(np.float64)
    return out


def state_motion_energy(state: FloatArray, scale: FloatArray) -> FloatArray:
    """E_s(t) = ||(q(t) - q(t-1)) / scale||. state: (T, D), scale: (D,) joint ranges -> (T-1,)."""
    if state.shape[0] < 2:
        return np.zeros(0)
    safe = np.where(scale > 0, scale, 1.0)
    return np.asarray(np.linalg.norm(np.diff(state, axis=0) / safe, axis=1), dtype=np.float64)


def robust_normalize(x: FloatArray, *, clip: float = 6.0) -> FloatArray:
    """(x - median) / (1.4826 * MAD), clipped to [-clip, clip], then z-scored.

    Clipping keeps one-frame spikes (a freeze releasing, a compression glitch) from owning the
    correlation. Returns zeros for constant input.
    """
    if x.size == 0:
        return x.astype(np.float64)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med))) * 1.4826
    if mad <= 1e-12:
        mad = float(np.std(x))
    if mad <= 1e-12:
        return np.zeros_like(x, dtype=np.float64)
    y = np.clip((x - med) / mad, -clip, clip)
    sd = float(y.std())
    if sd <= 1e-12:
        return np.zeros_like(x, dtype=np.float64)
    return np.asarray((y - y.mean()) / sd, dtype=np.float64)


def ncc_curve(es: FloatArray, ev: FloatArray, max_lag: int) -> tuple[FloatArray, FloatArray]:
    """Pearson correlation of es[t] with ev[t + k] for k in -max_lag..max_lag.

    es, ev: (N,) and (M,) energies (already normalized or not; each overlap is re-standardized).
    Returns (lags, curve), both (2*max_lag+1,). Lags whose overlap is < 8 samples get NaN.
    """
    lags = np.arange(-max_lag, max_lag + 1, dtype=np.float64)
    curve = np.full(lags.shape, np.nan)
    n = min(es.size, ev.size)
    for i, k in enumerate(range(-max_lag, max_lag + 1)):
        if k >= 0:
            a, b = es[: n - k] if k else es[:n], ev[k:n]
        else:
            a, b = es[-k:n], ev[: n + k]
        if a.size < 8:
            continue
        a = a - a.mean()
        b = b - b.mean()
        den = float(np.sqrt((a * a).sum() * (b * b).sum()))
        curve[i] = float((a * b).sum() / den) if den > 1e-12 else 0.0
    return lags, curve


def estimate_lag(
    es: FloatArray,
    ev: FloatArray,
    *,
    max_lag: int,
    min_peak: float = 0.3,
    tie_margin: float = 0.03,
) -> LagEstimate:
    """Lag (frames, sub-frame by parabolic interpolation) maximizing NCC of state vs video energy.

    es: (N,) state motion energy, ev: (M,) video motion energy, same frame rate.
    Positive lag: the video lags the state. Local maxima within `tie_margin` of the global
    maximum are treated as tied and the one closest to zero lag wins (periodic motion produces
    near-equal side peaks; a recording is far more often in sync than 10 frames off). The
    estimate is not `confident` (-> "unknown") when the peak is below min_peak (too little
    motion to judge) or sits on the search boundary (true lag may lie outside the window).
    """
    lags, curve = ncc_curve(robust_normalize(es), robust_normalize(ev), max_lag)
    if not np.isfinite(curve).any():
        return LagEstimate(0.0, 0.0, 0.0, False, lags, np.nan_to_num(curve))
    c = np.nan_to_num(curve, nan=-1.0)
    i = _pick_peak(c, tie_margin)
    peak = float(c[i])
    offset = 0.0
    on_edge = i == 0 or i == c.size - 1
    if not on_edge:
        y0, y1, y2 = c[i - 1], c[i], c[i + 1]
        den = y0 - 2.0 * y1 + y2
        if den < 0:
            offset = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
            peak = float(y1 - 0.25 * (y0 - y2) * offset)
    prominence = peak - _competing_peak(c, i)
    confident = peak >= min_peak and not on_edge
    return LagEstimate(
        float(lags[i] + offset), peak, prominence, confident, lags, np.nan_to_num(curve)
    )


def resample_lags(
    es: FloatArray, ev: FloatArray, *, max_lag: int, resamples: int = 200, seed: int = 0
) -> FloatArray:
    """(resamples,) peak lags, in whole frames, of block-bootstrap resamples of one episode.

    The episode is cut into blocks of about `max_lag` frames (at least 6) that are drawn with
    replacement. The spread of the result is the uncertainty of `estimate_lag`: a broad or noisy
    correlation peak moves from resample to resample. Deterministic for a given seed.
    """
    es, ev = robust_normalize(es), robust_normalize(ev)
    n = min(es.size, ev.size)
    blocks = max(6, n // max(max_lag, 1))
    edges = np.linspace(0, n, blocks + 1).astype(int)
    # per block and lag: count, sums, squares and cross products, which add up across blocks
    lags = 2 * max_lag + 1
    a = np.zeros((lags, n))  # es[t], ev[t + k] and their count, 0 outside the overlap
    b = np.zeros((lags, n))
    one = np.zeros((lags, n))
    for i, k in enumerate(range(-max_lag, max_lag + 1)):
        t = slice(max(0, -k), min(n, n - k))
        a[i, t], b[i, t], one[i, t] = es[t], ev[t.start + k : t.stop + k], 1.0
    terms = np.stack([one, a, b, a * a, b * b, a * b])
    stats = np.add.reduceat(terms, edges[:-1], axis=2)  # (6, lags, blocks)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(blocks, np.full(blocks, 1.0 / blocks), resamples).astype(np.float64)
    m, x, y, xx, yy, xy = np.einsum("jkb,rb->jrk", stats, draws)  # each (resamples, lags)
    m = np.maximum(m, 1.0)
    var = np.maximum((xx - x * x / m) * (yy - y * y / m), 0.0)
    ncc = np.where(var > 1e-12, (xy - x * y / m) / np.sqrt(var + 1e-12), 0.0)
    return np.asarray(ncc.argmax(axis=1) - max_lag, dtype=np.float64)


def lag_support(est: LagEstimate, *, reference: float, max_lag_frames: float) -> float:
    """Share of resamples that lie more than max_lag_frames from `reference`, on the same side as
    the estimate. 1.0 when the estimate was not resampled."""
    if est.resampled is None:
        return 1.0
    side = np.sign(est.lag_frames - reference)
    return float(np.mean((est.resampled - reference) * side > max_lag_frames))


def closer_rival_gap(est: LagEstimate, *, min_own: float = 0.05) -> float | None:
    """How far the chosen peak rises above the best distinct peak that lies closer to zero lag
    (NCC units), or None if there is none.

    A small gap means two readings of the episode fit almost equally well, one of them nearer
    to "in sync": the tie rule in `estimate_lag` resolves gaps up to its margin towards zero,
    and a gap just above it should not flip the episode to the far lag (L004 `unknown`).
    Distinct as in `_competing_peak`: >= 3 samples away, own prominence >= min_own.
    """
    c = est.curve
    if c.size < 3:
        return None
    i = int(np.argmin(np.abs(est.lags - round(est.lag_frames))))
    centre = int(np.argmin(np.abs(est.lags)))
    best: float | None = None
    for j in _local_maxima(c):
        if abs(j - i) < 3 or abs(j - centre) >= abs(i - centre):
            continue
        lo, hi = sorted((i, j))
        if c[j] - float(c[lo : hi + 1].min()) >= min_own:
            best = float(c[j]) if best is None else max(best, float(c[j]))
    return None if best is None else float(c[i]) - best


def _local_maxima(c: FloatArray) -> list[int]:
    return [j for j in range(1, c.size - 1) if c[j] >= c[j - 1] and c[j] >= c[j + 1]]


def _pick_peak(c: FloatArray, tie_margin: float) -> int:
    """Index of the global max, or of the tied local max closest to the centre (zero lag)."""
    g = int(np.argmax(c))
    centre = (c.size - 1) / 2
    tied = [j for j in _local_maxima(c) if c[j] >= c[g] - tie_margin]
    if g in (0, c.size - 1):
        tied.append(g)
    if not tied:
        return g
    return min(tied, key=lambda j: (abs(j - centre), -c[j]))


def _competing_peak(c: FloatArray, i: int, *, min_own: float = 0.05) -> float:
    """Height of the best distinct competitor of peak i: an interior local maximum >= 3 samples
    away whose own prominence (height above the valley separating it from i) is >= min_own.
    Shoulders on the flank of a broad peak are not competitors. Curve minimum if none."""
    best = float(c.min())
    for j in _local_maxima(c):
        if abs(j - i) < 3:
            continue
        lo, hi = sorted((i, j))
        if c[j] - float(c[lo : hi + 1].min()) >= min_own:
            best = max(best, float(c[j]))
    return best


@dataclass(frozen=True, slots=True)
class LagJudgement:
    flagged: bool
    unknown: bool
    deviation_frames: float  # lag minus the camera's typical lag (the mode)
    robust_z: float  # vs the camera's typical lag (mode), scaled by the MAD around it
    explained: bool  # flagged, but within max_lag of a systematic offset: fix the setup, keep it
    support: float = 1.0  # share of resamples that agree the lag is out of range


@dataclass(frozen=True, slots=True)
class DatasetLagSummary:
    mode_frames: float  # typical lag: peak of the kernel density of confident lags
    median_frames: float
    mad_frames: float  # median |lag - mode|
    n_confident: int
    systematic: bool  # most episodes late by about the mode: fix the recording setup


def lag_mode(lags: FloatArray, *, bandwidth: float = 0.5, step: float = 0.02) -> float:
    """Peak of a Gaussian kernel density of `lags` (frames): the camera's typical lag."""
    grid = np.arange(lags.min() - 2 * bandwidth, lags.max() + 2 * bandwidth + step, step)
    density = np.exp(-0.5 * ((grid[:, None] - lags[None, :]) / bandwidth) ** 2).sum(axis=1)
    return float(grid[int(np.argmax(density))])


def summarize_lags(
    lags: list[float], *, max_lag_frames: float, min_confident: int
) -> DatasetLagSummary:
    """Dataset-level statistics of one camera's confident per-episode lags.

    The offset is `systematic` (a dataset-level finding: fix the recording setup) when most
    episodes fail the absolute check (|lag| > max_lag_frames) AND most lie within
    max_lag_frames of the typical lag.
    """
    if len(lags) < min_confident:
        return DatasetLagSummary(0.0, 0.0, 0.0, len(lags), False)
    arr = np.asarray(lags, dtype=np.float64)
    mode = lag_mode(arr)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - mode)))
    near_zero = float(np.mean(np.abs(arr) <= max_lag_frames))
    near_mode = float(np.mean(np.abs(arr - mode) <= max_lag_frames))
    systematic = abs(mode) > max_lag_frames and near_zero < 0.5 and near_mode >= 0.5
    return DatasetLagSummary(mode, med, mad, arr.size, systematic)


def judge_lag(
    est: LagEstimate,
    summary: DatasetLagSummary,
    *,
    max_lag_frames: float,
    robust_z: float,
    mad_floor_frames: float,
    min_confident: int,
    min_support: float = 0.0,
) -> LagJudgement:
    """Flag |lag| > max_lag_frames, or robust z > robust_z against the camera's typical lag.

    The absolute rule depends on nothing but the episode itself, so bad episodes elsewhere can
    never flip the verdict of a good one. The z rule only adds flags for clear outliers; it is
    centred on the mode with the MAD around the mode (floored at mad_floor_frames) rather than
    on the median, because a minority cluster of bad episodes drags the median but not the
    mode. When the camera has a systematic
    offset, a flagged episode within max_lag_frames of the typical lag is `explained` by it:
    the recording setup needs fixing, and `fix` does not drop such episodes.

    Any other flag rests on this episode alone, so it also needs `min_support`: the share of
    resamples that are out of range too. Out of range is measured from zero, or from the typical
    lag when the offset is systematic or only the z rule fired. Below it, the verdict is unknown.
    """
    if not est.confident:
        return LagJudgement(False, True, 0.0, 0.0, False)
    z = 0.0
    if summary.n_confident >= min_confident:
        z = (est.lag_frames - summary.mode_frames) / (
            1.4826 * max(summary.mad_frames, mad_floor_frames)
        )
    flagged = abs(est.lag_frames) > max_lag_frames or abs(z) > robust_z
    dev = est.lag_frames - summary.mode_frames
    explained = flagged and summary.systematic and abs(dev) <= max_lag_frames
    support = 1.0
    if flagged and not explained:
        from_mode = summary.systematic or abs(est.lag_frames) <= max_lag_frames
        support = lag_support(
            est,
            reference=summary.mode_frames if from_mode else 0.0,
            max_lag_frames=max_lag_frames,
        )
        if support < min_support:
            return LagJudgement(False, True, dev, float(z), False, support)
    return LagJudgement(flagged, False, dev, float(z), explained, support)
