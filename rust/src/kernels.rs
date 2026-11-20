//! Pure-Rust signal kernels. Each function mirrors one function of the Python reference
//! implementation in `src/demo_lint/core/` and must agree with it (golden tests, NFR-2).

use rayon::prelude::*;

pub struct GapResult {
    pub n_gaps: usize,
    pub worst_gap_s: f64,
    pub first_rows: Vec<usize>,
}

pub struct MonotonicResult {
    pub n_duplicates: usize,
    pub n_backwards: usize,
    pub first_rows: Vec<usize>,
}

pub struct Lag {
    pub lag_frames: f64,
    pub peak: f64,
    pub prominence: f64,
    pub confident: bool,
    pub lags: Vec<f64>,
    pub curve: Vec<f64>,
}

pub struct Freeze {
    pub start_row: usize,
    pub n_frames: usize,
    pub action_travel: f64,
}

/// core.timestamps.find_gaps
pub fn find_gaps(ts: &[f64], fps: f64, gap_factor: f64) -> GapResult {
    if ts.len() < 2 {
        return GapResult {
            n_gaps: 0,
            worst_gap_s: 0.0,
            first_rows: vec![],
        };
    }
    let thr = gap_factor / fps + 1e-6;
    let mut worst = f64::NEG_INFINITY;
    let mut bad = vec![];
    let mut n = 0;
    for i in 0..ts.len() - 1 {
        let d = ts[i + 1] - ts[i];
        worst = worst.max(d);
        if d > thr {
            n += 1;
            if bad.len() < 5 {
                bad.push(i);
            }
        }
    }
    GapResult {
        n_gaps: n,
        worst_gap_s: worst,
        first_rows: bad,
    }
}

/// core.timestamps.find_non_monotonic
pub fn find_non_monotonic(ts: &[f64]) -> MonotonicResult {
    let mut r = MonotonicResult {
        n_duplicates: 0,
        n_backwards: 0,
        first_rows: vec![],
    };
    if ts.len() < 2 {
        return r;
    }
    for i in 0..ts.len() - 1 {
        let d = ts[i + 1] - ts[i];
        let (dup, back) = (d == 0.0, d < 0.0);
        r.n_duplicates += dup as usize;
        r.n_backwards += back as usize;
        if (dup || back) && r.first_rows.len() < 5 {
            r.first_rows.push(i);
        }
    }
    r
}

/// core.desync.video_motion_energy: frames is (n, h*w) row-major u8.
pub fn video_motion_energy(frames: &[u8], n: usize, hw: usize) -> Vec<f64> {
    if n < 2 {
        return vec![];
    }
    (1..n)
        .into_par_iter()
        .map(|t| {
            let a = &frames[(t - 1) * hw..t * hw];
            let b = &frames[t * hw..(t + 1) * hw];
            let s: u64 = a
                .iter()
                .zip(b)
                .map(|(&x, &y)| (x as i32 - y as i32).unsigned_abs() as u64)
                .sum();
            s as f64 / hw as f64
        })
        .collect()
}

fn safe(scale: &[f64]) -> Vec<f64> {
    scale
        .iter()
        .map(|&s| if s > 0.0 { s } else { 1.0 })
        .collect()
}

/// core.desync.state_motion_energy: state is (t, d) row-major.
pub fn state_motion_energy(state: &[f64], t: usize, d: usize, scale: &[f64]) -> Vec<f64> {
    if t < 2 {
        return vec![];
    }
    let sc = safe(scale);
    (1..t)
        .map(|i| {
            (0..d)
                .map(|j| {
                    let v = (state[i * d + j] - state[(i - 1) * d + j]) / sc[j];
                    v * v
                })
                .sum::<f64>()
                .sqrt()
        })
        .collect()
}

/// numpy.median semantics (mean of the two middle values for even n).
pub fn median(x: &[f64]) -> f64 {
    let mut v = x.to_vec();
    let n = v.len();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

fn std(x: &[f64]) -> f64 {
    let m = mean(x);
    (x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / x.len() as f64).sqrt()
}

/// core.desync.robust_normalize (clip = 6)
pub fn robust_normalize(x: &[f64], clip: f64) -> Vec<f64> {
    if x.is_empty() {
        return vec![];
    }
    let med = median(x);
    let dev: Vec<f64> = x.iter().map(|v| (v - med).abs()).collect();
    let mut mad = median(&dev) * 1.4826;
    if mad <= 1e-12 {
        mad = std(x);
    }
    if mad <= 1e-12 {
        return vec![0.0; x.len()];
    }
    let y: Vec<f64> = x
        .iter()
        .map(|v| ((v - med) / mad).clamp(-clip, clip))
        .collect();
    let sd = std(&y);
    if sd <= 1e-12 {
        return vec![0.0; x.len()];
    }
    let m = mean(&y);
    y.iter().map(|v| (v - m) / sd).collect()
}

/// core.desync.ncc_curve: NaN where the overlap has < 8 samples.
pub fn ncc_curve(es: &[f64], ev: &[f64], max_lag: usize) -> (Vec<f64>, Vec<f64>) {
    let n = es.len().min(ev.len());
    let ml = max_lag as i64;
    let mut lags = Vec::with_capacity(2 * max_lag + 1);
    let mut curve = Vec::with_capacity(2 * max_lag + 1);
    for k in -ml..=ml {
        lags.push(k as f64);
        let (a, b): (&[f64], &[f64]) = if k >= 0 {
            let k = k as usize;
            if k > n {
                (&[], &[])
            } else {
                (&es[..n - k], &ev[k..n])
            }
        } else {
            let k = (-k) as usize;
            if k > n {
                (&[], &[])
            } else {
                (&es[k..n], &ev[..n - k])
            }
        };
        if a.len() < 8 {
            curve.push(f64::NAN);
            continue;
        }
        let (ma, mb) = (mean(a), mean(b));
        let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
        for (x, y) in a.iter().zip(b) {
            let (x, y) = (x - ma, y - mb);
            sab += x * y;
            saa += x * x;
            sbb += y * y;
        }
        let den = (saa * sbb).sqrt();
        curve.push(if den > 1e-12 { sab / den } else { 0.0 });
    }
    (lags, curve)
}

fn local_maxima(c: &[f64]) -> Vec<usize> {
    (1..c.len().saturating_sub(1))
        .filter(|&j| c[j] >= c[j - 1] && c[j] >= c[j + 1])
        .collect()
}

fn argmax(c: &[f64]) -> usize {
    let mut g = 0;
    for (i, &v) in c.iter().enumerate() {
        if v > c[g] {
            g = i;
        }
    }
    g
}

fn pick_peak(c: &[f64], tie_margin: f64) -> usize {
    let g = argmax(c);
    let centre = (c.len() as f64 - 1.0) / 2.0;
    let mut tied: Vec<usize> = local_maxima(c)
        .into_iter()
        .filter(|&j| c[j] >= c[g] - tie_margin)
        .collect();
    if g == 0 || g == c.len() - 1 {
        tied.push(g);
    }
    if tied.is_empty() {
        return g;
    }
    let mut best = tied[0];
    for &j in &tied[1..] {
        let kj = ((j as f64 - centre).abs(), -c[j]);
        let kb = ((best as f64 - centre).abs(), -c[best]);
        if kj < kb {
            best = j;
        }
    }
    best
}

fn competing_peak(c: &[f64], i: usize, min_own: f64) -> f64 {
    let mut best = c.iter().cloned().fold(f64::INFINITY, f64::min);
    for j in local_maxima(c) {
        if (j as i64 - i as i64).abs() < 3 {
            continue;
        }
        let (lo, hi) = if i < j { (i, j) } else { (j, i) };
        let valley = c[lo..=hi].iter().cloned().fold(f64::INFINITY, f64::min);
        if c[j] - valley >= min_own {
            best = best.max(c[j]);
        }
    }
    best
}

/// core.desync.estimate_lag
pub fn estimate_lag(es: &[f64], ev: &[f64], max_lag: usize, min_peak: f64, tie_margin: f64) -> Lag {
    let (lags, curve) = ncc_curve(
        &robust_normalize(es, 6.0),
        &robust_normalize(ev, 6.0),
        max_lag,
    );
    let zeroed: Vec<f64> = curve
        .iter()
        .map(|v| if v.is_nan() { 0.0 } else { *v })
        .collect();
    if !curve.iter().any(|v| v.is_finite()) {
        return Lag {
            lag_frames: 0.0,
            peak: 0.0,
            prominence: 0.0,
            confident: false,
            lags,
            curve: zeroed,
        };
    }
    let c: Vec<f64> = curve
        .iter()
        .map(|v| if v.is_nan() { -1.0 } else { *v })
        .collect();
    let i = pick_peak(&c, tie_margin);
    let mut peak = c[i];
    let mut offset = 0.0;
    let on_edge = i == 0 || i == c.len() - 1;
    if !on_edge {
        let (y0, y1, y2) = (c[i - 1], c[i], c[i + 1]);
        let den = y0 - 2.0 * y1 + y2;
        if den < 0.0 {
            offset = (0.5 * (y0 - y2) / den).clamp(-0.5, 0.5);
            peak = y1 - 0.25 * (y0 - y2) * offset;
        }
    }
    let prominence = peak - competing_peak(&c, i, 0.05);
    Lag {
        lag_frames: lags[i] + offset,
        peak,
        prominence,
        confident: peak >= min_peak && !on_edge,
        lags,
        curve: zeroed,
    }
}

fn normalized(x: &[f64], rows: usize, d: usize, scale: &[f64]) -> Vec<f64> {
    let sc = safe(scale);
    (0..rows * d).map(|k| x[k] / sc[k % d]).collect()
}

/// Rows (from the start, or from the end when `reverse`) staying inside an eps-wide box.
fn still_prefix(x: &[f64], rows: usize, d: usize, eps: f64, reverse: bool) -> usize {
    let mut lo = vec![f64::INFINITY; d];
    let mut hi = vec![f64::NEG_INFINITY; d];
    for step in 0..rows {
        let r = if reverse { rows - 1 - step } else { step };
        let mut spread = f64::NEG_INFINITY;
        for j in 0..d {
            let v = x[r * d + j];
            lo[j] = lo[j].min(v);
            hi[j] = hi[j].max(v);
            spread = spread.max(hi[j] - lo[j]);
        }
        if spread > eps {
            return step;
        }
    }
    rows
}

/// core.stillness.idle_head_tail -> (head_frames, tail_frames)
pub fn idle_head_tail(
    state: &[f64],
    t: usize,
    d: usize,
    action: Option<(&[f64], usize)>,
    scale: &[f64],
    action_scale: Option<&[f64]>,
    eps: f64,
) -> (usize, usize) {
    let mut cols = d;
    let s = normalized(state, t, d, scale);
    let a = match action {
        Some((a, da)) if a.len() / da.max(1) == t => {
            cols += da;
            Some((normalized(a, t, da, action_scale.unwrap_or(scale)), da))
        }
        _ => None,
    };
    let mut x = vec![0.0; t * cols];
    for r in 0..t {
        x[r * cols..r * cols + d].copy_from_slice(&s[r * d..(r + 1) * d]);
        if let Some((ref av, da)) = a {
            x[r * cols + d..(r + 1) * cols].copy_from_slice(&av[r * da..(r + 1) * da]);
        }
    }
    (
        still_prefix(&x, t, cols, eps, false),
        still_prefix(&x, t, cols, eps, true),
    )
}

/// core.stillness.median_filter_rows (odd width, edges padded by repetition)
pub fn median_filter_rows(x: &[f64], rows: usize, d: usize, width: usize) -> Vec<f64> {
    if rows < width || width < 2 {
        return x.to_vec();
    }
    let half = width / 2;
    let mut out = vec![0.0; rows * d];
    let mut win = vec![0.0; width];
    for r in 0..rows {
        for j in 0..d {
            for (w, slot) in win.iter_mut().enumerate() {
                let idx = (r + w) as i64 - half as i64;
                *slot = x[idx.clamp(0, rows as i64 - 1) as usize * d + j];
            }
            out[r * d + j] = median(&win);
        }
    }
    out
}

/// core.stillness.find_freezes
#[allow(clippy::too_many_arguments)]
pub fn find_freezes(
    state: &[f64],
    t: usize,
    d: usize,
    action: &[f64],
    da: usize,
    scale: &[f64],
    action_scale: Option<&[f64]>,
    min_frames: usize,
    state_tol: f64,
    action_eps: f64,
    response_frames: usize,
) -> Vec<Freeze> {
    if t < min_frames || da == 0 || action.len() / da != t || t < 2 {
        return vec![];
    }
    let s = normalized(state, t, d, scale);
    let a = normalized(action, t, da, action_scale.unwrap_or(scale));
    let same: Vec<bool> = (0..t - 1)
        .map(|i| (0..d).all(|j| (s[(i + 1) * d + j] - s[i * d + j]).abs() <= state_tol))
        .collect();
    let n = same.len();
    let mut out = vec![];
    let mut k = 0;
    while k < n {
        if !same[k] {
            k += 1;
            continue;
        }
        let start = k;
        while k < n && same[k] {
            k += 1;
        }
        let rows = k - start + 1;
        let touches_edge = start == 0 || k == n;
        if rows >= min_frames && !touches_edge {
            let end = (start + 2).max((k + 1).saturating_sub(response_frames));
            let seg_rows = end - start;
            let seg = median_filter_rows(&a[start * da..end * da], seg_rows, da, 5);
            let mut travel = f64::NEG_INFINITY;
            for j in 0..da {
                let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                for r in 0..seg_rows {
                    lo = lo.min(seg[r * da + j]);
                    hi = hi.max(seg[r * da + j]);
                }
                travel = travel.max(hi - lo);
            }
            if travel > action_eps {
                out.push(Freeze {
                    start_row: start,
                    n_frames: rows,
                    action_travel: travel,
                });
            }
        }
    }
    out
}
