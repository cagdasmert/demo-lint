//! PyO3 bindings: `demo_lint_core`. Every function releases the GIL while it computes, so the
//! Python pipeline's per-episode threads run the kernels in parallel.

mod kernels;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;

fn vec2d(a: &PyReadonlyArray2<'_, f64>) -> (Vec<f64>, usize, usize) {
    let v = a.as_array();
    let (r, c) = v.dim();
    (v.iter().cloned().collect(), r, c)
}

#[pyfunction]
#[pyo3(signature = (ts, fps, gap_factor=1.5))]
fn find_gaps(
    py: Python<'_>,
    ts: PyReadonlyArray1<'_, f64>,
    fps: f64,
    gap_factor: f64,
) -> (usize, f64, Vec<usize>) {
    let ts: Vec<f64> = ts.as_array().iter().cloned().collect();
    let r = py.detach(|| kernels::find_gaps(&ts, fps, gap_factor));
    (r.n_gaps, r.worst_gap_s, r.first_rows)
}

#[pyfunction]
fn find_non_monotonic(py: Python<'_>, ts: PyReadonlyArray1<'_, f64>) -> (usize, usize, Vec<usize>) {
    let ts: Vec<f64> = ts.as_array().iter().cloned().collect();
    let r = py.detach(|| kernels::find_non_monotonic(&ts));
    (r.n_duplicates, r.n_backwards, r.first_rows)
}

#[pyfunction]
fn video_motion_energy<'py>(
    py: Python<'py>,
    frames: PyReadonlyArray3<'py, u8>,
) -> Bound<'py, PyArray1<f64>> {
    let v = frames.as_array();
    let (n, h, w) = v.dim();
    let owned;
    let flat: &[u8] = match v.as_slice() {
        Some(s) => s,
        None => {
            owned = v.iter().cloned().collect::<Vec<u8>>();
            &owned
        }
    };
    let out = py.detach(|| kernels::video_motion_energy(flat, n, h * w));
    out.into_pyarray(py)
}

#[pyfunction]
fn state_motion_energy<'py>(
    py: Python<'py>,
    state: PyReadonlyArray2<'py, f64>,
    scale: PyReadonlyArray1<'py, f64>,
) -> Bound<'py, PyArray1<f64>> {
    let (s, t, d) = vec2d(&state);
    let sc: Vec<f64> = scale.as_array().iter().cloned().collect();
    let out = py.detach(|| kernels::state_motion_energy(&s, t, d, &sc));
    out.into_pyarray(py)
}

/// Returns (lag_frames, peak, prominence, confident, lags, curve).
#[pyfunction]
#[pyo3(signature = (es, ev, *, max_lag, min_peak=0.3, tie_margin=0.03))]
#[allow(clippy::type_complexity)]
fn estimate_lag<'py>(
    py: Python<'py>,
    es: PyReadonlyArray1<'py, f64>,
    ev: PyReadonlyArray1<'py, f64>,
    max_lag: usize,
    min_peak: f64,
    tie_margin: f64,
) -> (
    f64,
    f64,
    f64,
    bool,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
) {
    let es: Vec<f64> = es.as_array().iter().cloned().collect();
    let ev: Vec<f64> = ev.as_array().iter().cloned().collect();
    let r = py.detach(|| kernels::estimate_lag(&es, &ev, max_lag, min_peak, tie_margin));
    (
        r.lag_frames,
        r.peak,
        r.prominence,
        r.confident,
        r.lags.into_pyarray(py),
        r.curve.into_pyarray(py),
    )
}

#[pyfunction]
#[pyo3(signature = (state, action, scale, *, action_scale=None, eps=0.02))]
fn idle_head_tail(
    py: Python<'_>,
    state: PyReadonlyArray2<'_, f64>,
    action: Option<PyReadonlyArray2<'_, f64>>,
    scale: PyReadonlyArray1<'_, f64>,
    action_scale: Option<PyReadonlyArray1<'_, f64>>,
    eps: f64,
) -> (usize, usize) {
    let (s, t, d) = vec2d(&state);
    let a = action.as_ref().map(vec2d);
    let sc: Vec<f64> = scale.as_array().iter().cloned().collect();
    let asc: Option<Vec<f64>> = action_scale.map(|x| x.as_array().iter().cloned().collect());
    py.detach(|| {
        let act = a
            .as_ref()
            .filter(|(_, r, _)| *r == t)
            .map(|(v, _, c)| (v.as_slice(), *c));
        kernels::idle_head_tail(&s, t, d, act, &sc, asc.as_deref(), eps)
    })
}

/// Returns [(start_row, n_frames, action_travel), ...].
#[pyfunction]
#[pyo3(signature = (state, action, scale, *, min_frames, action_scale=None, state_tol=1e-6,
                    action_eps=0.02, response_frames=0))]
#[allow(clippy::too_many_arguments)]
fn find_freezes(
    py: Python<'_>,
    state: PyReadonlyArray2<'_, f64>,
    action: Option<PyReadonlyArray2<'_, f64>>,
    scale: PyReadonlyArray1<'_, f64>,
    min_frames: usize,
    action_scale: Option<PyReadonlyArray1<'_, f64>>,
    state_tol: f64,
    action_eps: f64,
    response_frames: usize,
) -> Vec<(usize, usize, f64)> {
    let Some(action) = action else { return vec![] };
    let (s, t, d) = vec2d(&state);
    let (a, ta, da) = vec2d(&action);
    if ta != t {
        return vec![];
    }
    let sc: Vec<f64> = scale.as_array().iter().cloned().collect();
    let asc: Option<Vec<f64>> = action_scale.map(|x| x.as_array().iter().cloned().collect());
    let r = py.detach(|| {
        kernels::find_freezes(
            &s,
            t,
            d,
            &a,
            da,
            &sc,
            asc.as_deref(),
            min_frames,
            state_tol,
            action_eps,
            response_frames,
        )
    });
    r.into_iter()
        .map(|f| (f.start_row, f.n_frames, f.action_travel))
        .collect()
}

#[pymodule]
fn demo_lint_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(find_gaps, m)?)?;
    m.add_function(wrap_pyfunction!(find_non_monotonic, m)?)?;
    m.add_function(wrap_pyfunction!(video_motion_energy, m)?)?;
    m.add_function(wrap_pyfunction!(state_motion_energy, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_lag, m)?)?;
    m.add_function(wrap_pyfunction!(idle_head_tail, m)?)?;
    m.add_function(wrap_pyfunction!(find_freezes, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
