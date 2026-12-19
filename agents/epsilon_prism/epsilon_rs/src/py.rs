// SPDX-License-Identifier: GPL-3.0-or-later
//! Python bindings (feature `python`): the in-process service behind `epsilon_torch.service.EpsilonService(backend=
//! "rust")`, plus two small helpers kept from slice 1.
use crate::action::Action;
use crate::service::Service as RustService;
use crate::shape::{HandShapeAnalyzer, HandShapeState};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Epsilon action code -> display string, e.g. `Dahai(5m,T)`.
#[pyfunction]
fn action_str(index: i32) -> PyResult<String> {
    Action::from_index(index).map(|a| a.to_string()).map_err(PyValueError::new_err)
}

/// Best-form shanten of 34 tile counts with `meld_count` fixed melds (Epsilon's `calculateMinimum`).
#[pyfunction]
fn shanten(counts: Vec<i32>, meld_count: i32) -> PyResult<i32> {
    let mut state = HandShapeState::new();
    state.load_counts(&counts, meld_count).map_err(PyValueError::new_err)?;
    HandShapeAnalyzer::new().calculate_minimum(&state).map_err(PyValueError::new_err)
}

/// The service: `call(request_json) -> (reply_json, payload)` answers one frame exactly like the Java process
/// (`java/oracle/EpsilonService.java`, docs/agent-service.md). The GIL is released while it works.
#[pyclass]
struct Service {
    inner: RustService,
}

#[pymethods]
impl Service {
    #[new]
    fn new() -> Self {
        Service { inner: RustService::new() }
    }

    fn call<'py>(&mut self, py: Python<'py>, request: &[u8]) -> (Bound<'py, PyBytes>, Bound<'py, PyBytes>) {
        let inner = &mut self.inner;
        let (reply, payload) = py.detach(|| inner.call(request));
        (PyBytes::new(py, &reply), PyBytes::new(py, &payload))
    }

    /// Number of open streams.
    fn streams(&self) -> usize {
        self.inner.streams.len()
    }
}

/// The poll arrays `NativeAgent.observe` takes, in this order (`riichienv_ext.VecEnv.poll()` names), and their dtypes.
const POLL_FIELDS: [(&str, &str); 32] = [
    ("ev_offsets", "i8"), ("ev_type", "u1"), ("ev_actor", "u1"), ("ev_target", "u1"), ("ev_pai", "u1"), ("ev_flags", "u1"),
    ("ev_consumed", "u1"), ("ky_offsets", "i8"), ("ky_bakaze", "u1"), ("ky_kyoku", "u1"), ("ky_honba", "u1"),
    ("ky_kyotaku", "u1"), ("ky_oya", "u1"), ("ky_dora_marker", "u1"), ("ky_scores", "i4"), ("ky_tehais", "u1"),
    ("oc_offsets", "i8"), ("oc_deltas", "i4"), ("oc_ura_markers", "u1"), ("new_game", "u1"), ("game_idx", "i4"),
    ("seat", "u1"), ("mask", "u8"), ("kan_select", "u1"), ("leg_offsets", "i4"), ("leg_type", "u1"), ("leg_tile", "u1"),
    ("leg_consumed", "u1"), ("leg_tsumogiri", "u1"), ("leg_idx", "u1"), ("leg_kan_tile", "u1"), ("controlled", "u1"),
];

fn le<T, const N: usize>(b: &[u8], f: fn([u8; N]) -> T) -> Vec<T> {
    b.chunks_exact(N).map(|c| f(c.try_into().unwrap())).collect()
}

/// Epsilon straight from VecEnv polls (`crate::native`): `observe(arrays)` -> requests, `encode(i0, i1)` -> (merged
/// view block, rows), `finish(picks)`; then `out()` / `exact()`. The GIL is released while it works.
#[pyclass]
struct NativeAgent {
    inner: crate::native::NativeAgent,
}

#[pymethods]
impl NativeAgent {
    #[new]
    #[pyo3(signature = (strict=false))]
    fn new(strict: bool) -> Self {
        let mut inner = crate::native::NativeAgent::new();
        inner.strict = strict;
        NativeAgent { inner }
    }

    /// `(name, dtype)` of the arrays `observe` takes, in order (little-endian, C order, `controlled` = bool[games, 4]).
    #[staticmethod]
    fn poll_fields() -> Vec<(&'static str, &'static str)> {
        POLL_FIELDS.to_vec()
    }

    fn observe(&mut self, py: Python<'_>, arrays: Vec<Bound<'_, PyBytes>>) -> PyResult<usize> {
        if arrays.len() != POLL_FIELDS.len() {
            return Err(PyValueError::new_err(format!("{} arrays, expected {}", arrays.len(), POLL_FIELDS.len())));
        }
        let b: Vec<&[u8]> = arrays.iter().map(|x| x.as_bytes()).collect();
        let u = |i: usize| b[i].to_vec();
        let i4 = |i: usize| le(b[i], i32::from_le_bytes);
        let i8_ = |i: usize| le(b[i], i64::from_le_bytes);
        let p = crate::native::Poll {
            ev_offsets: i8_(0), ev_type: u(1), ev_actor: u(2), ev_target: u(3), ev_pai: u(4), ev_flags: u(5), ev_consumed: u(6),
            ky_offsets: i8_(7), ky_bakaze: u(8), ky_kyoku: u(9), ky_honba: u(10), ky_kyotaku: u(11), ky_oya: u(12),
            ky_dora_marker: u(13), ky_scores: i4(14), ky_tehais: u(15), oc_offsets: i8_(16), oc_deltas: i4(17),
            oc_ura_markers: u(18), new_game: u(19), game_idx: i4(20), seat: u(21), mask: le(b[22], u64::from_le_bytes),
            kan_select: u(23), leg_offsets: i4(24), leg_type: u(25), leg_tile: u(26), leg_consumed: u(27),
            leg_tsumogiri: u(28), leg_idx: u(29), leg_kan_tile: u(30), controlled: u(31),
        };
        let inner = &mut self.inner;
        py.detach(|| inner.observe(&p)).map_err(PyValueError::new_err)
    }

    fn encode<'py>(&mut self, py: Python<'py>, i0: usize, i1: usize) -> PyResult<(Bound<'py, PyBytes>, usize)> {
        let inner = &mut self.inner;
        let (block, n) = py.detach(|| inner.encode(i0, i1)).map_err(PyValueError::new_err)?;
        Ok((PyBytes::new(py, &block), n))
    }

    /// Poll rows of the merged block rows encoded so far, in block-row order.
    fn net_rows(&self) -> Vec<usize> {
        self.inner.net_rows()
    }

    fn finish(&mut self, picks: Vec<i64>) -> PyResult<()> {
        self.inner.finish(&picks).map_err(PyValueError::new_err)
    }

    /// int16[n_decisions] little-endian: the Mortal-46 id per controlled row (-1 elsewhere).
    fn out<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.out.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }

    /// int32[n_decisions] little-endian: the exact legal-list index per answered row (-1 elsewhere).
    fn exact<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.exact.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    }

    fn stats(&self) -> String {
        self.inner.stats_json().to_string()
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

#[pymodule]
fn epsilon_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(action_str, m)?)?;
    m.add_function(wrap_pyfunction!(shanten, m)?)?;
    m.add_class::<Service>()?;
    m.add_class::<NativeAgent>()?;
    Ok(())
}
