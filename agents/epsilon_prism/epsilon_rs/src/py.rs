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

#[pymodule]
fn epsilon_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(action_str, m)?)?;
    m.add_function(wrap_pyfunction!(shanten, m)?)?;
    m.add_class::<Service>()?;
    Ok(())
}
