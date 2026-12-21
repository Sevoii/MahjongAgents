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

/// RAII guard for a C-contiguous Python buffer view used while the GIL is released.
/// Safety contract: callers must ensure no Python thread mutates `obj` during `observe_bufs`.
struct RoBufView {
    view: pyo3::ffi::Py_buffer,
}

impl RoBufView {
    fn acquire(obj: &Bound<'_, PyAny>, elem_bytes: usize) -> PyResult<Self> {
        let mut view = std::mem::MaybeUninit::<pyo3::ffi::Py_buffer>::zeroed();
        let rc = unsafe { pyo3::ffi::PyObject_GetBuffer(obj.as_ptr(), view.as_mut_ptr(), pyo3::ffi::PyBUF_C_CONTIGUOUS) };
        if rc != 0 {
            return Err(PyErr::fetch(obj.py()));
        }
        let view = unsafe { view.assume_init() };
        if view.len < 0 || (view.len > 0 && view.buf.is_null()) {
            let mut v = view;
            unsafe { pyo3::ffi::PyBuffer_Release(&mut v) };
            return Err(PyValueError::new_err("invalid buffer view"));
        }
        if (view.len as usize) % elem_bytes != 0 || (view.itemsize > 1 && view.itemsize as usize != elem_bytes) {
            let mut v = view;
            unsafe { pyo3::ffi::PyBuffer_Release(&mut v) };
            return Err(PyValueError::new_err(format!("buffer size/itemsize mismatch for {elem_bytes}-byte field")));
        }
        Ok(Self { view })
    }

    fn as_bytes(&self) -> &[u8] {
        if self.view.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.view.buf as *const u8, self.view.len as usize) }
        }
    }
}

impl Drop for RoBufView {
    fn drop(&mut self) {
        unsafe { pyo3::ffi::PyBuffer_Release(&mut self.view) };
    }
}

/// RAII guard for a writable C-contiguous Python buffer (e.g. a ctypes array backed by pinned host memory).
struct RwBufView {
    view: pyo3::ffi::Py_buffer,
}

impl RwBufView {
    fn acquire(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut view = std::mem::MaybeUninit::<pyo3::ffi::Py_buffer>::zeroed();
        let flags = pyo3::ffi::PyBUF_WRITABLE | pyo3::ffi::PyBUF_C_CONTIGUOUS;
        let rc = unsafe { pyo3::ffi::PyObject_GetBuffer(obj.as_ptr(), view.as_mut_ptr(), flags) };
        if rc != 0 {
            return Err(PyErr::fetch(obj.py()));
        }
        let view = unsafe { view.assume_init() };
        if view.readonly != 0 || view.len < 0 || (view.len > 0 && view.buf.is_null()) {
            let mut v = view;
            unsafe { pyo3::ffi::PyBuffer_Release(&mut v) };
            return Err(PyValueError::new_err("destination buffer must be writable and valid"));
        }
        Ok(Self { view })
    }

    fn as_mut_bytes(&mut self) -> &mut [u8] {
        if self.view.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.view.buf as *mut u8, self.view.len as usize) }
        }
    }
}

impl Drop for RwBufView {
    fn drop(&mut self) {
        unsafe { pyo3::ffi::PyBuffer_Release(&mut self.view) };
    }
}

fn field_elem_bytes(dtype: &str) -> usize {
    match dtype {
        "u1" => 1,
        "i4" => 4,
        "i8" | "u8" => 8,
        _ => unreachable!("unknown poll dtype"),
    }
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
    #[pyo3(signature = (strict=false, encode_threads=1))]
    fn new(strict: bool, encode_threads: usize) -> Self {
        let mut inner = crate::native::NativeAgent::new();
        inner.strict = strict;
        inner.encode_threads = encode_threads;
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
        self.observe_slices(py, &b)
    }

    /// Zero-copy buffer-protocol variant of `observe` (caller must not mutate `arrays` concurrently).
    fn observe_bufs(&mut self, py: Python<'_>, arrays: Vec<Bound<'_, PyAny>>) -> PyResult<usize> {
        if arrays.len() != POLL_FIELDS.len() {
            return Err(PyValueError::new_err(format!("{} arrays, expected {}", arrays.len(), POLL_FIELDS.len())));
        }
        let views: Vec<RoBufView> = arrays
            .iter()
            .zip(POLL_FIELDS.iter())
            .map(|(obj, &(_, dt))| RoBufView::acquire(obj, field_elem_bytes(dt)))
            .collect::<PyResult<_>>()?;
        let b: Vec<&[u8]> = views.iter().map(RoBufView::as_bytes).collect();
        self.observe_slices(py, &b)
    }

    fn encode<'py>(&mut self, py: Python<'py>, i0: usize, i1: usize) -> PyResult<(Bound<'py, PyBytes>, usize)> {
        let inner = &mut self.inner;
        let (block, n) = py.detach(|| inner.encode(i0, i1)).map_err(PyValueError::new_err)?;
        Ok((PyBytes::new(py, &block), n))
    }

    /// Encode requests `i0..i1` directly into a writable C-contiguous destination buffer `dst`.
    /// Returns `None` if no network rows remain, else `(rows, events, transitions, actions, bytes, sections, row_first_action, row_actions)`.
    #[allow(clippy::type_complexity)]
    fn encode_packed(
        &mut self,
        py: Python<'_>,
        i0: usize,
        i1: usize,
        dst: Bound<'_, PyAny>,
    ) -> PyResult<Option<(usize, usize, usize, usize, usize, Vec<usize>, Vec<i32>, Vec<i32>)>> {
        let mut view = RwBufView::acquire(&dst)?;
        let dst_buf = view.as_mut_bytes();
        let inner = &mut self.inner;
        let res = py
            .detach(|| unsafe { inner.encode_packed(i0, i1, dst_buf.as_mut_ptr(), dst_buf.len()) })
            .map_err(PyValueError::new_err)?;
        Ok(res.map(|info| {
            (
                info.rows,
                info.events,
                info.transitions,
                info.actions,
                info.bytes,
                info.sections.to_vec(),
                info.row_first_action,
                info.row_actions,
            )
        }))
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

    fn stats_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let d = pyo3::types::PyDict::new(py);
        let s = &self.inner.stats;
        for (k, v) in [
            ("decisions", s.decisions), ("forced", s.forced), ("asked", s.asked), ("fallback", s.fallback), ("events", s.events),
            ("new_games", s.new_games), ("errors", s.errors), ("stale_windows", s.stale_windows), ("no_window", s.no_window),
            ("kan_select", s.kan_select), ("inexact", s.inexact), ("moves_checked", s.moves_checked),
            ("move_mismatch", s.move_mismatch), ("beyond_mortal", s.beyond_mortal),
        ] {
            d.set_item(k, v)?;
        }
        Ok(d)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}

impl NativeAgent {
    fn observe_slices(&mut self, py: Python<'_>, b: &[&[u8]]) -> PyResult<usize> {
        for (i, &(_, dt)) in POLL_FIELDS.iter().enumerate() {
            let elem = field_elem_bytes(dt);
            if b[i].len() % elem != 0 {
                return Err(PyValueError::new_err(format!("field {i} length {} not a multiple of {elem}", b[i].len())));
            }
        }
        let ky_scores = le(b[14], i32::from_le_bytes);
        let oc_deltas = le(b[17], i32::from_le_bytes);
        let game_idx = le(b[20], i32::from_le_bytes);
        let leg_offsets = le(b[24], i32::from_le_bytes);
        let ev_offsets = le(b[0], i64::from_le_bytes);
        let ky_offsets = le(b[7], i64::from_le_bytes);
        let oc_offsets = le(b[16], i64::from_le_bytes);
        let mask = le(b[22], u64::from_le_bytes);
        let p = crate::native::PollRef {
            ev_offsets: &ev_offsets, ev_type: b[1], ev_actor: b[2], ev_target: b[3], ev_pai: b[4], ev_flags: b[5],
            ev_consumed: b[6], ky_offsets: &ky_offsets, ky_bakaze: b[8], ky_kyoku: b[9], ky_honba: b[10],
            ky_kyotaku: b[11], ky_oya: b[12], ky_dora_marker: b[13], ky_scores: &ky_scores, ky_tehais: b[15],
            oc_offsets: &oc_offsets, oc_deltas: &oc_deltas, oc_ura_markers: b[18], new_game: b[19],
            game_idx: &game_idx, seat: b[21], mask: &mask, kan_select: b[23], leg_offsets: &leg_offsets,
            leg_type: b[25], leg_tile: b[26], leg_consumed: b[27], leg_tsumogiri: b[28], leg_idx: b[29],
            leg_kan_tile: b[30], controlled: b[31],
        };
        let inner = &mut self.inner;
        py.detach(|| inner.observe_ref(&p)).map_err(PyValueError::new_err)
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
