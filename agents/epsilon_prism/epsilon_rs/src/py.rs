// SPDX-License-Identifier: GPL-3.0-or-later
//! Python bindings (feature `python`): the in-process service behind `epsilon_torch.service.EpsilonService(backend=
//! "rust")`, plus two small helpers kept from slice 1.
use crate::action::Action;
use crate::input::schema::{tensor_widths, Generation};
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

fn generation(v4: bool) -> Generation {
    if v4 {
        Generation::V4
    } else {
        Generation::V2
    }
}

/// The service: `call(request_json) -> (reply_json, payload)` answers one frame exactly like the Java process
/// (`java/oracle/EpsilonService.java`, docs/agent-service.md). The GIL is released while it works.
#[pyclass]
struct Service {
    inner: RustService,
}

#[pymethods]
impl Service {
    /// `v4`: encode for Epsilon-Prism v4.0 instead of v760.
    #[new]
    #[pyo3(signature = (v4=false))]
    fn new(v4: bool) -> Self {
        Service { inner: RustService::of(generation(v4)) }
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
    #[pyo3(signature = (strict=false, v4=false))]
    fn new(strict: bool, v4: bool) -> Self {
        let mut inner = crate::native::NativeAgent::new();
        inner.strict = strict;
        inner.generation = generation(v4);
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

    #[pyo3(signature = (i0, i1, threads=1))]
    fn encode<'py>(&mut self, py: Python<'py>, i0: usize, i1: usize, threads: usize) -> PyResult<(Bound<'py, PyBytes>, usize)> {
        let inner = &mut self.inner;
        let (block, n) = py.detach(|| inner.encode(i0, i1, threads)).map_err(PyValueError::new_err)?;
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

type PyPack = (Vec<usize>, Vec<i32>, Vec<usize>, Vec<i32>);

/// The CUDA graph path's host side (`crate::batch`): fills the graphs' pinned input buffers from merged view blocks and
/// turns the network's values into picks.
#[pyclass]
struct GraphInputs {
    config: crate::batch::Config,
    head: crate::batch::Head,
}

/// The memory of a writable, C-contiguous uint8 array.
fn writable<'a>(b: &'a pyo3::buffer::PyBuffer<u8>) -> PyResult<&'a mut [u8]> {
    if b.readonly() || !b.is_c_contiguous() {
        return Err(PyValueError::new_err("needs a writable contiguous uint8 array"));
    }
    // SAFETY: writable and contiguous (checked), kept alive by `b`; the GIL is held while the slice is used, and the
    // callers' arrays are private staging buffers.
    Ok(unsafe { std::slice::from_raw_parts_mut(b.buf_ptr() as *mut u8, b.len_bytes()) })
}

#[pymethods]
impl GraphInputs {
    /// `packs`: (embedded columns, their table offsets, flag columns, vocabularies) of ROUND, SEAT, TILE, EVENT, TRANSITION.
    #[new]
    fn new(packs: Vec<PyPack>, code_count: u8, call_discard: usize, main_tile: usize) -> PyResult<Self> {
        let packs = packs
            .into_iter()
            .map(|(embedded, offsets, flags, vocabulary)| crate::batch::Pack { embedded, offsets, flags, vocabulary })
            .collect();
        let widths = tensor_widths(Generation::V2);
        let config = crate::batch::Config { packs, code_count, call_discard, main_tile, widths };
        config.check().map_err(PyValueError::new_err)?;
        Ok(GraphInputs { config, head: Default::default() })
    }

    /// Events of every row of a merged block.
    #[staticmethod]
    fn row_events(block: &[u8]) -> PyResult<Vec<i64>> {
        crate::batch::row_events(block, &tensor_widths(Generation::V2)).map_err(PyValueError::new_err)
    }

    /// `crate::batch::split` of rows with `tokens` (padded) each, by fixed + rows * (S * per_token + S^2 * per_pair).
    #[staticmethod]
    fn split(tokens: Vec<i64>, sizes: Vec<usize>, fixed: f64, per_token: f64, per_pair: f64) -> PyResult<Vec<(usize, usize)>> {
        if sizes.first().is_none_or(|&u| u == 0 || sizes.iter().any(|s| s % u != 0)) {
            return Err(PyValueError::new_err("row buckets must be multiples of the first"));
        }
        Ok(crate::batch::split(tokens.len(), &sizes, |rows, end| {
            let s = tokens[end - 1] as f64;
            fixed + rows as f64 * s * (per_token + per_pair * s)
        }))
    }

    /// Rows `r0 .. r1` of `block` into `dst` (`fused.layout(rows, events)`).
    fn backbone(&self, block: &[u8], r0: usize, r1: usize, rows: usize, events: usize, dst: pyo3::buffer::PyBuffer<u8>) -> PyResult<()> {
        self.config.backbone(block, r0, r1, rows, events, writable(&dst)?).map_err(PyValueError::new_err)
    }

    /// Transitions per attention group (`fused.head_layout`).
    #[classattr]
    const GROUP: usize = crate::batch::GROUP;

    /// Collect every row of `blocks` for the head: (transitions, attention groups, gates, longest aggregation).
    fn head_prepare(&mut self, blocks: Vec<Bound<'_, PyBytes>>) -> PyResult<(usize, usize, usize, usize)> {
        let b: Vec<&[u8]> = blocks.iter().map(|x| x.as_bytes()).collect();
        self.head.prepare(&self.config, &b).map_err(PyValueError::new_err)
    }

    /// The prepared rows into `dst` (`fused.head_layout(transitions, groups, gates, width)`).
    fn head_write(&self, transitions: usize, groups: usize, gates: usize, width: usize, dst: pyo3::buffer::PyBuffer<u8>) -> PyResult<()> {
        self.head.write(transitions, groups, gates, width, writable(&dst)?).map_err(PyValueError::new_err)
    }

    /// The greedy pick of every prepared row from the head graph's output: `transitions` values, then the gate deltas.
    fn picks(&self, py: Python<'_>, output: pyo3::buffer::PyBuffer<f32>, transitions: usize) -> PyResult<Vec<i64>> {
        let v = output.to_vec(py)?;
        if transitions > v.len() {
            return Err(PyValueError::new_err("output shorter than its transitions"));
        }
        self.head.picks(&v[..transitions], &v[transitions..]).map_err(PyValueError::new_err)
    }
}

/// `GraphInputs` of v4.0: its columns come from the encoder's own tables, and its head has transitions only.
#[pyclass]
struct GraphInputs4 {
    config: crate::batch::Config,
    units: Vec<Vec<i32>>,
    head: crate::batch::Head4,
}

#[pymethods]
impl GraphInputs4 {
    #[new]
    fn new() -> PyResult<Self> {
        let (config, units) = crate::batch::Config::v4();
        config.check().map_err(PyValueError::new_err)?;
        Ok(GraphInputs4 { config, units, head: Default::default() })
    }

    /// (embedded columns, their table offsets, dense columns, vocabularies) of ROUND, SEAT, TILE, EVENT, TRANSITION.
    fn packs(&self) -> Vec<PyPack> {
        self.config.packs.iter().map(|p| (p.embedded.clone(), p.offsets.clone(), p.flags.clone(), p.vocabulary.clone())).collect()
    }

    /// What the dense columns of each of the packs are divided by.
    fn units(&self) -> Vec<Vec<i32>> {
        self.units.clone()
    }

    /// The first column of the tile tokens' field `name`.
    #[staticmethod]
    fn tile_column(name: &str) -> PyResult<usize> {
        use crate::input::schema::{Format, Token, TokenLayout, V4};
        let l = TokenLayout::of("", <V4 as Format>::Tile::FIELDS);
        let i = l.fields.iter().position(|f| f.name == name).ok_or_else(|| PyValueError::new_err(format!("no tile field {name}")))?;
        Ok(l.first_column[i])
    }

    /// Codes of the 39 states, and the rows of each segment's table.
    fn codes(&self) -> (usize, Vec<usize>) {
        (self.config.code_count as usize, crate::input::schema::segment::ROWS.to_vec())
    }

    fn row_events(&self, block: &[u8]) -> PyResult<Vec<i64>> {
        crate::batch::row_events(block, &self.config.widths).map_err(PyValueError::new_err)
    }

    #[staticmethod]
    fn split(tokens: Vec<i64>, sizes: Vec<usize>, fixed: f64, per_token: f64, per_pair: f64) -> PyResult<Vec<(usize, usize)>> {
        GraphInputs::split(tokens, sizes, fixed, per_token, per_pair)
    }

    /// Rows `r0 .. r1` of `block` into `dst` (`v4.layout(rows, events)`).
    fn backbone(&self, block: &[u8], r0: usize, r1: usize, rows: usize, events: usize, dst: pyo3::buffer::PyBuffer<u8>) -> PyResult<()> {
        self.config.backbone(block, r0, r1, rows, events, writable(&dst)?).map_err(PyValueError::new_err)
    }

    /// Collect every row of `blocks` for the head: (transitions, attention groups).
    fn head_prepare(&mut self, blocks: Vec<Bound<'_, PyBytes>>) -> PyResult<(usize, usize)> {
        let b: Vec<&[u8]> = blocks.iter().map(|x| x.as_bytes()).collect();
        self.head.prepare(&self.config, &b).map_err(PyValueError::new_err)
    }

    /// The prepared rows into `dst` (`v4.head_layout(transitions, groups)`).
    fn head_write(&self, transitions: usize, groups: usize, dst: pyo3::buffer::PyBuffer<u8>) -> PyResult<()> {
        self.head.write(transitions, groups, writable(&dst)?).map_err(PyValueError::new_err)
    }

    /// The pick of every prepared row from the head's output, `transitions` values per network.
    fn picks(&self, py: Python<'_>, output: pyo3::buffer::PyBuffer<f32>, transitions: usize) -> PyResult<Vec<i64>> {
        let scores = self.head.scores(&output.to_vec(py)?, transitions).map_err(PyValueError::new_err)?;
        Ok(self.head.picks(&scores))
    }

    /// The value of every action, row after row, and the actions of every row.
    fn scores(&self, py: Python<'_>, output: pyo3::buffer::PyBuffer<f32>, transitions: usize) -> PyResult<(Vec<f32>, Vec<usize>)> {
        let scores = self.head.scores(&output.to_vec(py)?, transitions).map_err(PyValueError::new_err)?;
        Ok((scores, self.head.row_actions().to_vec()))
    }
}

#[pymodule]
fn epsilon_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(action_str, m)?)?;
    m.add_function(wrap_pyfunction!(shanten, m)?)?;
    m.add_class::<Service>()?;
    m.add_class::<NativeAgent>()?;
    m.add_class::<GraphInputs>()?;
    m.add_class::<GraphInputs4>()?;
    Ok(())
}
