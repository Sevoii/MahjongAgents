// SPDX-License-Identifier: MIT
//! Python module `miai_rs`: classes `MikiriEncoder` / `MikiriFrame`: one seat's Mikiri view (4-player). Mirrors the
//! oracle's `MikiriProjector.apply` (frames) plus the session-level semantics a native agent needs (decision gating,
//! pending atomic riichi, policy id -> MJAI reply).

use crate::dp_distance::{self as mdist, NUM_DISTANCE_FAMILIES as MDIST_F};
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayDyn, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArrayDyn,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use serde_json::Value;

use crate::event::Event;
use crate::seats::{DecisionRows, EventRows, Seats};
use crate::session::{MikiriEncoder, MjaiAction};
use crate::state::{ACTIONS, KEYS, SLOTS};

fn verr(e: String) -> PyErr {
    PyValueError::new_err(e)
}

/// RuntimeError for an encoder poisoned by an earlier failed apply, else ValueError. The session returns its
/// poisoned-state message as the error, which starts with "encoder is in an error state".
fn enc_err(e: String) -> PyErr {
    if e.starts_with("encoder is in an error state") {
        PyRuntimeError::new_err(e)
    } else {
        PyValueError::new_err(e)
    }
}

fn event_from_py(o: &Bound<'_, PyAny>) -> PyResult<Event> {
    if let Ok(s) = o.cast::<PyString>() {
        return Event::from_json_str(s.to_str()?).map_err(verr);
    }
    let v = py_to_value(o)?;
    Event::from_json(&v).map_err(verr)
}

fn action_to_py<'py>(py: Python<'py>, a: &MjaiAction) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("type", a.ty)?;
    if let Some(x) = a.actor {
        d.set_item("actor", x)?;
    }
    if let Some(x) = a.target {
        d.set_item("target", x)?;
    }
    if let Some(x) = a.pai {
        d.set_item("pai", crate::event::tile_name(x))?;
    }
    if let Some(x) = a.tsumogiri {
        d.set_item("tsumogiri", x)?;
    }
    if let Some(c) = &a.consumed {
        let names: Vec<&str> = c.iter().map(|&t| crate::event::tile_name(t)).collect();
        d.set_item("consumed", names)?;
    }
    if let Some(r) = a.reason {
        d.set_item("reason", r)?;
    }
    Ok(d)
}

/// One projected frame: `cells` int16 `[39, 72]`, `mask` uint8 `[684]` (id 683 = NOOP), `held` (viewer's distinct
/// physical tile ids), `actions` (`[(policy_id, mjai_dict)]` for every legal id), `reset` (the history ring was reset
/// since the previous frame) and `acted` (the viewer has a legal non-NOOP decision).
#[pyclass(name = "MikiriFrame", frozen)]
struct PyFrame {
    cells: Vec<i16>,
    mask: Vec<u8>,
    held: Vec<u8>,
    actions: Vec<(i32, MjaiAction)>,
    reset: bool,
    acted: bool,
}

#[pymethods]
impl PyFrame {
    #[getter]
    fn cells<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i16>>> {
        Ok(PyArray1::from_slice(py, &self.cells).reshape([KEYS, SLOTS])?)
    }
    #[getter]
    fn mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        PyArray1::from_slice(py, &self.mask)
    }
    #[getter]
    fn held<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.held.iter().map(|&t| t as i32))
    }
    #[getter]
    fn actions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for (id, a) in &self.actions {
            out.append(PyTuple::new(
                py,
                [
                    id.into_pyobject(py)?.into_any(),
                    action_to_py(py, a)?.into_any(),
                ],
            )?)?;
        }
        Ok(out)
    }
    #[getter]
    fn reset(&self) -> bool {
        self.reset
    }
    #[getter]
    fn acted(&self) -> bool {
        self.acted
    }
}

/// `MikiriEncoder(seat, bot, east_only=False)`: applies this seat's MJAI stream.
#[pyclass(name = "MikiriEncoder")]
struct PyEncoder {
    enc: MikiriEncoder,
    cells: Vec<i16>,
    mask: Vec<u8>,
    last_event_reset: bool,
}

impl PyEncoder {
    /// `apply` without the GIL: the frame (if any) and whether the event was a history reset point.
    fn apply_one(&mut self, ev: &Event) -> Result<(Option<PyFrame>, bool), String> {
        let r = self.enc.apply_into(ev, &mut self.cells, &mut self.mask)?;
        self.last_event_reset = r.reset_event;
        if !r.frame {
            return Ok((None, r.reset_event));
        }
        let frame = PyFrame {
            cells: self.cells.clone(),
            mask: self.mask.clone(),
            held: self.enc.held(),
            actions: self.enc.action_table(&self.mask),
            reset: r.frame_reset,
            acted: r.acted,
        };
        Ok((Some(frame), r.reset_event))
    }

    fn check_usable(&self) -> PyResult<()> {
        match self.enc.broken() {
            Some(b) => Err(PyRuntimeError::new_err(format!(
                "encoder is in an error state after: {b}; create a new encoder"
            ))),
            None => Ok(()),
        }
    }
}

#[pymethods]
impl PyEncoder {
    #[new]
    #[pyo3(signature = (seat, bot, east_only=false))]
    fn new(seat: usize, bot: &str, east_only: bool) -> PyResult<Self> {
        Ok(PyEncoder {
            enc: MikiriEncoder::new(seat, bot, east_only).map_err(verr)?,
            cells: vec![0; KEYS * SLOTS],
            mask: vec![0; ACTIONS],
            last_event_reset: false,
        })
    }

    #[getter]
    fn seat(&self) -> usize {
        self.enc.seat
    }
    #[getter]
    fn bot(&self) -> String {
        self.enc.bot.clone()
    }
    /// policy id of a riichi discard waiting for the viewer's own `reach` event, or -1
    #[getter]
    fn pending_riichi(&self) -> i32 {
        self.enc.pending_riichi()
    }
    /// whether the last `apply` / `consume_reach` event was `start_game` / `start_kyoku` (history reset point)
    #[getter]
    fn last_event_reset(&self) -> bool {
        self.last_event_reset
    }
    /// the viewer's distinct physical tile ids (0..36; 34/35/36 = red 5m/5p/5s), ascending
    #[getter]
    fn held<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.enc.held().into_iter().map(i32::from))
    }

    /// Apply one MJAI event (dict or JSON string). Returns a [`MikiriFrame`] when the event is a frame for the
    /// viewer, else `None`. Same frames as the oracle's `MikiriProjector.apply`.
    fn apply(&mut self, event: &Bound<'_, PyAny>) -> PyResult<Option<PyFrame>> {
        self.check_usable()?;
        let ev = event_from_py(event)?;
        Ok(self.apply_one(&ev).map_err(enc_err)?.0)
    }

    /// Call before `apply` for every event: when a riichi discard was chosen and `event` is the viewer's own
    /// `reach`, the event is applied (no frame) and `(policy_id, dahai_dict)` is returned; otherwise `None` and
    /// nothing happens (then call `apply`).
    fn consume_reach<'py>(
        &mut self,
        py: Python<'py>,
        event: &Bound<'py, PyAny>,
    ) -> PyResult<Option<(i32, Bound<'py, PyDict>)>> {
        self.check_usable()?;
        let ev = event_from_py(event)?;
        match self.enc.consume_reach(&ev).map_err(enc_err)? {
            // `None`: nothing was applied, so `last_event_reset` keeps describing the previous event (the caller
            // goes on to `apply`, which sets it for this one)
            None => Ok(None),
            Some((id, a)) => {
                self.last_event_reset = false;
                Ok(Some((id, action_to_py(py, &a)?)))
            }
        }
    }

    /// The reply for choosing `policy_id` on the latest frame (`reach` for a riichi discard id, which is cached for
    /// `consume_reach`). Call it right after the `apply` that produced the decision frame.
    fn choose<'py>(&mut self, py: Python<'py>, policy_id: i32) -> PyResult<Bound<'py, PyDict>> {
        let a = self.enc.choose(policy_id).map_err(enc_err)?;
        action_to_py(py, &a)
    }

    /// `action_to_mjai_json` for any policy id in the current state (`live=False`: riichi ids give `reach_dahai`).
    #[pyo3(signature = (policy_id, live=false))]
    fn action_to_mjai<'py>(
        &self,
        py: Python<'py>,
        policy_id: i32,
        live: bool,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.check_usable()?;
        match self.enc.action_to_mjai(policy_id, live) {
            None => Ok(None),
            Some(a) => Ok(Some(action_to_py(py, &a)?)),
        }
    }
}

/// Python -> serde_json::Value (dict / list / str / int / float / bool / None).
fn py_to_value(o: &Bound<'_, PyAny>) -> PyResult<Value> {
    if o.is_none() {
        Ok(Value::Null)
    } else if o.is_instance_of::<PyBool>() {
        Ok(Value::Bool(o.extract()?))
    } else if o.is_instance_of::<PyInt>() {
        match o.extract::<i64>() {
            Ok(i) => Ok(Value::from(i)),
            Err(_) => Ok(Value::from(o.extract::<u64>()?)),
        }
    } else if o.is_instance_of::<PyFloat>() {
        Ok(serde_json::Number::from_f64(o.extract()?)
            .map(Value::Number)
            .unwrap_or(Value::Null))
    } else if o.is_instance_of::<PyString>() {
        Ok(Value::String(o.extract()?))
    } else if let Ok(d) = o.cast::<PyDict>() {
        let mut m = serde_json::Map::new();
        for (k, v) in d.iter() {
            m.insert(k.extract::<String>()?, py_to_value(&v)?);
        }
        Ok(Value::Object(m))
    } else if o.is_instance_of::<PyList>() || o.is_instance_of::<pyo3::types::PyTuple>() {
        Ok(Value::Array(
            o.try_iter()?
                .map(|x| py_to_value(&x?))
                .collect::<PyResult<_>>()?,
        ))
    } else {
        Err(PyTypeError::new_err(format!(
            "cannot convert {} to JSON",
            o.get_type().name()?
        )))
    }
}

/// Mikiri hand-distance DPs for one hand. Returns `(tile_struct (34, 16) int8, seat_yaku (16,) int8,
/// waits (35,) uint64)`; `waits[:34]` is waits-after-discard per tile, `waits[34]` the current waits.
#[pyfunction]
#[pyo3(signature = (hand34, melds4, meld_count, seat_wind, round_wind))]
#[allow(clippy::type_complexity)]
fn private_distances<'py>(
    py: Python<'py>,
    hand34: Vec<i32>,
    melds4: Vec<u16>,
    meld_count: i32,
    seat_wind: i32,
    round_wind: i32,
) -> PyResult<(
    Bound<'py, PyArray2<i8>>,
    Bound<'py, PyArray1<i8>>,
    Bound<'py, PyArray1<u64>>,
)> {
    let h: [i32; 34] = hand34
        .try_into()
        .map_err(|_| PyValueError::new_err("hand34 must have 34 entries"))?;
    let m: [u16; 4] = melds4
        .try_into()
        .map_err(|_| PyValueError::new_err("melds4 must have 4 entries"))?;
    let r = mdist::compute_private_distances(&h, &m, meld_count, seat_wind, round_wind)
        .map_err(PyValueError::new_err)?;
    let ts: Vec<i8> = r.tile_struct.iter().flatten().copied().collect();
    let mut waits: Vec<u64> = r.waits_after_discard.to_vec();
    waits.push(r.waits_current);
    Ok((
        PyArray1::from_vec(py, ts).reshape([34, MDIST_F])?,
        PyArray1::from_vec(py, r.seat_yaku.to_vec()),
        PyArray1::from_vec(py, waits),
    ))
}

/// Batched [`private_distances`]: `hand34 (N, 34) int32`, `melds4 (N, 4) uint16`, `meld_count`,
/// `seat_wind`, `round_wind` as `(N,) int32`. Returns `(tile_struct (N, 34, 16) int8, seat_yaku (N, 16) int8,
/// waits (N, 35) uint64)`. Runs on `threads` rayon workers with the GIL released.
#[pyfunction]
#[pyo3(signature = (hand34, melds4, meld_count, seat_wind, round_wind, threads=1))]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn private_distances_batch<'py>(
    py: Python<'py>,
    hand34: PyReadonlyArray2<'py, i32>,
    melds4: PyReadonlyArray2<'py, u16>,
    meld_count: PyReadonlyArray1<'py, i32>,
    seat_wind: PyReadonlyArray1<'py, i32>,
    round_wind: PyReadonlyArray1<'py, i32>,
    threads: usize,
) -> PyResult<(
    Bound<'py, PyArray3<i8>>,
    Bound<'py, PyArray2<i8>>,
    Bound<'py, PyArray2<u64>>,
)> {
    use rayon::prelude::*;
    let n = hand34.shape()[0];
    if hand34.shape()[1] != 34 || melds4.shape() != [n, 4] {
        return Err(PyValueError::new_err(
            "expected hand34 (N, 34) and melds4 (N, 4)",
        ));
    }
    if meld_count.len() != n || seat_wind.len() != n || round_wind.len() != n {
        return Err(PyValueError::new_err(
            "meld_count / seat_wind / round_wind must have N entries",
        ));
    }
    // owned copies: the GIL is released below, so the caller's arrays must not be read while it can mutate them
    let hs = hand34.as_array().to_owned();
    let ms = melds4.as_array().to_owned();
    let (mc, sw, rw) = (
        meld_count.as_array().to_owned(),
        seat_wind.as_array().to_owned(),
        round_wind.as_array().to_owned(),
    );
    let one = |i: usize| -> Result<mdist::PrivateDistanceResult, String> {
        let mut h = [0i32; 34];
        for (d, s) in h.iter_mut().zip(hs.row(i).iter()) {
            *d = *s;
        }
        let mut m = [0u16; 4];
        for (d, s) in m.iter_mut().zip(ms.row(i).iter()) {
            *d = *s;
        }
        mdist::compute_private_distances(&h, &m, mc[i], sw[i], rw[i])
    };
    let results: Vec<Result<mdist::PrivateDistanceResult, String>> = py.detach(|| {
        if threads <= 1 {
            (0..n).map(one).collect()
        } else {
            match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
                Ok(pool) => pool.install(|| (0..n).into_par_iter().map(one).collect()),
                Err(_) => (0..n).map(one).collect(),
            }
        }
    });
    let mut ts = Vec::with_capacity(n * 34 * MDIST_F);
    let mut sy = Vec::with_capacity(n * MDIST_F);
    let mut wt = Vec::with_capacity(n * 35);
    for r in results {
        let r = r.map_err(PyValueError::new_err)?;
        ts.extend(r.tile_struct.iter().flatten().copied());
        sy.extend_from_slice(&r.seat_yaku);
        wt.extend_from_slice(&r.waits_after_discard);
        wt.push(r.waits_current);
    }
    Ok((
        PyArray1::from_vec(py, ts).reshape([n, 34, MDIST_F])?,
        PyArray1::from_vec(py, sy).reshape([n, MDIST_F])?,
        PyArray1::from_vec(py, wt).reshape([n, 35])?,
    ))
}
/// `apply_batch(encoders, events)`: `encoders[i].apply(e)` for every event `e` of `events[i]` in order, in one call
/// (one thread, GIL released). The encoders must be distinct objects. Returns, per encoder, a list of
/// `(MikiriFrame or None, last_event_reset)` per event. On an error the first one is raised (that encoder is poisoned
/// as with `apply`; the other encoders have applied their events).
#[pyfunction]
fn apply_batch<'py>(
    py: Python<'py>,
    encoders: Vec<Bound<'py, PyEncoder>>,
    events: Vec<Vec<Bound<'py, PyAny>>>,
) -> PyResult<Bound<'py, PyList>> {
    if encoders.len() != events.len() {
        return Err(PyValueError::new_err("encoders and events must have the same length"));
    }
    let evs: Vec<Vec<Event>> = events
        .iter()
        .map(|l| l.iter().map(event_from_py).collect::<PyResult<Vec<_>>>())
        .collect::<PyResult<_>>()?;
    // a repeated encoder fails its second borrow here
    let mut guards: Vec<PyRefMut<'py, PyEncoder>> = encoders
        .iter()
        .map(|e| e.try_borrow_mut().map_err(|_| PyValueError::new_err("apply_batch: encoders must be distinct")))
        .collect::<PyResult<_>>()?;
    for g in &guards {
        g.check_usable()?;
    }
    let mut encs: Vec<&mut PyEncoder> = guards.iter_mut().map(|g| &mut **g).collect();
    type Out = Result<Vec<(Option<PyFrame>, bool)>, String>;
    let results: Vec<Out> = py.detach(|| {
        encs.iter_mut()
            .zip(&evs)
            .map(|(enc, es)| es.iter().map(|ev| enc.apply_one(ev)).collect())
            .collect()
    });
    drop(encs);
    drop(guards);
    let out = PyList::empty(py);
    for r in results {
        let row = PyList::empty(py);
        for (frame, reset) in r.map_err(enc_err)? {
            let f = match frame {
                Some(f) => Bound::new(py, f)?.into_any(),
                None => py.None().into_bound(py),
            };
            row.append(PyTuple::new(py, [f, PyBool::new(py, reset).to_owned().into_any()])?)?;
        }
        out.append(row)?;
    }
    Ok(out)
}

/// The poll's array `name`, flat and copied (the GIL is released while it is read).
fn flat<T: numpy::Element + Copy>(poll: &Bound<'_, PyDict>, name: &str) -> PyResult<Vec<T>> {
    let a = poll
        .get_item(name)?
        .ok_or_else(|| PyValueError::new_err(format!("the poll has no '{name}'")))?;
    let a = a
        .cast::<PyArrayDyn<T>>()
        .map_err(|_| PyTypeError::new_err(format!("poll['{name}'] has an unexpected type")))?;
    Ok(a.try_readonly()?.as_slice()?.to_vec())
}

/// `MikiriSeats(games, bot, threads=1, east_only=False)`: all seats of a VecEnv with `games` slots, fed straight from its polls.
/// Per poll: `observe`, `write` the frames into arrays of `rows` rows, run the network over `steps`, `decide`.
#[pyclass(name = "MikiriSeats")]
struct PySeats {
    seats: Seats,
}

#[pymethods]
impl PySeats {
    #[new]
    #[pyo3(signature = (games, bot, threads=1, east_only=false))]
    fn new(games: usize, bot: &str, threads: usize, east_only: bool) -> PyResult<Self> {
        Ok(PySeats { seats: Seats::new(games, bot, threads, east_only).map_err(verr)? })
    }

    #[getter]
    fn games(&self) -> usize {
        self.seats.games()
    }

    /// Apply the poll's events to the seats of `ctrl` (bool, 4 per game). Returns `(rows, steps, checked, mismatches)`:
    /// the number of frames, `[(start, n, acted)]` per network step (the first `acted` rows of a step need logits), how
    /// many of our moves came back as events, and `[(stream, sent, played)]` for those that came back different.
    #[allow(clippy::type_complexity)]
    fn observe<'py>(
        &mut self,
        py: Python<'py>,
        poll: &Bound<'py, PyDict>,
        ctrl: PyReadonlyArray1<'py, bool>,
    ) -> PyResult<(usize, Vec<(usize, usize, usize)>, u64, Vec<(usize, Bound<'py, PyDict>, Bound<'py, PyDict>)>)> {
        let ev = EventRows {
            ev_offsets: flat(poll, "ev_offsets")?,
            ty: flat(poll, "ev_type")?,
            actor: flat(poll, "ev_actor")?,
            target: flat(poll, "ev_target")?,
            pai: flat(poll, "ev_pai")?,
            flags: flat(poll, "ev_flags")?,
            consumed: flat(poll, "ev_consumed")?,
            ky_offsets: flat(poll, "ky_offsets")?,
            ky_bakaze: flat(poll, "ky_bakaze")?,
            ky_kyoku: flat(poll, "ky_kyoku")?,
            ky_honba: flat(poll, "ky_honba")?,
            ky_kyotaku: flat(poll, "ky_kyotaku")?,
            ky_oya: flat(poll, "ky_oya")?,
            ky_dora_marker: flat(poll, "ky_dora_marker")?,
            ky_scores: flat(poll, "ky_scores")?,
            ky_tehais: flat(poll, "ky_tehais")?,
            oc_offsets: flat(poll, "oc_offsets")?,
            oc_deltas: flat(poll, "oc_deltas")?,
        };
        let new_game: Vec<bool> = flat(poll, "new_game")?;
        let ctrl = ctrl.as_slice()?.to_vec();
        let seats = &mut self.seats;
        py.detach(|| seats.observe(&ev, &new_game, &ctrl)).map_err(enc_err)?;
        let steps = self.seats.steps().iter().map(|s| (s.start, s.n, s.acted)).collect();
        let (n, bad) = self.seats.checked();
        let bad = bad
            .into_iter()
            .map(|(k, a, b)| Ok((k, action_to_py(py, a)?, action_to_py(py, b)?)))
            .collect::<PyResult<_>>()?;
        Ok((self.seats.rows(), steps, n, bad))
    }

    /// Copy the poll's frames into `cells` int16 `[rows, 39, 72]`, `mask` uint8 `[rows, 684]`, `stream` int32 `[rows]`
    /// (`4 * game + seat`) and `reset` uint8 `[rows]`.
    fn write(
        &self,
        mut cells: PyReadwriteArrayDyn<'_, i16>,
        mut mask: PyReadwriteArrayDyn<'_, u8>,
        mut stream: PyReadwriteArrayDyn<'_, i32>,
        mut reset: PyReadwriteArrayDyn<'_, u8>,
    ) -> PyResult<()> {
        self.seats
            .write(cells.as_slice_mut()?, mask.as_slice_mut()?, stream.as_slice_mut()?, reset.as_slice_mut()?)
            .map_err(verr)
    }

    /// Answer the poll from the masked logits float32 `[sum of acted, 684]` of its decision frames in step order. Returns
    /// `(ids int16, exact int32, problems, counts)`; `problems` are `(row, kan_select, move or None)` for the rows
    /// without an exact engine move, which stay -1.
    #[allow(clippy::type_complexity)]
    fn decide<'py>(
        &mut self,
        py: Python<'py>,
        poll: &Bound<'py, PyDict>,
        logits: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<(
        Bound<'py, PyArray1<i16>>,
        Bound<'py, PyArray1<i32>>,
        Vec<(usize, bool, Option<Bound<'py, PyDict>>)>,
        Bound<'py, PyDict>,
    )> {
        let d = DecisionRows {
            game: flat(poll, "game_idx")?,
            seat: flat(poll, "seat")?,
            kan_select: flat(poll, "kan_select")?,
            leg_offsets: flat(poll, "leg_offsets")?,
            leg_type: flat(poll, "leg_type")?,
            leg_tile: flat(poll, "leg_tile")?,
            leg_consumed: flat(poll, "leg_consumed")?,
            leg_tsumogiri: flat(poll, "leg_tsumogiri")?,
            leg_idx: flat(poll, "leg_idx")?,
        };
        let r = self.seats.decide(&d, logits.as_slice()?).map_err(verr)?;
        let problems = r
            .problems
            .iter()
            .map(|p| Ok((p.row, p.kan_select, p.mv.as_ref().map(|m| action_to_py(py, m)).transpose()?)))
            .collect::<PyResult<_>>()?;
        let c = PyDict::new(py);
        for (k, v) in [
            ("decisions", r.counts.decisions),
            ("asked", r.counts.asked),
            ("forced", r.counts.forced),
            ("kan_select", r.counts.kan_select),
            ("no_window", r.counts.no_window),
            ("inexact", r.counts.inexact),
            ("forced_disagree", r.counts.forced_disagree),
            ("forced_no_frame", r.counts.forced_no_frame),
        ] {
            c.set_item(k, v)?;
        }
        Ok((PyArray1::from_vec(py, r.action), PyArray1::from_vec(py, r.exact), problems, c))
    }
}

#[pymodule]
fn miai_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(private_distances, m)?)?;
    m.add_function(wrap_pyfunction!(private_distances_batch, m)?)?;
    m.add_function(wrap_pyfunction!(apply_batch, m)?)?;
    m.add_class::<PyEncoder>()?;
    m.add_class::<PyFrame>()?;
    m.add_class::<PySeats>()?;
    Ok(())
}
