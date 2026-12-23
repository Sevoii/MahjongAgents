//! The batch from the seats' own views (pxr_mahjong.play.seats).

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyBytes, PyTuple};
use riichienv_core::action::Action;

use super::engine::{self as h, Got, Room};
use crate::play::poll::{FIELDS, Poll, TYPES};
use crate::play::seats::Seats as Games;

/// A legal action of `seat`: a riichienv `Action`, or its (action type, tile, consumed tiles).
fn action(a: &Bound<'_, PyAny>, seat: u8) -> PyResult<Action> {
    let (t, tile, used): (usize, Option<u8>, Vec<u8>) = match a.cast::<PyTuple>() {
        Ok(t) => t.extract()?,
        Err(_) => (
            a.getattr("action_type")?.call_method0("__int__")?.extract()?,
            a.getattr("tile")?.extract()?,
            a.getattr("consume_tiles")?.extract()?,
        ),
    };
    let t = *TYPES
        .get(t)
        .ok_or_else(|| PyValueError::new_err(format!("action type {t}")))?;
    Ok(Action::new(t, tile, used, Some(seat)))
}

/// The policy's batch from the seats' own views (pxr_mahjong.play.seats.Seats wraps it).
#[pyclass]
struct Seats(Games);

#[pymethods]
impl Seats {
    /// Slots slot0 .. slot0 + slots for the games' carried states at first (more games held at once take the next
    /// numbers: `top`); threads write the batch; a game without a decision for `evict` rounds is dropped.
    #[new]
    #[pyo3(signature = (slots, threads=1, slot0=0, evict=500))]
    fn new(slots: usize, threads: usize, slot0: i32, evict: u64) -> PyResult<Self> {
        Games::new(slots, threads, slot0, evict)
            .map(Seats)
            .map_err(PyValueError::new_err)
    }

    /// A decision: the seat's mjai lines since its last decision, its legal actions (riichienv `Action`s or (type,
    /// tile, consumed)) and the tile it has just drawn.  The place in `legal` of the action it plays without a choice,
    /// else -1 (a row of the next batch).
    fn add(
        &mut self,
        game: i32,
        seat: u8,
        events: Vec<PyBackedStr>,
        legal: Vec<Bound<'_, PyAny>>,
        drawn: Option<u8>,
    ) -> PyResult<i64> {
        let legal = legal
            .iter()
            .map(|a| action(a, seat))
            .collect::<PyResult<Vec<_>>>()?;
        let k = self
            .0
            .add(game, usize::from(seat), &events, legal, drawn)
            .map_err(PyRuntimeError::new_err)?;
        Ok(k.map_or(-1, |k| k as i64))
    }

    /// The poll's arrays that `observe` takes, in order: (name, numpy type).
    #[staticmethod]
    fn poll_fields() -> Vec<(&'static str, &'static str)> {
        FIELDS.to_vec()
    }

    /// A whole VecEnv poll (`poll_fields` as little-endian bytes) instead of `add` per decision: int32 pairs, per
    /// controlled decision row its number in the poll and the place in its legal list of a move without a choice (-1:
    /// a row of the next batch; `apply` numbers the decisions in this order).
    fn observe<'py>(&mut self, py: Python<'py>, arrays: Vec<Bound<'py, PyBytes>>) -> PyResult<Bound<'py, PyBytes>> {
        let p = Poll::new(arrays.iter().map(|a| a.as_bytes()).collect()).map_err(PyValueError::new_err)?;
        let out = py.detach(|| self.0.observe(&p)).map_err(PyRuntimeError::new_err)?;
        let bytes: Vec<u8> = out.iter().flat_map(|&(i, k)| [i.to_le_bytes(), k.to_le_bytes()]).flatten().collect();
        Ok(PyBytes::new(py, &bytes))
    }

    /// Write the decisions waiting for the batch into `buffer` (laid out as `Engine.table(room)`), as many games as it
    /// has room for: its rows in each of the room's dimensions, the new kyoku rows and the most new events of a game
    /// row; None when none is left (which ends the round).
    fn collect(&mut self, py: Python<'_>, buffer: PyBuffer<u8>, room: Room) -> PyResult<Option<Got>> {
        let l = h::layout(room);
        let base = h::base_of(&buffer, &l)?;
        // `buffer` keeps the memory alive; the caller leaves it alone until the call returns.
        let c = py
            .detach(|| unsafe { self.0.collect(base as *mut u8, &l) })
            .map_err(PyRuntimeError::new_err)?;
        Ok(c.map(h::got))
    }

    /// The rows' action indices: per row (decision's number in the round, its action's place in its legal actions).
    fn apply(&mut self, py: Python<'_>, actions: PyBuffer<i32>) -> PyResult<Vec<(usize, usize)>> {
        let actions = actions.to_vec(py)?;
        self.0.apply(&actions).map_err(PyRuntimeError::new_err)
    }

    /// Drop a game (its slot freed): whether it was held.
    fn end(&mut self, game: i32) -> PyResult<bool> {
        self.0.end(game).map_err(PyRuntimeError::new_err)
    }

    /// The games held.
    #[getter]
    fn games(&self) -> usize {
        self.0.games()
    }

    /// One past the highest slot given out (the carried states need room for the slots below it).
    #[getter]
    fn top(&self) -> i32 {
        self.0.top()
    }
}

/// Adds the seats to the module.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Seats>()
}
