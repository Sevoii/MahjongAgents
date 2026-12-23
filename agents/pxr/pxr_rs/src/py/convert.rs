//! Argument parsing and output of the bindings: little-endian bytes, shape checks, the batch runner, melds and winds.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;

use crate::rules::melds::{MeldKind, meld_kind};

pub(super) fn i64s(b: &[u8]) -> Vec<i64> {
    b.as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect()
}

pub(super) fn f64s(b: &[u8]) -> Vec<f64> {
    b.as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect()
}

pub(super) fn check_shapes(ok: bool) -> PyResult<()> {
    if ok {
        Ok(())
    } else {
        Err(PyValueError::new_err("inconsistent shapes"))
    }
}

/// f(i) for the items i < b, in parallel threads (more than one item) with the GIL released.
pub(super) fn batch<T: Send>(py: Python<'_>, b: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    py.detach(|| {
        if b <= 1 {
            (0..b).map(&f).collect()
        } else {
            (0..b).into_par_iter().map(&f).collect()
        }
    })
}

/// float64 values as little-endian bytes.
pub(super) fn f64_bytes<'py, 'a>(
    py: Python<'py>,
    n: usize,
    v: impl Iterator<Item = &'a f64>,
) -> Bound<'py, PyBytes> {
    let mut bytes = Vec::with_capacity(n * 8);
    v.for_each(|x| bytes.extend_from_slice(&x.to_le_bytes()));
    PyBytes::new(py, &bytes)
}

/// Melds as (type code 0..4, [(kind, red)]).
pub(super) fn parse_melds(
    melds: Vec<(u8, Vec<(u8, bool)>)>,
) -> PyResult<Vec<(MeldKind, Vec<(u8, bool)>)>> {
    melds
        .into_iter()
        .map(|(t, tiles)| {
            let kind =
                meld_kind(t).ok_or_else(|| PyValueError::new_err(format!("meld type {t}")))?;
            Ok((kind, tiles))
        })
        .collect()
}

/// Whether the seat and round winds are wind kinds (27..30).
pub(super) fn winds_ok(seat_wind: u8, round_wind: u8) -> bool {
    (27..31).contains(&seat_wind) && (27..31).contains(&round_wind)
}

pub(super) fn arr34(v: &[u8]) -> PyResult<[u8; 34]> {
    v.try_into()
        .map_err(|_| PyValueError::new_err("expected 34 counts"))
}
