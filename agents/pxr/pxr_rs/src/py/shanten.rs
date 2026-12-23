//! Shanten of concealed hands.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use super::convert::check_shapes;
use riichienv_core::shanten::calc_shanten_from_counts;

/// Shanten of concealed hands (uint8 (B, 34)) with `sets` (uint8 (B,), tiles / 3) as int8 bytes, -1 complete.
#[pyfunction]
fn shanten_batch<'py>(py: Python<'py>, hands: &[u8], sets: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    let b = sets.len();
    check_shapes(hands.len() == b * 34 && sets.iter().all(|&s| s <= 4))?;
    let hs = hands.as_chunks::<34>().0;
    if let Some(i) = (0..b)
        .find(|&i| hs[i].iter().map(|&c| usize::from(c)).sum::<usize>() / 3 != usize::from(sets[i]))
    {
        return Err(PyValueError::new_err(format!(
            "hand {i}: sets {} is not its tiles / 3",
            sets[i]
        )));
    }
    let out: Vec<u8> = py.detach(|| {
        hs.iter()
            .zip(sets)
            .map(|(h, &s)| calc_shanten_from_counts(h, s) as u8)
            .collect()
    });
    Ok(PyBytes::new(py, &out))
}

/// Adds this file's functions to the module.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(shanten_batch, m)?)
}
