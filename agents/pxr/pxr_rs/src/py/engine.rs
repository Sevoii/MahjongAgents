//! The batch buffer's binding helpers (`pxr_rs.Seats` and `pxr_rs.batch_table`).

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::play::batch::{Layout, Sizes};
use crate::play::engine::Counts;

/// The buffer's bytes, and its arrays as (name, element type, offset in bytes, shape, which of `Room` is the first
/// dimension).
pub type Table = (
    usize,
    Vec<(&'static str, &'static str, usize, Vec<usize>, usize)>,
);

/// A buffer's room, or a batch's rows: decisions, game rows, new events, discards after a call.
pub type Room = (usize, usize, usize, usize);

/// A batch as `collect` gives it: its rows in each of the room's dimensions, the new kyoku rows and the most new
/// events of a game row.
pub type Got = (Room, usize, usize);

/// The layout of a buffer with this room.
pub fn layout((m, u, e, t): Room) -> Layout {
    Layout::new(Sizes { m, u, e, t })
}

/// The address of a buffer laid out by `l`, checked: writable, contiguous, as large as the layout and aligned to 4.
///
/// # Errors
/// Any of these fails.
pub fn base_of(buffer: &PyBuffer<u8>, l: &Layout) -> PyResult<usize> {
    if buffer.readonly() || !buffer.is_c_contiguous() || buffer.len_bytes() < l.bytes {
        return Err(PyValueError::new_err(format!(
            "a writable contiguous buffer of {} bytes is needed",
            l.bytes
        )));
    }
    let base = buffer.buf_ptr() as usize;
    if base % 4 != 0 {
        return Err(PyValueError::new_err(
            "the buffer must be aligned to 4 bytes",
        ));
    }
    Ok(base)
}

/// A batch's counts as `collect` gives them.
pub fn got(c: Counts) -> Got {
    (
        (c.sizes.m, c.sizes.u, c.sizes.e, c.sizes.t),
        c.fresh,
        c.window,
    )
}

/// The arrays of a buffer with this room.
#[cfg(feature = "extension-module")]
#[pyfunction]
#[pyo3(name = "batch_table")]
pub fn table(room: Room) -> Table {
    let l = layout(room);
    (l.bytes, l.table())
}
