//! What the seats' batch shares with upstream's self-play engine (left out of this port: the VecEnv plays the games):
//! a batch's counts, the action index check, the batch items of the games' new events and a game row's writer.

use super::actions::N_ACTIONS;
use super::batch::{self as b, Out, Sizes};
use super::inputs::{Board, View};
use super::kyoku::Kyoku;
use super::sched::Step;

/// What a batch holds: its sizes, its new kyoku rows (the first entries of `c_fresh`) and the most new events of a row.
#[derive(Clone, Copy, Debug, Default)]
pub struct Counts {
    pub sizes: Sizes,
    pub fresh: usize,
    pub window: usize,
}

/// An action index, checked.
///
/// # Errors
/// Out of range.
pub fn index(i: i32) -> Result<usize, String> {
    usize::try_from(i)
        .ok()
        .filter(|&i| i < N_ACTIONS)
        .ok_or(format!("action index {i}"))
}

/// The batch items of the games' new events (`lens`: each game's number of them, in the games' order): by position in
/// a game's window, each position's in the order of the games.  The window's length (the most new events of a game).
pub fn event_items(lens: impl Iterator<Item = usize> + Clone, items: &mut Vec<usize>) -> usize {
    let mut at = Vec::new(); // games per position in the window
    for e in lens.clone() {
        at.resize(at.len().max(e), 0usize);
        at[..e].iter_mut().for_each(|n| *n += 1);
    }
    let window = at.len();
    let mut first = 0;
    for n in &mut at {
        first += std::mem::replace(n, first);
    }
    items.clear();
    for e in lens {
        items.extend(at[..e].iter_mut().map(|n| {
            *n += 1;
            *n - 1
        }));
    }
    window
}

/// A game row of a batch: its kyoku, the slot of its carried state, the public events since its last batch (`win`,
/// from the kyoku's event `t0` on), the game's index and the lines of the kyoku's mjai log so far.
pub struct Row<'a> {
    pub kyoku: &'a Kyoku,
    pub slot: i32,
    pub win: &'a [Step],
    pub t0: usize,
    pub id: i32,
    pub lines: usize,
}

impl Row<'_> {
    /// Write the row at `p.u`, its new events at `items` and its decisions (`views`) from `p.m` on (their discards
    /// after a call from `p.t` on).
    ///
    /// # Safety
    /// As `Out::at`: the rows from `p` on and the items are this row's.
    ///
    /// # Errors
    /// A decision's (`View::write`).
    pub unsafe fn write<'v, B: Board + 'v>(
        &self,
        out: &Out,
        p: &Sizes,
        items: &[usize],
        views: impl Iterator<Item = View<'v, B>>,
    ) -> Result<(), String> {
        unsafe {
            let u = p.u;
            out.at(b::CTX, u).copy_from_slice(&self.kyoku.ctx);
            out.at(b::C_SLOTS, u)[0] = self.slot;
            out.at(b::C_LEN, u)[0] = self.win.len() as i16;
            for (l, (s, &e)) in self.win.iter().zip(items).enumerate() {
                s.write(out, e);
                out.at(b::E_ROW, e)[0] = u as i32;
                out.at(b::E_POS, e)[0] = l as i32;
                out.at(b::E_TSTEP, e)[0] = (self.t0 + l) as i16;
            }
            self.kyoku.sched.write(out, u);
            let mut t = p.t;
            for (i, v) in views.enumerate() {
                let m = p.m + i;
                v.write(out, m, u, t)
                    .map_err(|e| format!("game {} seat {}: {e}", self.id, v.seat()))?;
                out.at(b::GAME, m)[0] = self.id;
                out.at(b::LINES, m)[0] = self.lines as i16;
                t += v.transitions();
            }
        }
        Ok(())
    }
}
