//! Analytic features of a decision root: per discard slot (shanten, effective and improving kinds, ukeire, waits,
//! ron yaku, furiten), the hand's own shanten and effective kinds, and one row per candidate.

use crate::rules::melds::Melds;
use crate::rules::tiles::{Counts, SLOTS};

mod candidates;
mod facts;
pub(crate) mod hand_value;
mod improving;
mod simd;
mod suits;
#[cfg(test)]
mod tests;

pub(crate) use candidates::call_discards;
use candidates::{cand_rows, discard_slots};

/// shanten_after of a slot off the hand.
pub(crate) const NO_SHANTEN: i8 = 99;
pub(crate) const C_DISCARD: u8 = 0;
pub(crate) const C_RIICHI: u8 = 1;
pub(crate) const C_PASS: u8 = 2;
pub(crate) const C_CHI: u8 = 3;
pub(crate) const C_PON: u8 = 4;
/// An own-turn kan (ankan, or kakan of a pon) of the kind `tile`.
pub(crate) const C_KAN: u8 = 5;
/// A daiminkan of the called tile `tile` (a slot).
pub(crate) const C_DAIMINKAN: u8 = 6;

/// A candidate: code, the tile (slot, -1 none), the tiles used (slots, -1 none).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cand {
    pub(crate) code: u8,
    pub(crate) tile: i16,
    pub(crate) used: [i16; 2],
}

/// The root seat's view.
pub(crate) struct Root<'a> {
    /// Concealed copies per kind (14 - 3 melds on a discard root, 13 - 3 melds on a call root).
    pub(crate) hand: Counts,
    /// The red 5m / 5p / 5s in the concealed hand.
    pub(crate) red: [bool; 3],
    /// 4 - melds.
    pub(crate) sets: usize,
    pub(crate) unseen: [u8; 34],
    /// Expected copies in the wall per kind.
    pub(crate) wall: [f64; 34],
    /// The kinds in the seat's own river (bit k).
    pub(crate) river: u64,
    /// The drawn tile's kind (a discard root after a draw).
    pub(crate) drawn: Option<usize>,
    pub(crate) melds: &'a Melds,
    pub(crate) seat_wind: u8,
    pub(crate) round_wind: u8,
    pub(crate) discard_root: bool,
    /// Per-slot facts of a discard root for the candidates' slots only (the others left at their defaults).
    pub(crate) slots_only: bool,
    pub(crate) cands: &'a [Cand],
}

/// Shanten, effective kinds (bit k) and ukeire of a 3n+1 hand.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Facts {
    pub(crate) shanten: i8,
    pub(crate) eff: u64,
    pub(crate) uv: f64,
    pub(crate) uw: f64,
}

/// One candidate's row.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CandRow {
    pub(crate) shanten: i8,
    pub(crate) uv: f64,
    pub(crate) uw: f64,
    pub(crate) has_yaku: bool,
    pub(crate) best_discard: i8,
}

/// A root's analytic features (masks: bit k of kind k; slot sets: bit s of slot s).
pub(crate) struct Features {
    pub(crate) slot_discard: u64,
    pub(crate) slot_riichi: u64,
    pub(crate) shanten_after: [i8; SLOTS],
    pub(crate) eff_after: [u64; SLOTS],
    pub(crate) improve_after: [u64; SLOTS],
    pub(crate) waits_after: [u64; SLOTS],
    pub(crate) waits_yaku: [u64; SLOTS],
    pub(crate) furiten_after: u64,
    pub(crate) ukeire_vis: [f64; SLOTS],
    pub(crate) ukeire_wall: [f64; SLOTS],
    pub(crate) shanten_now: i8,
    pub(crate) eff_now: u64,
    pub(crate) cands: Vec<CandRow>,
}

/// The features of a root; an error for a call without a legal discard.
pub(crate) fn features(r: &Root) -> Result<Features, &'static str> {
    let mut out = Features {
        slot_discard: 0,
        slot_riichi: 0,
        shanten_after: [NO_SHANTEN; SLOTS],
        eff_after: [0; SLOTS],
        improve_after: [0; SLOTS],
        waits_after: [0; SLOTS],
        waits_yaku: [0; SLOTS],
        furiten_after: 0,
        ukeire_vis: [0.0; SLOTS],
        ukeire_wall: [0.0; SLOTS],
        shanten_now: 0,
        eff_now: 0,
        cands: Vec::new(),
    };
    if r.discard_root {
        discard_slots(r, &mut out);
    }
    cand_rows(r, &mut out)?;
    Ok(out)
}

impl Features {
    /// The fields as int8 and float64 values in the order below (masks as 0/1 per kind, slot sets as 0/1 per slot).
    pub(crate) fn to_bytes(&self) -> (Vec<u8>, Vec<f64>) {
        let n = self.cands.len();
        let mut b = Vec::with_capacity(SLOTS * (5 + 4 * 34) + 35 + 3 * n);
        let set = |b: &mut Vec<u8>, m: u64, w: usize| b.extend((0..w).map(|i| (m >> i & 1) as u8));
        set(&mut b, self.slot_discard, SLOTS);
        set(&mut b, self.slot_riichi, SLOTS);
        b.extend(self.shanten_after.iter().map(|&x| x as u8));
        for rows in [
            &self.eff_after,
            &self.improve_after,
            &self.waits_after,
            &self.waits_yaku,
        ] {
            for &m in rows {
                set(&mut b, m, 34);
            }
        }
        set(&mut b, self.furiten_after, SLOTS);
        set(&mut b, self.eff_now, 34);
        b.push(self.shanten_now as u8);
        b.extend(self.cands.iter().map(|c| c.shanten as u8));
        b.extend(self.cands.iter().map(|c| u8::from(c.has_yaku)));
        b.extend(self.cands.iter().map(|c| c.best_discard as u8));
        let mut f = Vec::with_capacity(2 * SLOTS + 2 * n);
        f.extend_from_slice(&self.ukeire_vis);
        f.extend_from_slice(&self.ukeire_wall);
        f.extend(self.cands.iter().map(|c| c.uv));
        f.extend(self.cands.iter().map(|c| c.uw));
        (b, f)
    }
}
