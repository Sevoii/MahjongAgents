//! Wait points (pxr_mahjong.features.wait_points): per tenpai discard slot the mean points of a win on its waits, ron
//! and tsumo, as now and declaring riichi, weighted by the unseen copies.

use crate::rules::verdict::Verdict;
use riichienv_core::score::calculate_score;
use riichienv_core::types::{Conditions, Meld, Wind};

use super::actions::counts_of;
use crate::analytic::Features;
use crate::rules::tiles::{Counts, FIVES, bits, slot_kind};

const SCALE: f64 = 10_000.0;

/// The seat whose wins are scored.
pub struct Scorer<'a> {
    /// The evaluator of the melds alone.
    ev: Verdict,
    /// Black fives among the meld tiles, and the red ones.
    meld_fives: [u8; 3],
    meld_reds: [bool; 3],
    /// Dora indicators (136 ids).
    indicators: &'a [u8],
    seat_wind: Wind,
    round_wind: Wind,
}

impl<'a> Scorer<'a> {
    /// `winds`: the seat's and the round's, 0..3.
    pub fn new(melds: Vec<Meld>, indicators: &'a [u8], winds: (u8, u8)) -> Self {
        let (mut meld_fives, mut meld_reds) = ([0u8; 3], [false; 3]);
        for m in &melds {
            let c = counts_of(&m.tiles);
            for (i, &f) in FIVES.iter().enumerate() {
                let red = m.tiles.contains(&(4 * f as u8));
                meld_reds[i] |= red;
                meld_fives[i] += c[f] - u8::from(red);
            }
        }
        Scorer {
            ev: Verdict::new(melds),
            meld_fives,
            meld_reds,
            indicators,
            seat_wind: Wind::from(winds.0),
            round_wind: Wind::from(winds.1),
        }
    }

    /// The points of a win of the 13 tiles `h` (with the red fives `reds`) on kind `win` (0 without a yaku).
    pub fn points(
        &self,
        h: &Counts,
        reds: &[bool; 3],
        win: usize,
        tsumo: bool,
        riichi: bool,
    ) -> f64 {
        // a black copy of the winning kind while one is free, else the red one
        let mut id = 4 * win as u8 + 1;
        if let Some(i) = FIVES.iter().position(|&f| f == win)
            && h[win] - u8::from(reds[i]) + self.meld_fives[i] >= 3
        {
            if reds[i] || self.meld_reds[i] {
                return 0.0;
            }
            id = 4 * win as u8;
        }
        let cond = Conditions {
            tsumo,
            riichi,
            player_wind: self.seat_wind,
            round_wind: self.round_wind,
            ..Default::default()
        };
        let akas = reds.iter().filter(|&&r| r).count() as u8;
        let Some((han, fu, yakuman)) = self.ev.verdict(h, akas, id, self.indicators, &cond) else {
            return 0.0;
        };
        let dealer = self.seat_wind == Wind::East;
        let han = if yakuman { han } else { han.min(13) };
        let s = calculate_score(han as u8, fu as u8, dealer, tsumo, 0, 4);
        f64::from(match (tsumo, dealer) {
            (false, _) => s.pay_ron,
            (true, true) => 3 * s.pay_tsumo_ko,
            (true, false) => s.pay_tsumo_oya + 2 * s.pay_tsumo_ko,
        })
    }

    /// The 4 columns of every slot of `f` that leaves the 14 tiles `hand` tenpai: ron and tsumo as now, then declaring
    /// riichi (`riichi_ok` and a riichi slot). `out(slot, columns)` is called for those slots alone.
    pub(crate) fn slots(
        &self,
        hand: &Counts,
        reds: &[bool; 3],
        f: &Features,
        unseen: &Counts,
        riichi_ok: bool,
        in_riichi: bool,
        mut out: impl FnMut(usize, [f32; 4]),
    ) {
        for s in bits(f.slot_discard | f.slot_riichi).filter(|&s| f.shanten_after[s] == 0) {
            let (mut h, mut rd, k) = (*hand, *reds, slot_kind(s));
            h[k] -= 1;
            if s >= 34 {
                rd[s - 34] = false;
            }
            let total: u32 = bits(f.waits_after[s]).map(|t| u32::from(unseen[t])).sum();
            if total == 0 {
                continue;
            }
            let furiten = f.furiten_after >> s & 1 != 0;
            let mut cols = [0f32; 4];
            for (j, c) in cols.iter_mut().enumerate() {
                let (declare, tsumo) = (j >= 2, j % 2 == 1);
                if declare && !(riichi_ok && f.slot_riichi >> s & 1 != 0) || !tsumo && furiten {
                    continue;
                }
                let mut sum = 0.0f64;
                for t in bits(f.waits_after[s]).filter(|&t| unseen[t] > 0) {
                    let w = f64::from(unseen[t]) / f64::from(total);
                    sum += w * self.points(&h, &rd, t, tsumo, declare || in_riichi);
                }
                *c = (sum / SCALE) as f32;
            }
            out(s, cols);
        }
    }
}
