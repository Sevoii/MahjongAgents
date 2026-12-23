// SPDX-License-Identifier: MIT
//! What riichienv's evaluator says of a win, for melds held fixed and many concealed hands: the interface of yamawake's
//! `HandEvaluator::verdict` (a patch to its riichienv-core), built here on the fork's stock `HandEvaluator::calc`, so the
//! repository keeps one riichienv.  The same han, fu and yakuman: `calc` runs the same `yaku::calculate_yaku`.

use riichienv_core::hand_evaluator::HandEvaluator;
use riichienv_core::types::{Conditions, Hand, Meld, MeldType};

use super::tiles::Counts;

/// An evaluator of the melds alone; `verdict` adds a concealed hand.
pub struct Verdict(HandEvaluator);

impl Verdict {
    /// `melds` in 136 ids, as `HandEvaluator::new` takes them.
    pub fn new(melds: Vec<Meld>) -> Self {
        Verdict(HandEvaluator::new(Vec::new(), melds))
    }

    /// (han, fu, yakuman) of the win, `None` when it does not win: the concealed `counts` (13 tiles, the win tile
    /// `win_tile` (136 id) then added; or 14 holding it) with `akas` red fives among them, no ura dora.
    pub fn verdict(
        &self,
        counts: &Counts,
        akas: u8,
        win_tile: u8,
        dora_indicators: &[u8],
        conditions: &Conditions,
    ) -> Option<(u32, u32, bool)> {
        let base = &self.0;
        let mut hand = Hand { counts: *counts };
        let mut full_hand = base.full_hand.clone();
        for (f, c) in full_hand.counts.iter_mut().zip(counts) {
            *f += *c;
        }
        // as `HandEvaluator::new`: a kan's fourth copy among the concealed counts reads as three (the melds hold 34 ids)
        for m in &base.melds {
            if matches!(m.meld_type, MeldType::Daiminkan | MeldType::Ankan | MeldType::Kakan)
                && hand.counts[m.tiles[0] as usize] == 4
            {
                hand.counts[m.tiles[0] as usize] = 3;
            }
        }
        let e = HandEvaluator {
            hand,
            full_hand,
            melds: base.melds.clone(),
            aka_dora_count: base.aka_dora_count + akas,
        };
        let r = e.calc(win_tile, dora_indicators.to_vec(), Vec::new(), Some(conditions.clone()));
        r.is_win.then_some((r.han, r.fu, r.yakuman))
    }
}
