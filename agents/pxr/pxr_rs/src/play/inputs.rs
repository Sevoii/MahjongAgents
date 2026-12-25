//! One decision's arrays (pxr_mahjong.features.decision and .batch), from what the seat sees of the game (`Board`:
//! riichienv's state, or a seat's view fed by its mjai events) and the kyoku's events.

use std::cell::RefCell;

use crate::sp::{self, EvalCache, Solver};
use riichienv_core::action::{Action, ActionType};
use riichienv_core::state::GameState;
use riichienv_core::types::{Meld, MeldType};

use super::actions::{PASS, RIICHI0, counts_of, red_of, slot_of};
use super::batch::{self as b, Out};
use super::kyoku::{Kyoku, LIVE_WALL};
use super::points::Scorer;
use super::sched::{ANKAN, CHI, KAKAN, PON, dora_kind};
use crate::analytic::hand_value::{HV_N, MeldFacts, hand_value_rows, meld_facts};
use crate::analytic::{
    C_CHI, C_DAIMINKAN, C_DISCARD, C_PASS, C_PON, C_RIICHI, Cand, Features, NO_SHANTEN, Root,
    call_discards, features,
};
use crate::rules::melds::{MeldKind, meld_kind};
use crate::rules::shanten::HandShanten;
use crate::rules::tiles::{Counts, FIVES, SLOTS, bits, slot_kind};

const ROW_F: usize = 21;
const HV0: usize = 7; // the rows' first hand-value column
const WP0: usize = 17; // the rows' first wait-point column
const DP_T: usize = 17; // DP curve entries kept
const DP_F: usize = 56;
const DP_EXP_SCALE: f64 = 10_000.0;
/// The DP's verdict cache is emptied above this many entries.
const EVAL_CAP: usize = 1 << 16;

thread_local! {
    static EVAL: RefCell<EvalCache> = RefCell::new(EvalCache::default());
}

type MeldTiles = Vec<(MeldKind, Vec<(u8, bool)>)>;

/// What a decision's arrays read of the game besides the kyoku's events: the deciding seat's own tiles and what every
/// seat sees.  Tiles are 136 ids, of which only the kind and whether it is a red five count.
pub trait Board {
    /// A seat's concealed tiles (only the deciding seat's are read).
    fn hand(&self, seat: usize) -> &[u8];
    fn melds(&self, seat: usize) -> &[Meld];
    fn discards(&self, seat: usize) -> &[u8];
    /// The tile just drawn by the seat to act, if any.
    fn drawn(&self) -> Option<u8>;
    fn score(&self, seat: usize) -> i32;
    fn oya(&self) -> u8;
    fn round_wind(&self) -> u8;
    fn honba(&self) -> u8;
    /// The riichi sticks on the table.
    fn sticks(&self) -> u32;
    /// The dora indicators.
    fn doras(&self) -> &[u8];
    /// The live wall's tiles left.
    fn live(&self) -> u8;
}

impl Board for GameState {
    #[inline]
    fn hand(&self, seat: usize) -> &[u8] {
        &self.players[seat].hand
    }
    #[inline]
    fn melds(&self, seat: usize) -> &[Meld] {
        &self.players[seat].melds
    }
    #[inline]
    fn discards(&self, seat: usize) -> &[u8] {
        &self.players[seat].discards
    }
    #[inline]
    fn drawn(&self) -> Option<u8> {
        self.drawn_tile
    }
    #[inline]
    fn score(&self, seat: usize) -> i32 {
        self.players[seat].score
    }
    #[inline]
    fn oya(&self) -> u8 {
        self.oya
    }
    #[inline]
    fn round_wind(&self) -> u8 {
        self.round_wind
    }
    #[inline]
    fn honba(&self) -> u8 {
        self.honba
    }
    #[inline]
    fn sticks(&self) -> u32 {
        self.riichi_sticks
    }
    #[inline]
    fn doras(&self) -> &[u8] {
        &self.wall.dora_indicators
    }
    #[inline]
    fn live(&self) -> u8 {
        self.wall.drawable_count
    }
}

/// The seat's view of one decision.
pub struct View<'a, B: Board = GameState> {
    st: &'a B,
    k: &'a Kyoku,
    seat: usize,
    mask: u128,
    reaction: bool,
    hand: Counts,
    reds: [bool; 3],
    melds: MeldTiles,
    unseen: Counts,
    red_seen: [bool; 3],
    /// The round's and the seat's winds, 0..3.
    round: u8,
    wind: u8,
    cands: Vec<Cand>,
}

/// The candidates of a reaction: pass, the daiminkan, then each distinct pon and chi (game.calls.call_candidates).
fn call_candidates(legal: &[Action]) -> Vec<Cand> {
    let mut out = vec![Cand {
        code: C_PASS,
        tile: -1,
        used: [-1, -1],
    }];
    let slot = |a: &Action| a.tile.map_or(-1, |t| slot_of(t) as i16);
    if let Some(a) = legal
        .iter()
        .find(|a| a.action_type == ActionType::Daiminkan)
    {
        out.push(Cand {
            code: C_DAIMINKAN,
            tile: slot(a),
            used: [-1, -1],
        });
    }
    let n = out.len();
    for a in legal {
        let code = match a.action_type {
            ActionType::Pon => C_PON,
            ActionType::Chi => C_CHI,
            _ => continue,
        };
        let mut used = [
            slot_of(a.consume_tiles[0]) as i16,
            slot_of(a.consume_tiles[1]) as i16,
        ];
        used.sort_unstable();
        if !out[n..].iter().any(|c| c.code == code && c.used == used) {
            out.push(Cand {
                code,
                tile: slot(a),
                used,
            });
        }
    }
    out[n..].sort_by_key(|c| (std::cmp::Reverse(c.code), c.used));
    out
}

/// The reaction row (decision.REACT_ACTIONS) of a call candidate.
fn react_row(c: &Cand) -> usize {
    let red = usize::from(c.used.iter().any(|&u| u >= 34));
    match c.code {
        C_PASS => 0,
        C_DAIMINKAN => 1,
        C_PON => 8 + red,
        _ => {
            let called = slot_kind(c.tile as usize);
            2 + 2 * c
                .used
                .iter()
                .filter(|&&u| slot_kind(u as usize) < called)
                .count()
                + red
        }
    }
}

fn is_call(c: &Cand) -> bool {
    c.code == C_CHI || c.code == C_PON
}

impl<'a, B: Board> View<'a, B> {
    /// The decision of `seat` over the legal actions `legal` (`mask`: their indices).
    pub fn new(st: &'a B, k: &'a Kyoku, seat: usize, legal: &[Action], mask: u128) -> Self {
        let own = st.hand(seat);
        let reaction = mask >> PASS & 1 != 0;
        let hand = counts_of(own);
        let reds = std::array::from_fn(|i| own.contains(&(4 * FIVES[i] as u8)));
        let melds = st
            .melds(seat)
            .iter()
            .map(|m| {
                let kind = meld_kind(m.meld_type as u8).expect("a meld type");
                (
                    kind,
                    m.tiles
                        .iter()
                        .map(|&t| (t / 4, red_of(t).is_some()))
                        .collect(),
                )
            })
            .collect();
        let cands = if reaction {
            call_candidates(legal)
        } else {
            let of = |code, lo: usize| {
                bits((mask >> lo) as u64 & ((1 << SLOTS) - 1)).map(move |s| Cand {
                    code,
                    tile: s as i16,
                    used: [-1; 2],
                })
            };
            of(C_DISCARD, 0).chain(of(C_RIICHI, RIICHI0)).collect()
        };
        View {
            st,
            k,
            seat,
            mask,
            reaction,
            hand,
            reds,
            melds,
            unseen: std::array::from_fn(|i| 4 - (k.vis[i] + hand[i]).min(4)),
            red_seen: std::array::from_fn(|i| reds[i] || k.red_seen[i]),
            round: st.round_wind(),
            wind: (seat as u8 + 4 - st.oya()) % 4,
            cands,
        }
    }

    /// The deciding seat.
    pub fn seat(&self) -> usize {
        self.seat
    }

    /// The decision's rows of the `t_*` arrays: the discards after each chi and pon.
    pub fn transitions(&self) -> usize {
        let calls = self.cands.iter().filter(|c| is_call(c));
        calls
            .map(|c| call_discards(&self.hand, &self.reds, c).0.count_ones() as usize)
            .sum()
    }

    /// Write decision `m` of kyoku row `rb` with its transitions from row `t` on.
    ///
    /// # Safety
    /// As `Out::at`: these rows are this caller's.
    ///
    /// # Errors
    /// A call without a legal discard.
    pub unsafe fn write(
        &self,
        out: &Out,
        m: usize,
        rb: usize,
        t: usize,
    ) -> Result<(), String> {
        let (st, k, seat) = (self.st, self.k, self.seat);
        let sets = 4 - self.melds.len();
        let river = st
            .discards(seat)
            .iter()
            .fold(0u64, |a, &d| a | 1 << (d / 4));
        let drawn = if self.reaction { None } else { st.drawn() };
        let unseen_f = self.unseen.map(f64::from);
        let root = Root {
            hand: self.hand,
            red: self.reds,
            sets,
            unseen: self.unseen,
            wall: unseen_f,
            river,
            drawn: drawn.map(|d| usize::from(d / 4)),
            melds: &self.melds,
            seat_wind: 27 + self.wind,
            round_wind: 27 + self.round,
            discard_root: !self.reaction,
            slots_only: false,
            cands: &self.cands,
        };
        let f = features(&root)?;
        // the hand-value rows
        let mut dora = [0u8; 34];
        st.doras()
            .iter()
            .for_each(|&i| dora[usize::from(dora_kind(i / 4))] += 1);
        let dora_f = dora.map(f64::from);
        let mut yak = [false; 34];
        [
            31,
            32,
            33,
            27 + usize::from(self.wind),
            27 + usize::from(self.round),
        ]
        .iter()
        .for_each(|&i| yak[i] = true);
        let facts = meld_facts(self.melds.iter().map(|(_, t)| t.as_slice()), &yak);
        let cand_rows: Vec<[i64; 4]> = self
            .cands
            .iter()
            .map(|c| {
                [
                    i64::from(c.code),
                    i64::from(c.tile),
                    i64::from(c.used[0]),
                    i64::from(c.used[1]),
                ]
            })
            .collect();
        let best: Vec<i64> = f.cands.iter().map(|c| i64::from(c.best_discard)).collect();
        let (hv_slot, hv_cand) = hand_value_rows(
            &self.hand,
            &self.reds.map(u8::from),
            &facts,
            &dora_f,
            &yak,
            !self.reaction,
            &cand_rows,
            &best,
        );
        let target = if self.reaction { k.target } else { None };

        unsafe {
            // the decision and the reader's read-out request
            out.at(b::RB, m)[0] = rb as i32;
            out.at(b::RT, m)[0] = k.ev.len() as i16 - 1;
            out.at(b::RO, m)[0] = seat as u8;
            out.at(b::OWN, m).copy_from_slice(&self.hand);
            let vis = out.at(b::VIS, m);
            (0..34).for_each(|i| vis[i] = k.vis[i].min(4));
            out.at(b::LIVE, m)[0] = st.live();
            out.at(b::DRAWN, m)[0] = drawn.map_or(-1, |d| (d / 4) as i8);
            out.at(b::DKIND, m)[0] = match (self.reaction, k.last) {
                (true, KAKAN | ANKAN) => 3,
                (true, _) => 2,
                (false, CHI | PON) => 1,
                _ => 0,
            };
            let melds = out.at(b::MELDS, m);
            (0..3).for_each(|j| melds[j] = k.calls[(seat + j + 1) % 4]);
            let legal = out.at(b::LEGAL, m);
            (0..legal.len()).for_each(|i| legal[i] = (self.mask >> i & 1) as u8);

            // the discard slots
            let rows = out.at(b::ROWS, m);
            rows.fill(0.0);
            let eff = out.at(b::EFF_AFTER, m);
            eff.fill(0);
            let rel = out.at(b::HAND_REL, m);
            rel.fill(0);
            if !self.reaction {
                for s in (0..SLOTS).filter(|&s| f.shanten_after[s] != NO_SHANTEN) {
                    slot_row(
                        &f,
                        s,
                        &hv_slot[s],
                        f.ukeire_vis[s] as f32 / 20.0,
                        &mut rows[ROW_F * s..][..ROW_F],
                    );
                    bits(f.eff_after[s]).for_each(|j| eff[34 * s + j] = 1);
                }
                for i in 0..34 {
                    // only the red copy held: the red slot's
                    let red = FIVES.iter().position(|&v| v == i);
                    let s = match red {
                        Some(r) if f.shanten_after[i] == NO_SHANTEN => 34 + r,
                        _ => i,
                    };
                    let masks = [
                        f.eff_after[s],
                        f.improve_after[s],
                        f.waits_after[s],
                        f.waits_yaku[s],
                    ];
                    for (c, &mk) in masks.iter().enumerate() {
                        bits(mk).for_each(|j| rel[4 * (34 * i + j) + c] = 1);
                    }
                }
                let melds = st.melds(seat).to_vec();
                let scorer = Scorer::new(melds, st.doras(), (self.wind, self.round));
                scorer.slots(
                    &self.hand,
                    &self.reds,
                    &f,
                    &self.unseen,
                    true,
                    k.reach[seat],
                    |s, c| {
                        rows[ROW_F * s + WP0..][..4].copy_from_slice(&c);
                    },
                );
            }

            // the reactions
            let (react, react_hv) = (out.at(b::REACT, m), out.at(b::REACT_HV, m));
            react.fill(0.0);
            react_hv.fill(0.0);
            let react_eff = out.at(b::REACT_EFF, m);
            react_eff.fill(0);
            if self.reaction {
                for ((c, row), hv) in self.cands.iter().zip(&f.cands).zip(&hv_cand) {
                    let r = react_row(c);
                    react[5 * r] = (f32::from(row.shanten) + 1.0) / 8.0;
                    react[5 * r + 1] = row.uv as f32 / 20.0;
                    react[5 * r + 3] = f32::from(u8::from(row.has_yaku));
                    react[5 * r + 4] = 1.0;
                    react_hv[HV_N * r..][..HV_N].copy_from_slice(hv);
                }
                bits(f.eff_now).for_each(|j| react_eff[j] = 1);
                if let Some(c) = self.cands.iter().find(|c| c.code == C_DAIMINKAN) {
                    let mut h = self.hand;
                    h[slot_kind(c.tile as usize)] -= 3;
                    let open = (0..34).filter(|&j| h[j] < 4).fold(0u64, |a, j| a | 1 << j);
                    bits(HandShanten::new(&h, sets - 1).lowering_draws(open))
                        .for_each(|j| react_eff[34 + j] = 1);
                }
                self.calls(out, m, t, &root, &facts, (&dora_f, &yak), react_eff)?;
            }

            self.own_static(out.at(b::OWN_STATIC, m), &f, &dora, drawn);
            self.globals(out, m, &f, target.map(|t| (t.actor, t.kan)));
            self.dp(out, m, &f, &dora, target.map_or(seat, |t| t.actor));
        }
        Ok(())
    }

    /// own_static (34, 19).
    fn own_static(&self, x: &mut [f32], f: &Features, dora: &[u8; 34], drawn: Option<u8>) {
        const F: usize = 19;
        x.fill(0.0);
        let five = |k: usize| FIVES.iter().position(|&v| v == k);
        for k in 0..34 {
            let (held, unseen) = (self.hand[k], self.unseen[k]);
            let (red, red_unseen) = five(k).map_or((0, 0), |i| {
                (u8::from(self.reds[i]), u8::from(!self.red_seen[i]))
            });
            let r = &mut x[F * k..][..F];
            r[0] = f32::from(held - red) / 4.0;
            r[1] = f32::from(red);
            r[12] = f32::from(unseen.saturating_sub(red_unseen)) / 4.0;
            r[13] = f32::from(red_unseen);
            r[14] = f32::from(dora[k]) / 4.0;
            let yak = u8::from(k >= 31)
                + u8::from(k == 27 + usize::from(self.wind))
                + u8::from(k == 27 + usize::from(self.round));
            r[15] = (f64::from(yak) / 3.0) as f32;
        }
        for (kind, tiles) in &self.melds {
            for &(k, red) in tiles {
                x[F * usize::from(k) + if red { 7 } else { 2 + *kind as usize }] +=
                    if red { 1.0 } else { 0.25 };
            }
        }
        if let Some(d) = drawn {
            x[F * usize::from(d / 4) + 8 + usize::from(red_of(d).is_some())] = 1.0;
        }
        for &d in self.st.discards(self.seat) {
            let red = red_of(d).is_some();
            x[F * usize::from(d / 4) + 10 + usize::from(red)] += if red { 1.0 } else { 0.25 };
        }
        if let (true, Some(t)) = (self.reaction, self.k.target) {
            x[F * t.kind + 16 + usize::from(t.red)] = 1.0;
        }
        bits(f.eff_now).for_each(|k| x[F * k + 18] = 1.0);
    }

    /// glob_pre (35) and seat5 (3, 5); `target`: a reaction's (the seat it answers, a kan to rob).
    ///
    /// # Safety
    /// As `write`.
    unsafe fn globals(&self, out: &Out, m: usize, f: &Features, target: Option<(usize, bool)>) {
        let (st, k, seat) = (self.st, self.k, self.seat);
        let score = |j: usize| st.score((seat + j) % 4) as f32;
        let dealer = (usize::from(st.oya()) + 4 - seat) % 4;
        let furiten = self.reaction && f.shanten_now == 0 && {
            let mut since = k.since[seat];
            if let (super::sched::DAHAI, Some(t)) = (k.last, k.target) {
                since[t.kind] -= u8::from(t.actor != seat);
            }
            bits(f.eff_now).any(|j| since[j] > 0)
        };
        let (round, kyoku) = (usize::from(st.round_wind()), usize::from(st.oya()) + 1);
        let flag = |x: bool| f32::from(u8::from(x));
        let (g, seats) = unsafe { (out.at(b::GLOB_PRE, m), out.at(b::SEAT5, m)) };
        g.fill(0.0);
        g[round.min(3)] = 1.0;
        g[4 + kyoku - 1] = 1.0;
        g[8] = f32::from(st.honba()) / 4.0;
        g[9] = st.sticks() as f32 / 4.0;
        g[10 + usize::from(self.wind)] = 1.0;
        g[14 + dealer] = 1.0;
        g[18] = f32::from(st.live()) / 70.0;
        g[19] = st.discards(seat).len() as f32 / 24.0;
        g[20] = (score(0) - 25000.0) / 10000.0;
        g[21] = flag(furiten);
        g[22] = flag(round >= 1);
        g[23] = flag(round >= 2);
        g[24] = flag(round >= 1 && kyoku == 4);
        g[25] = flag(self.reaction);
        g[26] = flag(target.is_some_and(|t| t.1));
        g[27 + (f.shanten_now + 1).clamp(0, 7) as usize] = 1.0;
        for j in 1..4 {
            let r = &mut seats[5 * (j - 1)..][..5];
            let s = (seat + j) % 4;
            r[0] = flag(k.reach[s]);
            r[1] = (score(j) - 25000.0) / 10000.0;
            r[2] = (score(j) - score(0)) / 10000.0;
            r[3] = flag(dealer == j);
            r[4] = flag(target.is_some_and(|t| t.0 == s));
        }
    }

    /// The discards after each chi and pon: the `t_*` rows from `t` on and the calls' rows of react_eff.
    ///
    /// # Safety
    /// As `write`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn calls(
        &self,
        out: &Out,
        m: usize,
        mut t: usize,
        root: &Root,
        facts: &MeldFacts,
        (dora, yak): (&[f64; 34], &[bool; 34]),
        react_eff: &mut [u8],
    ) -> Result<(), String> {
        for c in self.cands.iter().filter(|c| is_call(c)) {
            let (slots, h11) = call_discards(&self.hand, &self.reds, c);
            let mut reds = self.reds;
            c.used
                .iter()
                .filter(|&&u| u >= 34)
                .for_each(|&u| reds[u as usize - 34] = false);
            let tiles: Vec<(u8, bool)> = [c.used[0], c.used[1], c.tile]
                .iter()
                .map(|&s| (slot_kind(s as usize) as u8, s >= 34))
                .collect();
            let mf = add_meld(facts, &tiles, yak);
            let mut melds = self.melds.clone();
            melds.push((
                if c.code == C_CHI {
                    MeldKind::Chi
                } else {
                    MeldKind::Pon
                },
                tiles,
            ));
            let cands: Vec<Cand> = bits(slots)
                .map(|s| Cand {
                    code: C_DISCARD,
                    tile: s as i16,
                    used: [-1; 2],
                })
                .collect();
            let f = features(&Root {
                hand: h11,
                red: reds,
                sets: root.sets - 1,
                drawn: None,
                melds: &melds,
                discard_root: true,
                slots_only: true,
                cands: &cands,
                ..*root
            })?;
            let (hv, _) =
                hand_value_rows(&h11, &reds.map(u8::from), &mf, dora, yak, true, &[], &[]);
            let t0 = t;
            let row = react_row(c);
            for s in bits(slots) {
                unsafe {
                    let x = out.at(b::T_ROWS, t);
                    x.fill(0.0);
                    slot_row(&f, s, &hv[s], (f.ukeire_vis[s] / 20.0) as f32, x);
                    let eff = out.at(b::T_EFF, t);
                    eff.fill(0);
                    bits(f.eff_after[s]).for_each(|j| eff[j] = 1);
                    out.at(b::T_DEC, t)[0] = m as i32;
                    out.at(b::T_ROW, t)[0] = row as u8 - 2;
                    out.at(b::T_SLOT, t)[0] = s as u8;
                }
                t += 1;
            }
            if bits(slots).any(|s| f.shanten_after[s] == 0) {
                let mut ms = self.st.melds(self.seat).to_vec();
                ms.push(called_meld(&melds[melds.len() - 1]));
                let scorer = Scorer::new(ms, self.st.doras(), (self.wind, self.round));
                scorer.slots(&h11, &reds, &f, &self.unseen, false, false, |s, cols| {
                    let i = t0 + (slots & ((1 << s) - 1)).count_ones() as usize;
                    let x = unsafe { out.at(b::T_ROWS, i) };
                    x[WP0..].copy_from_slice(&cols);
                });
            }
            // the best discard: the lowest shanten, then the most unseen ukeire, then the slot
            let key = |s: usize| {
                (
                    f.shanten_after[s],
                    std::cmp::Reverse(f.ukeire_vis[s] as u32),
                    s,
                )
            };
            let best = bits(slots)
                .min_by_key(|&s| key(s))
                .ok_or("a call without a legal discard")?;
            bits(f.eff_after[best]).for_each(|j| react_eff[34 * row + j] = 1);
        }
        Ok(())
    }

    /// dp_rows (37, 56) and dp_hand (4): yamawake's run_sp at shanten 1 or 0, the seat not in riichi. `prev`: the seat
    /// whose tile a reaction answers (else the own one).
    ///
    /// # Safety
    /// As `write`.
    unsafe fn dp(&self, out: &Out, m: usize, f: &Features, dora: &[u8; 34], prev: usize) {
        let (st, k, seat) = (self.st, self.k, self.seat);
        let (rows, hand) = unsafe { (out.at(b::DP_ROWS, m), out.at(b::DP_HAND, m)) };
        rows.fill(0.0);
        hand.fill(0.0);
        if f.shanten_now > 1 || k.reach[seat] {
            return;
        }
        let (discards, melds) = (st.discards(seat), st.melds(seat));
        let drawable = i32::from(st.live());
        debug_assert!(drawable <= LIVE_WALL);
        let pool = drawable - (seat as i32 - prev as i32).rem_euclid(4);
        let menzen = !k.opened[seat];
        let input = sp::Input {
            hand: self.hand,
            akas_in_hand: self.reds,
            seen_counts: self.unseen.map(|u| 4 - u),
            akas_seen: self.red_seen,
            draws_left: pool.div_euclid(4).max(0) as usize,
            own_turn: !self.reaction,
            last_draw_is_haitei: pool >= 0 && pool % 4 == 0,
            double_riichi_possible: !self.reaction && discards.is_empty() && k.calls == [0; 4],
            riichi_when_tenpai: menzen && st.score(seat) >= 1000 && drawable >= 4,
            is_menzen: menzen,
            player_wind: 27 + self.wind,
            round_wind: 27 + self.round,
            dora_indicators: st.doras().iter().map(|&i| i / 4).collect(),
            // As the original does (pxr-mahjong 87a59b0, native/pxr_rs/src/play/inputs.rs:654): the DP counts the dora
            // indicators over `melds` too, so a dora in a meld counts twice. Kept, so that the network gets the inputs it was made for.
            meld_dora_han: self
                .melds
                .iter()
                .flat_map(|(_, t)| t)
                .map(|&(t, red)| u32::from(dora[usize::from(t)]) + u32::from(red))
                .sum(),
            melds: melds
                .iter()
                .map(|m| {
                    (
                        m.meld_type as u8,
                        m.tiles.clone(),
                        m.meld_type != MeldType::Ankan,
                        0,
                    )
                })
                .collect(),
            collect_tiles: Vec::new(),
            ron: None,
        };
        let cands = EVAL.with_borrow_mut(|eval| {
            eval.bound(EVAL_CAP);
            if self.reaction {
                return Solver::run_cached(&input, eval);
            }
            let mut solver = Solver::with_eval_cache(&input, std::mem::take(eval));
            let out = solver.run();
            *eval = solver.take_eval_cache().expect("the cache attached above");
            out
        });
        let mut best = 0.0f64;
        for c in &cands {
            let n = c.ev.len().min(DP_T);
            if n > 0 {
                best = best.max(c.ev[0]);
            }
            let Ok(t) = usize::try_from(c.tile_type) else {
                if n > 0 {
                    hand[..3].copy_from_slice(&[
                        c.tenpai[0] as f32,
                        c.win[0] as f32,
                        (c.ev[0] / DP_EXP_SCALE) as f32,
                    ]);
                }
                continue;
            };
            let red = FIVES
                .iter()
                .position(|&v| v == t)
                .filter(|_| c.discard_is_aka);
            let r = &mut rows[DP_F * red.map_or(t, |i| 34 + i)..][..DP_F];
            r[0] = 1.0;
            for i in 0..n {
                r[1 + i] = c.tenpai[i] as f32;
                r[1 + DP_T + i] = c.win[i] as f32;
                r[1 + 2 * DP_T + i] = (c.ev[i] / DP_EXP_SCALE) as f32;
            }
        }
        hand[3] = (best / DP_EXP_SCALE) as f32;
    }
}

/// The first 17 columns of slot s's row (layout.slot_rows); `uv`: its ukeire column.
fn slot_row(f: &Features, s: usize, hv: &[f32; HV_N], uv: f32, x: &mut [f32]) {
    let bit = |m: u64| (m >> s & 1) as f32;
    let count = |m: u64, d: f32| m.count_ones() as f32 / d;
    x[0] = bit(f.slot_discard);
    x[1] = bit(f.slot_riichi);
    x[2] = 1.0;
    x[3] = (f64::from(f.shanten_after[s].clamp(0, 6)) / 6.0) as f32;
    x[4] = bit(f.furiten_after);
    x[5] = uv;
    x[HV0..HV0 + HV_N].copy_from_slice(hv);
    x[13] = count(f.eff_after[s], 20.0);
    x[14] = count(f.improve_after[s], 20.0);
    x[15] = count(f.waits_after[s], 10.0);
    x[16] = count(f.waits_yaku[s], 10.0);
}

/// The melds' facts with one more meld.
fn add_meld(m: &MeldFacts, tiles: &[(u8, bool)], yak: &[bool; 34]) -> MeldFacts {
    let n = meld_facts([tiles], yak);
    MeldFacts {
        counts: std::array::from_fn(|k| m.counts[k] + n.counts[k]),
        red: m.red + n.red,
        yakuhai_sets: m.yakuhai_sets + n.yakuhai_sets,
        tanyao_ok: m.tanyao_ok && n.tanyao_ok,
    }
}

/// A chi or pon as riichienv's meld, its tiles' ids by kind and redness.
fn called_meld((kind, tiles): &(MeldKind, Vec<(u8, bool)>)) -> Meld {
    let mut ids: Vec<u8> = Vec::with_capacity(tiles.len());
    for &(k, red) in tiles {
        let same = ids
            .iter()
            .filter(|&&t| t / 4 == k && red_of(t).is_none())
            .count() as u8;
        ids.push(if red { 4 * k } else { 4 * k + 1 + same });
    }
    let typ = if *kind == MeldKind::Chi {
        MeldType::Chi
    } else {
        MeldType::Pon
    };
    Meld::new(typ, ids, true, 0, None)
}
