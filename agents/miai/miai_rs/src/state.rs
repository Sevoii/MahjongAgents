// SPDX-License-Identifier: MIT
// Ported from Mikiri (https://github.com/nanomena/mikiri, v2612, MIT License, Copyright (c) 2026 nanomena):
// `src/mikiri/riichi/table_state.hpp` and the event application of `mjai_session.cpp`
// (`MjaiProjector::apply_event_to_state`, `viewer_best_claim_priority`). 4-player only: no `is_3p`, no kita.
//! One viewer's table state, updated from MJAI events (`apply_event`).

use crate::dp_distance::{PrivateDistanceResult, compute_private_distances, compute_wait_mask};
use crate::event::*;
use crate::projection::has_valid_yaku;

pub const PLAYERS: usize = 4;
pub const KEYS: usize = 39;
pub const TILE_KEYS: usize = 34;
pub const SLOTS: usize = 72;
pub const TILE_FAMILIES: usize = 20;
pub const ACTIONS: usize = TILE_KEYS * TILE_FAMILIES + 4; // 684
pub const ID_PASS: usize = TILE_KEYS * TILE_FAMILIES;
pub const ID_KYUUSHU: usize = ID_PASS + 1;
pub const ID_NOOP: usize = ID_PASS + 3;

pub const PHASE_TURN: i32 = 0;
pub const PHASE_CLAIM_DISCARD: i32 = 1;
pub const PHASE_CLAIM_AFTER_KAN: i32 = 2;
pub const PHASE_HAND_END: i32 = 3;

pub const TURN_NONE: i32 = 0;
pub const TURN_DRAW: i32 = 1;
pub const TURN_RINSHAN: i32 = 2;
pub const TURN_CALL: i32 = 3;

pub const NO_MELD: u16 = 65535;

/// Bot reward vectors (`mikiri.json`, table "4"). `H` is the same vector as `C`.
pub fn bot_weights(id: &str) -> Result<[i32; 4], String> {
    match id {
        "A" => Ok([9, 3, 3, 1]),
        "B" => Ok([6, 6, 6, 1]),
        "C" | "H" => Ok([3, 3, 9, 1]),
        _ => Err(format!("mikiri: unknown bot '{id}' for 4-player table")),
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MeldRecord {
    /// bit-packed meld for `dp_distance`: `action | target << 7 | source << 13`
    pub packed: u16,
    pub active: bool,
    pub is_chi: bool,
    pub is_pon: bool,
    pub is_kan: bool,
    pub is_closed_kan: bool,
    pub is_added_kan: bool,
    pub contains_red: bool,
    pub target_is_red: bool,
    pub hand_red: bool,
    pub target_type: i32,
    pub chi_low_type: i32,
    pub from_relative: i32,
}

impl MeldRecord {
    pub const EMPTY: MeldRecord = MeldRecord {
        packed: NO_MELD,
        active: false,
        is_chi: false,
        is_pon: false,
        is_kan: false,
        is_closed_kan: false,
        is_added_kan: false,
        contains_red: false,
        target_is_red: false,
        hand_red: false,
        target_type: -1,
        chi_low_type: -1,
        from_relative: 0,
    };
}

#[derive(Clone, Copy, Debug)]
pub struct RiverEntry {
    pub tile37: i32,
    pub tsumogiri: bool,
    pub riichi_decl: bool,
    pub called_away: bool,
}

#[derive(Clone, Debug)]
pub struct SeatState {
    pub init_wind: i32,
    pub seat_wind: i32,
    /// hundreds of points (250 = 25000)
    pub score: i32,
    pub riichi: bool,
    pub riichi_declared: bool,
    pub double_riichi: bool,
    pub double_riichi_pending: bool,
    pub ippatsu: bool,
    pub concealed: bool,
    pub furiten_by_discard: bool,
    pub furiten_by_pass: bool,
    pub nagashi_possible: bool,
    pub shown: bool,
    /// populated only for the viewer (or revealed at hand end)
    pub hand37: [i32; 37],
    pub meld_count: i32,
    pub melds: [MeldRecord; 4],
    pub river_count: i32,
    pub river: [RiverEntry; 32],
    pub passed: [bool; 34],
    pub after_riichi: [bool; 34],
    pub since_discard: [bool; 34],
    pub reward: [i32; 4],
}

impl SeatState {
    pub fn new() -> SeatState {
        SeatState {
            init_wind: 0,
            seat_wind: 0,
            score: 250,
            riichi: false,
            riichi_declared: false,
            double_riichi: false,
            double_riichi_pending: false,
            ippatsu: false,
            concealed: true,
            furiten_by_discard: false,
            furiten_by_pass: false,
            nagashi_possible: true,
            shown: false,
            hand37: [0; 37],
            meld_count: 0,
            melds: [MeldRecord::EMPTY; 4],
            river_count: 0,
            river: [RiverEntry {
                tile37: -1,
                tsumogiri: false,
                riichi_decl: false,
                called_away: false,
            }; 32],
            passed: [false; 34],
            after_riichi: [false; 34],
            since_discard: [false; 34],
            reward: [0; 4],
        }
    }

    pub fn fill_hand34(&self) -> [i32; 34] {
        let mut out = [0i32; 34];
        out.copy_from_slice(&self.hand37[..34]);
        out[4] += self.hand37[34];
        out[13] += self.hand37[35];
        out[22] += self.hand37[36];
        out
    }

    pub fn hand_size(&self) -> i32 {
        self.hand37.iter().sum()
    }

    pub fn kan_count(&self) -> i32 {
        self.melds[..self.meld_count as usize]
            .iter()
            .filter(|m| m.active && m.is_kan)
            .count() as i32
    }

    pub fn packed_melds(&self) -> [u16; 4] {
        let mut m = [NO_MELD; 4];
        for i in 0..self.meld_count as usize {
            m[i] = self.melds[i].packed;
        }
        m
    }
}

impl Default for SeatState {
    fn default() -> Self {
        SeatState::new()
    }
}

#[derive(Clone, Debug)]
pub struct RiichiTableState {
    pub east_only: bool,
    pub use_red_fives: bool,
    pub round_wind: i32,
    pub round_num: i32,
    pub honba: i32,
    pub kyotaku: i32,
    pub dealer: i32,
    pub live_wall: i32,
    pub phase: i32,
    pub focus: i32,
    pub turn_kind: i32,
    pub ended: i32,
    pub is_haitei: bool,
    pub first_turn_uninterrupted: bool,
    pub next_tsumo_is_rinshan: bool,
    pub claim_viewer_was_furiten: bool,
    pub viewer_hand_incomplete: bool,
    pub last_draw: i32,
    pub claim_tile: i32,
    pub claim_from: i32,
    pub won_tile: i32,
    pub dora_count: i32,
    pub dora_indicators: [i32; 5],
    pub hide_pending_kan_dora: bool,
    pub seats: [SeatState; 4],
}

impl RiichiTableState {
    pub fn initial(east_only: bool, weights: [i32; 4]) -> RiichiTableState {
        let mut seats = [
            SeatState::new(),
            SeatState::new(),
            SeatState::new(),
            SeatState::new(),
        ];
        for (s, seat) in seats.iter_mut().enumerate() {
            seat.init_wind = s as i32;
            seat.seat_wind = s as i32;
            seat.score = 250;
            seat.reward = weights;
        }
        RiichiTableState {
            east_only,
            use_red_fives: true,
            round_wind: 0,
            round_num: 0,
            honba: 0,
            kyotaku: 0,
            dealer: 0,
            live_wall: 70,
            phase: PHASE_TURN,
            focus: 0,
            turn_kind: TURN_NONE,
            ended: END_NONE,
            is_haitei: false,
            first_turn_uninterrupted: true,
            next_tsumo_is_rinshan: false,
            claim_viewer_was_furiten: false,
            viewer_hand_incomplete: false,
            last_draw: -1,
            claim_tile: -1,
            claim_from: -1,
            won_tile: -1,
            dora_count: 0,
            dora_indicators: [-1; 5],
            hide_pending_kan_dora: false,
            seats,
        }
    }

    pub fn total_round_index(&self) -> i32 {
        self.round_wind * 4 + self.round_num
    }
    pub fn round_limit(&self) -> i32 {
        if self.east_only { 3 } else { 7 }
    }
    /// 30000 points for a 4-player table, in hundreds
    pub fn target_score(&self) -> i32 {
        300
    }
}

#[inline]
pub fn pack_meld(action: i32, target: i32, src_rel: i32) -> u16 {
    ((action & 127) | ((target & 63) << 7) | ((src_rel & 3) << 13)) as u16
}

fn require_seat(s: i32, field: &str) -> Result<i32, String> {
    if !(0..4).contains(&s) {
        return Err(format!("mikiri::riichi: {field} seat out of range"));
    }
    Ok(s)
}

/// Remove one tile from a hand. With `strict` (the viewer's own, fully known hand) a tile that is not there is a
/// desync and an error; otherwise (hidden opponents / hands with unknown tiles) it is silently ignored.
fn remove_tile_from_hand(seat: &mut SeatState, t37: i32, strict: bool) -> Result<(), String> {
    if (0..37).contains(&t37) {
        if seat.hand37[t37 as usize] > 0 {
            seat.hand37[t37 as usize] -= 1;
        } else if strict {
            return Err(format!(
                "mikiri::riichi: viewer hand desync: tile {} is not in the viewer's hand",
                tile_name(t37)
            ));
        }
    }
    Ok(())
}

fn apply_terminal_settlement(ev: &Event, st: &mut RiichiTableState) {
    if let Some(sc) = &ev.scores {
        if sc.len() >= 4 {
            for s in 0..4 {
                st.seats[s].score = sc[s] / 100;
            }
            return;
        }
    }
    if let Some(dl) = &ev.deltas {
        if dl.len() >= 4 {
            for s in 0..4 {
                st.seats[s].score += dl[s] / 100;
            }
        }
    }
}

/// Everything [`compute_private_distances`] reads.
#[derive(Clone, Debug, PartialEq, Eq)]
struct DistanceKey {
    hand34: [i32; 34],
    melds: [u16; 4],
    meld_count: i32,
    seat_wind: i32,
    round_wind: i32,
}

/// The viewer's last distances with and without a drawn tile (the DP is the expensive part of state tracking). Others'
/// events leave the hand as it is, and discarding the drawn tile returns to the hand from before the draw. An entry is
/// used only for exactly the inputs it was computed from, so nothing has to invalidate it. The two slots follow
/// upstream Mikiri (ff58e7b).
#[derive(Clone, Debug, Default)]
pub struct DistanceCache {
    slots: [Option<(DistanceKey, PrivateDistanceResult)>; 2],
    /// DP runs so far
    pub runs: u64,
}

impl DistanceCache {
    /// The viewer's private distances for its current hand.
    pub fn get(&mut self, st: &RiichiTableState, viewer: usize) -> Result<&PrivateDistanceResult, String> {
        let vs = &st.seats[viewer];
        let key = DistanceKey {
            hand34: vs.fill_hand34(),
            melds: vs.packed_melds(),
            meld_count: vs.meld_count,
            seat_wind: vs.seat_wind,
            round_wind: st.round_wind,
        };
        let slot = &mut self.slots[(vs.hand_size() % 3 == 2) as usize];
        if slot.as_ref().is_none_or(|(k, _)| *k != key) {
            let d = compute_private_distances(&key.hand34, &key.melds, key.meld_count, key.seat_wind, key.round_wind)?;
            self.runs += 1;
            *slot = Some((key, d));
        }
        Ok(&slot.as_ref().unwrap().1)
    }
}

/// The viewer's `waits_current` without the distances: the raw wait mask minus tiles of which the seat owns all four.
fn viewer_waits_current(st: &RiichiTableState, viewer: usize) -> u64 {
    let vs = &st.seats[viewer];
    let mut owned = vs.fill_hand34();
    let raw = compute_wait_mask(&owned);
    if raw == 0 {
        return 0;
    }
    for m in &vs.melds[..vs.meld_count as usize] {
        if m.is_chi {
            for r in 0..3 {
                owned[(m.chi_low_type + r) as usize] += 1;
            }
        } else if (0..34).contains(&m.target_type) {
            owned[m.target_type as usize] += if m.is_kan { 4 } else { 3 };
        }
    }
    (0..34).filter(|&t| owned[t] < 4).fold(0, |w, t| w | (raw & 1u64 << t))
}

/// Highest claim the viewer could make on the current claim tile: 3 = ron, 2 = pon / open kan, 1 = chi, 0 = none.
pub fn viewer_best_claim_priority(st: &RiichiTableState, viewer: usize) -> Result<i32, String> {
    if st.phase != PHASE_CLAIM_DISCARD && st.phase != PHASE_CLAIM_AFTER_KAN {
        return Ok(0);
    }
    if st.claim_from == viewer as i32 || st.claim_tile < 0 {
        return Ok(0);
    }
    let ct = tile37_to_type(st.claim_tile);
    if ct < 0 {
        return Ok(0);
    }
    let vs = &st.seats[viewer];
    if !st.claim_viewer_was_furiten
        && (viewer_waits_current(st, viewer) >> ct) & 1 == 1
        && has_valid_yaku(st, viewer as i32, ct, false)
    {
        return Ok(3);
    }
    if st.phase == PHASE_CLAIM_DISCARD && !vs.riichi && !vs.riichi_declared && st.live_wall > 0 {
        let h34 = vs.fill_hand34();
        if h34[ct as usize] >= 2 {
            return Ok(2);
        }
        if (st.claim_from + 1) % 4 == viewer as i32 && ct < 27 {
            let rank = ct % 9;
            let base = (ct / 9) * 9;
            let has_pair = |r1: i32, r2: i32| {
                r1 >= 0 && r2 <= 8 && h34[(base + r1) as usize] > 0 && h34[(base + r2) as usize] > 0
            };
            if has_pair(rank + 1, rank + 2)
                || has_pair(rank - 1, rank + 1)
                || has_pair(rank - 2, rank - 1)
            {
                return Ok(1);
            }
        }
    }
    Ok(0)
}

fn update_discard_furiten(seat: &mut SeatState, waits_current: u64) {
    let mut seen = 0u64;
    for i in 0..seat.river_count as usize {
        let tt = tile37_to_type(seat.river[i].tile37);
        if tt >= 0 {
            seen |= 1u64 << tt;
        }
    }
    seat.furiten_by_discard = (waits_current & seen) != 0;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ApplyFlags {
    /// `start_game` / `start_kyoku`: the history ring is reset here
    pub reset_ring: bool,
    /// the event is a semantic frame for the viewer (before the `viewer_hand_incomplete` check)
    pub emit_frame: bool,
}

/// Update `st` (the view of seat `viewer`) with one MJAI event. Port of `MjaiProjector::apply_event_to_state`.
pub fn apply_event(
    st: &mut RiichiTableState,
    viewer: usize,
    weights: [i32; 4],
    ev: &Event,
) -> Result<ApplyFlags, String> {
    let mut flags = ApplyFlags::default();
    let v = viewer as i32;
    let ty = ev.ty;

    match ty {
        EvType::StartGame => {
            *st = RiichiTableState::initial(st.east_only, weights);
            flags.reset_ring = true;
            return Ok(flags);
        }
        EvType::EndGame | EvType::EndKyoku | EvType::Other => return Ok(flags),
        EvType::StartKyoku => {
            flags.reset_ring = true;
            st.round_wind = ev.bakaze;
            st.dealer = require_seat(ev.oya, "oya")?;
            let kyoku = ev.kyoku;
            if kyoku < 1 {
                return Err("mikiri::riichi: kyoku must be >= 1".into());
            }
            st.round_num = kyoku - 1;
            st.honba = ev.honba.max(0);
            st.kyotaku = ev.kyotaku.max(0);
            st.live_wall = 70;
            st.phase = PHASE_TURN;
            st.focus = st.dealer;
            st.turn_kind = TURN_NONE;
            st.ended = END_NONE;
            st.is_haitei = false;
            st.first_turn_uninterrupted = true;
            st.next_tsumo_is_rinshan = false;
            st.last_draw = -1;
            st.claim_tile = -1;
            st.claim_from = -1;
            st.won_tile = -1;
            st.hide_pending_kan_dora = false;
            st.viewer_hand_incomplete = false;
            st.dora_count = 1;
            st.dora_indicators = [-1; 5];
            st.dora_indicators[0] = ev.dora_marker;
            let scores = ev
                .scores
                .as_ref()
                .ok_or("mikiri::riichi: start_kyoku needs scores")?;
            let tehais = ev
                .tehais
                .as_ref()
                .ok_or("mikiri::riichi: start_kyoku needs tehais")?;
            if scores.len() < 4 || tehais.len() < 4 {
                return Err(
                    "mikiri::riichi: scores/tehais length smaller than player count".into(),
                );
            }
            let first_dealer = (((st.dealer - (kyoku - 1)) % 4) + 4) % 4;
            for s in 0..4usize {
                let seat = &mut st.seats[s];
                seat.init_wind = (s as i32 - first_dealer + 4) % 4;
                seat.seat_wind = (s as i32 - st.dealer + 4) % 4;
                seat.score = scores[s] / 100;
                seat.riichi = false;
                seat.riichi_declared = false;
                seat.double_riichi = false;
                seat.double_riichi_pending = false;
                seat.ippatsu = false;
                seat.concealed = true;
                seat.furiten_by_discard = false;
                seat.furiten_by_pass = false;
                seat.nagashi_possible = true;
                seat.shown = false;
                seat.hand37 = [0; 37];
                seat.meld_count = 0;
                seat.melds = [MeldRecord::EMPTY; 4];
                seat.river_count = 0;
                seat.passed = [false; 34];
                seat.after_riichi = [false; 34];
                seat.since_discard = [false; 34];
                seat.reward = weights;
                let th = tehais[s]
                    .as_ref()
                    .ok_or("mikiri::riichi: tehais[] must be an array")?;
                for &t37 in th {
                    if t37 >= 0 {
                        seat.hand37[t37 as usize] += 1;
                    } else if s == viewer {
                        st.viewer_hand_incomplete = true;
                    }
                }
            }
            return Ok(flags);
        }
        EvType::Dora => {
            if st.dora_count < 5 {
                st.dora_indicators[st.dora_count as usize] = ev.dora_marker;
                st.dora_count += 1;
            }
            st.hide_pending_kan_dora = false;
            return Ok(flags);
        }
        EvType::ReachAccepted => {
            let actor = require_seat(ev.actor, "actor")? as usize;
            let a = &mut st.seats[actor];
            a.riichi = true;
            a.riichi_declared = false;
            a.double_riichi = a.double_riichi_pending;
            a.double_riichi_pending = false;
            a.ippatsu = true;
            a.score -= 10;
            st.kyotaku += 1;
            return Ok(flags);
        }
        _ => {}
    }

    // Record viewer pass / temporary pass furiten when a claim window closes.
    if st.phase == PHASE_CLAIM_DISCARD || st.phase == PHASE_CLAIM_AFTER_KAN {
        let closing = matches!(
            ty,
            EvType::Tsumo
                | EvType::Chi
                | EvType::Pon
                | EvType::Daiminkan
                | EvType::Hora
                | EvType::Ryukyoku
        );
        if closing && st.claim_tile >= 0 && st.claim_from != v {
            let carried_prio = match ty {
                EvType::Hora => 3,
                EvType::Pon | EvType::Daiminkan => 2,
                EvType::Chi => 1,
                _ => 0,
            };
            let viewer_acted = ev.actor == v
                && matches!(
                    ty,
                    EvType::Hora | EvType::Chi | EvType::Pon | EvType::Daiminkan
                );
            if !viewer_acted {
                let best_prio = viewer_best_claim_priority(st, viewer)?;
                let ct = tile37_to_type(st.claim_tile);
                if best_prio == 3 {
                    st.seats[viewer].furiten_by_pass = true;
                }
                if best_prio > 0 && best_prio >= carried_prio && ct >= 0 && ty != EvType::Ryukyoku {
                    st.seats[viewer].passed[ct as usize] = true;
                }
            }
        }
    }

    match ty {
        EvType::Tsumo => {
            let actor = require_seat(ev.actor, "actor")? as usize;
            let t37 = ev.pai.unwrap_or(-1);
            let was_rinshan = st.next_tsumo_is_rinshan;
            if st.phase == PHASE_CLAIM_AFTER_KAN {
                for s in 0..4 {
                    st.seats[s].ippatsu = false;
                }
                st.first_turn_uninterrupted = false;
            }
            if st.live_wall > 0 {
                st.live_wall -= 1;
            }
            st.is_haitei = !was_rinshan && st.live_wall == 0;
            st.phase = PHASE_TURN;
            st.focus = actor as i32;
            st.claim_tile = -1;
            st.claim_from = -1;
            st.hide_pending_kan_dora = false;
            st.last_draw = t37;
            if actor == viewer {
                if t37 >= 0 {
                    st.seats[actor].hand37[t37 as usize] += 1;
                } else {
                    st.viewer_hand_incomplete = true;
                }
            }
            st.seats[actor].passed = [false; 34];
            if !st.seats[actor].riichi && !st.seats[actor].riichi_declared {
                st.seats[actor].furiten_by_pass = false;
            }
            st.turn_kind = if was_rinshan { TURN_RINSHAN } else { TURN_DRAW };
            st.next_tsumo_is_rinshan = false;
            flags.emit_frame = true;
        }
        EvType::Reach => {
            let actor = require_seat(ev.actor, "actor")? as usize;
            st.seats[actor].riichi_declared = true;
            st.seats[actor].double_riichi_pending =
                st.first_turn_uninterrupted && st.seats[actor].river_count == 0;
            // Atomic riichi: `reach` emits no frame; the following dahai closes the turn.
        }
        EvType::Dahai => {
            let actor = require_seat(ev.actor, "actor")? as usize;
            let t37 = ev.pai.unwrap_or(-1);
            let tt = tile37_to_type(t37);
            if actor == viewer {
                let strict = !st.viewer_hand_incomplete;
                remove_tile_from_hand(&mut st.seats[actor], t37, strict)?;
            }
            let seat = &mut st.seats[actor];
            let is_riichi_decl = seat.riichi_declared && !seat.riichi;
            if seat.river_count < 32 {
                seat.river[seat.river_count as usize] = RiverEntry {
                    tile37: t37,
                    tsumogiri: ev.tsumogiri,
                    riichi_decl: is_riichi_decl,
                    called_away: false,
                };
                seat.river_count += 1;
            }
            if tt >= 0 && !(tt >= 27 || tt % 9 == 0 || tt % 9 == 8) {
                seat.nagashi_possible = false;
            }
            seat.ippatsu = false;
            seat.since_discard = [false; 34];
            let river_count = seat.river_count;
            if tt >= 0 {
                for s in 0..4usize {
                    if st.seats[s].riichi || st.seats[s].riichi_declared {
                        st.seats[s].after_riichi[tt as usize] = true;
                    }
                    if s != actor {
                        st.seats[s].since_discard[tt as usize] = true;
                    }
                }
            }
            if river_count >= 1 && actor as i32 == (st.dealer + 3) % 4 {
                st.first_turn_uninterrupted = false;
            }
            st.phase = PHASE_CLAIM_DISCARD;
            st.focus = actor as i32;
            st.claim_tile = t37;
            st.claim_from = actor as i32;
            st.last_draw = -1;
            st.turn_kind = TURN_NONE;
            st.next_tsumo_is_rinshan = false;
            st.claim_viewer_was_furiten =
                st.seats[viewer].furiten_by_discard || st.seats[viewer].furiten_by_pass;
            if actor == viewer {
                let waits = viewer_waits_current(st, viewer);
                update_discard_furiten(&mut st.seats[actor], waits);
            } else if tt >= 0 {
                // Mark furiten_by_pass now only when the viewer completes without a legal ron window (e.g. no
                // yaku); with a legal window it is set when the window is passed.
                let h34 = st.seats[viewer].fill_hand34();
                let waits = compute_wait_mask(&h34);
                if (waits >> tt) & 1 == 1 && viewer_best_claim_priority(st, viewer)? != 3 {
                    st.seats[viewer].furiten_by_pass = true;
                }
            }
            flags.emit_frame = true;
        }
        EvType::Chi | EvType::Pon | EvType::Daiminkan => {
            let actor = require_seat(ev.actor, "actor")? as usize;
            let target = require_seat(ev.target, "target")? as usize;
            let t37 = ev.pai.unwrap_or(-1);
            if t37 < 0 {
                return Err("mikiri::riichi: call pai must be a known tile".into());
            }
            let expected = if ty == EvType::Daiminkan { 3 } else { 2 };
            if ev.n_consumed != expected {
                return Err(format!(
                    "mikiri::riichi: invalid consumed tile count for {ty:?}"
                ));
            }
            let consumed = &ev.consumed[..ev.n_consumed];
            let target_type = tile37_to_type(t37);
            let mut has_red = tile37_is_red(t37);
            let mut min_type = target_type;
            let mut max_type = target_type;
            for &c37 in consumed {
                if c37 < 0 {
                    return Err("mikiri::riichi: consumed call tile must be known".into());
                }
                has_red |= tile37_is_red(c37);
                let ct = tile37_to_type(c37);
                min_type = min_type.min(ct);
                max_type = max_type.max(ct);
            }
            if ty == EvType::Chi {
                let c0 = tile37_to_type(consumed[0]);
                let c1 = tile37_to_type(consumed[1]);
                let valid_seq = min_type >= 0
                    && max_type < 27
                    && (min_type / 9 == max_type / 9)
                    && (max_type - min_type == 2)
                    && c0 != c1
                    && c0 != target_type
                    && c1 != target_type;
                if !valid_seq {
                    return Err(
                        "mikiri::riichi: chi tiles must form a valid consecutive suit sequence"
                            .into(),
                    );
                }
            } else if consumed.iter().any(|&c| tile37_to_type(c) != target_type) {
                return Err(format!(
                    "mikiri::riichi: {ty:?} tiles must share the same tile type"
                ));
            }

            st.first_turn_uninterrupted = false;
            for s in 0..4 {
                st.seats[s].ippatsu = false;
            }
            {
                let tseat = &mut st.seats[target];
                if tseat.river_count > 0 {
                    let i = (tseat.river_count - 1) as usize;
                    tseat.river[i].called_away = true;
                    tseat.nagashi_possible = false;
                }
            }
            let strict_hand = !st.viewer_hand_incomplete;
            let seat = &mut st.seats[actor];
            seat.concealed = false;
            if !seat.riichi && !seat.riichi_declared {
                seat.furiten_by_pass = false;
            }
            if actor == viewer {
                for &c in consumed {
                    remove_tile_from_hand(seat, c, strict_hand)?;
                }
            }
            if seat.meld_count < 4 {
                let from_relative = (target as i32 - actor as i32 + 4) % 4;
                let mut mr = MeldRecord::EMPTY;
                mr.active = true;
                mr.target_type = target_type;
                mr.target_is_red = tile37_is_red(t37);
                mr.contains_red = has_red;
                mr.from_relative = from_relative;
                match ty {
                    EvType::Chi => {
                        mr.is_chi = true;
                        mr.chi_low_type = min_type;
                        let offset = mr.target_type - min_type; // 0 = low, 1 = mid, 2 = high
                        let m_act = 78 + offset * 2 + i32::from(has_red);
                        mr.packed = pack_meld(m_act, mr.target_type, from_relative);
                    }
                    EvType::Pon => {
                        mr.is_pon = true;
                        mr.packed =
                            pack_meld(if has_red { 76 } else { 75 }, mr.target_type, from_relative);
                    }
                    _ => {
                        mr.is_kan = true;
                        mr.packed = pack_meld(77, mr.target_type, from_relative);
                    }
                }
                seat.melds[seat.meld_count as usize] = mr;
                seat.meld_count += 1;
            }
            st.claim_tile = -1;
            st.claim_from = -1;
            st.last_draw = -1;
            st.focus = actor as i32;
            if ty == EvType::Daiminkan {
                st.phase = PHASE_TURN;
                st.turn_kind = TURN_NONE;
                st.next_tsumo_is_rinshan = true; // the rinshan tsumo follows
            } else {
                st.phase = PHASE_TURN;
                st.turn_kind = TURN_CALL;
                st.next_tsumo_is_rinshan = false;
                flags.emit_frame = true;
            }
        }
        EvType::Ankan | EvType::Kakan => {
            let actor = require_seat(ev.actor, "actor")? as usize;
            let mut k_t37 = -1;
            let mut has_red = false;
            let mut ankan_t37 = [-1i32; 4];
            if ty == EvType::Ankan {
                if ev.n_consumed != 4 {
                    return Err("mikiri::riichi: ankan requires 4 consumed tiles".into());
                }
                let mut first_tt = -1;
                for ci in 0..4 {
                    let c37 = ev.consumed[ci];
                    if c37 < 0 {
                        return Err("mikiri::riichi: ankan consumed tile must be known".into());
                    }
                    let ct = tile37_to_type(c37);
                    if ci == 0 {
                        first_tt = ct;
                    } else if ct != first_tt {
                        return Err(
                            "mikiri::riichi: ankan tiles must share the same tile type".into()
                        );
                    }
                    ankan_t37[ci] = c37;
                    k_t37 = c37;
                    has_red |= tile37_is_red(c37);
                }
            } else {
                k_t37 = ev.pai.unwrap_or(-1);
                if k_t37 < 0 {
                    return Err("mikiri::riichi: kakan pai must be a known tile".into());
                }
            }
            let tt = tile37_to_type(k_t37);
            let strict_hand = !st.viewer_hand_incomplete;
            let seat = &mut st.seats[actor];
            if ty == EvType::Ankan {
                if actor == viewer {
                    for c in ankan_t37 {
                        remove_tile_from_hand(seat, c, strict_hand)?;
                    }
                }
                if seat.meld_count < 4 {
                    let mut mr = MeldRecord::EMPTY;
                    mr.active = true;
                    mr.is_kan = true;
                    mr.is_closed_kan = true;
                    mr.contains_red = has_red;
                    mr.target_type = tt;
                    mr.from_relative = 0;
                    mr.packed = pack_meld(37 + tt, tt, 0);
                    seat.melds[seat.meld_count as usize] = mr;
                    seat.meld_count += 1;
                }
            } else {
                if actor == viewer {
                    remove_tile_from_hand(seat, k_t37, strict_hand)?;
                }
                for m in 0..seat.meld_count as usize {
                    let mr = &mut seat.melds[m];
                    if mr.active && mr.is_pon && mr.target_type == tt {
                        let pon_had_hand_red = mr.contains_red && !mr.target_is_red;
                        mr.is_pon = false;
                        mr.is_kan = true;
                        mr.is_added_kan = true;
                        mr.hand_red = pon_had_hand_red || tile37_is_red(k_t37);
                        mr.contains_red |= tile37_is_red(k_t37);
                        mr.packed = pack_meld(37 + tt, tt, mr.from_relative);
                        break;
                    }
                }
            }
            st.phase = PHASE_CLAIM_AFTER_KAN;
            st.focus = actor as i32;
            st.claim_tile = k_t37;
            st.claim_from = actor as i32;
            st.last_draw = -1;
            st.turn_kind = TURN_NONE;
            st.next_tsumo_is_rinshan = true;
            st.claim_viewer_was_furiten =
                st.seats[viewer].furiten_by_discard || st.seats[viewer].furiten_by_pass;
            flags.emit_frame = true;
        }
        EvType::Hora => {
            let actor = require_seat(ev.actor, "actor")? as usize;
            let target = require_seat(ev.target, "target")?;
            st.phase = PHASE_HAND_END;
            st.ended = if actor as i32 == target {
                END_TSUMO
            } else {
                END_RON
            };
            st.focus = st.dealer;
            st.turn_kind = TURN_NONE;
            let fallback_won = if actor as i32 == target {
                st.last_draw
            } else if st.claim_tile >= 0 {
                st.claim_tile
            } else {
                st.won_tile
            };
            st.won_tile = ev.pai.unwrap_or(fallback_won);
            st.claim_tile = -1;
            st.claim_from = -1;
            st.kyotaku = 0;
            apply_terminal_settlement(ev, st);
            if actor == viewer {
                st.seats[actor].shown = true;
            }
            if let Some(arr) = &ev.tehai {
                let mut h = [0i32; 37];
                let mut known_count = 0;
                for &t37 in arr {
                    if t37 >= 0 {
                        h[t37 as usize] += 1;
                        known_count += 1;
                    }
                }
                if known_count > 0 {
                    let expected_without_won = 13 - 3 * st.seats[actor].meld_count;
                    if actor as i32 == target
                        && st.won_tile >= 0
                        && known_count == expected_without_won
                    {
                        h[st.won_tile as usize] += 1;
                    }
                    if actor != viewer {
                        st.seats[actor].hand37 = h;
                    }
                    st.seats[actor].shown = true;
                }
            }
            reveal_tehais(ev, st);
            flags.emit_frame = true;
        }
        EvType::Ryukyoku => {
            st.phase = PHASE_HAND_END;
            st.ended = ev.reason.unwrap_or(END_EXHAUSTIVE);
            st.focus = st.dealer;
            st.turn_kind = TURN_NONE;
            st.claim_tile = -1;
            st.claim_from = -1;
            apply_terminal_settlement(ev, st);
            reveal_tehais(ev, st);
            flags.emit_frame = true;
        }
        _ => {}
    }
    Ok(flags)
}

/// `tehais` of `hora` / `ryukyoku`: reveal every listed hand.
fn reveal_tehais(ev: &Event, st: &mut RiichiTableState) {
    if let Some(th) = &ev.tehais {
        if th.len() >= 4 {
            for s in 0..4 {
                let Some(arr) = &th[s] else { continue };
                let mut h = [0i32; 37];
                let mut any_known = false;
                for &t37 in arr {
                    if t37 >= 0 {
                        h[t37 as usize] += 1;
                        any_known = true;
                    }
                }
                if any_known {
                    st.seats[s].hand37 = h;
                    st.seats[s].shown = true;
                }
            }
        }
    }
}
