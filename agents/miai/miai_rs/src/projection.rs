// SPDX-License-Identifier: MIT
// Ported from Mikiri (https://github.com/nanomena/mikiri, v2612, MIT License, Copyright (c) 2026 nanomena):
// `src/mikiri/riichi/projection.cpp` (observation cells, legal mask, yaku check, reversal classes).
// 4-player only: the 3-player branches (`is_3p`, kita, 3p tables) are not ported.
//! Frame projection of one viewer's [`RiichiTableState`]: the `[39, 72]` cell table and the 684-entry legal mask.

use crate::dp_distance::{NUM_DISTANCE_FAMILIES, PrivateDistanceResult, compute_wait_mask};
use crate::event::*;
use crate::state::*;

const ABSENT: i32 = -1;
const BASE_POINTS: [i32; 15] = [
    240, 320, 400, 480, 640, 800, 960, 1280, 1600, 1920, 2000, 3000, 4000, 6000, 8000,
];

const TILE_SIZES: [i32; 72] = [
    9, 2, //
    19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, //
    4,  //
    3, 9, //
    11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, //
    9, 9, 9, 9, 9, 9, 9, 9, 2, 2, 2, 2, 2, 2, 2, 2, 9, 9, 9, 9, //
    3, 3, 9, 9, 5, 3, 2, //
    3, 3, 3, 3, 9, 9, 9, 9,
];
const SEAT_SIZES: [i32; 52] = [
    4, 4, 2, 16, 10, 10, 4, 3, 2, 2, 2, 5, 5, 9, 2, //
    9, 2, 2, 6, 24, 2, //
    16, 16, 16, 16, 16, 16, 16, 16, 16, //
    3,  //
    19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, //
    4, 12, 12, 12, 12,
];
const REG_SIZES: [i32; 15] = [4, 4, 16, 16, 18, 4, 4, 4, 5, 2, 5, 2, 2, 10, 14];

struct Offsets {
    tile: [i32; 72],
    seat: [i32; 52],
    reg: [i32; 15],
}

const fn build_offsets() -> Offsets {
    let mut o = Offsets {
        tile: [0; 72],
        seat: [0; 52],
        reg: [0; 15],
    };
    let mut acc = 0;
    let mut i = 0;
    while i < 72 {
        o.tile[i] = acc;
        acc += TILE_SIZES[i];
        i += 1;
    }
    i = 0;
    while i < 52 {
        o.seat[i] = acc;
        acc += SEAT_SIZES[i];
        i += 1;
    }
    i = 0;
    while i < 15 {
        o.reg[i] = acc;
        acc += REG_SIZES[i];
        i += 1;
    }
    o
}
const OFFS: Offsets = build_offsets();

#[inline]
fn is_five_type(t: i32) -> bool {
    t == 4 || t == 13 || t == 22
}

#[inline]
fn hand_class_for_type(seat: &SeatState, t: i32) -> i32 {
    let ord = seat.hand37[t as usize];
    let rid = tile_type_red_id(t);
    let red = if rid >= 0 {
        seat.hand37[rid as usize]
    } else {
        0
    };
    ord + 5 * red
}

#[inline]
fn tile_flag_class(t37: i32, t: i32, red_val: i32) -> i32 {
    if t37 < 0 || tile37_to_type(t37) != t {
        return 0;
    }
    if tile37_is_red(t37) { red_val } else { 1 }
}

#[inline]
fn is_terminal_or_honor(t: i32) -> bool {
    t >= 27 || (t >= 0 && (t % 9 == 0 || t % 9 == 8))
}

#[inline]
fn is_yakuhai_tile(t: i32, seat_wind: i32, round_wind: i32) -> bool {
    t >= 31 || t == 27 + seat_wind || t == 27 + round_wind
}

#[inline]
fn is_green_tile(t: i32) -> bool {
    matches!(t, 19 | 20 | 21 | 23 | 25 | 32)
}

#[derive(Clone, Copy, Default)]
struct CompleteSet {
    is_seq: bool,
    is_closed: bool,
    /// lowest tile for a sequence, tile type for a triplet / kan
    low: i32,
}

fn evaluate_decomp_yaku(
    sets: &[CompleteSet; 4],
    pair_t: i32,
    win_type: i32,
    is_tsumo: bool,
    concealed: bool,
    seat_wind: i32,
    round_wind: i32,
) -> bool {
    // 1. Yakuhai triplet / kan.
    for s in sets {
        if !s.is_seq && is_yakuhai_tile(s.low, seat_wind, round_wind) {
            return true;
        }
    }
    // 2. Toitoi.
    if sets.iter().all(|s| !s.is_seq) {
        return true;
    }
    // 3. Chanta / Junchan.
    if is_terminal_or_honor(pair_t) {
        let chanta = sets.iter().all(|s| {
            if s.is_seq {
                s.low % 9 == 0 || s.low % 9 == 6
            } else {
                is_terminal_or_honor(s.low)
            }
        });
        if chanta {
            return true;
        }
    }
    // 4. Ittsu.
    for su in 0..3 {
        let (mut has0, mut has3, mut has6) = (false, false, false);
        for s in sets {
            if !s.is_seq {
                continue;
            }
            if s.low == 9 * su {
                has0 = true;
            }
            if s.low == 9 * su + 3 {
                has3 = true;
            }
            if s.low == 9 * su + 6 {
                has6 = true;
            }
        }
        if has0 && has3 && has6 {
            return true;
        }
    }
    // 5. Sanshoku doujun & doukou.
    for r in 0..7 {
        let (mut s0, mut s1, mut s2) = (false, false, false);
        for s in sets {
            if !s.is_seq {
                continue;
            }
            if s.low == r {
                s0 = true;
            }
            if s.low == 9 + r {
                s1 = true;
            }
            if s.low == 18 + r {
                s2 = true;
            }
        }
        if s0 && s1 && s2 {
            return true;
        }
    }
    for r in 0..9 {
        let (mut t0, mut t1, mut t2) = (false, false, false);
        for s in sets {
            if s.is_seq {
                continue;
            }
            if s.low == r {
                t0 = true;
            }
            if s.low == 9 + r {
                t1 = true;
            }
            if s.low == 18 + r {
                t2 = true;
            }
        }
        if t0 && t1 && t2 {
            return true;
        }
    }
    // 6. Shousangen / Daisangen / Shousuushii / Daisuushii.
    let (mut dragon_trips, mut wind_trips) = (0, 0);
    for s in sets {
        if !s.is_seq {
            if s.low >= 31 {
                dragon_trips += 1;
            } else if s.low >= 27 {
                wind_trips += 1;
            }
        }
    }
    if dragon_trips == 3 || (dragon_trips == 2 && pair_t >= 31) {
        return true;
    }
    if wind_trips == 4 || (wind_trips == 3 && (27..=30).contains(&pair_t)) {
        return true;
    }
    // 7. Concealed-only yaku: Iipeikou, Pinfu.
    if concealed {
        for i in 0..4 {
            if !sets[i].is_seq {
                continue;
            }
            for j in (i + 1)..4 {
                if sets[j].is_seq && sets[i].low == sets[j].low {
                    return true;
                }
            }
        }
        let all_seq = sets.iter().all(|s| s.is_seq);
        if all_seq && !is_yakuhai_tile(pair_t, seat_wind, round_wind) {
            for s in sets {
                let low = s.low;
                let rank = low % 9;
                if (win_type == low && rank < 6) || (win_type == low + 2 && rank > 0) {
                    return true;
                }
            }
        }
    }
    // 8. Sanankou.
    let mut closed_trips = 0;
    let mut win_in_pair_or_seq = pair_t == win_type;
    let mut win_in_closed_trip = false;
    for s in sets {
        if !s.is_closed {
            continue;
        }
        if s.is_seq {
            if win_type >= s.low && win_type <= s.low + 2 {
                win_in_pair_or_seq = true;
            }
        } else {
            closed_trips += 1;
            if s.low == win_type {
                win_in_closed_trip = true;
            }
        }
    }
    if !is_tsumo && !win_in_pair_or_seq && win_in_closed_trip {
        closed_trips -= 1;
    }
    closed_trips >= 3
}

#[allow(clippy::too_many_arguments)]
fn search_closed_sets_yaku(
    h: &mut [i32; 34],
    mut start_t: usize,
    sets: &mut [CompleteSet; 4],
    set_idx: usize,
    pair_t: i32,
    win_type: i32,
    is_tsumo: bool,
    concealed: bool,
    seat_wind: i32,
    round_wind: i32,
) -> bool {
    while start_t < 34 && h[start_t] == 0 {
        start_t += 1;
    }
    if start_t == 34 {
        if set_idx != 4 {
            return false;
        }
        return evaluate_decomp_yaku(
            sets, pair_t, win_type, is_tsumo, concealed, seat_wind, round_wind,
        );
    }
    if set_idx >= 4 {
        return false;
    }
    if h[start_t] >= 3 {
        h[start_t] -= 3;
        sets[set_idx] = CompleteSet {
            is_seq: false,
            is_closed: true,
            low: start_t as i32,
        };
        let ok = search_closed_sets_yaku(
            h,
            start_t,
            sets,
            set_idx + 1,
            pair_t,
            win_type,
            is_tsumo,
            concealed,
            seat_wind,
            round_wind,
        );
        h[start_t] += 3;
        if ok {
            return true;
        }
    }
    if start_t < 27 && (start_t % 9) <= 6 && h[start_t + 1] > 0 && h[start_t + 2] > 0 {
        h[start_t] -= 1;
        h[start_t + 1] -= 1;
        h[start_t + 2] -= 1;
        sets[set_idx] = CompleteSet {
            is_seq: true,
            is_closed: true,
            low: start_t as i32,
        };
        let ok = search_closed_sets_yaku(
            h,
            start_t,
            sets,
            set_idx + 1,
            pair_t,
            win_type,
            is_tsumo,
            concealed,
            seat_wind,
            round_wind,
        );
        h[start_t] += 1;
        h[start_t + 1] += 1;
        h[start_t + 2] += 1;
        if ok {
            return true;
        }
    }
    false
}

fn compute_kuikae_forbidden(last: &MeldRecord) -> (i32, i32) {
    let (mut f0, mut f1) = (-1, -1);
    if !last.active {
        return (f0, f1);
    }
    if last.is_pon {
        f0 = last.target_type;
    } else if last.is_chi {
        f0 = last.target_type;
        let rank = last.target_type % 9;
        if last.target_type == last.chi_low_type && rank < 6 {
            f1 = last.target_type + 3;
        } else if last.target_type == last.chi_low_type + 2 && rank > 2 {
            f1 = last.target_type - 3;
        }
    }
    (f0, f1)
}

/// Exact yaku eligibility check for a structurally complete winning hand of the viewer.
pub fn has_valid_yaku(st: &RiichiTableState, viewer: i32, win_type: i32, is_tsumo: bool) -> bool {
    let vs = &st.seats[viewer as usize];
    let mut h14 = vs.fill_hand34();
    if !is_tsumo {
        if !(0..34).contains(&win_type) {
            return false;
        }
        h14[win_type as usize] += 1;
    }

    // Closed-kan chankan is legal only for kokushi musou.
    let mut closed_kan_claim = false;
    if !is_tsumo && st.phase == PHASE_CLAIM_AFTER_KAN && (0..4).contains(&st.claim_from) {
        let kanner = &st.seats[st.claim_from as usize];
        for m in 0..kanner.meld_count as usize {
            if kanner.melds[m].active
                && kanner.melds[m].is_closed_kan
                && kanner.melds[m].target_type == win_type
            {
                closed_kan_claim = true;
                break;
            }
        }
    }

    // Kokushi musou.
    if vs.meld_count == 0 {
        const ORPHANS: [usize; 13] = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];
        let mut orphan_sum = 0;
        let mut all_present = true;
        for &ot in &ORPHANS {
            if h14[ot] == 0 {
                all_present = false;
                break;
            }
            orphan_sum += h14[ot];
        }
        if all_present && orphan_sum == 14 {
            return true;
        }
    }
    if closed_kan_claim {
        return false;
    }

    // Situational yaku.
    if vs.riichi || vs.riichi_declared {
        return true;
    }
    if is_tsumo && vs.concealed {
        return true;
    }
    if is_tsumo && st.turn_kind == TURN_RINSHAN {
        return true;
    }
    if is_tsumo && st.is_haitei && st.turn_kind != TURN_RINSHAN {
        return true;
    }
    if !is_tsumo && st.live_wall == 0 && st.phase == PHASE_CLAIM_DISCARD {
        return true;
    }
    if !is_tsumo && st.phase == PHASE_CLAIM_AFTER_KAN {
        return true;
    }

    // Chiitoitsu.
    if vs.meld_count == 0 {
        let pairs = h14.iter().filter(|&&c| c == 2).count();
        if pairs == 7 {
            return true;
        }
    }

    // Whole-hand yaku across closed tiles + declared melds.
    if vs.kan_count() >= 3 {
        return true;
    }
    let mut all_simples = true;
    let mut all_th = true;
    let mut all_green = true;
    let mut has_suit = [false; 3];
    let mut visit_tile = |t: i32| {
        if t < 27 {
            has_suit[(t / 9) as usize] = true;
            let r = t % 9;
            if r == 0 || r == 8 {
                all_simples = false;
            } else {
                all_th = false;
            }
        } else {
            all_simples = false;
        }
        if !is_green_tile(t) {
            all_green = false;
        }
    };
    for t in 0..34 {
        if h14[t as usize] > 0 {
            visit_tile(t);
        }
    }
    let mut base_sets = [CompleteSet::default(); 4];
    let mut open_idx = 0usize;
    for m in 0..vs.meld_count as usize {
        let mr = &vs.melds[m];
        if !mr.active {
            continue;
        }
        if mr.is_chi {
            for off in 0..3 {
                visit_tile(mr.chi_low_type + off);
            }
            base_sets[open_idx] = CompleteSet {
                is_seq: true,
                is_closed: false,
                low: mr.chi_low_type,
            };
            open_idx += 1;
        } else {
            visit_tile(mr.target_type);
            if is_yakuhai_tile(mr.target_type, vs.seat_wind, st.round_wind) {
                return true;
            }
            base_sets[open_idx] = CompleteSet {
                is_seq: false,
                is_closed: mr.is_closed_kan,
                low: mr.target_type,
            };
            open_idx += 1;
        }
    }
    let suit_cnt = has_suit.iter().filter(|&&b| b).count();
    if all_simples || all_th || all_green || suit_cnt <= 1 {
        return true;
    }

    // Exact standard 4-set + 1-pair decomposition yaku search.
    for pair_t in 0..34usize {
        if h14[pair_t] < 2 {
            continue;
        }
        h14[pair_t] -= 2;
        let mut sets = [CompleteSet::default(); 4];
        sets[..open_idx].copy_from_slice(&base_sets[..open_idx]);
        let ok = search_closed_sets_yaku(
            &mut h14,
            0,
            &mut sets,
            open_idx,
            pair_t as i32,
            win_type,
            is_tsumo,
            vs.concealed,
            vs.seat_wind,
            st.round_wind,
        );
        h14[pair_t] += 2;
        if ok {
            return true;
        }
    }
    false
}

pub fn indicator_to_dora_type(ind_type: i32) -> i32 {
    if !(0..34).contains(&ind_type) {
        return -1;
    }
    if ind_type < 27 {
        let suit = ind_type / 9;
        let rank = ind_type % 9;
        return suit * 9 + ((rank + 1) % 9);
    }
    if ind_type < 31 {
        return 27 + ((ind_type - 27 + 1) % 4);
    }
    31 + ((ind_type - 31 + 1) % 3)
}

/// Reversal categories `[seat][target_rel - 1][route]`: 0 = already ahead, 1..15 = class, -1 = impossible.
pub fn compute_reversal_classes(st: &RiichiTableState) -> [[[i32; 3]; 3]; 4] {
    let mut out = [[[0i32; 3]; 3]; 4];
    let p = 4i32;
    for w in 0..4usize {
        let w_dealer = w as i32 == st.dealer;
        for rel in 1..4usize {
            let tgt = (w + rel) % 4;
            let t_dealer = tgt as i32 == st.dealer;
            let tie_win = st.seats[w].init_wind < st.seats[tgt].init_wind;
            let gap = st.seats[w].score - st.seats[tgt].score;
            let ahead = gap > 0 || (gap == 0 && tie_win);
            if ahead {
                out[w][rel - 1] = [0, 0, 0];
                continue;
            }
            let mut best = [ABSENT; 3];
            for (idx, &base) in BASE_POINTS.iter().enumerate() {
                let single = (base + 99) / 100;
                let dbl = (2 * base + 99) / 100;
                let ron = (base * if w_dealer { 6 } else { 4 } + 99) / 100 + (p - 1) * st.honba;
                let w_tsumo = (if w_dealer {
                    (p - 1) * dbl
                } else {
                    dbl + (p - 2) * single
                }) + (p - 1) * st.honba;
                let t_tsumo = (if w_dealer || t_dealer { dbl } else { single }) + st.honba;
                let gains = [
                    2 * ron + 10 * st.kyotaku,
                    ron + 10 * st.kyotaku,
                    w_tsumo + t_tsumo + 10 * st.kyotaku,
                ];
                for r in 0..3 {
                    if best[r] != ABSENT {
                        continue;
                    }
                    let fg = gap + gains[r];
                    if fg > 0 || (fg == 0 && tie_win) {
                        best[r] = 1 + idx as i32;
                    }
                }
            }
            out[w][rel - 1] = best;
        }
    }
    out
}

struct Writer<'a> {
    cells: &'a mut [i16],
}

impl Writer<'_> {
    #[inline]
    fn put(&mut self, row: usize, slot: usize, cat: i32, offs: &[i32]) {
        if cat >= 0 {
            self.cells[row * SLOTS + slot] = (cat + offs[slot]) as i16;
        }
    }
}

/// Exact actor observation projection: fills `out_cells` (`KEYS * SLOTS` int16 field ids, -1 = absent).
pub fn project_actor_observation(
    st: &RiichiTableState,
    viewer: usize,
    dist: &PrivateDistanceResult,
    out_cells: &mut [i16],
) {
    debug_assert_eq!(out_cells.len(), KEYS * SLOTS);
    out_cells.fill(ABSENT as i16);
    let mut wr = Writer { cells: out_cells };
    let p = 4usize;
    let v = viewer as i32;
    let tile_off = &OFFS.tile[..];
    let seat_off = &OFFS.seat[..];
    let reg_off = &OFFS.reg[..];

    let mut tedashi = [[0i32; 34]; 4];
    let mut tsumogiri = [[0i32; 34]; 4];
    let mut called_away = [[0i32; 34]; 4];
    let mut riichi_discard = [[0i32; 34]; 4];
    let mut discard_types = [[false; 34]; 4];
    let mut meld_cls = [[[0i32; 34]; 4]; 4];
    let mut meld_hand = [[[0i32; 34]; 4]; 4];

    for s in 0..p {
        let seat = &st.seats[s];
        for i in 0..seat.river_count as usize {
            let re = &seat.river[i];
            let tt = tile37_to_type(re.tile37);
            if tt < 0 {
                continue;
            }
            let tt = tt as usize;
            let red = tile37_is_red(re.tile37);
            let cls_add = 1 + if red { 4 } else { 0 };
            discard_types[s][tt] = true;
            if re.tsumogiri {
                tsumogiri[s][tt] += cls_add;
            } else {
                tedashi[s][tt] += cls_add;
            }
            if re.called_away {
                called_away[s][tt] += cls_add;
            }
            if re.riichi_decl {
                riichi_discard[s][tt] |= if red { 2 } else { 1 };
            }
        }
        for m in 0..seat.meld_count as usize {
            let mr = &seat.melds[m];
            if !mr.active {
                continue;
            }
            let use_red = st.use_red_fives;
            if mr.is_chi {
                for off in 0..3 {
                    let t = mr.chi_low_type + off;
                    let is_red = mr.contains_red && is_five_type(t);
                    meld_cls[s][m][t as usize] = 1 + if is_red { 5 } else { 0 };
                    let claimed = t == mr.target_type;
                    let c_val = if claimed {
                        1 + if mr.target_is_red && is_five_type(t) {
                            4
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    meld_hand[s][m][t as usize] = 1 + if is_red { 4 } else { 0 } - c_val;
                }
            } else if mr.is_pon {
                let t = mr.target_type;
                let is_red = mr.contains_red && is_five_type(t) && use_red;
                meld_cls[s][m][t as usize] = 3 + if is_red { 5 } else { 0 };
                let c_val = 1 + if mr.target_is_red && is_five_type(t) {
                    4
                } else {
                    0
                };
                meld_hand[s][m][t as usize] = 3 + if is_red { 4 } else { 0 } - c_val;
            } else if mr.is_kan {
                let t = mr.target_type;
                let is_red = is_five_type(t) && use_red;
                meld_cls[s][m][t as usize] =
                    (if mr.is_closed_kan { 5 } else { 4 }) + if is_red { 5 } else { 0 };
                if mr.is_closed_kan {
                    meld_hand[s][m][t as usize] = 4 + if is_red { 4 } else { 0 };
                } else if mr.is_added_kan {
                    let hr = mr.hand_red && is_five_type(t) && use_red;
                    meld_hand[s][m][t as usize] = 3 + if hr { 4 } else { 0 };
                } else {
                    let c_val = 1 + if mr.target_is_red && is_five_type(t) {
                        4
                    } else {
                        0
                    };
                    meld_hand[s][m][t as usize] = 4 + if is_red { 4 } else { 0 } - c_val;
                }
            }
        }
    }

    // Dora indicator counts and multipliers.
    let mut ind_counts = [0i32; 34];
    let mut dora_mult = [0i32; 34];
    for d in 0..st.dora_count {
        if st.hide_pending_kan_dora && d == st.dora_count - 1 {
            continue;
        }
        let ind37 = st.dora_indicators[d as usize];
        let tt = tile37_to_type(ind37);
        if tt < 0 {
            continue;
        }
        ind_counts[tt as usize] += 1 + if tile37_is_red(ind37) { 4 } else { 0 };
        let dt = indicator_to_dora_type(tt);
        if dt >= 0 {
            dora_mult[dt as usize] += 1;
        }
    }

    // Public not_public counts and revealed hands.
    let mut not_public = [0i32; 34];
    let mut shown_cls = [[0i32; 34]; 4];
    for t in 0..34usize {
        let has_red = st.use_red_fives && is_five_type(t as i32);
        let mut played = 0;
        for s in 0..p {
            played += tedashi[s][t] + tsumogiri[s][t];
            for m in 0..4 {
                played += meld_hand[s][m][t];
            }
            if st.seats[s].shown {
                shown_cls[s][t] = hand_class_for_type(&st.seats[s], t as i32);
            }
        }
        let np_val = (4 + if has_red { 4 } else { 0 }) - played - ind_counts[t];
        not_public[t] = np_val.max(0);
    }

    // Viewer private hand classes, furiten per tile, unseen counts.
    let mut viewer_hand_cls = [0i32; 34];
    let viewer_hand34 = st.seats[viewer].fill_hand34();
    let v_kind = if st.seats[viewer].hand_size() % 3 == 2 {
        1
    } else {
        0
    };
    let mut viewer_seen_bits = 0u64;
    for t in 0..34usize {
        viewer_hand_cls[t] = hand_class_for_type(&st.seats[viewer], t as i32);
        if discard_types[viewer][t] {
            viewer_seen_bits |= 1u64 << t;
        }
    }
    let pre_draw_furiten = (dist.waits_current & viewer_seen_bits) != 0;
    let mut viewer_furiten = [0i32; 34];
    for t in 0..34usize {
        if dist.tile_struct[t][0] < 0 {
            viewer_furiten[t] = ABSENT;
        } else {
            let df = (dist.waits_after_discard[t] & (viewer_seen_bits | (1u64 << t))) != 0;
            let fur = (if v_kind == 0 { pre_draw_furiten } else { df })
                || st.seats[viewer].furiten_by_pass;
            viewer_furiten[t] = v_kind * 2 + i32::from(fur);
        }
    }

    let rel_seat = |rel: usize| (viewer + rel) % p;

    let mut viewer_unseen_cls = [0i32; 34];
    let mut viewer_unseen_copies = [0i32; 34];
    let mut viewer_orphan_types = 0;
    for t in 0..34usize {
        let mut others_shown = 0;
        for s in 0..p {
            if s != viewer {
                others_shown += shown_cls[s][t];
            }
        }
        let ucls = not_public[t] - viewer_hand_cls[t] - others_shown;
        viewer_unseen_cls[t] = ucls.max(0);
        viewer_unseen_copies[t] = ((ucls % 5) + (ucls / 5)).max(0);
        if is_terminal_or_honor(t as i32) && viewer_hand34[t] > 0 {
            viewer_orphan_types += 1;
        }
    }
    let viewer_nag_alive = st.seats[viewer].nagashi_possible;
    let claim_tt = tile37_to_type(st.claim_tile);
    let claim_nag_active = st.phase == PHASE_CLAIM_DISCARD
        && st.claim_tile >= 0
        && (0..4).contains(&st.focus)
        && st.seats[st.focus as usize].nagashi_possible;

    // 1. Tile rows.
    let turn_phase = st.phase == PHASE_TURN;
    let viewer_is_focus = st.focus == v;
    for row in 0..TILE_KEYS {
        let t = row;
        let ti = t as i32;
        let mut col = 0usize;
        macro_rules! put {
            ($cat:expr) => {{
                wr.put(row, col, $cat, tile_off);
                col += 1;
            }};
        }
        put!(viewer_hand_cls[t]);
        put!(i32::from(st.seats[viewer].passed[t]));
        for f in 0..NUM_DISTANCE_FAMILIES {
            put!(dist.tile_struct[t][f] as i32);
        }
        put!(viewer_furiten[t]);
        let disc_ok = v_kind == 1 && viewer_hand34[t] > 0;
        let nag_after = if disc_ok {
            if viewer_nag_alive {
                if is_terminal_or_honor(ti) { 2 } else { 1 }
            } else {
                0
            }
        } else {
            ABSENT
        };
        put!(nag_after);
        let mut wc = ABSENT;
        if disc_ok {
            let mut live_sum = 0;
            let wm = dist.waits_after_discard[t];
            for w in 0..34usize {
                if (wm >> w) & 1 == 1 {
                    live_sum += viewer_unseen_copies[w];
                }
            }
            wc = live_sum.min(8);
        }
        put!(wc);
        for rel in 0..p {
            let s = rel_seat(rel);
            for m in 0..4 {
                put!(meld_cls[s][m][t]);
            }
        }
        for rel in 0..p {
            put!(tedashi[rel_seat(rel)][t]);
        }
        for rel in 0..p {
            put!(tsumogiri[rel_seat(rel)][t]);
        }
        for rel in 0..p {
            put!(i32::from(st.seats[rel_seat(rel)].after_riichi[t]));
        }
        for rel in 0..p {
            put!(i32::from(st.seats[rel_seat(rel)].since_discard[t]));
        }
        for rel in 0..p {
            let s = rel_seat(rel);
            let mut rev = shown_cls[s][t];
            if st.ended == END_RON && st.seats[s].shown {
                rev += tile_flag_class(st.won_tile, ti, 5);
            }
            put!(rev);
        }
        put!(if turn_phase && viewer_is_focus {
            tile_flag_class(st.last_draw, ti, 2)
        } else {
            0
        });
        put!(tile_flag_class(st.claim_tile, ti, 2));
        put!(viewer_unseen_cls[t]);
        put!(not_public[t]);
        put!(dora_mult[t].min(4));
        put!(tile_flag_class(st.won_tile, ti, 2));
        put!(i32::from(claim_nag_active && ti == claim_tt));
        for rel in 0..p {
            put!(riichi_discard[rel_seat(rel)][t]);
        }
        for rel in 0..p {
            put!(called_away[rel_seat(rel)][t]);
        }
        debug_assert_eq!(col, SLOTS);
    }

    // Places and reversal classes.
    let mut places = [0i32; 4];
    for s in 0..p {
        let mut pl = 0;
        for o in 0..p {
            if st.seats[o].score > st.seats[s].score
                || (st.seats[o].score == st.seats[s].score
                    && st.seats[o].init_wind < st.seats[s].init_wind)
            {
                pl += 1;
            }
        }
        places[s] = pl;
    }
    let rev_cls = compute_reversal_classes(st);

    let vs = &st.seats[viewer];
    let perm_fur = vs.furiten_by_pass && (vs.riichi || vs.riichi_declared);
    let fur_kind = if perm_fur {
        3
    } else if vs.furiten_by_pass {
        2
    } else if vs.furiten_by_discard {
        1
    } else {
        0
    };

    // 2. Seat tokens.
    let win_end = st.ended == END_RON || st.ended == END_TSUMO;
    for rel in 0..p {
        let s = rel_seat(rel);
        let seat = &st.seats[s];
        let key_row = TILE_KEYS + rel;
        let mut col = 0usize;
        macro_rules! put {
            ($cat:expr) => {{
                wr.put(key_row, col, $cat, seat_off);
                col += 1;
            }};
        }
        put!(seat.init_wind);
        put!(seat.seat_wind);
        put!(i32::from(s as i32 == st.dealer));
        let clamped_score = seat.score.max(0);
        put!((clamped_score / 100).min(15));
        put!((clamped_score / 10) % 10);
        put!(clamped_score % 10);
        put!(places[s]);
        let r_state = if seat.riichi || seat.riichi_declared {
            1 + i32::from(seat.double_riichi)
        } else {
            0
        };
        put!(r_state);
        let r_eligible = seat.score >= 10
            && seat.concealed
            && !seat.riichi
            && !seat.riichi_declared
            && st.live_wall >= 4;
        put!(i32::from(r_eligible));
        put!(i32::from(seat.ippatsu));
        put!(i32::from(seat.concealed));
        put!(seat.meld_count);
        put!(seat.kan_count());
        put!((seat.river_count / 3).min(8));
        let skind = (turn_phase && s as i32 == st.focus)
            || ((st.ended == END_TSUMO || st.ended == END_KYUUSHU) && seat.shown);
        put!(i32::from(skind));

        // Meld cues.
        let mut m_counts = [0i32; 34];
        let mut m_red = 0;
        for m in 0..seat.meld_count as usize {
            for t in 0..34usize {
                let mc = meld_cls[s][m][t];
                if mc <= 0 {
                    continue;
                }
                let red = if mc >= 6 { 1 } else { 0 };
                let base = mc - 5 * red;
                m_counts[t] += if base == 5 { 4 } else { base };
                m_red += red;
            }
        }
        let mut has_suit = [false; 3];
        let mut has_honors = false;
        let mut all_simples = true;
        let mut m_dora = m_red;
        for t in 0..34usize {
            if m_counts[t] == 0 {
                continue;
            }
            if t < 27 {
                has_suit[t / 9] = true;
                if t % 9 == 0 || t % 9 == 8 {
                    all_simples = false;
                }
            } else {
                has_honors = true;
                all_simples = false;
            }
            m_dora += m_counts[t] * dora_mult[t];
        }
        let suit_sum = has_suit.iter().filter(|&&b| b).count();
        let mut suit_kind = 1;
        if seat.meld_count == 0 {
            suit_kind = 0;
        } else if suit_sum == 0 {
            suit_kind = 8;
        } else if suit_sum == 1 {
            let which = if has_suit[0] {
                0
            } else if has_suit[1] {
                1
            } else {
                2
            };
            suit_kind = 2 + 2 * which + i32::from(has_honors);
        }
        let mut all_pungs = true;
        let mut m_yakuhai = 0;
        for m in 0..seat.meld_count as usize {
            let mr = &seat.melds[m];
            if !mr.active {
                continue;
            }
            if mr.is_chi {
                all_pungs = false;
            } else {
                let tt = mr.target_type;
                if tt >= 31 {
                    m_yakuhai += 1;
                }
                if tt == 27 + seat.seat_wind {
                    m_yakuhai += 1;
                }
                if tt == 27 + st.round_wind {
                    m_yakuhai += 1;
                }
            }
        }
        put!(suit_kind);
        put!(i32::from(all_simples));
        put!(i32::from(all_pungs));
        put!(m_yakuhai.min(5));
        put!(m_dora.min(23));
        put!(i32::from(seat.nagashi_possible));

        for o in 0..3 {
            for r in 0..3 {
                put!(rev_cls[s][o][r]);
            }
        }
        put!(if seat.shown {
            if win_end { 1 } else { 2 }
        } else {
            0
        });
        if rel == 0 {
            for f in 0..NUM_DISTANCE_FAMILIES {
                put!(dist.seat_yaku[f] as i32);
            }
            put!(fur_kind);
            for r in 0..p {
                let w = seat.reward[r];
                put!(if w > 0 { w - 1 } else { ABSENT });
            }
        } else {
            col += 16 + 1 + p;
        }
        debug_assert_eq!(col, 52);
    }

    // 3. Register token.
    let reg_row = KEYS - 1;
    let mut total_kans = 0;
    let mut max_score = st.seats[0].score;
    for s in 0..p {
        total_kans += st.seats[s].kan_count();
        if st.seats[s].score > max_score {
            max_score = st.seats[s].score;
        }
    }
    let rel_focus = (st.focus - v + 4) % 4;
    let west_possible = st.total_round_index() >= st.round_limit() && max_score < st.target_score();
    let reg_vals: [i32; 15] = [
        st.round_wind.min(3),
        st.round_num % 4,
        st.honba.min(15),
        st.kyotaku.min(15),
        (st.live_wall / 4).clamp(0, 17),
        st.live_wall.max(0) % 4,
        st.phase,
        rel_focus,
        st.turn_kind,
        i32::from(st.is_haitei),
        total_kans.min(4),
        i32::from(west_possible),
        i32::from(st.east_only),
        st.ended,
        viewer_orphan_types,
    ];
    for (i, &val) in reg_vals.iter().enumerate() {
        wr.put(reg_row, i, val, reg_off);
    }
}

/// Exact legal action mask (`ACTIONS` bytes, 0 or 1). `ID_NOOP` is set when the viewer has no decision.
pub fn compute_legal_mask(
    st: &RiichiTableState,
    viewer: usize,
    dist: &PrivateDistanceResult,
    out: &mut [u8],
) {
    debug_assert_eq!(out.len(), ACTIONS);
    out.fill(0);
    const F: usize = TILE_FAMILIES;
    let v = viewer as i32;
    if st.phase == PHASE_HAND_END || st.viewer_hand_incomplete {
        out[ID_NOOP] = 1;
        return;
    }
    let vs = &st.seats[viewer];
    let h34 = vs.fill_hand34();

    if st.phase == PHASE_TURN {
        if st.focus != v {
            out[ID_NOOP] = 1;
            return;
        }
        let drawn37 = st.last_draw;
        let drawn_type = tile37_to_type(drawn37);
        let drawn_red = tile37_is_red(drawn37);
        let after_call = st.turn_kind == TURN_CALL;

        // Tsumo.
        if !after_call
            && drawn_type >= 0
            && ((dist.waits_after_discard[drawn_type as usize] >> drawn_type) & 1) == 1
            && has_valid_yaku(st, v, drawn_type, true)
        {
            out[drawn_type as usize * F + 9] = 1;
        }

        // Riichi eligibility (atomic riichi discards).
        let riichi_ok = !after_call
            && !vs.riichi
            && !vs.riichi_declared
            && vs.concealed
            && vs.score >= 10
            && st.live_wall >= 4;

        // Kuikae.
        let (mut forbid0, mut forbid1) = (-1, -1);
        if after_call && vs.meld_count > 0 {
            (forbid0, forbid1) = compute_kuikae_forbidden(&vs.melds[vs.meld_count as usize - 1]);
        }

        if vs.riichi && !after_call {
            if drawn_type >= 0 {
                out[drawn_type as usize * F + if drawn_red { 3 } else { 2 }] = 1;
            }
        } else {
            for row in 0..TILE_KEYS {
                let t = row as i32;
                if after_call && (t == forbid0 || t == forbid1) {
                    continue;
                }
                let ord = vs.hand37[row];
                let rid = tile_type_red_id(t);
                let red = if rid >= 0 { vs.hand37[rid as usize] } else { 0 };
                let is_drawn_ord = !after_call && drawn_type == t && !drawn_red;
                let is_drawn_red = !after_call && drawn_type == t && drawn_red;
                let tenpai = dist.waits_after_discard[row] != 0;
                if ord > i32::from(is_drawn_ord) {
                    out[row * F] = 1;
                    if riichi_ok && tenpai {
                        out[row * F + 4] = 1;
                    }
                }
                if red > i32::from(is_drawn_red) {
                    out[row * F + 1] = 1;
                    if riichi_ok && tenpai {
                        out[row * F + 5] = 1;
                    }
                }
                if is_drawn_ord && ord > 0 {
                    out[row * F + 2] = 1;
                    if riichi_ok && tenpai {
                        out[row * F + 6] = 1;
                    }
                }
                if is_drawn_red && red > 0 {
                    out[row * F + 3] = 1;
                    if riichi_ok && tenpai {
                        out[row * F + 7] = 1;
                    }
                }
            }
        }

        // Closed / added kan.
        let total_kans: i32 = st.seats.iter().map(|s| s.kan_count()).sum();
        if !after_call && st.live_wall > 0 && total_kans < 4 {
            for row in 0..TILE_KEYS {
                let t = row as i32;
                if h34[row] == 4 {
                    if !vs.riichi {
                        out[row * F + 8] = 1;
                    } else if t == drawn_type {
                        // Riichi closed kan only if removing all 4 copies keeps the pre-draw wait mask.
                        let mut h_before = h34;
                        h_before[row] -= 1;
                        let mut h_after = h34;
                        h_after[row] = 0;
                        let waits_before = compute_wait_mask(&h_before);
                        let waits_after = compute_wait_mask(&h_after);
                        if waits_before != 0 && waits_before == waits_after {
                            out[row * F + 8] = 1;
                        }
                    }
                }
                if !vs.riichi && h34[row] >= 1 {
                    for m in 0..vs.meld_count as usize {
                        if vs.melds[m].active && vs.melds[m].is_pon && vs.melds[m].target_type == t
                        {
                            out[row * F + 8] = 1;
                        }
                    }
                }
            }
        }

        // Kyuushu kyuuhai.
        if st.first_turn_uninterrupted && !after_call {
            let orphans = (0..34usize)
                .filter(|&t| (t >= 27 || t % 9 == 0 || t % 9 == 8) && h34[t] > 0)
                .count();
            if orphans >= 9 {
                out[ID_KYUUSHU] = 1;
            }
        }
        return;
    }

    // Claim phases.
    if st.claim_from == v || st.claim_tile < 0 {
        out[ID_NOOP] = 1;
        return;
    }
    let ct = tile37_to_type(st.claim_tile);
    if ct < 0 {
        out[ID_NOOP] = 1;
        return;
    }
    let crow = ct as usize;

    let mut any_claim = false;
    let furiten = st.claim_viewer_was_furiten;
    if !furiten && ((dist.waits_current >> ct) & 1) == 1 && has_valid_yaku(st, v, ct, false) {
        out[crow * F + 10] = 1;
        any_claim = true;
    }

    let mut total_kans = 0;
    let mut max_player_kans = 0;
    for s in 0..4 {
        let kc = st.seats[s].kan_count();
        total_kans += kc;
        max_player_kans = max_player_kans.max(kc);
    }
    let four_kan_abort_discard = total_kans >= 4 && max_player_kans < 4;

    if st.phase == PHASE_CLAIM_DISCARD
        && !vs.riichi
        && !vs.riichi_declared
        && st.live_wall > 0
        && !four_kan_abort_discard
    {
        let ord = vs.hand37[crow];
        let rid = tile_type_red_id(ct);
        let red = if rid >= 0 { vs.hand37[rid as usize] } else { 0 };
        let has_non_ct_tile = (0..34usize).any(|t| t != crow && h34[t] > 0);
        if has_non_ct_tile && ord >= 2 {
            out[crow * F + 11] = 1;
            any_claim = true;
        }
        if has_non_ct_tile && red >= 1 && ord >= 1 {
            out[crow * F + 12] = 1;
            any_claim = true;
        }
        if h34[crow] >= 3 && total_kans < 4 {
            out[crow * F + 13] = 1;
            any_claim = true;
        }
        // Chi: from the previous seat only, suited tiles only.
        if (st.claim_from + 1) % 4 == v && ct < 27 {
            let rank = ct % 9;
            let suit_base = (ct / 9) * 9;
            let mut check_chi =
                |r1: i32, r2: i32, fam_plain: usize, fam_red: usize, swap_forbid: i32| {
                    if r1 < 0 || r2 > 8 {
                        return;
                    }
                    let t1 = (suit_base + r1) as usize;
                    let t2 = (suit_base + r2) as usize;
                    let o1 = vs.hand37[t1];
                    let o2 = vs.hand37[t2];
                    let rid1 = tile_type_red_id(t1 as i32);
                    let rid2 = tile_type_red_id(t2 as i32);
                    let red1 = if rid1 >= 0 {
                        vs.hand37[rid1 as usize]
                    } else {
                        0
                    };
                    let red2 = if rid2 >= 0 {
                        vs.hand37[rid2 as usize]
                    } else {
                        0
                    };
                    let mut has_legal_discard = false;
                    for t in 0..34usize {
                        if t as i32 == ct || t as i32 == swap_forbid {
                            continue;
                        }
                        let rem = h34[t] - i32::from(t == t1) - i32::from(t == t2);
                        if rem > 0 {
                            has_legal_discard = true;
                            break;
                        }
                    }
                    if !has_legal_discard {
                        return;
                    }
                    if o1 >= 1 && o2 >= 1 {
                        out[crow * F + fam_plain] = 1;
                        any_claim = true;
                    }
                    if (red1 >= 1 && o2 >= 1) || (o1 >= 1 && red2 >= 1) {
                        out[crow * F + fam_red] = 1;
                        any_claim = true;
                    }
                };
            check_chi(
                rank + 1,
                rank + 2,
                14,
                17,
                if rank < 6 { ct + 3 } else { -1 },
            );
            check_chi(rank - 1, rank + 1, 15, 18, -1);
            check_chi(
                rank - 2,
                rank - 1,
                16,
                19,
                if rank > 2 { ct - 3 } else { -1 },
            );
        }
    }

    if any_claim {
        out[ID_PASS] = 1;
    } else {
        out[ID_NOOP] = 1;
    }
}
