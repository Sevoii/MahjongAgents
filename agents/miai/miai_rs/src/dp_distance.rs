// SPDX-License-Identifier: MIT
// Ported from Mikiri (https://github.com/nanomena/mikiri, v2612, MIT License, Copyright (c) 2026 nanomena):
// `src/mikiri/riichi/dp_distance.cpp` and `dp_distance.hpp`. The algorithms, integer semantics and INF handling
// follow the C++ 4-player path one to one (its 3-player branches are not ported); results are checked bit for bit
// against the C++ library.
//! Zero-table online structural-distance, yaku-distance and wait-mask DP for 4P Riichi (the port is 4P-only).
//!
//! Distance family index order:
//! ```text
//!   0: standard         4: pinfu            8: outside           12: peikou
//!   1: chiitoi          5: honitsu          9: ittsu             13: sanankou
//!   2: tanyao           6: chinitsu        10: sanshoku_doujun   14: shousangen
//!   3: yakuhai          7: toitoi          11: sanshoku_doukou   15: yakuman
//! ```
//! Bit-packed meld: `action = m & 127`, `target = (m >> 7) & 63`, `source = (m >> 13) & 3` (0 = self/closed kan);
//! the empty slot is 65535. As packed by `mjai_session.cpp` (`pack_meld`, confirmed in P3; `source` is the caller's
//! relative seat 1..3 for open melds): pon 75 (76 with a red five), daiminkan 77 (`target` = tile type), chi
//! `78 + 2 * offset + red` (`offset` 0/1/2 = the claimed tile is the low/mid/high one; `target` = claimed tile
//! type), closed kan `37 + t` with `source` 0, added kan `37 + t` with the pon's `source` (non-zero).

pub const DIST_INF: i32 = 32;
pub const NUM_DISTANCE_FAMILIES: usize = 16;
pub const DISTANCE_UNREACHABLE: i8 = 18;

const INF: i32 = DIST_INF;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrivateDistanceResult {
    /// `tile_struct[t][f]`: size-kind-encoded category in [0, 17], 18 (unreachable) or -1 (absent).
    pub tile_struct: [[i8; NUM_DISTANCE_FAMILIES]; 34],
    pub seat_yaku: [i8; NUM_DISTANCE_FAMILIES],
    pub waits_after_discard: [u64; 34],
    pub waits_current: u64,
}

/// The per-suit DPs of suits without the seat's own melds (capacity 4 everywhere) depend only on the suit's 9 tile
/// counts, so they are tabulated per suit state like tomohxx's shanten tables (index = base-5 counts, 5^9 states).
/// Each entry is filled by the DP itself the first time that state is needed, so the table is exact by construction
/// and needs no generator or data file; pages that are never touched are never committed. An entry packs the 10 costs
/// of [`Rows`] (each clamped to [0, INF = 32] by the DPs) in 6 bits each, bit 63 = filled; concurrent fills of one
/// entry store the same value.
mod suit_table {
    use super::{Rows, INF};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;

    pub const NORMAL: usize = 0;
    pub const SEQ_ONLY: usize = 1;
    pub const DUP: usize = 2;
    pub const TANYAO: usize = 3;
    const KINDS: usize = 4;
    const STATES: usize = 1_953_125; // 5^9

    static TABLE: OnceLock<Box<[AtomicU64]>> = OnceLock::new();

    fn table() -> &'static [AtomicU64] {
        TABLE.get_or_init(|| (0..KINDS * STATES).map(|_| AtomicU64::new(0)).collect())
    }

    /// [`get`] for a suit that holds some of the seat's melds: the capacities `cap` count too, which is too many states
    /// for a table. A direct-mapped cache of (key ^ value, value) pairs, so an entry torn by a race does not match.
    pub fn get_capped(kind: usize, hand: &[i32], cap: &[i32], dp: impl FnOnce() -> Rows) -> Rows {
        const BITS: u32 = 14;
        static CACHE: OnceLock<Box<[[AtomicU64; 2]]>> = OnceLock::new();
        let mut key = 4 | kind as u64;
        for (&h, &c) in hand[..9].iter().zip(&cap[..9]) {
            debug_assert!((0..=4).contains(&h) && (0..=4).contains(&c));
            key = key << 6 | (h << 3 | c) as u64;
        }
        let cache = CACHE.get_or_init(|| (0..1usize << BITS).map(|_| [AtomicU64::new(0), AtomicU64::new(0)]).collect());
        let slot = &cache[(key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - BITS)) as usize];
        let w = slot[1].load(Ordering::Relaxed);
        if slot[0].load(Ordering::Relaxed) ^ w == key {
            return unpack(w);
        }
        let r = dp();
        let w = pack(&r);
        slot[0].store(key ^ w, Ordering::Relaxed);
        slot[1].store(w, Ordering::Relaxed);
        r
    }

    #[inline]
    fn pack(r: &Rows) -> u64 {
        let mut w = 1u64 << 63;
        for k in 0..5 {
            for p in 0..2 {
                w |= (r.cost[k][p] as u64 & 63) << (6 * (2 * k + p));
            }
        }
        w
    }

    #[inline]
    fn unpack(w: u64) -> Rows {
        let mut r = Rows { cost: [[INF, INF]; 5] };
        for k in 0..5 {
            for p in 0..2 {
                r.cost[k][p] = ((w >> (6 * (2 * k + p))) & 63) as i32;
            }
        }
        r
    }

    /// `dp(hand)` for a suit `hand` (9 counts), from the table when possible.
    #[inline]
    pub fn get(kind: usize, hand: &[i32], dp: impl FnOnce() -> Rows) -> Rows {
        let mut idx = 0usize;
        for &c in hand[..9].iter().rev() {
            if !(0..=4).contains(&c) {
                return dp();
            }
            idx = idx * 5 + c as usize;
        }
        let slot = &table()[kind * STATES + idx];
        let w = slot.load(Ordering::Relaxed);
        if w >> 63 != 0 {
            return unpack(w);
        }
        let r = dp();
        slot.store(pack(&r), Ordering::Relaxed);
        r
    }
}

/// [`capped_suit_01_triple`] of suits without the seat's own melds, after a forced route took its tiles: 9 counts and one
/// of 18 capacity patterns, so a hand's 34 edits and its neighbours keep asking for the same few. A direct-mapped cache;
/// an entry holds its whole key, so a hit is exact and a race only costs a recomputation.
mod triple_cache {
    use super::capped_suit_01_triple;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;

    const BITS: u32 = 16;
    static CACHE: OnceLock<Box<[AtomicU64]>> = OnceLock::new();

    #[inline]
    pub fn get(pattern: usize, hand: &[i32; 9], cap: &[i32]) -> [i32; 3] {
        let mut key = pattern as u64;
        for &c in hand {
            key = key << 3 | c as u64; // counts are 0..=4
        }
        // 5 + 27 bits of key, 18 bits of value, bit 63 = filled
        let cache = CACHE.get_or_init(|| (0..1usize << BITS).map(|_| AtomicU64::new(0)).collect());
        let slot = &cache[(key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - BITS)) as usize];
        let w = slot.load(Ordering::Relaxed);
        if w >> 18 == key | 1 << 45 {
            return [(w & 63) as i32, (w >> 6 & 63) as i32, (w >> 12 & 63) as i32];
        }
        let v = capped_suit_01_triple(hand, cap);
        let packed = v[0] as u64 | (v[1] as u64) << 6 | (v[2] as u64) << 12;
        slot.store((key | 1 << 45) << 18 | packed, Ordering::Relaxed);
        v
    }
}

/// The capacity pattern of suit `s` once route `r` took its tiles: a run (0..=6), a triplet (7..=15), 123456789 (16) or
/// nothing (17).
#[inline]
fn route_pattern(r: usize, s: usize) -> usize {
    match r {
        0..=15 => r,
        _ if r - 16 == s => 16,
        _ => 17,
    }
}

#[derive(Clone, Copy)]
struct Rows {
    cost: [[i32; 2]; 5],
}

#[inline]
fn inf_rows() -> Rows {
    Rows {
        cost: [[INF, INF]; 5],
    }
}

#[inline]
fn combine(a: &Rows, b: &Rows) -> Rows {
    let mut res = inf_rows();
    for k in 0..=4usize {
        for i in 0..=k {
            res.cost[k][0] = res.cost[k][0].min(a.cost[i][0] + b.cost[k - i][0]);
            res.cost[k][1] = res.cost[k][1]
                .min(a.cost[i][0] + b.cost[k - i][1])
                .min(a.cost[i][1] + b.cost[k - i][0]);
        }
    }
    res
}

#[inline]
fn complete(a: &Rows, b: &Rows, k: i32) -> i32 {
    let k = k as usize;
    let mut res = INF;
    for i in 0..=k {
        res = res
            .min(a.cost[i][0] + b.cost[k - i][1])
            .min(a.cost[i][1] + b.cost[k - i][0]);
    }
    res.min(INF)
}

fn complements(rows: &[Rows; 4]) -> [Rows; 4] {
    let left = combine(&rows[0], &rows[1]);
    let right = combine(&rows[2], &rows[3]);
    [
        combine(&rows[1], &right),
        combine(&rows[0], &right),
        combine(&left, &rows[3]),
        combine(&left, &rows[2]),
    ]
}

#[inline]
fn is_orphan(tile: usize) -> bool {
    tile >= 27 || tile % 9 == 0 || tile % 9 == 8
}

#[inline]
fn is_terminal(tile: usize) -> bool {
    tile < 27 && (tile % 9 == 0 || tile % 9 == 8)
}

#[inline]
fn is_green(tile: usize) -> bool {
    matches!(tile, 19 | 20 | 21 | 23 | 25 | 32)
}

#[inline]
fn group_of(tile: usize) -> usize {
    if tile < 27 { tile / 9 } else { 3 }
}

#[inline]
fn b(x: bool) -> i32 {
    x as i32
}

type PungStats = (i32, i32, i32, i32, i32, i32);

/// Shared core of the capacity-aware pung/pair cost: `items` yields `(hand, cap)` for the tiles in scope.
/// Returns `(n3, n2_only, c1, c2, c3, best_cap2)`.
#[inline]
fn pung_stats(items: impl Iterator<Item = (i32, i32)>) -> PungStats {
    let (mut n3, mut n2_only, mut c1, mut c2, mut c3, mut best_cap2) = (0, 0, 0, 0, 0, -1);
    for (h, cap) in items {
        if cap >= 3 {
            n3 += 1;
            c1 += b(h >= 1);
            c2 += b(h >= 2);
            c3 += b(h >= 3);
        } else if cap == 2 {
            n2_only += 1;
            best_cap2 = best_cap2.max(h.min(2));
        }
    }
    (n3, n2_only, c1, c2, c3, best_cap2)
}

/// `pung_stats` after one tile's count went from `old` to `new` (one apart) at capacity `cap`; None when it has to be
/// counted again (the best pair among the capacity-2 tiles may have changed).
#[inline]
fn edit_stats(mut st: PungStats, old: i32, new: i32, cap: i32) -> Option<PungStats> {
    if cap == 2 {
        return None;
    }
    if cap >= 3 {
        let by = new - old;
        match old.max(new) {
            1 => st.2 += by,
            2 => st.3 += by,
            3 => st.4 += by,
            _ => {}
        }
    }
    Some(st)
}

/// Capacity-aware pung/pair DP over `len` ranks (up to 9).
fn pung_dp(hand: &[i32], cap: &[i32], len: usize) -> Rows {
    let (n3, n2_only, c1, c2, c3, best_cap2) = pung_stats((0..len).map(|r| (hand[r], cap[r])));
    let mut res = inf_rows();
    for k in 0..=4i32 {
        if n3 < k {
            continue;
        }
        let pung_sav = c1.min(k) + c2.min(k) + c3.min(k);
        res.cost[k as usize][0] = (3 * k - pung_sav).min(INF);
        let pair3 = if n3 > k { b(c1 > k) + b(c2 > k) } else { -1 };
        let pair2 = if n2_only > 0 { best_cap2 } else { -1 };
        let best_pair = pair3.max(pair2);
        if best_pair >= 0 {
            res.cost[k as usize][1] = (3 * k + 2 - pung_sav - best_pair).min(INF);
        }
    }
    res
}

fn pung_pair_cost_core(stats: PungStats, num_sets: i32) -> i32 {
    let (n3, n2_only, c1, c2, c3, best_cap2) = stats;
    if n3 < num_sets {
        return INF;
    }
    let pung_sav = c1.min(num_sets) + c2.min(num_sets) + c3.min(num_sets);
    let pair3 = if n3 > num_sets {
        b(c1 > num_sets) + b(c2 > num_sets)
    } else {
        -1
    };
    let pair2 = if n2_only > 0 { best_cap2 } else { -1 };
    let best_pair = pair3.max(pair2);
    if best_pair < 0 {
        return INF;
    }
    (3 * num_sets + 2 - pung_sav - best_pair).min(INF)
}

/// Exact missing-tile cost for `num_sets` pungs and one pair under `cap` over `len` tiles.
fn pung_pair_cost(hand: &[i32], cap: &[i32], len: usize, num_sets: i32) -> i32 {
    pung_pair_cost_core(pung_stats((0..len).map(|r| (hand[r], cap[r]))), num_sets)
}

/// Exact [3] costs (pair, 1 set, 1 set + pair) for a 9-rank suit under arbitrary capacity.
fn capped_suit_01_triple(h: &[i32], c: &[i32]) -> [i32; 3] {
    let (mut n3, mut n2, mut n2_only, mut c1, mut c2, mut c3) = (0, 0, 0, 0, 0, 0);
    let (mut best_pair0, mut best_cap2) = (-1, -1);
    for r in 0..9 {
        if c[r] >= 2 {
            n2 += 1;
            best_pair0 = best_pair0.max(h[r].min(2));
        }
        if c[r] >= 3 {
            n3 += 1;
            c1 += b(h[r] >= 1);
            c2 += b(h[r] >= 2);
            c3 += b(h[r] >= 3);
        } else if c[r] == 2 {
            n2_only += 1;
            best_cap2 = best_cap2.max(h[r].min(2));
        }
    }
    let pair_cost = if n2 > 0 { 2 - best_pair0 } else { INF };

    let pung_sav1 = c1.min(1) + c2.min(1) + c3.min(1);
    let pung_s1p0 = if n3 >= 1 { 3 - pung_sav1 } else { INF };
    let pair3_1 = if n3 > 1 { b(c1 > 1) + b(c2 > 1) } else { -1 };
    let pair2_1 = if n2_only > 0 { best_cap2 } else { -1 };
    let best_pair1 = pair3_1.max(pair2_1);
    let pung_s1p1 = if n3 >= 1 && best_pair1 >= 0 {
        5 - pung_sav1 - best_pair1
    } else {
        INF
    };

    // pair potential of each rank (-1: no pair possible), and its prefix / suffix maxima, so the best pair outside
    // a run is O(1) per run
    let pair_of = |hr: i32, cr: i32| -> i32 { if cr >= 2 { hr.min(2) } else { -1 } };
    let mut pre = [-1i32; 10];
    let mut suf = [-1i32; 10];
    for r in 0..9usize {
        pre[r + 1] = pre[r].max(pair_of(h[r], c[r]));
    }
    for r in (0..9usize).rev() {
        suf[r] = suf[r + 1].max(pair_of(h[r], c[r]));
    }
    let mut run_s1p0 = INF;
    let mut run_s1p1 = INF;
    for start in 0..7usize {
        if c[start] < 1 || c[start + 1] < 1 || c[start + 2] < 1 {
            continue;
        }
        let miss = b(h[start] == 0) + b(h[start + 1] == 0) + b(h[start + 2] == 0);
        run_s1p0 = run_s1p0.min(miss);
        let mut rem_pair = pre[start].max(suf[start + 3]);
        for r in start..start + 3 {
            rem_pair = rem_pair.max(pair_of((h[r] - 1).max(0), c[r] - 1));
        }
        if rem_pair >= 0 {
            run_s1p1 = run_s1p1.min(miss + 2 - rem_pair);
        }
    }
    [
        pair_cost.min(INF),
        pung_s1p0.min(run_s1p0).min(INF),
        pung_s1p1.min(run_s1p1).min(INF),
    ]
}

fn pung_pair_01_triple(h: &[i32], c: &[i32], len: usize) -> [i32; 3] {
    let tbl = pung_dp(h, c, len);
    [tbl.cost[0][1], tbl.cost[1][0], tbl.cost[1][1]]
}

const ST_SIZE: usize = 5 * 5 * 5 * 2;

#[inline]
fn st_idx(c1: usize, c2: usize, sets: usize, pair: usize) -> usize {
    ((c1 * 5 + c2) * 5 + sets) * 2 + pair
}

/// Exact physical 9-rank suit DP enforcing target[r] <= cap[r] for all r in 0..8, sets <= max_sets.
fn physical_suit_dp(hand: &[i32], cap: &[i32], allow_pung: bool, max_sets: i32) -> Rows {
    let ms = max_sets as usize;
    let mut cur = [INF as u8; ST_SIZE];
    let mut nxt = [INF as u8; ST_SIZE];
    cur[st_idx(0, 0, 0, 0)] = 0;

    for r in 0..9usize {
        nxt.fill(INF as u8);
        let hr = hand[r];
        let cr = cap[r];
        let max_s = if r <= 6 { max_sets } else { 0 };
        for c1 in 0..=ms {
            for c2 in 0..=(ms - c1) {
                let carry = (c1 + c2) as i32;
                if carry > cr {
                    continue;
                }
                for sets in (carry as usize)..=ms {
                    for pair in 0..=1usize {
                        let base = cur[st_idx(c1, c2, sets, pair)];
                        if base as i32 >= INF {
                            continue;
                        }
                        let rem_sets = max_sets - sets as i32;
                        let max_pung = if allow_pung { 1.min(rem_sets) } else { 0 };
                        let max_pair = 1 - pair as i32;
                        for pg in 0..=max_pung {
                            let s_lim = max_s.min(rem_sets - pg);
                            for pr in 0..=max_pair {
                                let base_need = carry + 3 * pg + 2 * pr;
                                if base_need > cr {
                                    continue;
                                }
                                let s_cap = s_lim.min(cr - base_need);
                                for s in 0..=s_cap {
                                    let need = base_need + s;
                                    let add = if need > hr { need - hr } else { 0 };
                                    let nc = (INF.min(base as i32 + add)) as u8;
                                    let ni = st_idx(
                                        s as usize,
                                        c1,
                                        sets + pg as usize + s as usize,
                                        pair + pr as usize,
                                    );
                                    if nc < nxt[ni] {
                                        nxt[ni] = nc;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        cur = nxt;
    }

    let mut res = inf_rows();
    for sets in 0..=ms {
        res.cost[sets][0] = cur[st_idx(0, 0, sets, 0)] as i32;
        res.cost[sets][1] = cur[st_idx(0, 0, sets, 1)] as i32;
    }
    res
}

/// Physical suit DP requiring at least one duplicate sequence (seq_start >= 2 at some rank r <= 6).
fn physical_duplicate_dp(hand: &[i32], cap: &[i32], max_sets: i32) -> Rows {
    let ms = max_sets as usize;
    let mut cur = [INF as u8; ST_SIZE * 2];
    let mut nxt = [INF as u8; ST_SIZE * 2];
    cur[st_idx(0, 0, 0, 0) * 2] = 0;

    for r in 0..9usize {
        nxt.fill(INF as u8);
        let hr = hand[r];
        let cr = cap[r];
        let max_s = if r <= 6 { max_sets } else { 0 };
        for c1 in 0..=ms {
            for c2 in 0..=(ms - c1) {
                let carry = (c1 + c2) as i32;
                if carry > cr {
                    continue;
                }
                for sets in (carry as usize)..=ms {
                    for pair in 0..=1usize {
                        for dup in 0..=1usize {
                            let base = cur[st_idx(c1, c2, sets, pair) * 2 + dup];
                            if base as i32 >= INF {
                                continue;
                            }
                            let rem_sets = max_sets - sets as i32;
                            let max_pung = 1.min(rem_sets);
                            let max_pair = 1 - pair as i32;
                            for pg in 0..=max_pung {
                                let s_lim = max_s.min(rem_sets - pg);
                                for pr in 0..=max_pair {
                                    let base_need = carry + 3 * pg + 2 * pr;
                                    if base_need > cr {
                                        continue;
                                    }
                                    let s_cap = s_lim.min(cr - base_need);
                                    for s in 0..=s_cap {
                                        let need = base_need + s;
                                        let add = if need > hr { need - hr } else { 0 };
                                        let ndup = dup | (s >= 2) as usize;
                                        let nc = (INF.min(base as i32 + add)) as u8;
                                        let ni = st_idx(
                                            s as usize,
                                            c1,
                                            sets + pg as usize + s as usize,
                                            pair + pr as usize,
                                        ) * 2
                                            + ndup;
                                        if nc < nxt[ni] {
                                            nxt[ni] = nc;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        cur = nxt;
    }

    let mut res = inf_rows();
    for sets in 2..=ms {
        res.cost[sets][0] = cur[st_idx(0, 0, sets, 0) * 2 + 1] as i32;
        res.cost[sets][1] = cur[st_idx(0, 0, sets, 1) * 2 + 1] as i32;
    }
    res
}

/// Unrestricted tanyao DP.
fn unrestricted_tanyao_suit_dp(hand: &[i32]) -> Rows {
    let mut cur = [INF as u8; ST_SIZE];
    let mut nxt = [INF as u8; ST_SIZE];
    cur[st_idx(0, 0, 0, 0)] = 0;

    for idx in 0..7usize {
        nxt.fill(INF as u8);
        let hr = hand[idx + 1];
        let max_s: i32 = if idx <= 4 { 4 } else { 0 };
        for c1 in 0..=4usize {
            for c2 in 0..=(4 - c1) {
                let carry = (c1 + c2) as i32;
                for sets in (carry as usize)..=4 {
                    for pair in 0..=1usize {
                        let base = cur[st_idx(c1, c2, sets, pair)];
                        if base as i32 >= INF {
                            continue;
                        }
                        let rem_sets = 4 - sets as i32;
                        let max_pair = 1 - pair as i32;
                        for pg in 0..=rem_sets {
                            let s_lim = max_s.min(rem_sets - pg);
                            for pr in 0..=max_pair {
                                for s in 0..=s_lim {
                                    let need = carry + 3 * pg + 2 * pr + s;
                                    let add = if need > hr { need - hr } else { 0 };
                                    let nc = (INF.min(base as i32 + add)) as u8;
                                    let ni = st_idx(
                                        s as usize,
                                        c1,
                                        sets + pg as usize + s as usize,
                                        pair + pr as usize,
                                    );
                                    if nc < nxt[ni] {
                                        nxt[ni] = nc;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        cur = nxt;
    }

    let mut res = inf_rows();
    for sets in 0..=4usize {
        res.cost[sets][0] = cur[st_idx(0, 0, sets, 0)] as i32;
        res.cost[sets][1] = cur[st_idx(0, 0, sets, 1)] as i32;
    }
    res
}

/// Capacity-exact outside wing DP (11 legal (runs, pung, pair) choices for {terminal, mid, inner}).
fn capped_outside_wing_dp(h0: i32, h1: i32, h2: i32, c0: i32, c1: i32, c2: i32) -> Rows {
    let mut res = inf_rows();
    for a in 0..=4i32 {
        if a > c1 || a > c2 {
            continue;
        }
        let cost12 = (a - h1).max(0) + (a - h2).max(0);
        for t in 0..=1i32 {
            if a + t > 4 {
                continue;
            }
            for p in 0..=1i32 {
                let u0 = a + 3 * t + 2 * p;
                if u0 > 4 || u0 > c0 {
                    continue;
                }
                let total = (u0 - h0).max(0) + cost12;
                let slot = &mut res.cost[(a + t) as usize][p as usize];
                *slot = (*slot).min(total.min(INF));
            }
        }
    }
    res
}

fn capped_outside_suit_dp(hand: &[i32], cap: &[i32]) -> Rows {
    let left = capped_outside_wing_dp(hand[0], hand[1], hand[2], cap[0], cap[1], cap[2]);
    let right = capped_outside_wing_dp(hand[8], hand[7], hand[6], cap[8], cap[7], cap[6]);
    combine(&left, &right)
}

fn gates_cost_suit(hand: &[i32]) -> i32 {
    const BASE: [i32; 9] = [3, 1, 1, 1, 1, 1, 1, 1, 3];
    let mut best = INF;
    for extra in 0..9usize {
        let mut cost = 0;
        for r in 0..9usize {
            let need = BASE[r] + b(r == extra);
            cost += (need - hand[r]).max(0);
        }
        best = best.min(cost);
    }
    best
}

fn is_complete_sets(c: &mut [i32; 9]) -> bool {
    for r in 0..9usize {
        let rem = c[r] % 3;
        if rem == 0 {
            continue;
        }
        if r > 6 || c[r + 1] < rem || c[r + 2] < rem {
            return false;
        }
        c[r + 1] -= rem;
        c[r + 2] -= rem;
    }
    true
}

fn is_complete_suit(hand: &[i32]) -> bool {
    let sum: i32 = hand[..9].iter().sum();
    let rem = sum % 3;
    if rem == 1 {
        return false;
    }
    let mut tmp = [0i32; 9];
    if rem == 0 {
        tmp.copy_from_slice(&hand[..9]);
        return is_complete_sets(&mut tmp);
    }
    for p in 0..9usize {
        if hand[p] < 2 {
            continue;
        }
        tmp.copy_from_slice(&hand[..9]);
        tmp[p] -= 2;
        if is_complete_sets(&mut tmp) {
            return true;
        }
    }
    false
}

fn compute_wait_mask_capped(hand34: &[i32; 34], exposed34: &[i32; 34]) -> u64 {
    let raw = compute_wait_mask(hand34);
    let mut filtered = 0u64;
    for t in 0..34usize {
        if (raw >> t) & 1 == 1 && hand34[t] + exposed34[t] < 4 {
            filtered |= 1u64 << t;
        }
    }
    filtered
}

/// Fast zero-table wait bitmask (bits 0..33) for any 3k+1 closed hand before accounting for exposed tiles.
pub fn compute_wait_mask(hand34: &[i32; 34]) -> u64 {
    let mut sizes = [0i32; 3];
    let mut valid = [false; 3];
    for s in 0..3usize {
        for r in 0..9usize {
            sizes[s] += hand34[9 * s + r];
        }
        valid[s] = is_complete_suit(&hand34[9 * s..9 * s + 9]);
    }
    let (mut honor_bad, mut honor_pairs, mut suit_heads, mut pairs, mut missing, mut orphan_tiles) =
        (0, 0, 0, 0, 0, 0);
    for s in 0..3usize {
        suit_heads += b(sizes[s] % 3 == 2);
    }
    for t in 0..34usize {
        pairs += b(hand34[t] == 2);
        if t >= 27 {
            honor_bad += b(hand34[t] == 1 || hand34[t] == 4);
            honor_pairs += b(hand34[t] == 2);
        }
        if is_orphan(t) {
            missing += b(hand34[t] == 0);
            orphan_tiles += hand34[t];
        }
    }
    let mut result = 0u64;
    for t in 0..34usize {
        if hand34[t] >= 4 {
            continue;
        }
        let normal;
        if t < 27 {
            let s = t / 9;
            let mut tmp = [0i32; 9];
            tmp.copy_from_slice(&hand34[9 * s..9 * s + 9]);
            tmp[t % 9] += 1;
            // cheap conditions first: the suit check only runs when the rest of the hand already fits
            normal = valid[(s + 1) % 3]
                && valid[(s + 2) % 3]
                && honor_bad == 0
                && suit_heads - b(sizes[s] % 3 == 2) + b((sizes[s] + 1) % 3 == 2) + honor_pairs == 1
                && is_complete_suit(&tmp);
        } else {
            let next = hand34[t] + 1;
            normal = valid[0]
                && valid[1]
                && valid[2]
                && next != 1
                && next != 4
                && honor_bad - b(hand34[t] == 1 || hand34[t] == 4) == 0
                && suit_heads + honor_pairs - b(hand34[t] == 2) + b(next == 2) == 1;
        }
        let seven = pairs - b(hand34[t] == 2) + b(hand34[t] == 1) == 7;
        let orphan = is_orphan(t) && orphan_tiles + 1 == 14 && (missing - b(hand34[t] == 0) == 0);
        if normal || seven || orphan {
            result |= 1u64 << t;
        }
    }
    result
}

struct Route {
    need: [i32; 34],
    rem_hand: [i32; 34],
    rem_cap: [i32; 34],
    base_triple: [[i32; 3]; 4],
    other: [[i32; 3]; 4],
    missing: i32,
    free_sets: i32,
    valid: bool,
}

impl Route {
    fn new() -> Self {
        Route {
            need: [0; 34],
            rem_hand: [0; 34],
            rem_cap: [0; 34],
            base_triple: [[0; 3]; 4],
            other: [[0; 3]; 4],
            missing: 0,
            free_sets: 0,
            valid: true,
        }
    }
}

const GREEN_TILES: [usize; 6] = [19, 20, 21, 23, 25, 32];

/// Compute exact structural distances, yaku/yakuman distances, and capacity-filtered wait masks
/// for one seat's closed hand.
///
/// * `hand34`: closed hand tile counts per tile type (each 0..=4)
/// * `melds`: up to 4 packed melds (only `melds[..meld_count]` is read)
/// * `seat_wind`, `round_wind`: 0..=3 (East..North)
///
/// Errors (the C++ throws `std::invalid_argument`) are returned as the same message strings.
pub fn compute_private_distances(
    hand34: &[i32; 34],
    melds: &[u16; 4],
    meld_count: i32,
    seat_wind: i32,
    round_wind: i32,
) -> Result<PrivateDistanceResult, String> {
    if !(0..=4).contains(&meld_count) {
        return Err("mikiri::riichi: meld_count out of range [0, 4]".into());
    }
    if !(0..=3).contains(&seat_wind) || !(0..=3).contains(&round_wind) {
        return Err("mikiri::riichi: seat_wind or round_wind out of range [0, 3]".into());
    }
    let mut size = 0i32;
    for t in 0..34usize {
        if hand34[t] < 0 || hand34[t] > 4 {
            return Err("mikiri::riichi: hand34 count out of range [0, 4]".into());
        }
        size += hand34[t];
    }

    let num_sets = 4 - meld_count;
    let kind: i32 = if size % 3 == 2 { 1 } else { 0 };
    let yakuhai_targets: [usize; 5] = [
        31,
        32,
        33,
        27 + seat_wind as usize,
        27 + round_wind as usize,
    ];

    // Parse declared melds.
    let mut low = [-1i32; 4];
    let mut pung_target = [-1i32; 4];
    let mut pon_mask = [false; 4];
    let mut pon_target = [-1i32; 4];
    let mut exposed = [0i32; 34];
    let mut pung_tiles = [false; 34];
    let (mut outside_allowed, mut tanyao_allowed, mut toitoi_allowed) = (true, true, true);
    let mut yakuhai_held = false;
    let mut flush_allowed = [true; 3];
    let mut pure_flush_allowed = [true; 3];
    let mut closed = true;
    let mut chi_any = false;
    let mut closed_kan_count = 0i32;

    for m in 0..meld_count as usize {
        if melds[m] == 65535 {
            continue;
        }
        let action = (melds[m] & 127) as i32;
        let target = ((melds[m] >> 7) & 63) as i32;
        let source = ((melds[m] >> 13) & 3) as i32;
        if target >= 34 {
            return Err("mikiri::riichi: packed meld target out of range [0, 33]".into());
        }
        let chi_pos: i32 = if action == 78 || action == 79 {
            0
        } else if action == 80 || action == 81 {
            1
        } else if action == 82 || action == 83 {
            2
        } else {
            -1
        };
        let is_chi = chi_pos >= 0;
        let is_pon = action == 75 || action == 76;
        let is_kan = (37..71).contains(&action) || action == 77;
        if !is_chi && !is_pon && !is_kan {
            return Err("mikiri::riichi: unknown packed meld action".into());
        }
        let is_closed_kan = (37..71).contains(&action) && source == 0;
        let base = if is_chi { target - chi_pos } else { target };
        if is_chi {
            if base < 0 || base + 2 >= 27 || (base / 9) != ((base + 2) / 9) {
                return Err("mikiri::riichi: packed chi meld sequence out of suit bounds".into());
            }
            low[m] = base;
            chi_any = true;
            for r in 0..3 {
                exposed[(base + r) as usize] += 1;
            }
        } else {
            pung_target[m] = target;
            pung_tiles[target as usize] = true;
            exposed[target as usize] += 3 + if is_kan { 1 } else { 0 };
            if is_pon {
                pon_mask[m] = true;
                pon_target[m] = target;
            }
        }
        closed &= is_closed_kan;
        closed_kan_count += is_closed_kan as i32;

        let edge = if is_chi {
            base % 9 == 0 || base % 9 == 6
        } else {
            is_orphan(base as usize)
        };
        outside_allowed &= edge;
        tanyao_allowed &= !edge;
        toitoi_allowed &= !is_chi;
        for s in 0..3usize {
            flush_allowed[s] = flush_allowed[s] && (base >= 27 || (base / 9) as usize == s);
            pure_flush_allowed[s] =
                pure_flush_allowed[s] && (base < 27 && (base / 9) as usize == s);
        }
        for &tv in &yakuhai_targets {
            yakuhai_held |= !is_chi && target == tv as i32;
        }
    }
    let owned = exposed;

    let mut capacity = [0i32; 34];
    for t in 0..34usize {
        capacity[t] = (4 - owned[t]).max(0);
    }
    let mut suit_blocked = [false; 3];
    for s in 0..3usize {
        for r in 0..9usize {
            if capacity[9 * s + r] < 4 {
                suit_blocked[s] = true;
            }
        }
    }

    const CAP4: [i32; 9] = [4; 9];

    let suit_normal_dp = |sh: &[i32], s: usize| -> Rows {
        if suit_blocked[s] {
            let c = &capacity[9 * s..9 * s + 9];
            return suit_table::get_capped(suit_table::NORMAL, sh, c, || physical_suit_dp(sh, c, true, 3));
        }
        suit_table::get(suit_table::NORMAL, sh, || physical_suit_dp(sh, &CAP4, true, 4))
    };

    let suit_tanyao_dp = |sh: &[i32], s: usize| -> Rows {
        if suit_blocked[s] {
            let c = &capacity[9 * s..9 * s + 9];
            let tcap = [0, c[1], c[2], c[3], c[4], c[5], c[6], c[7], 0];
            return suit_table::get_capped(suit_table::NORMAL, sh, &tcap, || physical_suit_dp(sh, &tcap, true, 3));
        }
        suit_table::get(suit_table::TANYAO, sh, || unrestricted_tanyao_suit_dp(sh))
    };

    let suit_seq_only_dp = |sh: &[i32]| -> Rows {
        suit_table::get(suit_table::SEQ_ONLY, sh, || physical_suit_dp(sh, &CAP4, false, 4))
    };

    let suit_dup_dp = |sh: &[i32], s: usize| -> Rows {
        if suit_blocked[s] {
            let mut dcap = [0i32; 9];
            for r in 0..9usize {
                dcap[r] = if capacity[9 * s + r] < 4 { 0 } else { 4 };
            }
            return physical_duplicate_dp(sh, &dcap, 3);
        }
        suit_table::get(suit_table::DUP, sh, || physical_duplicate_dp(sh, &CAP4, 4))
    };

    // Base rows across all 4 groups (3 suits + honors).
    let mut base_norm = [inf_rows(); 4];
    let mut base_out = [inf_rows(); 4];
    let mut base_pinfu = [inf_rows(); 4];
    let mut base_tan = [inf_rows(); 3];
    let mut base_dup = [inf_rows(); 3];
    let mut base_gates = [INF; 3];

    for s in 0..3usize {
        let sh = &hand34[9 * s..9 * s + 9];
        base_norm[s] = suit_normal_dp(sh, s);
        base_out[s] = capped_outside_suit_dp(sh, &capacity[9 * s..9 * s + 9]);
        base_tan[s] = suit_tanyao_dp(sh, s);
        if meld_count == 0 {
            base_pinfu[s] = suit_seq_only_dp(sh);
            base_gates[s] = gates_cost_suit(sh);
        } else {
            base_pinfu[s] = inf_rows();
        }
        if closed && num_sets >= 2 {
            base_dup[s] = suit_dup_dp(sh, s);
        } else {
            base_dup[s] = inf_rows();
        }
    }
    base_norm[3] = pung_dp(&hand34[27..], &capacity[27..], 7);
    base_out[3] = base_norm[3];
    let base_winds = pung_dp(&hand34[27..], &capacity[27..], 4);
    let base_dragons = pung_dp(&hand34[31..], &capacity[31..], 3);

    let make_pinfu_honors = |h7: &[i32]| -> Rows {
        let mut r = inf_rows();
        r.cost[0][0] = 0;
        for w in 0..4i32 {
            if w != seat_wind && w != round_wind {
                r.cost[0][1] = r.cost[0][1].min((2 - h7[w as usize]).max(0));
            }
        }
        r
    };
    base_pinfu[3] = make_pinfu_honors(&hand34[27..]);

    let norm_comps = complements(&base_norm);
    let out_comps = complements(&base_out);
    let pinfu_comps = complements(&base_pinfu);
    let suited_comp = [
        combine(&base_norm[1], &base_norm[2]),
        combine(&base_norm[0], &base_norm[2]),
        combine(&base_norm[0], &base_norm[1]),
    ];
    let suited_all_base = combine(&base_norm[0], &suited_comp[0]);
    let tan_comp = [
        combine(&base_tan[1], &base_tan[2]),
        combine(&base_tan[0], &base_tan[2]),
        combine(&base_tan[0], &base_tan[1]),
    ];
    let pinfu_suited_all = combine(&combine(&base_pinfu[0], &base_pinfu[1]), &base_pinfu[2]);
    let suited_wind_comp = [
        combine(&suited_comp[0], &base_winds),
        combine(&suited_comp[1], &base_winds),
        combine(&suited_comp[2], &base_winds),
    ];

    // Precompute peikou dup_other_comp[g] (g=0..3).
    let mut dup_other_comp = [inf_rows(); 4];
    for g in 0..4usize {
        dup_other_comp[g] = inf_rows();
        if !(closed && num_sets >= 2) {
            continue;
        }
        for s in 0..3usize {
            if s == g {
                continue;
            }
            let (mut r0, mut r1) = (-1i32, -1i32);
            for q in 0..4usize {
                if q != g && q != s {
                    if r0 < 0 {
                        r0 = q as i32;
                    } else {
                        r1 = q as i32;
                    }
                }
            }
            let cand = combine(
                &base_dup[s],
                &combine(&base_norm[r0 as usize], &base_norm[r1 as usize]),
            );
            for n in 0..=4usize {
                dup_other_comp[g].cost[n][0] = dup_other_comp[g].cost[n][0].min(cand.cost[n][0]);
                dup_other_comp[g].cost[n][1] = dup_other_comp[g].cost[n][1].min(cand.cost[n][1]);
            }
        }
    }

    // Base yakuhai honor rows (for suited edits). Returns (rows, missing).
    let compute_yakuhai_honors = |h7: &[i32]| -> (Rows, i32) {
        if yakuhai_held {
            return (pung_dp(h7, &capacity[27..], 7), 0);
        }
        let mut best_t = yakuhai_targets[0];
        for &tv in &yakuhai_targets {
            if h7[tv - 27] > h7[best_t - 27] {
                best_t = tv;
            }
        }
        let idx = best_t - 27;
        let out_missing = (3 - h7[idx]).max(0);
        let mut rh = [0i32; 7];
        let mut rc = [0i32; 7];
        for r in 0..7usize {
            rh[r] = h7[r];
            rc[r] = capacity[27 + r];
        }
        rh[idx] = (rh[idx] - 3).max(0);
        rc[idx] = (rc[idx] - 3).max(0);
        (pung_dp(&rh, &rc, 7), out_missing)
    };
    let (base_yaku_honors, base_yaku_missing) = compute_yakuhai_honors(&hand34[27..]);
    let yaku_comp = [
        combine(&suited_comp[0], &base_yaku_honors),
        combine(&suited_comp[1], &base_yaku_honors),
        combine(&suited_comp[2], &base_yaku_honors),
    ];
    let free_y = if yakuhai_held {
        num_sets
    } else {
        (num_sets - 1).max(0)
    };

    let route_triple = |r: usize, s: usize, rh: &[i32; 9], cap: &[i32]| -> [i32; 3] {
        if suit_blocked[s] {
            capped_suit_01_triple(rh, cap)
        } else {
            triple_cache::get(route_pattern(r, s), rh, cap)
        }
    };
    let base_honor_triple = pung_pair_01_triple(&hand34[27..], &capacity[27..], 7);

    // The 19 capacity-exact forced routes (0..6 sanshoku_doujun, 7..15 sanshoku_doukou, 16..18 ittsu).
    let mut routes: Vec<Route> = (0..19).map(|_| Route::new()).collect();
    for r in 0..19i32 {
        let rt = &mut routes[r as usize];
        let mut done = 0;
        for block in 0..3i32 {
            let triple = (7..16).contains(&r);
            let start = if r < 7 {
                9 * block + r
            } else if triple {
                9 * block + r - 7
            } else {
                9 * (r - 16) + 3 * block
            };
            let list = if triple { &pung_target } else { &low };
            let matched = list.iter().any(|&v| v == start);
            done += matched as i32;
            if !matched {
                if triple {
                    rt.need[start as usize] += 3;
                } else {
                    for off in 0..3 {
                        rt.need[(start + off) as usize] += 1;
                    }
                }
            }
        }
        rt.free_sets = num_sets - (3 - done);
        if rt.free_sets < 0 || rt.free_sets > 1 {
            rt.valid = false;
            continue;
        }
        for t in 0..34usize {
            if rt.need[t] > capacity[t] {
                rt.valid = false;
                break;
            }
            rt.missing += (rt.need[t] - hand34[t]).max(0);
            rt.rem_hand[t] = (hand34[t] - rt.need[t]).max(0);
            rt.rem_cap[t] = capacity[t] - rt.need[t];
        }
        if !rt.valid {
            continue;
        }
        for s in 0..3usize {
            let mut rh = [0i32; 9];
            rh.copy_from_slice(&rt.rem_hand[9 * s..9 * s + 9]);
            rt.base_triple[s] = route_triple(r as usize, s, &rh, &rt.rem_cap[9 * s..9 * s + 9]);
        }
        rt.base_triple[3] = base_honor_triple; // no route takes an honor
        for g in 0..4usize {
            let mut oth = [INF; 3];
            for s in 0..4usize {
                if s == g {
                    continue;
                }
                for j in 0..3usize {
                    oth[j] = oth[j].min(rt.base_triple[s][j]);
                }
                for p in 0..4usize {
                    if p != g && p != s {
                        oth[2] = oth[2].min(rt.base_triple[s][0] + rt.base_triple[p][1]);
                    }
                }
            }
            rt.other[g] = oth;
        }
    }

    // Whole-hand masks and meld eligibility flags for yakuman & shousangen.
    let mut mask_term = [false; 34];
    let mut mask_non_drg = [false; 34];
    let mut mask_non_wind = [false; 34];
    for t in 0..34usize {
        mask_term[t] = is_terminal(t);
        mask_non_drg[t] = t < 31;
        mask_non_wind[t] = t < 27 || t >= 31;
    }
    let mut dragon_pungs = 0i32;
    let mut wind_pungs = 0i32;
    for t in 27..34usize {
        if t < 31 {
            wind_pungs += b(pung_tiles[t]);
        } else {
            dragon_pungs += b(pung_tiles[t]);
        }
    }
    let (mut honors_only_melds, mut term_melds_ok, mut green_melds_ok) = (true, !chi_any, true);
    for t in 0..34usize {
        if exposed[t] > 0 {
            if t < 27 {
                honors_only_melds = false;
            }
            if !is_terminal(t) {
                term_melds_ok = false;
            }
            if !is_green(t) {
                green_melds_ok = false;
            }
        }
    }

    let pair_cost_over = |h: &[i32; 34], mask: &[bool; 34]| -> i32 {
        let mut best = -1;
        for t in 0..34usize {
            if mask[t] && capacity[t] >= 2 {
                best = best.max(h[t].min(2));
            }
        }
        if best >= 0 { 2 - best } else { INF }
    };

    // Whole-hand counts of the unedited hand; an edit changes them at one tile.
    let all_stats = |h: &[i32; 34]| pung_stats((0..34).map(|t| (h[t], capacity[t])));
    let term_stats =
        |h: &[i32; 34]| pung_stats((0..34).filter(|&t| mask_term[t]).map(|t| (h[t], capacity[t])));
    let base_all = all_stats(hand34);
    let base_term = term_stats(hand34);
    let (mut base_k1, mut base_k2) = (0, 0);
    let (mut base_ok, mut base_op) = (0, 0);
    let (mut cap_all_1, mut cap_any_2) = (true, false);
    let mut n4 = 0;
    let mut base_qc = [0i32; 5]; // [c]: capacity-4 tiles held at least c times
    for t in 0..34usize {
        base_k1 += b(hand34[t] >= 1);
        base_k2 += b(hand34[t] >= 2);
        if is_orphan(t) {
            cap_all_1 &= capacity[t] >= 1;
            cap_any_2 |= capacity[t] >= 2;
            base_ok += b(hand34[t] > 0);
            base_op += b(hand34[t] >= 2);
        }
        if capacity[t] == 4 {
            n4 += 1;
            for c in 1..5 {
                base_qc[c] += b(hand34[t] >= c as i32);
            }
        }
    }
    let honors_cost = |h: &[i32; 34]| -> i32 {
        let mut cost = pung_pair_cost(&h[27..], &capacity[27..], 7, num_sets);
        if meld_count == 0 {
            cost = cost.min((27..34).map(|t| (2 - h[t]).max(0)).sum());
        }
        cost
    };
    let green_cost = |h: &[i32; 34]| -> i32 {
        let gh = GREEN_TILES.map(|t| h[t]);
        let gc = GREEN_TILES.map(|t| capacity[t]);
        let mut best = INF;
        for r in 0..=num_sets {
            if r > gc[0] || r > gc[1] || r > gc[2] {
                break;
            }
            let miss = (r - gh[0]).max(0) + (r - gh[1]).max(0) + (r - gh[2]).max(0);
            let mut rgh = [0i32; 6];
            let mut rgc = [0i32; 6];
            for i in 0..6usize {
                let used = if i < 3 { r } else { 0 };
                rgh[i] = (gh[i] - used).max(0);
                rgc[i] = gc[i] - used;
            }
            best = best.min(miss + pung_pair_cost(&rgh, &rgc, 6, num_sets - r));
        }
        best
    };
    let base_honors_cost = if honors_only_melds { honors_cost(hand34) } else { INF };
    let base_green_cost = if green_melds_ok { green_cost(hand34) } else { INF };

    // Evaluate all 16 families for one hand (delta == 0 -> seat, or single-tile edit at `tile`).
    let eval_lane = |tile: usize, delta: i32| -> [i32; NUM_DISTANCE_FAMILIES] {
        let mut out = [INF; NUM_DISTANCE_FAMILIES];

        let mut h = *hand34;
        if delta != 0 {
            h[tile] += delta;
        }
        let g = if delta == 0 { 3 } else { group_of(tile) };
        let (old, new) = (hand34[tile], h[tile]);
        // what the edit adds to "tiles held at least c times"
        let held = |c: i32| b(new >= c) - b(old >= c);

        let local_norm = if delta == 0 {
            base_norm[3]
        } else if g < 3 {
            suit_normal_dp(&h[9 * g..9 * g + 9], g)
        } else {
            pung_dp(&h[27..], &capacity[27..], 7)
        };
        let local_winds = if delta == 0 || g < 3 || tile >= 31 {
            base_winds
        } else {
            pung_dp(&h[27..], &capacity[27..], 4)
        };
        let local_dragons = if delta == 0 || tile < 31 {
            base_dragons
        } else {
            pung_dp(&h[31..], &capacity[31..], 3)
        };

        // 0. Standard
        out[0] = complete(&local_norm, &norm_comps[g], num_sets);

        // 1. Chiitoi
        if meld_count == 0 {
            let (k1, k2) = (base_k1 + held(1), base_k2 + held(2));
            out[1] = 7 - k2 + (7 - k1).max(0);
        }

        // 2. Tanyao
        if tanyao_allowed {
            if g < 3 {
                let local_tan = suit_tanyao_dp(&h[9 * g..9 * g + 9], g);
                out[2] = complete(&local_tan, &tan_comp[g], num_sets);
            } else {
                out[2] = complete(&base_tan[0], &tan_comp[0], num_sets);
            }
        }

        // 3. Yakuhai
        if yakuhai_held || num_sets > 0 {
            if g < 3 {
                out[3] =
                    (base_yaku_missing + complete(&local_norm, &yaku_comp[g], free_y)).min(INF);
            } else {
                let (y_hon, y_miss) = if delta == 0 {
                    (base_yaku_honors, base_yaku_missing)
                } else {
                    compute_yakuhai_honors(&h[27..])
                };
                out[3] = (y_miss + complete(&suited_all_base, &y_hon, free_y)).min(INF);
            }
        }

        // 4. Pinfu
        if meld_count == 0 {
            if g < 3 {
                let local_pf = suit_seq_only_dp(&h[9 * g..9 * g + 9]);
                out[4] = complete(&local_pf, &pinfu_comps[g], 4);
            } else {
                let pf_h = if delta == 0 {
                    base_pinfu[3]
                } else {
                    make_pinfu_honors(&h[27..])
                };
                out[4] =
                    pinfu_suited_all.cost[4][1].min(pinfu_suited_all.cost[4][0] + pf_h.cost[0][1]);
            }
        }

        // 5. Honitsu & 6. Chinitsu
        {
            let hon_r = if g == 3 { &local_norm } else { &base_norm[3] };
            for s in 0..3usize {
                let sr = if g == s { &local_norm } else { &base_norm[s] };
                if flush_allowed[s] {
                    out[5] = out[5].min(complete(sr, hon_r, num_sets));
                }
                if pure_flush_allowed[s] {
                    out[6] = out[6].min(sr.cost[num_sets as usize][1]);
                }
            }
        }

        // Shared capacity-exact all-pung + pair cost (used by toitoi, sanankou, suuankou).
        let all = if delta == 0 {
            base_all
        } else {
            edit_stats(base_all, old, new, capacity[tile]).unwrap_or_else(|| all_stats(&h))
        };
        let pure_cost = pung_pair_cost_core(all, num_sets);

        // 7. Toitoi
        if toitoi_allowed {
            out[7] = pure_cost;
        }

        // 8. Outside
        if outside_allowed {
            let local_out = if g < 3 {
                capped_outside_suit_dp(&h[9 * g..9 * g + 9], &capacity[9 * g..9 * g + 9])
            } else {
                local_norm
            };
            out[8] = complete(&local_out, &out_comps[g], num_sets);
        }

        // 9. Ittsu, 10. Sanshoku doujun, 11. Sanshoku doukou
        let honor_triple = if delta != 0 && g == 3 {
            pung_pair_01_triple(&h[27..], &capacity[27..], 7)
        } else {
            base_honor_triple
        };
        for r in 0..19usize {
            let rt = &routes[r];
            if !rt.valid {
                continue;
            }
            let mut missing = rt.missing;
            let mut loc = rt.base_triple[g];
            if delta != 0 {
                let need = rt.need[tile];
                missing += (need - h[tile]).max(0) - (need - hand34[tile]).max(0);
                if (h[tile] - need).max(0) == rt.rem_hand[tile] {
                    // the route's leftover hand is unchanged by this edit: keep the base triple
                } else if g < 3 {
                    let mut rh = [0i32; 9];
                    rh.copy_from_slice(&rt.rem_hand[9 * g..9 * g + 9]);
                    rh[tile - 9 * g] = (h[tile] - need).max(0);
                    loc = route_triple(r, g, &rh, &rt.rem_cap[9 * g..9 * g + 9]);
                } else {
                    loc = honor_triple;
                }
            }
            let oth = &rt.other[g];
            let tail = if rt.free_sets == 0 {
                loc[0].min(oth[0])
            } else {
                loc[2].min(oth[2]).min(loc[0] + oth[1]).min(loc[1] + oth[0])
            };
            let cost = (missing + tail).min(INF);
            let fam = if r < 7 {
                10
            } else if r < 16 {
                11
            } else {
                9
            };
            out[fam] = out[fam].min(cost);
        }

        // 12. Peikou
        if closed && num_sets >= 2 {
            let mut best_pk = complete(&local_norm, &dup_other_comp[g], num_sets);
            if g < 3 {
                let local_dup = suit_dup_dp(&h[9 * g..9 * g + 9], g);
                best_pk = best_pk.min(complete(&local_dup, &norm_comps[g], num_sets));
            }
            out[12] = best_pk;
        }

        // 13. Sanankou
        {
            let mut best_sa = INF;
            if num_sets + closed_kan_count >= 3 {
                best_sa = best_sa.min(pure_cost);
            }
            if closed && num_sets >= 1 && (num_sets - 1 + closed_kan_count) >= 3 {
                let k_rem = num_sets - 1;
                // `pung_pair_cost_masked` over the hand without the run. A closed hand's capacities are 4, or 0 for its
                // closed kans, so taking a copy leaves every tile a possible pung and only the "held at least c times"
                // counts move: a tile held c times (1..=3) leaves the c-th.
                debug_assert!(capacity.iter().all(|&c| c == 4 || c == 0));
                let (n3, n2_only, c1, c2, c3, _) = all;
                for s in 0..3usize {
                    for start in 0..7usize {
                        let t0 = 9 * s + start;
                        if capacity[t0] < 1 || capacity[t0 + 1] < 1 || capacity[t0 + 2] < 1 {
                            continue;
                        }
                        let mut held = [0i32, c1, c2, c3, 0];
                        let miss = b(h[t0] == 0) + b(h[t0 + 1] == 0) + b(h[t0 + 2] == 0);
                        for t in t0..t0 + 3 {
                            held[h[t] as usize] -= 1;
                        }
                        let st = (n3, n2_only, held[1], held[2], held[3], -1);
                        best_sa = best_sa.min((miss + pung_pair_cost_core(st, k_rem)).min(INF));
                    }
                }
            }
            out[13] = best_sa;
        }

        // 14. Shousangen
        {
            let free_s = num_sets - (2 - dragon_pungs);
            if dragon_pungs <= 2 && free_s >= 0 {
                let mut pn = [0i32; 3];
                let mut prn = [0i32; 3];
                let mut sum_pn = 0;
                for d in 0..3usize {
                    let dt = 31 + d;
                    pn[d] = if pung_tiles[dt] {
                        0
                    } else {
                        (3 - h[dt]).max(0)
                    };
                    prn[d] = if pung_tiles[dt] {
                        INF
                    } else {
                        (2 - h[dt]).max(0)
                    };
                    sum_pn += pn[d];
                }
                let mut d_cost = INF;
                for d in 0..3usize {
                    d_cost = d_cost.min(sum_pn - pn[d] + prn[d]);
                }
                let mut r_cost = INF;
                for take in 0..=free_s {
                    let c = if g < 3 {
                        local_norm.cost[take as usize][0]
                            + suited_wind_comp[g].cost[(free_s - take) as usize][0]
                    } else {
                        suited_all_base.cost[take as usize][0]
                            + local_winds.cost[(free_s - take) as usize][0]
                    };
                    r_cost = r_cost.min(c);
                }
                out[14] = (d_cost + r_cost).min(INF);
            }
        }

        // 15. Unified Yakuman (minimum over all 9 structural yakuman).
        {
            let mut yk = INF;

            // 15.1 Kokushi musou (respecting owned-copy capacity)
            if meld_count == 0 {
                let (mut ok, mut op) = (base_ok, base_op);
                if is_orphan(tile) {
                    ok += held(1);
                    op += held(2);
                }
                if cap_all_1 && cap_any_2 {
                    yk = yk.min(14 - ok - b(op > 0));
                }
            }

            // 15.2 Suuankou
            if closed {
                yk = yk.min(pure_cost);
            }

            // 15.3 Daisangen
            {
                let free_d = num_sets - (3 - dragon_pungs);
                if free_d == 0 || free_d == 1 {
                    let mut drg_miss = 0;
                    for d in 0..3usize {
                        if !pung_tiles[31 + d] {
                            drg_miss += (3 - h[31 + d]).max(0);
                        }
                    }
                    if free_d == 0 {
                        yk = yk.min(drg_miss + pair_cost_over(&h, &mask_non_drg));
                    } else {
                        let rest1 = if g < 3 {
                            complete(&local_norm, &suited_wind_comp[g], 1)
                        } else {
                            complete(&suited_all_base, &local_winds, 1)
                        };
                        yk = yk.min(drg_miss + rest1);
                    }
                }
            }

            // 15.4 Suushiihou (daisuushii & shousuushii)
            {
                let mut wpn = [0i32; 4];
                let mut wprn = [0i32; 4];
                let mut sum_wpn = 0;
                for w in 0..4usize {
                    let wt = 27 + w;
                    wpn[w] = if pung_tiles[wt] {
                        0
                    } else {
                        (3 - h[wt]).max(0)
                    };
                    wprn[w] = if pung_tiles[wt] {
                        INF
                    } else {
                        (2 - h[wt]).max(0)
                    };
                    sum_wpn += wpn[w];
                }
                if num_sets - (4 - wind_pungs) == 0 {
                    yk = yk.min(sum_wpn + pair_cost_over(&h, &mask_non_wind));
                }
                let free_sw = num_sets - (3 - wind_pungs);
                if wind_pungs <= 3 && (free_sw == 0 || free_sw == 1) {
                    let mut small_w = INF;
                    for w in 0..4usize {
                        small_w = small_w.min(sum_wpn - wpn[w] + wprn[w]);
                    }
                    if free_sw == 0 {
                        yk = yk.min(small_w);
                    } else {
                        let mut non_w_1 = local_dragons.cost[1][0];
                        for s in 0..3usize {
                            non_w_1 = non_w_1
                                .min((if g == s { &local_norm } else { &base_norm[s] }).cost[1][0]);
                        }
                        yk = yk.min(small_w + non_w_1);
                    }
                }
            }

            // 15.5 Tsuuiisou (standard + 7 honor pairs)
            if honors_only_melds {
                yk = yk.min(if g == 3 && delta != 0 { honors_cost(&h) } else { base_honors_cost });
            }

            // 15.6 Chinroutou
            if term_melds_ok {
                let term = if delta == 0 || !mask_term[tile] {
                    base_term
                } else {
                    edit_stats(base_term, old, new, capacity[tile]).unwrap_or_else(|| term_stats(&h))
                };
                yk = yk.min(pung_pair_cost_core(term, num_sets));
            }

            // 15.7 Ryuuiisou
            if green_melds_ok {
                yk = yk.min(if delta != 0 && is_green(tile) { green_cost(&h) } else { base_green_cost });
            }

            // 15.8 Chuuren poutou
            if meld_count == 0 {
                for s in 0..3usize {
                    let gc = if delta != 0 && g == s {
                        gates_cost_suit(&h[9 * s..9 * s + 9])
                    } else {
                        base_gates[s]
                    };
                    yk = yk.min(gc);
                }
            }

            // 15.9 Suukantsu (no chi)
            if !chi_any {
                let mut kakan_miss = 0;
                for m in 0..meld_count as usize {
                    if pon_mask[m] {
                        kakan_miss += (1 - h[pon_target[m] as usize]).max(0);
                    }
                }
                let mut qc = base_qc;
                if capacity[tile] == 4 {
                    for c in 1..5 {
                        qc[c] += held(c as i32);
                    }
                }
                if n4 >= num_sets {
                    let quad_sav = qc[1].min(num_sets)
                        + qc[2].min(num_sets)
                        + qc[3].min(num_sets)
                        + qc[4].min(num_sets);
                    let q_pair_sav = if n4 > num_sets {
                        b(qc[1] > num_sets) + b(qc[2] > num_sets)
                    } else {
                        -1
                    };
                    if q_pair_sav >= 0 {
                        yk = yk.min(kakan_miss + 4 * num_sets + 2 - quad_sav - q_pair_sav);
                    }
                }
            }

            out[15] = yk.min(INF);
        }

        for v in out.iter_mut() {
            *v = (*v).min(INF);
        }
        out
    };

    let encode_cat = |v: i32| -> i8 {
        if v >= INF {
            return DISTANCE_UNREACHABLE;
        }
        (kind * 9 + v.min(8)) as i8
    };

    let mut out = PrivateDistanceResult {
        tile_struct: [[0; NUM_DISTANCE_FAMILIES]; 34],
        seat_yaku: [0; NUM_DISTANCE_FAMILIES],
        waits_after_discard: [0; 34],
        waits_current: 0,
    };
    let seat_raw = eval_lane(0, 0);
    for f in 0..NUM_DISTANCE_FAMILIES {
        out.seat_yaku[f] = encode_cat(seat_raw[f]);
    }

    let delta = if kind != 0 { -1 } else { 1 };
    for t in 0..34usize {
        let possible = if kind != 0 {
            hand34[t] > 0
        } else {
            hand34[t] + owned[t] < 4
        };
        if !possible {
            out.tile_struct[t] = [-1; NUM_DISTANCE_FAMILIES];
            continue;
        }
        let tile_raw = eval_lane(t, delta);
        for f in 0..NUM_DISTANCE_FAMILIES {
            out.tile_struct[t][f] = encode_cat(tile_raw[f]);
        }
    }

    out.waits_current = compute_wait_mask_capped(hand34, &owned);
    for t in 0..34usize {
        if hand34[t] > 0 {
            let mut cand = *hand34;
            cand[t] -= 1;
            out.waits_after_discard[t] = compute_wait_mask_capped(&cand, &owned);
        } else {
            out.waits_after_discard[t] = out.waits_current;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hand(tiles: &[(usize, i32)]) -> [i32; 34] {
        let mut h = [0; 34];
        for &(t, n) in tiles {
            h[t] += n;
        }
        h
    }

    const NO_MELDS: [u16; 4] = [65535; 4];

    #[test]
    fn complete_hand_is_kind1_distance0() {
        // 123m 456p 789s 111z + 22z : 14 tiles, a complete standard hand.
        let h = hand(&[
            (0, 1),
            (1, 1),
            (2, 1),
            (12, 1),
            (13, 1),
            (14, 1),
            (24, 1),
            (25, 1),
            (26, 1),
            (27, 3),
            (28, 2),
        ]);
        let r = compute_private_distances(&h, &NO_MELDS, 0, 0, 0).unwrap();
        // size 14 -> kind 1 -> category 9 + 0
        assert_eq!(r.seat_yaku[0], 9);
        assert_eq!(r.seat_yaku[3], 9); // yakuhai: east pung (seat/round wind east)
    }

    #[test]
    fn kokushi_tenpai() {
        let mut h = hand(&[]);
        for t in [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33] {
            h[t] = 1;
        }
        let r = compute_private_distances(&h, &NO_MELDS, 0, 0, 0).unwrap();
        assert_eq!(r.seat_yaku[15], 1); // one tile away, kind 0
        assert_eq!(r.waits_current.count_ones(), 13);
    }

    #[test]
    fn chiitoi_tenpai() {
        let h = hand(&[(0, 2), (3, 2), (10, 2), (14, 2), (20, 2), (28, 2), (33, 1)]);
        let r = compute_private_distances(&h, &NO_MELDS, 0, 0, 0).unwrap();
        assert_eq!(r.seat_yaku[1], 1); // one tile away, kind 0
        assert_eq!(r.waits_current, 1u64 << 33);
    }

    #[test]
    fn errors_match_cpp_messages() {
        let h = hand(&[]);
        assert!(compute_private_distances(&h, &NO_MELDS, 5, 0, 0).is_err());
        assert!(compute_private_distances(&h, &NO_MELDS, 0, 4, 0).is_err());
        let mut bad = h;
        bad[0] = 5;
        assert!(compute_private_distances(&bad, &NO_MELDS, 0, 0, 0).is_err());
    }

    #[test]
    fn wait_mask_tanki_pair() {
        // 123456789m 123p + 4p: waits 1p (tanki on 234p+1p) and 4p (tanki on 123p+4p).
        let h = hand(&[
            (0, 1),
            (1, 1),
            (2, 1),
            (3, 1),
            (4, 1),
            (5, 1),
            (6, 1),
            (7, 1),
            (8, 1),
            (9, 1),
            (10, 1),
            (11, 1),
            (12, 1),
        ]);
        assert_eq!(compute_wait_mask(&h), (1u64 << 9) | (1u64 << 12));
    }
}
