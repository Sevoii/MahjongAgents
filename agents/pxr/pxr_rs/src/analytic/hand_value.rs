//! Hand-value rows: a summary of the hand's value after each discard slot (discard root) or after each candidate and
//! its best discard (call root). Sums are of small integers, exact in any order, and each field is one division.

use super::{C_DAIMINKAN, C_PASS};
use crate::rules::tiles::{FIVES, SLOTS, YAOCHU, slot_kind};

/// The fields of a summary row: dora / 4, yakuhai pairs / 2, yakuhai sets / 2, tanyao possible, terminals and
/// honors / 14, the largest suit's share with honors.
pub(crate) const HV_N: usize = 6;

const IS_YAOCHU: [bool; 34] = {
    let mut m = [false; 34];
    let mut i = 0;
    while i < YAOCHU.len() {
        m[YAOCHU[i]] = true;
        i += 1;
    }
    m
};

/// The melds' part of a summary: copies per kind, red fives, yakuhai sets, whether no meld holds a terminal or honor.
#[derive(Clone, Copy)]
pub(crate) struct MeldFacts {
    pub(crate) counts: [f64; 34],
    pub(crate) red: f64,
    pub(crate) yakuhai_sets: f64,
    pub(crate) tanyao_ok: bool,
}

/// The facts of melds given as their tiles (kind, red).
pub(crate) fn meld_facts<'a>(
    melds: impl IntoIterator<Item = &'a [(u8, bool)]>,
    yak: &[bool; 34],
) -> MeldFacts {
    let mut m = MeldFacts {
        counts: [0.0; 34],
        red: 0.0,
        yakuhai_sets: 0.0,
        tanyao_ok: true,
    };
    for tiles in melds {
        for &(k, r) in tiles {
            m.counts[k as usize] += 1.0;
            m.red += f64::from(u8::from(r));
        }
        if let Some(&(k0, _)) = tiles.first() {
            if tiles.iter().all(|&(k, _)| k == k0) && yak[k0 as usize] {
                m.yakuhai_sets += 1.0;
            }
        }
        if tiles.iter().any(|&(k, _)| IS_YAOCHU[k as usize]) {
            m.tanyao_ok = false;
        }
    }
    m
}

/// The summary row of concealed copies `conc` with `red` red fives among them.
fn summary(
    conc: &[i64; 34],
    red: f64,
    m: &MeldFacts,
    dora: &[f64; 34],
    yak: &[bool; 34],
) -> [f32; HV_N] {
    let mut allc = [0.0f64; 34];
    let (mut dora_n, mut pairs, mut trip, mut yao, mut total) =
        (0.0, 0.0, m.yakuhai_sets, 0.0, 0.0);
    for k in 0..34 {
        let c = conc[k] as f64;
        allc[k] = c + m.counts[k];
        dora_n += allc[k] * dora[k];
        if yak[k] && conc[k] == 2 {
            pairs += 1.0;
        }
        if yak[k] && conc[k] >= 3 {
            trip += 1.0;
        }
        if IS_YAOCHU[k] {
            yao += c;
        }
        total += allc[k];
    }
    dora_n = dora_n + red + m.red;
    let hon: f64 = allc[27..].iter().sum();
    let suit = (0..3)
        .map(|s| allc[9 * s..9 * s + 9].iter().sum::<f64>())
        .fold(f64::NEG_INFINITY, f64::max);
    let share = (suit + hon) / total.max(1.0);
    [
        (dora_n / 4.0) as f32,
        (pairs / 2.0) as f32,
        (trip / 2.0) as f32,
        f64::from(u8::from(m.tanyao_ok)) as f32,
        (yao / 14.0) as f32,
        share as f32,
    ]
}

/// One root's rows: 37 slot rows (discard root, after each held slot) and one row per candidate (call root, after
/// the call and its best discard `best`, a slot or -1); the other part is zeros.
pub(crate) fn hand_value_rows(
    hand: &[u8; 34],
    red: &[u8; 3],
    melds: &MeldFacts,
    dora: &[f64; 34],
    yak: &[bool; 34],
    discard_root: bool,
    cands: &[[i64; 4]],
    best: &[i64],
) -> (Vec<[f32; HV_N]>, Vec<[f32; HV_N]>) {
    let h: [i64; 34] = hand.map(i64::from);
    let reds = red.iter().map(|&r| i64::from(r)).sum::<i64>();
    let mut slots = vec![[0.0f32; HV_N]; SLOTS];
    let mut rows = vec![[0.0f32; HV_N]; cands.len()];
    if discard_root {
        let mut black = h;
        for (i, &f) in FIVES.iter().enumerate() {
            black[f] -= i64::from(red[i]);
        }
        for (s, row) in slots.iter_mut().enumerate() {
            let held = if s < 34 {
                black[s] > 0
            } else {
                red[s - 34] > 0
            };
            if held {
                let mut conc = h;
                conc[slot_kind(s)] -= 1;
                *row = summary(&conc, (reds - i64::from(s >= 34)) as f64, melds, dora, yak);
            }
        }
        return (slots, rows);
    }
    for (i, (c, row)) in cands.iter().zip(rows.iter_mut()).enumerate() {
        let (mut conc, mut r, mut m) = (h, reds, *melds);
        if c[0] == i64::from(C_DAIMINKAN) {
            // three own copies and the called one into a kan, no discard
            let (tile, k) = (c[1] as usize, slot_kind(c[1] as usize));
            let own_red = FIVES
                .iter()
                .position(|&f| f == k)
                .map_or(0, |i| i64::from(red[i]));
            conc[k] -= 3;
            r -= own_red;
            m.counts[k] += 4.0;
            m.red = melds.red + own_red as f64 + f64::from(u8::from(tile >= 34));
            if yak[k] {
                m.yakuhai_sets = melds.yakuhai_sets + 1.0;
            }
            if IS_YAOCHU[k] {
                m.tanyao_ok = false;
            }
        } else if c[0] != i64::from(C_PASS) {
            let used: Vec<usize> = c[2..]
                .iter()
                .filter(|&&u| u >= 0)
                .map(|&u| u as usize)
                .collect();
            let tile = c[1] as usize;
            let kinds: Vec<usize> = used
                .iter()
                .map(|&u| slot_kind(u))
                .chain([slot_kind(tile)])
                .collect();
            for &u in &used {
                conc[slot_kind(u)] -= 1;
                r -= i64::from(u >= 34);
            }
            for &k in &kinds {
                m.counts[k] += 1.0;
            }
            m.red = melds.red
                + used.iter().filter(|&&u| u >= 34).count() as f64
                + f64::from(u8::from(tile >= 34));
            if kinds.iter().all(|&k| k == kinds[0]) && yak[kinds[0]] {
                m.yakuhai_sets = melds.yakuhai_sets + 1.0;
            }
            if kinds.iter().any(|&k| IS_YAOCHU[k]) {
                m.tanyao_ok = false;
            }
            if best[i] >= 0 {
                let bd = best[i] as usize;
                conc[slot_kind(bd)] -= 1;
                r -= i64::from(bd >= 34);
            }
        }
        *row = summary(&conc, r as f64, &m, dora, yak);
    }
    (slots, rows)
}
