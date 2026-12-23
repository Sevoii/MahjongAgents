//! The rows of a root: per discard slot of a discard root and per candidate (for a call: the kuikae rule, the best
//! discard after it, whether a yaku is sure).

use crate::rules::melds::{MeldKind, Melds};
use crate::rules::score::RonYaku;
use crate::rules::tiles::{Counts, FIVES, SLOTS, bits, slot_kind};

use super::facts::{facts, np_sum34};
use super::improving::{Base, Bases};
use super::{
    C_CHI, C_DAIMINKAN, C_DISCARD, C_KAN, C_PASS, C_RIICHI, Cand, CandRow, Facts, Features, Root,
};

const DRAGONS: [usize; 3] = [31, 32, 33];

/// Whether a meld other than a chi is of a yakuhai kind (the dragons, the seat and round winds).
fn yakuhai(melds: &Melds, seat_wind: u8, round_wind: u8) -> bool {
    melds.iter().any(|(kind, tiles)| {
        let k = tiles[0].0;
        *kind != MeldKind::Chi
            && (DRAGONS.contains(&(k as usize)) || k == seat_wind || k == round_wind)
    })
}

/// The waits (bit w) a ron completes with a yaku (no riichi, no dora).
fn ron_yaku(ry: &RonYaku, h: &Counts, waits: u64) -> u64 {
    bits(waits)
        .filter(|&w| ry.has_yaku(h, w))
        .fold(0, |m, w| m | 1 << w)
}

/// The legal discard slots after a chi / pon (kuikae: not the called kind, nor for a chi called at an end of its run
/// the kind three away) and the concealed counts after the call.
pub(crate) fn call_discards(hand: &Counts, red: &[bool; 3], c: &Cand) -> (u64, Counts) {
    let mut h = *hand;
    let mut red = *red;
    for &u in &c.used {
        let u = u as usize;
        h[slot_kind(u)] -= 1;
        if u >= 34 {
            red[u - 34] = false;
        }
    }
    let x = slot_kind(c.tile as usize);
    let mut forbid = 1u64 << x;
    if c.code == C_CHI {
        let lo = slot_kind(c.used[0] as usize).min(slot_kind(c.used[1] as usize));
        let hi = slot_kind(c.used[0] as usize).max(slot_kind(c.used[1] as usize));
        if x < lo && x % 9 + 3 <= 8 {
            forbid |= 1 << (x + 3);
        } else if x > hi && x % 9 >= 3 {
            forbid |= 1 << (x - 3);
        }
    }
    let mut slots = 0u64;
    for (k, &c) in h.iter().enumerate() {
        let reds = FIVES.iter().position(|&f| f == k).is_some_and(|i| red[i]);
        if c > u8::from(reds) && forbid >> k & 1 == 0 {
            slots |= 1 << k;
        }
    }
    for i in 0..3 {
        if red[i] && forbid >> FIVES[i] & 1 == 0 {
            slots |= 1 << (34 + i);
        }
    }
    (slots, h)
}

/// The meld a chi / pon makes (tiles sorted by (kind, red)).
fn call_meld(c: &Cand) -> (MeldKind, Vec<(u8, bool)>) {
    let mut tiles: Vec<(u8, bool)> = [c.used[0], c.used[1], c.tile]
        .iter()
        .map(|&s| (slot_kind(s as usize) as u8, s >= 34))
        .collect();
    tiles.sort_unstable();
    (
        if c.code == C_CHI {
            MeldKind::Chi
        } else {
            MeldKind::Pon
        },
        tiles,
    )
}

/// Whether a yaku is sure: a yakuhai meld, or tenpai with a ron yaku on one of the waits.
fn has_yaku(r: &Root, melds: &Melds, h: &Counts, f: &Facts) -> bool {
    if yakuhai(melds, r.seat_wind, r.round_wind) {
        return true;
    }
    f.shanten == 0 && {
        let ry = RonYaku::new(r.seat_wind, r.round_wind, melds);
        bits(f.eff).any(|w| ry.has_yaku(h, w))
    }
}

pub(super) fn discard_slots(r: &Root, out: &mut Features) {
    let (hand, b) = (&r.hand, Bases::new(&r.hand, r.sets));
    // the bases: every held kind, or (slots_only) the candidates' kinds
    let wanted = r
        .cands
        .iter()
        .filter(|c| c.code == C_DISCARD || c.code == C_RIICHI)
        .fold(0u64, |m, c| m | 1 << slot_kind(c.tile as usize));
    let on = |k: usize| !r.slots_only || wanted >> k & 1 != 0;
    let fs: Vec<Option<Base>> = (0..b.kinds.len())
        .map(|j| on(b.kinds[j]).then(|| b.base(j, &r.unseen)))
        .collect();
    let imp = b.improving(&fs, &r.unseen);
    for c in r.cands {
        match c.code {
            C_DISCARD => out.slot_discard |= 1 << c.tile,
            C_RIICHI => out.slot_riichi |= 1 << c.tile,
            _ => {}
        }
    }
    let ry = RonYaku::new(r.seat_wind, r.round_wind, r.melds);
    for slot in 0..SLOTS {
        let k = slot_kind(slot);
        if slot >= 34 && !r.red[slot - 34] || hand[k] == 0 {
            continue;
        }
        if let Some(i) = FIVES.iter().position(|&f| f == k)
            && slot < 34
            && hand[k] == u8::from(r.red[i])
        {
            continue; // the only copy of the five is the red one
        }
        let j = b.kinds.partition_point(|&x| x < k);
        let Some(f) = &fs[j] else {
            continue; // slots_only: not a candidate's kind
        };
        out.shanten_after[slot] = f.shanten;
        out.eff_after[slot] = f.eff;
        out.improve_after[slot] = imp[j];
        out.ukeire_vis[slot] = f64::from(f.unseen);
        out.ukeire_wall[slot] = np_sum34(f.eff, &r.wall);
        if f.shanten == 0 {
            out.waits_after[slot] = f.eff;
            let mut h = *hand;
            h[k] -= 1;
            out.waits_yaku[slot] = ron_yaku(&ry, &h, f.eff);
            if f.eff & (r.river | 1 << k) != 0 {
                out.furiten_after |= 1 << slot;
            }
        }
    }
    if let Some(d) = r.drawn {
        let j = b.kinds.partition_point(|&x| x < d);
        out.eff_now = fs[j].unwrap_or_else(|| b.base(j, &r.unseen)).eff;
    }
    out.shanten_now = b.shanten();
}

pub(super) fn cand_rows(r: &Root, out: &mut Features) -> Result<(), &'static str> {
    let own_yakuhai = yakuhai(r.melds, r.seat_wind, r.round_wind);
    for c in r.cands {
        let row = match c.code {
            C_DISCARD | C_RIICHI => {
                let s = c.tile as usize;
                CandRow {
                    shanten: out.shanten_after[s],
                    uv: out.ukeire_vis[s],
                    uw: out.ukeire_wall[s],
                    has_yaku: c.code == C_RIICHI || own_yakuhai || out.waits_yaku[s] != 0,
                    best_discard: s as i8,
                }
            }
            C_PASS => {
                let f = facts(&r.hand, r.sets, &r.unseen, &r.wall);
                out.eff_now = f.eff;
                out.shanten_now = f.shanten;
                CandRow {
                    shanten: f.shanten,
                    uv: f.uv,
                    uw: f.uw,
                    has_yaku: has_yaku(r, r.melds, &r.hand, &f),
                    best_discard: -1,
                }
            }
            C_KAN | C_DAIMINKAN => {
                // the hand after the kan, before the rinshan draw (3 sets + 1 tiles): an ankan or a daiminkan adds
                // a meld; a kakan turns the pon of the kind into a kan (the sets stay)
                let k = slot_kind(c.tile as usize);
                let (mut h, mut melds) = (r.hand, r.melds.to_vec());
                let quad = vec![(k as u8, false); 4];
                let sets = if c.code == C_DAIMINKAN || h[k] == 4 {
                    if r.sets == 0 {
                        return Err("a kan with four melds");
                    }
                    let own = if c.code == C_DAIMINKAN { 3 } else { 4 };
                    if h[k] < own {
                        return Err("a kan without its tiles");
                    }
                    h[k] -= own;
                    melds.push((
                        if own == 3 {
                            MeldKind::Daiminkan
                        } else {
                            MeldKind::Ankan
                        },
                        quad,
                    ));
                    r.sets - 1
                } else {
                    let i = melds
                        .iter()
                        .position(|(m, t)| {
                            *m == MeldKind::Pon && t.first().map(|x| x.0) == Some(k as u8)
                        })
                        .ok_or("a kakan without its pon")?;
                    if h[k] == 0 {
                        return Err("a kakan without its tile");
                    }
                    h[k] -= 1;
                    melds[i] = (MeldKind::Kakan, quad);
                    r.sets
                };
                let f = facts(&h, sets, &r.unseen, &r.wall);
                CandRow {
                    shanten: f.shanten,
                    uv: f.uv,
                    uw: f.uw,
                    has_yaku: has_yaku(r, &melds, &h, &f),
                    best_discard: -1,
                }
            }
            _ => {
                if r.sets == 0 {
                    return Err("a call with four melds");
                }
                let (slots, h11) = call_discards(&r.hand, &r.red, c);
                let mut best: Option<(usize, Facts, Counts)> = None;
                for s in bits(slots) {
                    let mut h10 = h11;
                    h10[slot_kind(s)] -= 1;
                    let f = facts(&h10, r.sets - 1, &r.unseen, &r.wall);
                    // min by (shanten, -uv, -uw, slot), slots ascending
                    let better = match &best {
                        None => true,
                        Some((_, b, _)) => {
                            (f.shanten, -f.uv) < (b.shanten, -b.uv)
                                || (f.shanten, -f.uv) == (b.shanten, -b.uv) && -f.uw < -b.uw
                        }
                    };
                    if better {
                        best = Some((s, f, h10));
                    }
                }
                let (s, f, h10) = best.ok_or("a call without a legal discard")?;
                let mut melds = r.melds.to_vec();
                melds.push(call_meld(c));
                CandRow {
                    shanten: f.shanten,
                    uv: f.uv,
                    uw: f.uw,
                    has_yaku: has_yaku(r, &melds, &h10, &f),
                    best_discard: s as i8,
                }
            }
        };
        out.cands.push(row);
    }
    Ok(())
}
