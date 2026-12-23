//! Whether a ron completes a hand with a yaku (no riichi, no chance yaku, dora not counted), by riichienv's rules.
//! Every reading of the completed hand is tried: each standard decomposition with each set (or the pair) the winning
//! tile can complete, seven pairs and thirteen orphans. A triplet completed by the ron counts as open.

use super::melds::{Meld, MeldKind, Melds};
use super::tiles::{Counts, YAOCHU};

const MAX_SETS: usize = 4;

/// A set of a reading: a sequence (k = its start) or a triplet / kan of kind k; closed: concealed.
#[derive(Clone, Copy, Debug)]
struct Set {
    seq: bool,
    k: u8,
    kan: bool,
    closed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wait {
    Ryanmen,
    Kanchan,
    Penchan,
    Shanpon,
    Tanki,
}

#[inline]
fn yaochu(k: u8) -> bool {
    k >= 27 || k.is_multiple_of(9) || k % 9 == 8
}

#[inline]
fn dragon(k: u8) -> bool {
    k >= 31
}

#[inline]
fn wind(k: u8) -> bool {
    (27..31).contains(&k)
}

/// Properties of all the tiles (concealed, the winning one and the melds').
struct Comp {
    simple: bool,   // no terminal or honor (tanyao)
    yaochu: bool,   // terminals and honors only (honroutou)
    honor: bool,    // honors only (tsuuiisou)
    terminal: bool, // terminals only (chinroutou)
    green: bool,    // 2s 3s 4s 6s 8s and hatsu only (ryuuiisou)
    suits: u32,     // number suits used (bits)
    honors: bool,   // some honor
}

impl Comp {
    fn new(all: &Counts) -> Self {
        let mut c = Comp {
            simple: true,
            yaochu: true,
            honor: true,
            terminal: true,
            green: true,
            suits: 0,
            honors: false,
        };
        for k in 0..34u8 {
            if all[k as usize] == 0 {
                continue;
            }
            let y = yaochu(k);
            c.simple &= !y;
            c.yaochu &= y;
            c.honor &= k >= 27;
            c.terminal &= k < 27 && y;
            c.green &= matches!(k, 19 | 20 | 21 | 23 | 25 | 32);
            if k < 27 {
                c.suits |= 1 << (k / 9);
            } else {
                c.honors = true;
            }
        }
        c
    }
}

/// The readings' common context.
struct Ctx<'a> {
    melds: &'a [Meld],
    menzen: bool, // no open meld
    comp: Comp,
    seat: u8,         // seat wind kind
    round: u8,        // round wind kind
    hand: &'a Counts, // concealed, without the winning tile
    win: u8,
}

impl Ctx<'_> {
    /// Han of one standard reading (13 per yakuman if any): sets (concealed ones then the melds), pair, wait.
    fn standard(&self, sets: &[Set], pair: u8, wait: Wait) -> u32 {
        let (seat, round) = (self.seat, self.round);
        let trips = || sets.iter().filter(|s| !s.seq);
        let seq_at = |k: u8| sets.iter().any(|s| s.seq && s.k == k);
        let trip_at = |k: u8| trips().any(|s| s.k == k);
        let n_closed = trips().filter(|s| s.closed).count();
        let n_kan = sets.iter().filter(|s| s.kan).count();
        let all_trips = sets.iter().all(|s| !s.seq);

        // yakuman
        let mut ym = 0;
        let dragons = trips().filter(|s| dragon(s.k)).count();
        let winds = trips().filter(|s| wind(s.k)).count();
        if dragons == 3 {
            ym += 13;
        }
        if winds == 4 {
            ym += 26;
        } else if winds == 3 && wind(pair) {
            ym += 13;
        }
        if self.comp.honor {
            ym += 13;
        }
        if self.comp.green {
            ym += 13;
        }
        if self.comp.terminal {
            ym += 13;
        }
        if n_kan == 4 {
            ym += 13;
        }
        if n_closed == 4 {
            ym += if wait == Wait::Tanki { 26 } else { 13 };
        }
        if self.melds.is_empty() && self.comp.suits.count_ones() == 1 && !self.comp.honors {
            ym += self.chuuren();
        }
        if ym > 0 {
            return ym;
        }

        // yaku
        let menzen = self.menzen;
        let open_minus = |h: u32| if menzen { h } else { h - 1 };
        let mut han = 0;
        let yakuhai_pair = dragon(pair) || pair == seat || pair == round;
        if menzen
            && self.melds.is_empty()
            && sets.iter().all(|s| s.seq)
            && !yakuhai_pair
            && wait == Wait::Ryanmen
        {
            han += 1; // pinfu
        }
        if self.comp.simple {
            han += 1;
        }
        if menzen {
            let mut starts = [0u8; 27];
            for s in sets.iter().filter(|s| s.seq) {
                starts[s.k as usize] += 1;
            }
            let peiko: u8 = starts.iter().map(|&c| c / 2).sum();
            if peiko >= 2 {
                han += 3;
            } else if peiko == 1 {
                han += 1;
            }
        }
        for s in trips() {
            if dragon(s.k) {
                han += 1;
            }
            if s.k == seat {
                han += 1;
            }
            if s.k == round {
                han += 1;
            }
        }
        if (0..7).any(|n| seq_at(n) && seq_at(9 + n) && seq_at(18 + n)) {
            han += open_minus(2);
        }
        if (0..3).any(|x| seq_at(9 * x) && seq_at(9 * x + 3) && seq_at(9 * x + 6)) {
            han += open_minus(2);
        }
        let has_seq = sets.iter().any(|s| s.seq);
        let outside = yaochu(pair)
            && sets.iter().all(|s| {
                if s.seq {
                    s.k % 9 == 0 || s.k % 9 == 6
                } else {
                    yaochu(s.k)
                }
            });
        if outside && has_seq {
            han += if self.comp.honors {
                open_minus(2)
            } else {
                open_minus(3)
            };
        }
        if all_trips {
            han += 2;
        }
        if n_closed == 3 {
            han += 2;
        }
        if (0..9).any(|n| trip_at(n) && trip_at(9 + n) && trip_at(18 + n)) {
            han += 2;
        }
        if n_kan == 3 {
            han += 2;
        }
        if dragons == 2 && dragon(pair) {
            han += 2;
        }
        if self.comp.yaochu {
            han += 2;
        }
        han + self.flush()
    }

    /// Honitsu / chinitsu han.
    fn flush(&self) -> u32 {
        if self.comp.suits.count_ones() != 1 {
            return 0;
        }
        match (self.comp.honors, self.menzen) {
            (true, true) => 3,
            (true, false) => 2,
            (false, true) => 6,
            (false, false) => 5,
        }
    }

    /// Chuuren poutou (closed, one number suit, no honor): 26 if nine-sided, 13 if the completed hand has the
    /// pattern, else 0.
    fn chuuren(&self) -> u32 {
        let x = self.comp.suits.trailing_zeros() as usize;
        let h = &self.hand[9 * x..9 * x + 9];
        if h == [3, 1, 1, 1, 1, 1, 1, 1, 3] {
            return 26;
        }
        let w = self.win as usize;
        let full: [u8; 9] = std::array::from_fn(|i| h[i] + u8::from(9 * x + i == w));
        if full[0] >= 3 && full[8] >= 3 && full[1..8].iter().all(|&n| n >= 1) {
            13
        } else {
            0
        }
    }
}

/// A callback on the sets (sequence?, kind) of a split.
type OnSplit<'a> = dyn FnMut(&[(bool, u8)]) + 'a;

/// Every split of counts c (from kind `pos` on) into sets; f gets the sets of each.
fn sets_of(
    c: &mut Counts,
    pos: usize,
    cur: &mut [(bool, u8); MAX_SETS],
    n: usize,
    f: &mut OnSplit,
) {
    let mut p = pos;
    while p < 34 && c[p] == 0 {
        p += 1;
    }
    if p == 34 {
        f(&cur[..n]);
        return;
    }
    if n == MAX_SETS {
        return;
    }
    if c[p] >= 3 {
        c[p] -= 3;
        cur[n] = (false, p as u8);
        sets_of(c, p, cur, n + 1, f);
        c[p] += 3;
    }
    if p < 27 && p % 9 <= 6 && c[p + 1] > 0 && c[p + 2] > 0 {
        c[p] -= 1;
        c[p + 1] -= 1;
        c[p + 2] -= 1;
        cur[n] = (true, p as u8);
        sets_of(c, p, cur, n + 1, f);
        c[p] += 1;
        c[p + 1] += 1;
        c[p + 2] += 1;
    }
}

/// The ron yaku check of one seat: its melds and winds.
pub struct RonYaku {
    melds: Vec<Meld>,
    meld_counts: Counts,
    seat: u8,
    round: u8,
}

impl RonYaku {
    /// Winds as kinds 27..30.
    pub fn new(seat_wind: u8, round_wind: u8, melds: &Melds) -> Self {
        let mut meld_counts = [0u8; 34];
        let mut ms = Vec::with_capacity(melds.len());
        for (kind, tiles) in melds {
            let m = Meld {
                kind: *kind,
                base: tiles.iter().map(|&(k, _)| k).min().unwrap_or(0),
            };
            for (k, n) in m.tiles() {
                meld_counts[k as usize] += n;
            }
            ms.push(m);
        }
        RonYaku {
            melds: ms,
            meld_counts,
            seat: seat_wind,
            round: round_wind,
        }
    }

    /// Whether a ron on kind `win` completes the concealed `hand13` with a yaku.
    pub fn has_yaku(&self, hand13: &Counts, win: usize) -> bool {
        let melds = &self.melds;
        let mut c = *hand13;
        c[win] += 1;
        if melds.is_empty() {
            let seven = c.iter().all(|&x| x == 0 || x == 2);
            let orphans =
                YAOCHU.iter().all(|&k| c[k] >= 1) && YAOCHU.iter().map(|&k| c[k]).sum::<u8>() == 14;
            if seven || orphans {
                return true;
            }
        }
        let mut all = c;
        for (a, &m) in all.iter_mut().zip(&self.meld_counts) {
            *a += m;
        }
        let ctx = Ctx {
            melds,
            menzen: melds.iter().all(|m| m.kind == MeldKind::Ankan),
            comp: Comp::new(&all),
            seat: self.seat,
            round: self.round,
            hand: hand13,
            win: win as u8,
        };
        let want = MAX_SETS - melds.len();
        let w = win as u8;
        let mut yaku = false;
        let mut cur = [(false, 0u8); MAX_SETS];
        for p in 0..34 {
            if c[p] < 2 || yaku {
                continue;
            }
            c[p] -= 2;
            sets_of(&mut c, 0, &mut cur, 0, &mut |found| {
                if found.len() != want || yaku {
                    return;
                }
                let mut sets = [Set {
                    seq: false,
                    k: 0,
                    kan: false,
                    closed: false,
                }; MAX_SETS];
                for (i, &(seq, k)) in found.iter().enumerate() {
                    sets[i] = Set {
                        seq,
                        k,
                        kan: false,
                        closed: true,
                    };
                }
                for (i, m) in melds.iter().enumerate() {
                    sets[want + i] = Set {
                        seq: m.kind == MeldKind::Chi,
                        k: m.base,
                        kan: m.is_kan(),
                        closed: m.kind == MeldKind::Ankan,
                    };
                }
                if p as u8 == w {
                    yaku |= ctx.standard(&sets, p as u8, Wait::Tanki) > 0;
                }
                for i in 0..want {
                    let s = sets[i];
                    let wait = if !s.seq {
                        if s.k != w {
                            continue;
                        }
                        Wait::Shanpon
                    } else {
                        if w < s.k || w > s.k + 2 {
                            continue;
                        }
                        if w == s.k + 1 {
                            Wait::Kanchan
                        } else if (w == s.k && s.k % 9 == 6) || (w == s.k + 2 && s.k % 9 == 0) {
                            Wait::Penchan
                        } else {
                            Wait::Ryanmen
                        }
                    };
                    let mut v = sets;
                    if wait == Wait::Shanpon {
                        v[i].closed = false;
                    }
                    yaku |= ctx.standard(&v, p as u8, wait) > 0;
                }
            });
            c[p] += 2;
        }
        yaku
    }
}
