//! Shanten of a concealed hand that must make `sets` sets and a pair: per-suit distance tables built once, combined
//! by min-plus, with seven pairs and thirteen orphans for hands without melds.

use std::sync::OnceLock;

use rayon::prelude::*;

use super::tiles::Counts;
use super::tiles::YAOCHU as ORPHANS;

/// Distances of one suit: d[h][m] (h pairs, m sets), 15 = infeasible.
pub type Dist = [[u8; 5]; 2];

const INF: u8 = 15;
/// The sentinel of an infeasible sum in `conv` / `finish` (sums of two entries stay below 2 * BIG).
pub const BIG: u8 = 60;
pub const P5: [usize; 10] = [1, 5, 25, 125, 625, 3125, 15625, 78125, 390625, 1953125];

struct Tables {
    num: Vec<u64>,   // 5^9 number-suit codes (sum <= 14), packed Dist
    honor: Vec<u64>, // 5^7 honor codes
}

fn pack(d: &Dist) -> u64 {
    let mut x = 0u64;
    for h in 0..2 {
        for m in 0..5 {
            x |= (d[h][m] as u64) << (4 * (5 * h + m));
        }
    }
    x
}

#[inline]
fn unpack(x: u64) -> Dist {
    let mut d = [[0u8; 5]; 2];
    for h in 0..2 {
        for m in 0..5 {
            d[h][m] = (x >> (4 * (5 * h + m)) & 15) as u8;
        }
    }
    d
}

/// The DP state over kinds of one suit: per (x, y) pending sequences (x started two kinds before and needing
/// this kind, y started one before and needing this and the next) the distances so far.
type State = [[Dist; 5]; 5];

fn empty_state() -> State {
    [[[[INF; 5]; 2]; 5]; 5]
}

/// One kind of count c at position k of a suit of n kinds (seq: sequences allowed) applied to a state.
fn step(st: &State, c: u8, k: usize, n: usize, seq: bool) -> State {
    let mut out = empty_state();
    for x in 0..5 {
        for y in 0..5 - x {
            let v = &st[x][y];
            if v.iter().all(|r| r.iter().all(|&e| e == INF)) {
                continue;
            }
            let smax = if seq && k + 2 < n { 4 } else { 0 };
            for t in 0..2u8 {
                for p in 0..2u8 {
                    for s in 0..=smax as u8 {
                        let need = x as u8 + y as u8 + s + 3 * t + 2 * p;
                        if need > 4 {
                            break;
                        }
                        let cost = need.saturating_sub(c);
                        let dst = &mut out[y][s as usize];
                        let dm = (s + t) as usize;
                        for h in 0..2 - p as usize {
                            for m in 0..5 - dm.min(5) {
                                let e = v[h][m];
                                if e == INF {
                                    continue;
                                }
                                let w = &mut dst[h + p as usize][m + dm];
                                *w = (*w).min(e + cost);
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Fill the table of one suit type (n kinds) for every code with at most 14 tiles, by a walk over prefixes.
fn fill(n: usize, seq: bool) -> Vec<u64> {
    let size = P5[n];
    let mut start = empty_state();
    start[0][0][0][0] = 0;
    // Parallel over the first two kinds, but not on a rayon worker: a nested par_iter could steal a job that
    // borrows the thread-local suit memo again.
    let part = |ab: usize| {
        let (a, b) = ((ab % 5) as u8, (ab / 5) as u8);
        let s1 = step(&start, a, 0, n, seq);
        let s2 = step(&s1, b, 1, n, seq);
        let mut out = Vec::new();
        walk(
            &s2,
            2,
            n,
            seq,
            (a + b) as usize,
            a as usize + 5 * b as usize,
            &mut out,
        );
        out
    };
    let parts: Vec<Vec<(usize, u64)>> = if rayon::current_thread_index().is_some() {
        (0..25usize).map(part).collect()
    } else {
        (0..25usize).into_par_iter().map(part).collect()
    };
    let mut table = vec![pack(&[[INF; 5]; 2]); size];
    for p in parts {
        for (code, v) in p {
            table[code] = v;
        }
    }
    table
}

fn walk(
    st: &State,
    k: usize,
    n: usize,
    seq: bool,
    sum: usize,
    code: usize,
    out: &mut Vec<(usize, u64)>,
) {
    if k == n {
        out.push((code, pack(&st[0][0])));
        return;
    }
    for c in 0..5u8 {
        if sum + c as usize > 14 {
            break;
        }
        let next = step(st, c, k, n, seq);
        walk(
            &next,
            k + 1,
            n,
            seq,
            sum + c as usize,
            code + c as usize * P5[k],
            out,
        );
    }
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| Tables {
        num: fill(9, true),
        honor: fill(7, false),
    })
}

/// Table entries with INF as BIG (branch-free sums: anything >= BIG is infeasible).
#[inline]
fn big(d: Dist) -> Dist {
    d.map(|r| r.map(|x| if x == INF { BIG } else { x }))
}

/// min-plus of two suits' distances (entries BIG-coded; the result clamped back to BIG).
#[inline]
pub fn conv(a: &Dist, b: &Dist) -> Dist {
    let mut out = [[BIG; 5]; 2];
    for ha in 0..2 {
        for ma in 0..5 {
            let x = a[ha][ma];
            for hb in 0..2 - ha {
                for mb in 0..5 - ma {
                    let w = &mut out[ha + hb][ma + mb];
                    *w = (*w).min(x + b[hb][mb]);
                }
            }
        }
    }
    out.map(|r| r.map(|x| x.min(BIG)))
}

/// Distance to `sets` sets and one pair of the suit distances `a` combined with the rest `r` (BIG-coded).
#[inline]
pub fn finish(a: &Dist, r: &Dist, sets: usize) -> u8 {
    let mut best = 2 * BIG;
    for h in 0..2 {
        for m in 0..=sets {
            best = best.min(a[h][m] + r[1 - h][sets - m]);
        }
    }
    best
}

pub fn code(h: &Counts, g: usize) -> usize {
    let (lo, n) = if g < 3 { (9 * g, 9) } else { (27, 7) };
    (0..n).map(|i| h[lo + i] as usize * P5[i]).sum()
}

fn lookup(t: &Tables, g: usize, code: usize) -> Dist {
    big(unpack(if g < 3 { t.num[code] } else { t.honor[code] }))
}

/// The packed table entry of suit g with counts `code`: nibble 5h + m = the distance to (m sets, h pairs), 15
/// infeasible.
#[inline]
pub fn suit_packed(g: usize, code: usize) -> u64 {
    let t = tables();
    if g < 3 { t.num[code] } else { t.honor[code] }
}

/// The distances (BIG-coded) of suit g (0..2 numbers, 3 honors) with counts `code` (base 5, at most 14 tiles).
#[cfg(test)]
pub fn suit_dist(g: usize, code: usize) -> Dist {
    lookup(tables(), g, code)
}

/// A hand's suit distances and the rest of the hand for each suit, for one-tile changes.
pub struct HandShanten {
    hand: Counts,
    sets: usize,
    closed: bool, // no melds: seven pairs and thirteen orphans count
    codes: [usize; 4],
    rest: [Dist; 4],
    pairs: i32,
    kinds: i32,
    orphan_kinds: i32,
    orphan_pair: bool,
    shanten: i8,
}

#[inline]
pub fn group(t: usize) -> (usize, usize) {
    if t < 27 { (t / 9, t % 9) } else { (3, t - 27) }
}

impl HandShanten {
    /// The hand's state; `sets`: the sets the concealed hand must make (4 - melds).
    pub fn new(hand: &Counts, sets: usize) -> Self {
        let t = tables();
        let codes: [usize; 4] = std::array::from_fn(|g| code(hand, g));
        let d: [Dist; 4] = std::array::from_fn(|g| lookup(t, g, codes[g]));
        let p01 = conv(&d[0], &d[1]);
        let p23 = conv(&d[2], &d[3]);
        let rest = [
            conv(&d[1], &p23),
            conv(&d[0], &p23),
            conv(&p01, &d[3]),
            conv(&p01, &d[2]),
        ];
        let (mut pairs, mut kinds, mut ok, mut op) = (0, 0, 0, false);
        for k in 0..34 {
            pairs += i32::from(hand[k] >= 2);
            kinds += i32::from(hand[k] >= 1);
        }
        for &k in &ORPHANS {
            ok += i32::from(hand[k] >= 1);
            op |= hand[k] >= 2;
        }
        let mut s = HandShanten {
            hand: *hand,
            sets,
            closed: sets == 4,
            codes,
            rest,
            pairs,
            kinds,
            orphan_kinds: ok,
            orphan_pair: op,
            shanten: 0,
        };
        s.shanten = s.value(finish(&d[0], &s.rest[0], sets), pairs, kinds, ok, op);
        s
    }

    fn value(&self, std: u8, pairs: i32, kinds: i32, ok: i32, op: bool) -> i8 {
        let mut s = std as i32 - 1;
        if self.closed {
            s = s.min(6 - pairs + (7 - kinds).max(0));
            s = s.min(13 - ok - i32::from(op));
        }
        s as i8
    }

    pub fn shanten(&self) -> i8 {
        self.shanten
    }

    /// The shanten with one copy of kind t added (the hand holds fewer than 4).
    pub fn plus(&self, t: usize) -> i8 {
        let (g, i) = group(t);
        let d = lookup(tables(), g, self.codes[g] + P5[i]);
        let c = self.hand[t];
        let orphan = ORPHANS.contains(&t);
        self.value(
            finish(&d, &self.rest[g], self.sets),
            self.pairs + i32::from(c == 1),
            self.kinds + i32::from(c == 0),
            self.orphan_kinds + i32::from(orphan && c == 0),
            self.orphan_pair || (orphan && c == 1),
        )
    }

    /// The shanten with one copy of kind t taken out (the hand holds one or more; the sets to make stay).
    pub fn minus(&self, t: usize) -> i8 {
        let (g, i) = group(t);
        let d = lookup(tables(), g, self.codes[g] - P5[i]);
        let c = self.hand[t];
        let orphan = ORPHANS.contains(&t);
        let orphan_pair = ORPHANS.iter().any(|&k| self.hand[k] - u8::from(k == t) >= 2);
        self.value(
            finish(&d, &self.rest[g], self.sets),
            self.pairs - i32::from(c == 2),
            self.kinds - i32::from(c == 1),
            self.orphan_kinds - i32::from(orphan && c == 1),
            orphan_pair,
        )
    }

    /// The kinds (bit t) held whose discard keeps the shanten (port's addition: what yamawake's DP took from the
    /// `HandShanten` of its patched riichienv-core).
    pub fn keeping_discards(&self) -> u64 {
        (0..34)
            .filter(|&t| self.hand[t] > 0 && self.minus(t) == self.shanten)
            .fold(0u64, |m, t| m | 1 << t)
    }

    /// The kinds among `probe` (bit t) whose draw lowers the shanten (held fewer than 4).
    pub fn lowering_draws(&self, probe: u64) -> u64 {
        let mut out = 0u64;
        let mut left = probe;
        while left != 0 {
            let t = left.trailing_zeros() as usize;
            left &= left - 1;
            if self.hand[t] < 4 && self.plus(t) < self.shanten {
                out |= 1 << t;
            }
        }
        out
    }
}

/// The shanten of a concealed hand that must make `sets` sets and a pair.
#[cfg(test)]
pub fn shanten(hand: &Counts, sets: usize) -> i8 {
    HandShanten::new(hand, sets).shanten()
}

/// riichienv's shanten of a concealed hand, taking `sets` from the hand's size (tiles / 3).

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(s: &str) -> Counts {
        // "123m456p789s11z" style
        let mut c = [0u8; 34];
        let mut digits = Vec::new();
        for ch in s.chars() {
            if ch.is_ascii_digit() {
                digits.push(ch as usize - '0' as usize);
            } else {
                let base = match ch {
                    'm' => 0,
                    'p' => 9,
                    's' => 18,
                    _ => 27,
                };
                for &d in &digits {
                    c[base + d - 1] += 1;
                }
                digits.clear();
            }
        }
        c
    }

    #[test]
    fn known_hands() {
        assert_eq!(shanten(&counts("123m456p789s11122z"), 4), -1);
        assert_eq!(shanten(&counts("123m456p789s1112z"), 4), 0);
        assert_eq!(shanten(&counts("1133557799m1133p"), 4), -1); // seven pairs
        assert_eq!(shanten(&counts("19m19p19s1234567z"), 4), 0); // kokushi 13-sided
        assert_eq!(shanten(&counts("19m19p19s12345677z"), 4), -1);
        assert_eq!(shanten(&counts("147m258p369s1234z"), 4), 6);
        assert_eq!(shanten(&counts("1111m"), 1), 1); // 111 + 1: tanki on a fifth 1m is impossible
    }

    #[test]
    fn plus_matches_full() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n as u64) as usize
        };
        for round in 0..3000 {
            let n_tiles = [13, 14, 10, 11, 7, 8][round % 6];
            let sets = n_tiles / 3;
            let mut c = [0u8; 34];
            let mut placed = 0;
            while placed < n_tiles {
                let t = if round % 2 == 0 {
                    next(34)
                } else {
                    next(9) + 9 * next(2)
                };
                if c[t] < 4 {
                    c[t] += 1;
                    placed += 1;
                }
            }
            let hs = HandShanten::new(&c, sets);
            for t in 0..34 {
                if c[t] < 4 {
                    let mut d = c;
                    d[t] += 1;
                    assert_eq!(hs.plus(t), shanten(&d, sets), "{c:?} + {t}");
                }
            }
        }
    }

    /// Random hands of `n` tiles: uniform kinds, one suit, orphans and honors, or quad heavy (by `style`).
    fn random_hand(next: &mut impl FnMut(usize) -> usize, n: usize, style: usize) -> Counts {
        let mut c = [0u8; 34];
        if style == 3 {
            for _ in 0..n / 4 {
                let t = next(34);
                if c[t] == 0 && c.iter().map(|&x| x as usize).sum::<usize>() + 4 <= n {
                    c[t] = 4;
                }
            }
        }
        while c.iter().map(|&x| x as usize).sum::<usize>() < n {
            let t = match style {
                1 => next(9) + 9 * next(3),
                2 => [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33][next(13)],
                3 => {
                    let b = next(34);
                    if b < 27 {
                        (b / 9) * 9 + (b % 9 + next(3)).min(8)
                    } else {
                        b
                    }
                }
                _ => next(34),
            };
            if c[t] < 4 {
                c[t] += 1;
            }
        }
        c
    }

    fn xorshift(seed: u64) -> impl FnMut(usize) -> usize {
        let mut x = seed;
        move |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n as u64) as usize
        }
    }

    /// riichienv's shanten (`calc_shanten_from_counts`) against this module's on every hand size (sets = tiles / 3):
    /// shanten, plus and lowering_draws on 3n+1 hands, minus and keeping_discards on 3n+2 hands.
    #[test]
    fn rv_matches_hand_shanten() {
        use riichienv_core::shanten::calc_shanten_from_counts;
        let rv = |c: &Counts| calc_shanten_from_counts(c, (c.iter().sum::<u8>() / 3) as u8);
        let mut next = xorshift(0x2545_f491_4f6c_dd1d);
        for round in 0..40_000 {
            let n = 1 + round % 14;
            let c = random_hand(&mut next, n, (round / 14) % 4);
            let hs = HandShanten::new(&c, n / 3);
            assert_eq!(rv(&c), hs.shanten(), "{c:?}");
            if n % 3 == 1 {
                let plus = |t: usize| {
                    let mut d = c;
                    d[t] += 1;
                    rv(&d)
                };
                let probe = (0..34).fold(0u64, |m, t| m | u64::from(c[t] < 4) << t);
                let slow = |p: u64| (0..34).filter(|&t| p >> t & 1 == 1 && plus(t) < rv(&c)).fold(0u64, |m, t| m | 1 << t);
                assert_eq!(slow(probe), hs.lowering_draws(probe), "{c:?}");
                assert_eq!(slow(probe & 0x5555_5555_5), hs.lowering_draws(probe & 0x5555_5555_5));
                for t in (0..34).filter(|&t| c[t] < 4) {
                    assert_eq!(plus(t), hs.plus(t), "{c:?} + {t}");
                }
            }
            if n % 3 == 2 {
                let minus = |t: usize| {
                    let mut d = c;
                    d[t] -= 1;
                    rv(&d)
                };
                for t in (0..34).filter(|&t| c[t] > 0) {
                    assert_eq!(minus(t), hs.minus(t), "{c:?} - {t}");
                }
                let slow = (0..34).filter(|&t| c[t] > 0 && minus(t) == rv(&c)).fold(0u64, |m, t| m | 1 << t);
                assert_eq!(slow, hs.keeping_discards(), "{c:?}");
            }
        }
    }
}
