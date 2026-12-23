//! The bases of a discard root (the 14 tiles less one): their shanten, effective kinds and improving kinds.
//! Improving kind t of a base H (shanten S, unseen ukeire u0): held < 4 times and not effective, with some held
//! c != t keeping H + t - c at S with unseen ukeire above u0 (one copy of t taken out).
//!
//! With Z = H - c, the effective kinds of Z + t are the x with Z + t + x one shanten lower.  For t and x in two suits
//! they are read off the suits' distance vectors: one more tile lowers a lane of its suit by 0 or 1, so t and x lower
//! Z to a total d together, and neither alone, iff some pair of lanes adds up to d + 2 and both lower theirs.

use super::facts::{Forms, below4, plane_sum, planes};
use super::simd::{Shifts, V, V16, W16, budget_rev, corr16, finish_rev, reversed};
use super::suits::{Suit, suit};
use crate::rules::shanten::{P5, code, group};
use crate::rules::tiles::{Counts, bits};

/// The kinds of one suit.
const SUIT: u64 = 0x1FF;
/// The two other suits of a pair of suits.
const OTHERS: [[[usize; 2]; 4]; 4] = [
    [[0, 0], [2, 3], [1, 3], [1, 2]],
    [[2, 3], [0, 0], [0, 3], [0, 2]],
    [[1, 3], [0, 3], [0, 0], [0, 1]],
    [[1, 2], [0, 2], [0, 1], [0, 0]],
];

/// The concealed tiles of one suit.
#[derive(Clone, Copy)]
struct Part {
    code: usize,
    s: &'static Suit,
    /// Its distances reversed (simd::reversed).
    rev: V16,
}

impl Part {
    fn new(g: usize, code: usize, sets: usize) -> Self {
        let s = suit(g, code);
        Part {
            code,
            s,
            rev: reversed(&s.base, sets),
        }
    }
}

/// A hand of four suits: the suits, per pair of suits the reversed distances of both together, per suit those of the
/// other three.
#[derive(Clone, Copy)]
struct Suits {
    d: [Part; 4],
    pair: [[V16; 4]; 4],
    rest: [V16; 4],
}

impl Suits {
    fn new(d: [Part; 4]) -> Self {
        let mut pair = [[[0u8; 16]; 4]; 4];
        for i in 0..4 {
            for j in i + 1..4 {
                pair[i][j] = corr16(&d[i].s.base, &d[j].rev);
                pair[j][i] = pair[i][j];
            }
        }
        let rest = std::array::from_fn(|g| {
            let [i, j] = OTHERS[g][(g + 1) % 4];
            corr16(&d[(g + 1) % 4].s.base, &pair[i][j])
        });
        Suits { d, pair, rest }
    }

    /// The hand with suit g replaced by `p`.
    fn with(&self, g: usize, p: Part) -> Self {
        let mut out = *self;
        out.d[g] = p;
        for o in (0..4).filter(|&o| o != g) {
            out.pair[g][o] = corr16(&p.s.base, &self.d[o].rev);
            out.pair[o][g] = out.pair[g][o];
        }
        for o in (0..4).filter(|&o| o != g) {
            let [i, _] = OTHERS[g][o];
            out.rest[o] = corr16(&self.d[i].s.base, &out.pair[g][6 - g - o - i]);
        }
        out
    }

    /// The hand with both changes: `a` differs from `root` in suit ga, `c` in another suit gc.
    fn join(root: &Self, a: &Self, ga: usize, c: &Self, gc: usize) -> Self {
        let [i, j] = OTHERS[ga][gc];
        let mut out = *a;
        out.d[gc] = c.d[gc];
        for o in [i, j] {
            out.pair[gc][o] = c.pair[gc][o];
            out.pair[o][gc] = c.pair[gc][o];
        }
        out.pair[ga][gc] = corr16(&a.d[ga].s.base, &c.d[gc].rev);
        out.pair[gc][ga] = out.pair[ga][gc];
        out.rest[ga] = c.rest[ga];
        out.rest[i] = corr16(&root.d[j].s.base, &out.pair[ga][gc]);
        out.rest[j] = corr16(&root.d[i].s.base, &out.pair[ga][gc]);
        out
    }

    /// The tiles missing to the sets and the pair.
    #[inline]
    fn missing(&self) -> i32 {
        i32::from(finish_rev(&self.d[0].s.base, &self.rest[0]))
    }

    /// The kinds whose draw leaves fewer than `n` tiles missing.
    #[inline]
    fn below(&self, n: i32) -> u64 {
        (0..4).fold(0, |e, g| {
            e | self.d[g].s.lowering(budget_rev(&self.rest[g], n as u8)) << (9 * g)
        })
    }

    /// Per kind t of `need` (whose draw leaves the shanten at `sh` or above), the kinds whose draw after it gets the
    /// standard form below `sh`.  `missing`: the tiles missing; `alone`: the kinds that lower that by themselves.
    fn draws(&self, sh: i32, missing: i32, alone: u64, need: u64) -> [u64; 34] {
        let pairs = if missing <= sh + 2 {
            self.together(sh as u8 + 2, need)
        } else {
            [[[0; 16]; 4]; 4]
        };
        let alone = if missing == sh + 1 { alone } else { 0 };
        let mut out = [0u64; 34];
        for g in (0..4).filter(|&g| need >> (9 * g) & SUIT != 0) {
            let budget = budget_rev(&self.rest[g], sh as u8 + 1);
            let (alone, pairs) = (alone & !(SUIT << (9 * g)), &pairs[g]);
            for i in bits(need >> (9 * g) & SUIT) {
                let other = (0..4).fold(alone, |e, o| e | u64::from(pairs[o][i]) << (9 * o));
                out[9 * g + i] =
                    other | suit(g, self.d[g].code + P5[i]).lowering(budget) << (9 * g);
            }
        }
        out
    }

    /// Per suit g, other suit o and kind i of g, the kinds of o that make with i two lanes adding up to `total` both
    /// one lower (for the suits that `need` has kinds of).
    fn together(&self, total: u8, need: u64) -> [[W16; 4]; 4] {
        let mut out = [[[0u16; 16]; 4]; 4];
        let want = V::splat(total);
        // the lanes of each suit that can be part of such a total and that a draw lowers
        let lanes: [u32; 4] = std::array::from_fn(|g| {
            let least = V::load(&self.d[g].s.base).adds(V::load(&self.rest[g]));
            least.lt_mask(V::splat(total + 1)) & u32::from(self.d[g].s.lanes)
        });
        for ga in 0..4 {
            for gb in ga + 1..4 {
                let (na, nb) = (need >> (9 * ga) & SUIT != 0, need >> (9 * gb) & SUIT != 0);
                if !(na || nb) || lanes[ga] == 0 || lanes[gb] == 0 {
                    continue;
                }
                let (a, b) = (self.d[ga].s, self.d[gb].s);
                let [i, j] = OTHERS[ga][gb];
                let (rest, base) = (Shifts::new(&self.pair[i][j]), V::load(&b.base));
                let (mut ab, mut back) = ([0u16; 16], [0u16; 16]);
                for la in bits(u64::from(lanes[ga])) {
                    let hit = rest
                        .by(la)
                        .adds(V::splat(a.base[la]))
                        .adds(base)
                        .eq(want)
                        .wide();
                    let ka = a.steps[la];
                    let mut kb = 0;
                    for l in 0..16 {
                        kb |= hit[l] & b.steps[l];
                        back[l] |= hit[l] & ka;
                    }
                    spread(&mut ab, ka, kb);
                }
                out[ga][gb] = ab;
                if nb {
                    let mut ba = [0u16; 16];
                    bits(u64::from(lanes[gb])).for_each(|l| spread(&mut ba, b.steps[l], back[l]));
                    out[gb][ga] = ba;
                }
            }
        }
        out
    }
}

/// `what` into the entries whose bit of `at` is set.
#[inline(always)]
fn spread(out: &mut W16, at: u16, what: u16) {
    for (i, o) in out.iter_mut().enumerate() {
        *o |= if at & 1 << i != 0 { what } else { 0 };
    }
}

/// A base's facts.
#[derive(Clone, Copy)]
pub(super) struct Base {
    pub(super) shanten: i8,
    /// The effective kinds and their unseen copies.
    pub(super) eff: u64,
    pub(super) unseen: u32,
}

/// The bases of a 3n+2 hand.
pub(super) struct Bases<'a> {
    hand: &'a Counts,
    sets: usize,
    root: Suits,
    forms: Forms,
    /// The kinds held, the hand without one copy of each.
    pub(super) kinds: Vec<usize>,
    less: Vec<Suits>,
}

impl<'a> Bases<'a> {
    pub(super) fn new(hand: &'a Counts, sets: usize) -> Self {
        let root = Suits::new(std::array::from_fn(|g| Part::new(g, code(hand, g), sets)));
        let kinds: Vec<usize> = (0..34).filter(|&k| hand[k] > 0).collect();
        let less = kinds
            .iter()
            .map(|&k| {
                let (g, i) = group(k);
                root.with(g, Part::new(g, root.d[g].code - P5[i], sets))
            })
            .collect();
        Bases {
            hand,
            sets,
            root,
            forms: Forms::of(hand),
            kinds,
            less,
        }
    }

    /// The shanten of the whole hand.
    pub(super) fn shanten(&self) -> i8 {
        let std = self.root.missing();
        (if self.sets == 4 {
            self.forms.shanten(std)
        } else {
            std - 1
        }) as i8
    }

    /// The facts of the base without kinds[j].
    pub(super) fn base(&self, j: usize, unseen: &[u8; 34]) -> Base {
        let (s, k) = (&self.less[j], self.kinds[j]);
        let (shanten, eff) = facts(
            s,
            (self.sets == 4).then(|| self.forms.minus(k, self.hand[k])),
        );
        Base {
            shanten,
            eff,
            unseen: bits(eff).map(|x| u32::from(unseen[x])).sum(),
        }
    }

    /// Per kind t the kinds that base j with t accepts, below the base's shanten (all kinds where t is effective or
    /// held four times already): no 13 of those 14 tiles accept more.
    fn accepts(&self, j: usize, b: &Base) -> [u64; 34] {
        let (s, k) = (&self.less[j], self.kinds[j]);
        let mut h = *self.hand;
        h[k] -= 1;
        let mut out = [u64::MAX; 34];
        if s.d.iter().any(|p| p.s.full()) {
            return out; // (one suit of 13 tiles: the tables end at 14)
        }
        let (sh, need) = (i32::from(b.shanten), below4(&h) & !b.eff);
        let forms = (self.sets == 4)
            .then(|| self.forms.minus(k, self.hand[k]))
            .filter(|f| f.other() < sh + 2);
        let rows = s.draws(sh, s.missing(), b.eff, need);
        bits(need)
            .for_each(|t| out[t] = rows[t] | forms.map_or(0, |f| f.plus(t, h[t]).lowering(sh)));
        out
    }

    /// The improving kinds (bit t) of the bases given (None: not wanted).
    ///
    /// Each pair {a, c} of held tiles gives Z = hand - a - c, so the candidate hands of base a with discard c and of
    /// base c with discard a are both Z + t and are evaluated once.
    pub(super) fn improving(&self, bases: &[Option<Base>], unseen: &[u8; 34]) -> Vec<u64> {
        let (hand, pl) = (self.hand, planes(unseen));
        let mut imp = vec![0u64; bases.len()];
        // the tiles least missed first: most improving kinds show with them, and the other pairs have little left to do
        let mut order: Vec<usize> = (0..bases.len()).collect();
        order.sort_by_key(|&j| bases[j].map_or((i8::MAX, 0), |b| (b.shanten, u32::MAX - b.unseen)));
        let accepts: Vec<[u64; 34]> = bases
            .iter()
            .enumerate()
            .map(|(j, b)| b.map_or([u64::MAX; 34], |b| self.accepts(j, &b)))
            .collect();
        // the unseen copies of the kinds e after the draw t
        let left =
            |e: u64, t: usize| plane_sum(e, &pl) - i32::from(e >> t & 1 != 0 && unseen[t] > 0);
        for (n, &ja) in order.iter().enumerate() {
            for &jc in &order[n..] {
                let (a, c) = (self.kinds[ja], self.kinds[jc]);
                if ja == jc && hand[a] < 2 || bases[ja].is_none() && bases[jc].is_none() {
                    continue;
                }
                let mut z = *hand;
                z[a] -= 1;
                z[c] -= 1;
                // base a with the discard c, base c with the discard a: the draws still open.  Z + t accepts what both
                // bases with t accept at most (at the same shanten or, the other one's, a higher)
                let room = below4(&z);
                let sh = |j: usize| bases[j].map_or(i32::MAX, |b| i32::from(b.shanten));
                let open = |j: usize, o: usize, out: usize| {
                    let Some(b) = bases[j] else { return 0 };
                    let most = |t: usize| {
                        accepts[j][t]
                            & if sh(o) >= sh(j) {
                                accepts[o][t]
                            } else {
                                u64::MAX
                            }
                    };
                    bits(room & !b.eff & !(1 << out) & !imp[j])
                        .filter(|&t| left(most(t), t) > b.unseen as i32)
                        .fold(0, |m, t| m | 1 << t)
                };
                let (ta, tc) = (open(ja, jc, c), if ja == jc { 0 } else { open(jc, ja, a) });
                if ta | tc == 0 {
                    continue;
                }
                let ((ga, _), (gc, i)) = (group(a), group(c));
                let s = if ga == gc {
                    self.root.with(
                        ga,
                        Part::new(ga, self.less[ja].d[ga].code - P5[i], self.sets),
                    )
                } else {
                    Suits::join(&self.root, &self.less[ja], ga, &self.less[jc], gc)
                };
                let forms = (self.sets == 4).then(|| {
                    self.forms
                        .minus(a, hand[a])
                        .minus(c, hand[c] - u8::from(a == c))
                });
                let missing = s.missing();
                let alone = s.below(missing);
                // the shanten of Z + t: `now`, or one less for t in `lower`
                let other = forms.map_or(i32::MAX, |f| f.other());
                let now = other.min(missing - 1);
                let lower = if missing - 1 == now { alone } else { 0 }
                    | forms
                        .filter(|_| other == now)
                        .map_or(0, |f| f.lowering(now));
                let at = |sh: i32| {
                    if sh == now {
                        !lower
                    } else if sh == now - 1 {
                        lower
                    } else {
                        0
                    }
                };
                let (sa, sc) = (sh(ja), sh(jc));
                let (ta, tc) = (ta & at(sa), tc & at(sc));
                for (target, need) in [
                    (sa, ta | if sc == sa { tc } else { 0 }),
                    (sc, if sc == sa { 0 } else { tc }),
                ] {
                    if need == 0 {
                        continue;
                    }
                    let rows = s.draws(target, missing, alone, need);
                    for t in bits(need) {
                        let mut e = rows[t];
                        if let Some(f) = forms.filter(|_| other < target + 2) {
                            e |= f.plus(t, z[t]).lowering(target);
                        }
                        let u = left(e, t);
                        for (j, open) in [(ja, ta), (jc, tc)] {
                            if open >> t & 1 != 0
                                && target == sh(j)
                                && bases[j].is_some_and(|b| u > b.unseen as i32)
                            {
                                imp[j] |= 1 << t;
                            }
                        }
                    }
                }
            }
        }
        imp
    }
}

/// The shanten and effective kinds of a 3n+1 hand (`forms`: of a closed one).
fn facts(s: &Suits, forms: Option<Forms>) -> (i8, u64) {
    let std = s.missing();
    let sh = forms.map_or(std - 1, |f| f.shanten(std));
    (
        sh as i8,
        s.below(sh + 1) | forms.map_or(0, |f| f.lowering(sh)),
    )
}

/// `facts` of a hand from scratch.
#[cfg(test)]
pub(super) fn eff_fast(hand: &Counts, sets: usize) -> (i8, u64) {
    let s = Suits::new(std::array::from_fn(|g| Part::new(g, code(hand, g), sets)));
    facts(&s, (sets == 4).then(|| Forms::of(hand)))
}
