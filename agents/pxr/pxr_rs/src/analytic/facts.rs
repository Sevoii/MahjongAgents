//! A hand's shanten, effective kinds and ukeire, its seven-pairs and thirteen-orphans view (`Forms`) and the unseen
//! bit planes of the fast paths.

use crate::rules::shanten::HandShanten;
use crate::rules::tiles::{Counts, YAOCHU, bits};

use super::Facts;

/// The sum of `w` over the mask in numpy's pairwise order (eight accumulators over the first 32 values, then the
/// last two), so that it matches numpy bit for bit.
#[inline]
pub(crate) fn np_sum34(mask: u64, w: &[f64; 34]) -> f64 {
    let v = |i: usize| if mask >> i & 1 != 0 { w[i] } else { 0.0 };
    let mut r: [f64; 8] = std::array::from_fn(v);
    for i in (8..32).step_by(8) {
        for (j, x) in r.iter_mut().enumerate() {
            *x += v(i + j);
        }
    }
    let s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    s + v(32) + v(33)
}

/// The kinds held fewer than 4 times.
#[inline]
pub(super) fn below4(h: &Counts) -> u64 {
    h.iter()
        .enumerate()
        .fold(0, |m, (k, &c)| m | u64::from(c < 4) << k)
}

#[inline]
pub(super) fn unseen_sum(mask: u64, unseen: &[u8; 34]) -> u32 {
    bits(mask).map(|k| u32::from(unseen[k])).sum()
}

/// The facts of a 3n+1 hand.
pub(crate) fn facts(h: &Counts, sets: usize, unseen: &[u8; 34], wall: &[f64; 34]) -> Facts {
    let hs = HandShanten::new(h, sets);
    let eff = hs.lowering_draws(below4(h));
    Facts {
        shanten: hs.shanten(),
        eff,
        uv: f64::from(unseen_sum(eff, unseen)),
        uw: np_sum34(eff, wall),
    }
}

const ORPHANS: u64 = {
    let mut m = 0u64;
    let mut i = 0;
    while i < YAOCHU.len() {
        m |= 1 << YAOCHU[i];
        i += 1;
    }
    m
};

/// The seven-pairs and thirteen-orphans view of a hand: the kinds held 0, 1 and at least 2 times (bits).
#[derive(Clone, Copy)]
pub(super) struct Forms {
    zeros: u64,
    ones: u64,
    multi: u64,
}

impl Forms {
    pub(super) fn of(h: &Counts) -> Self {
        let mask = |f: &dyn Fn(u8) -> bool| {
            h.iter()
                .enumerate()
                .fold(0u64, |m, (k, &c)| m | u64::from(f(c)) << k)
        };
        Forms {
            zeros: mask(&|c| c == 0),
            ones: mask(&|c| c == 1),
            multi: mask(&|c| c >= 2),
        }
    }

    /// The view with one copy of kind t less (held c > 0 times).
    #[inline]
    pub(super) fn minus(mut self, t: usize, c: u8) -> Self {
        match c {
            1 => {
                self.ones &= !(1 << t);
                self.zeros |= 1 << t;
            }
            2 => {
                self.multi &= !(1 << t);
                self.ones |= 1 << t;
            }
            _ => {}
        }
        self
    }

    /// The view with one more copy of kind t (held c < 4 times).
    #[inline]
    pub(super) fn plus(mut self, t: usize, c: u8) -> Self {
        match c {
            0 => {
                self.zeros &= !(1 << t);
                self.ones |= 1 << t;
            }
            1 => {
                self.ones &= !(1 << t);
                self.multi |= 1 << t;
            }
            _ => {}
        }
        self
    }

    /// (pairs, kinds, orphan kinds, an orphan pair) as HandShanten counts them.
    #[inline]
    fn counts(&self) -> (i32, i32, i32, bool) {
        (
            self.multi.count_ones() as i32,
            34 - self.zeros.count_ones() as i32,
            (ORPHANS & !self.zeros).count_ones() as i32,
            self.multi & ORPHANS != 0,
        )
    }

    /// The shanten of seven pairs and thirteen orphans.
    #[inline]
    pub(super) fn other(&self) -> i32 {
        let (pairs, kinds, ok, op) = self.counts();
        (6 - pairs + (7 - kinds).max(0)).min(13 - ok - i32::from(op))
    }

    /// The shanten of a closed hand with standard distance `std`.
    #[inline]
    pub(super) fn shanten(&self, std: i32) -> i32 {
        self.other().min(std - 1)
    }

    /// The kinds whose draw lowers the seven-pairs or thirteen-orphans shanten below s.
    #[inline]
    pub(super) fn lowering(&self, s: i32) -> u64 {
        let (pairs, kinds, ok, op) = self.counts();
        let mut e = 0;
        if 6 - pairs + (6 - kinds).max(0) < s {
            e |= self.zeros;
        }
        if 5 - pairs + (7 - kinds).max(0) < s {
            e |= self.ones;
        }
        if 12 - ok - i32::from(op) < s {
            e |= self.zeros & ORPHANS;
        }
        if 12 - ok < s {
            e |= self.ones & ORPHANS;
        }
        e
    }
}

/// The unseen counts as bit planes (bit k of plane p: bit p of unseen[k]) for masked sums by popcount.
#[inline]
pub(super) fn planes(unseen: &[u8; 34]) -> [u64; 3] {
    std::array::from_fn(|p| (0..34).fold(0, |m, k| m | u64::from(unseen[k] >> p & 1) << k))
}

#[inline]
pub(super) fn plane_sum(mask: u64, pl: &[u64; 3]) -> i32 {
    ((mask & pl[0]).count_ones()
        + 2 * (mask & pl[1]).count_ones()
        + 4 * (mask & pl[2]).count_ones()) as i32
}
