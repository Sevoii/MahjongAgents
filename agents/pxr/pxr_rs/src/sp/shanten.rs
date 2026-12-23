//! Shanten with one tile added or removed, and the `facts_packed` cache of hand
//! facts (a shanten and a tile mask per hand).
//!
//! `HandShanten` (yamawake: from its patched riichienv-core) is pxr's own
//! `rules::shanten::HandShanten` in this port, for a hand that makes tiles / 3
//! sets: its values equal riichienv's `calc_shanten_from_counts` (tested below).

use std::cell::RefCell;

use crate::sp::dp::Counts;
use crate::sp::hash::pack;

/// A hand's shanten with one tile added or removed (pxr's `rules::shanten::HandShanten`, the sets taken from the
/// hand's size as riichienv's `calc_shanten_from_counts` takes them).
pub struct HandShanten(crate::rules::shanten::HandShanten);

impl HandShanten {
    pub fn new(hand: &Counts) -> Self {
        let n: usize = hand.iter().map(|&c| usize::from(c)).sum();
        HandShanten(crate::rules::shanten::HandShanten::new(hand, n / 3))
    }

    pub fn shanten(&self) -> i8 {
        self.0.shanten()
    }

    pub fn plus(&self, t: usize) -> i8 {
        self.0.plus(t)
    }

    pub fn minus(&self, t: usize) -> i8 {
        self.0.minus(t)
    }

    pub fn lowering_draws(&self, probe: u64) -> u64 {
        self.0.lowering_draws(probe)
    }

    pub fn keeping_discards(&self) -> u64 {
        self.0.keeping_discards()
    }
}

/// The kinds of hand facts `facts_packed` keeps: a shanten and a tile mask, each a
/// pure function of the counts alone.
#[derive(Clone, Copy)]
pub enum Facts {
    /// `keeping`.
    Keeping,
    /// The DP's improving draws (`dp::effective`).
    DpImproving,
    /// suzume' ukeire draws (`suzume::ukeire`).
    Improving,
}

/// Entries per kind of a thread's table (as a power of two). Small on purpose:
/// most misses are hands never seen before, not hands pushed out (no limit at
/// all gave the same hit rate), so a bigger table only reads memory further
/// away (2^12 was the fastest on an Apple M4 Pro and an AMD EPYC 4564P, by
/// about 1% over 2^14; 2^19 clearly slower).
const FACTS_BITS: u32 = 12;

/// A key no hand has (`pack` fills 102 bits).
const EMPTY: u128 = u128::MAX;

/// One direct-mapped slot: a colliding hand replaces what it finds there, so
/// the table has a fixed size and is never cleared.
#[derive(Clone, Copy)]
struct Slot {
    key: u128,
    mask: u64,
    shanten: i8,
}

thread_local! {
    static FACTS: RefCell<[Box<[Slot]>; 3]> = RefCell::new(std::array::from_fn(|_| {
        vec![Slot { key: EMPTY, mask: 0, shanten: 0 }; 1 << FACTS_BITS].into_boxed_slice()
    }));
}

/// The slot of `key` (the same in every kind's table).
#[inline]
fn slot_of(key: u128) -> usize {
    // Both halves through a multiply: hands a few tiles apart (one decision's) spread like random keys. Folding
    // the halves first (`lo.rotate_left(5) ^ hi`) maps tile types 23 apart onto the same bits, so such hands
    // shared slots (12% of one decision's keys at 2^16 slots, a random hash 0.3%).
    let mixed = (key as u64 ^ ((key >> 64) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (mixed >> (64 - FACTS_BITS)) as usize
}

/// What `kind`'s table holds for `key`, if its slot holds that key (no
/// computing on a miss).
#[inline]
pub fn facts_peek(kind: Facts, key: u128) -> Option<(i8, u64)> {
    FACTS.with_borrow(|m| {
        let s = &m[kind as usize][slot_of(key)];
        (s.key == key).then_some((s.shanten, s.mask))
    })
}

/// `f(hand)`, kept per thread under `kind` (exact: `f` must depend on the
/// counts alone; a slot holds its whole key). `key`: the hand's `hash::pack`.
#[inline]
pub fn facts_packed(kind: Facts, key: u128, hand: &Counts, f: impl FnOnce(&Counts) -> (i8, u64)) -> (i8, u64) {
    let k = kind as usize;
    let i = slot_of(key);
    let hit = FACTS.with_borrow(|m| {
        let s = &m[k][i];
        (s.key == key).then_some((s.shanten, s.mask))
    });
    if let Some(v) = hit {
        return v;
    }
    let v = f(hand);
    FACTS.with_borrow_mut(|m| m[k][i] = Slot { key, mask: v.1, shanten: v.0 });
    v
}

/// The shanten of a 3n+2 hand and the held tile types whose discard keeps
/// it (bit `d`), kept per thread.
pub fn keeping(hand: &Counts) -> (i8, u64) {
    keeping_packed(pack(hand), hand)
}

/// `keeping` with the hand already packed (`hash::pack`).
pub fn keeping_packed(key: u128, hand: &Counts) -> (i8, u64) {
    facts_packed(Facts::Keeping, key, hand, |hand| {
        let hs = HandShanten::new(hand);
        (hs.shanten(), hs.keeping_discards())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use riichienv_core::shanten::calc_shanten_from_counts;

    fn reference(c: &Counts) -> i8 {
        let n: u8 = c.iter().sum();
        calc_shanten_from_counts(c, n / 3)
    }

    /// Every hand size a seat holds (1..=14 tiles), random hands plus
    /// chiitoitsu- and kokushi-heavy ones: `shanten`, and `plus` on 3n+1 and
    /// `minus` on 3n+2 hands, equal riichienv's value for the changed hand.
    #[test]
    fn matches_riichienv() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n as u64) as usize
        };
        let orphans = [0usize, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];
        for round in 0..60_000 {
            let n_tiles = [14, 13, 11, 10, 8, 7, 5, 4, 2, 1][round % 10];
            let mut c = [0u8; 34];
            let mut placed = 0;
            while placed < n_tiles {
                let t = match round % 3 {
                    0 => next(34),
                    1 => orphans[next(13)],
                    _ => next(9) + 9 * next(2),
                };
                if c[t] < 4 && (round % 7 != 0 || c[t] < 2) {
                    c[t] += 1;
                    placed += 1;
                }
            }
            let hs = HandShanten::new(&c);
            assert_eq!(hs.shanten(), reference(&c), "{c:?}");
            let base = hs.shanten();
            // pxr's HandShanten keeps the hand's sets: a tile goes onto a 3n+1 hand and off a 3n+2 one (the sizes
            // the DP asks about; yamawake's counted the sets again, as riichienv does, also on 3n+2 -> 3n+3)
            if n_tiles % 3 == 1 {
                let slow = (0..34).filter(|&t| c[t] < 4 && hs.plus(t) < base).fold(0u64, |m, t| m | 1 << t);
                assert_eq!(hs.lowering_draws((1u64 << 34) - 1), slow, "{c:?}");
            }
            if n_tiles % 3 == 2 {
                let slow = (0..34).filter(|&t| c[t] > 0 && hs.minus(t) == base).fold(0u64, |m, t| m | 1 << t);
                assert_eq!(hs.keeping_discards(), slow, "{c:?}");
            }
            for t in 0..34 {
                if c[t] < 4 && n_tiles % 3 == 1 {
                    let mut d = c;
                    d[t] += 1;
                    assert_eq!(hs.plus(t), reference(&d), "{c:?} + {t}");
                }
                if c[t] > 0 && n_tiles % 3 == 2 {
                    let mut d = c;
                    d[t] -= 1;
                    assert_eq!(hs.minus(t), reference(&d), "{c:?} - {t}");
                }
            }
        }
    }
}
