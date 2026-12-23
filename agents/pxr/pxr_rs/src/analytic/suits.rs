//! A suit's distances and what one more tile does to them, for every suit code of at most 14 tiles.

use std::sync::OnceLock;

use super::simd::{V, V16, W16, suit_v16};
use crate::rules::shanten::P5;

/// One suit code: its distances and, per lane, the kinds whose draw lowers it.
///
/// One more tile lowers each distance by 0 or 1, so a draw passes a budget b iff base is below b in some lane, or
/// equal to b in a lane the kind lowers.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(super) struct Suit {
    pub(super) base: V16,
    /// Per lane, the kinds (bit j) whose draw lowers it.
    pub(super) steps: W16,
    /// The lanes that some draw lowers.
    pub(super) lanes: u16,
    /// The kinds held fewer than 4 times.
    kinds: u16,
    tiles: u8,
}

impl Suit {
    fn new(g: usize, code: usize) -> Self {
        let n = if g < 3 { 9 } else { 7 };
        let base = suit_v16(g, code);
        let (mut steps, mut kinds) = ([0u16; 16], 0);
        for j in (0..n).filter(|&j| code / P5[j] % 5 < 4) {
            kinds |= 1 << j;
            let plus = suit_v16(g, code + P5[j]);
            for l in 0..16 {
                debug_assert!(plus[l] >= base[l] || plus[l] + 1 == base[l]);
                steps[l] |= u16::from(plus[l] < base[l]) << j;
            }
        }
        let lanes = (0..16).fold(0, |m, l| m | u16::from(steps[l] != 0) << l);
        Suit {
            base,
            steps,
            lanes,
            kinds,
            tiles: tiles(code) as u8,
        }
    }

    /// Whether two more tiles may go beyond the codes of the table.
    #[inline]
    pub(super) fn full(&self) -> bool {
        usize::from(self.tiles) > TILES - 2
    }

    /// The kinds (bit j) whose draw gets a lane below the budget b (`budget_rev`).
    #[inline]
    pub(super) fn lowering(&self, b: V) -> u64 {
        let base = V::load(&self.base);
        if base.lt_mask(b) != 0 {
            return u64::from(self.kinds);
        }
        let eq = base.eq(b).wide();
        u64::from((0..16).fold(0, |m, l| m | eq[l] & self.steps[l]))
    }
}

/// The codes of a number suit by their high four digits (one block each) and, within a block, their low five, the
/// low codes in the order of their tiles: a block ends where the suit would hold more than 14.
struct Table {
    start: Vec<u32>,
    place: Vec<u32>,
    num: Vec<Suit>,
    honor: Vec<Suit>,
}

/// Values of the low five digits of a number suit's code.
const LOW: usize = P5[5];
const TILES: usize = 14;

fn tiles(mut code: usize) -> usize {
    let mut n = 0;
    while code > 0 {
        n += code % 5;
        code /= 5;
    }
    n
}

fn table() -> &'static Table {
    static T: OnceLock<Table> = OnceLock::new();
    T.get_or_init(|| {
        let mut low: Vec<usize> = (0..LOW).collect();
        low.sort_by_key(|&c| tiles(c));
        let mut place = vec![0; LOW];
        low.iter()
            .enumerate()
            .for_each(|(i, &c)| place[c] = i as u32);
        let (mut start, mut num) = (Vec::with_capacity(P5[4]), Vec::new());
        for high in 0..P5[4] {
            start.push(num.len() as u32);
            let held = tiles(high);
            let fits = low.iter().take_while(|&&c| held + tiles(c) <= TILES);
            num.extend(fits.map(|&c| Suit::new(0, high * LOW + c)));
        }
        let honor = (0..P5[7])
            .map(|c| Suit::new(3, if tiles(c) <= TILES { c } else { 0 }))
            .collect();
        Table {
            start,
            place,
            num,
            honor,
        }
    })
}

/// Suit g (0..2 numbers, 3 honors) with counts `code` (base 5, at most 14 tiles).
#[inline]
pub(super) fn suit(g: usize, code: usize) -> &'static Suit {
    let t = table();
    if g == 3 {
        return &t.honor[code];
    }
    &t.num[(t.start[code / LOW] + t.place[code % LOW]) as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_code_is_in_its_place() {
        for code in (0..P5[9]).filter(|&c| tiles(c) <= TILES) {
            assert_eq!(suit(1, code).base, suit_v16(1, code), "{code}");
        }
    }
}
