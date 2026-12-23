//! Tiles: hand counts, red fives, the 37 discard slots, the thirteen orphans and kind masks.

/// Copies per kind (34 kinds) of a hand or of the unseen tiles.
pub type Counts = [u8; 34];

/// The kinds with a red copy (5m, 5p, 5s).
pub const FIVES: [usize; 3] = [4, 13, 22];

/// The 37 discard slots: kinds 0..33 (black copies), 34..36 the red 5m / 5p / 5s.
pub const SLOTS: usize = 37;

/// The kind of a discard slot.
#[inline]
pub fn slot_kind(s: usize) -> usize {
    if s < 34 { s } else { FIVES[s - 34] }
}

/// The terminals and honors (the thirteen orphans).
pub const YAOCHU: [usize; 13] = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];

/// The set bits of a mask in ascending order.
#[inline]
pub fn bits(mut m: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if m == 0 {
            return None;
        }
        let t = m.trailing_zeros() as usize;
        m &= m - 1;
        Some(t)
    })
}
