//! Melds: their types (codes 0 chi, 1 pon, 2 daiminkan, 3 ankan, 4 kakan) and the scorer's form (type, lowest kind).

/// Meld types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeldKind {
    Chi,
    Pon,
    Daiminkan,
    Ankan,
    Kakan,
}

/// One meld: its type and its lowest kind.
#[derive(Clone, Copy, Debug)]
pub struct Meld {
    pub kind: MeldKind,
    pub base: u8,
}

impl Meld {
    pub fn is_kan(self) -> bool {
        !matches!(self.kind, MeldKind::Chi | MeldKind::Pon)
    }

    /// Copies of each kind (kind, count) the meld holds.
    pub fn tiles(self) -> [(u8, u8); 3] {
        match self.kind {
            MeldKind::Chi => [(self.base, 1), (self.base + 1, 1), (self.base + 2, 1)],
            MeldKind::Pon => [(self.base, 3), (0, 0), (0, 0)],
            _ => [(self.base, 4), (0, 0), (0, 0)],
        }
    }
}

/// The meld types by code.
const MELD_KINDS: [MeldKind; 5] = [
    MeldKind::Chi,
    MeldKind::Pon,
    MeldKind::Daiminkan,
    MeldKind::Ankan,
    MeldKind::Kakan,
];

/// Melds as (type, tiles (kind, red)).
pub type Melds = [(MeldKind, Vec<(u8, bool)>)];

/// The meld type of a code (None: not 0..4).
#[inline]
pub fn meld_kind(code: u8) -> Option<MeldKind> {
    MELD_KINDS.get(code as usize).copied()
}
