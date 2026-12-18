// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `core/Meld.java`: Epsilon's interned meld value with its canonical id (the id is part of the encoder's
//! cache signatures, so the numbering must match Java exactly). riichienv-core's `types::Meld` carries physical tile
//! ids instead and has no canonical id, hence the port; [`Meld::riichienv_type`] maps the meld type across.
use crate::tile;
use riichienv_core::types::MeldType as RiichiMeldType;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MeldKind {
    Chi,
    Pon,
    Daiminkan,
    Ankan,
    Kakan,
}

impl MeldKind {
    pub const ALL: [MeldKind; 5] = [MeldKind::Chi, MeldKind::Pon, MeldKind::Daiminkan, MeldKind::Ankan, MeldKind::Kakan];
    pub fn ordinal(self) -> i32 {
        self as i32
    }
    pub fn name(self) -> &'static str {
        ["CHI", "PON", "DAIMINKAN", "ANKAN", "KAKAN"][self as usize]
    }
    pub fn tile_count(self) -> i32 {
        match self {
            MeldKind::Chi | MeldKind::Pon => 3,
            _ => 4,
        }
    }
    pub fn is_kan(self) -> bool {
        self.tile_count() == 4
    }
    pub fn preserves_menzen(self) -> bool {
        self == MeldKind::Ankan
    }
    pub fn called_from_discard(self) -> bool {
        matches!(self, MeldKind::Chi | MeldKind::Pon | MeldKind::Daiminkan)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RelativeSource {
    None,
    Shimocha,
    Toimen,
    Kamicha,
}

impl RelativeSource {
    pub const ALL: [RelativeSource; 4] =
        [RelativeSource::None, RelativeSource::Shimocha, RelativeSource::Toimen, RelativeSource::Kamicha];
    pub fn ordinal(self) -> i32 {
        self as i32
    }
    pub fn name(self) -> &'static str {
        ["NONE", "SHIMOCHA", "TOIMEN", "KAMICHA"][self as usize]
    }
    pub fn player_offset(self) -> i32 {
        [-1, 1, 2, 3][self as usize]
    }
    pub fn from_player_offset(offset: i32) -> Result<RelativeSource, String> {
        match offset {
            1 => Ok(RelativeSource::Shimocha),
            2 => Ok(RelativeSource::Toimen),
            3 => Ok(RelativeSource::Kamicha),
            _ => Err(format!("playerOffset out of range: {offset}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AkaSource {
    None,
    CalledTile,
    ConsumedHandTile,
    AddedKanTile,
}

impl AkaSource {
    pub const ALL: [AkaSource; 4] =
        [AkaSource::None, AkaSource::CalledTile, AkaSource::ConsumedHandTile, AkaSource::AddedKanTile];
    pub fn ordinal(self) -> i32 {
        self as i32
    }
    pub fn name(self) -> &'static str {
        ["NONE", "CALLED_TILE", "CONSUMED_HAND_TILE", "ADDED_KAN_TILE"][self as usize]
    }
    pub fn for_call(called_tile_is_aka: bool, consumed_hand_tile_is_aka: bool) -> Result<AkaSource, String> {
        if called_tile_is_aka && consumed_hand_tile_is_aka {
            return Err("a meld cannot contain two red fives".into());
        }
        Ok(if called_tile_is_aka {
            AkaSource::CalledTile
        } else if consumed_hand_tile_is_aka {
            AkaSource::ConsumedHandTile
        } else {
            AkaSource::None
        })
    }
}

const CHI_CALLED_POSITION_COUNT: i32 = 3;
const RELATIVE_SOURCE_COUNT: i32 = 4;
const AKA_SOURCE_COUNT: i32 = 4;
const CANONICAL_TABLE_SIZE: usize = 5 * tile::NUM_TILE_TYPES * 4 * 3 * 4;
const OPEN_SOURCES: [RelativeSource; 3] = [RelativeSource::Shimocha, RelativeSource::Toimen, RelativeSource::Kamicha];

/// An interned meld: two melds are equal iff their canonical ids are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Meld {
    kind: MeldKind,
    base_tile_type: i32,
    called_tile_type: i32,
    relative_source: RelativeSource,
    aka_source: AkaSource,
    canonical_index: i32,
}

fn canonical_index(kind: MeldKind, base: i32, called: i32, rel: RelativeSource, aka: AkaSource) -> i32 {
    let called_position = if kind == MeldKind::Chi { called - base } else { 0 };
    ((((kind.ordinal() * tile::NUM_TILE_TYPES as i32 + base) * RELATIVE_SOURCE_COUNT + rel.ordinal())
        * CHI_CALLED_POSITION_COUNT
        + called_position)
        * AKA_SOURCE_COUNT)
        + aka.ordinal()
}

fn table() -> &'static Vec<Option<Meld>> {
    static TABLE: OnceLock<Vec<Option<Meld>>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut melds: Vec<Option<Meld>> = vec![None; CANONICAL_TABLE_SIZE];
        let mut register = |kind, base, called, rel, aka| {
            let m = Meld::raw(kind, base, called, rel, aka);
            melds[m.canonical_index as usize] = Some(m);
        };
        // registerChiMelds
        for suit in 0..3 {
            let suit_base = suit * 9;
            for start in 0..7 {
                let seq_base = suit_base + start;
                let contains_five = start <= 4 && start + 2 >= 4;
                for pos in 0..CHI_CALLED_POSITION_COUNT {
                    let called = seq_base + pos;
                    register(MeldKind::Chi, seq_base, called, RelativeSource::Kamicha, AkaSource::None);
                    if tile::can_be_aka(called) {
                        register(MeldKind::Chi, seq_base, called, RelativeSource::Kamicha, AkaSource::CalledTile);
                    } else if contains_five {
                        register(MeldKind::Chi, seq_base, called, RelativeSource::Kamicha, AkaSource::ConsumedHandTile);
                    }
                }
            }
        }
        // registerTripletMelds
        for t in 0..tile::NUM_TILE_TYPES as i32 {
            register(MeldKind::Ankan, t, -1, RelativeSource::None, AkaSource::None);
            if tile::can_be_aka(t) {
                register(MeldKind::Ankan, t, -1, RelativeSource::None, AkaSource::ConsumedHandTile);
            }
            for source in OPEN_SOURCES {
                let mut open = |aka| {
                    register(MeldKind::Pon, t, t, source, aka);
                    register(MeldKind::Daiminkan, t, t, source, aka);
                    register(MeldKind::Kakan, t, t, source, aka);
                };
                open(AkaSource::None);
                if tile::can_be_aka(t) {
                    open(AkaSource::CalledTile);
                    open(AkaSource::ConsumedHandTile);
                    register(MeldKind::Kakan, t, t, source, AkaSource::AddedKanTile);
                }
            }
        }
        melds
    })
}

fn require_chi_sequence(base: i32, called: i32) -> Result<(), String> {
    tile::require_valid_type(base, "CHI sequence base")?;
    tile::require_valid_type(called, "CHI called tile")?;
    if !tile::is_number_tile(base) || tile::number_of(base) > 6 {
        return Err(format!("CHI sequence base must be a suited 1-7 tile: {base}"));
    }
    let pos = called - base;
    if !(0..CHI_CALLED_POSITION_COUNT).contains(&pos) {
        return Err(format!("CHI called tile must be in the sequence: {called}"));
    }
    Ok(())
}

fn require_open_source(rel: RelativeSource) -> Result<(), String> {
    if rel == RelativeSource::None {
        Err("open meld requires another-player source".into())
    } else {
        Ok(())
    }
}

impl Meld {
    fn raw(kind: MeldKind, base: i32, called: i32, rel: RelativeSource, aka: AkaSource) -> Meld {
        Meld {
            kind,
            base_tile_type: base,
            called_tile_type: called,
            relative_source: rel,
            aka_source: aka,
            canonical_index: canonical_index(kind, base, called, rel, aka),
        }
    }

    fn canonical(kind: MeldKind, base: i32, called: i32, rel: RelativeSource, aka: AkaSource) -> Result<Meld, String> {
        let idx = canonical_index(kind, base, called, rel, aka);
        if idx >= 0 {
            if let Some(Some(m)) = table().get(idx as usize) {
                return Ok(*m);
            }
        }
        Err(format!(
            "illegal meld: type={} baseTileType={base} calledTileType={called} relativeSource={} akaSource={}",
            kind.name(),
            rel.name(),
            aka.name()
        ))
    }

    pub fn chi(sequence_base: i32, called: i32, aka: AkaSource) -> Result<Meld, String> {
        require_chi_sequence(sequence_base, called)?;
        Meld::canonical(MeldKind::Chi, sequence_base, called, RelativeSource::Kamicha, aka)
    }

    pub fn pon(tile_type: i32, rel: RelativeSource, aka: AkaSource) -> Result<Meld, String> {
        tile::require_valid_type(tile_type, "PON tile")?;
        require_open_source(rel)?;
        Meld::canonical(MeldKind::Pon, tile_type, tile_type, rel, aka)
    }

    pub fn daiminkan(tile_type: i32, rel: RelativeSource, aka: AkaSource) -> Result<Meld, String> {
        tile::require_valid_type(tile_type, "DAIMINKAN tile")?;
        require_open_source(rel)?;
        Meld::canonical(MeldKind::Daiminkan, tile_type, tile_type, rel, aka)
    }

    pub fn ankan(tile_type: i32, contains_aka_tile: bool) -> Result<Meld, String> {
        tile::require_valid_type(tile_type, "ANKAN tile")?;
        let aka = if contains_aka_tile { AkaSource::ConsumedHandTile } else { AkaSource::None };
        Meld::canonical(MeldKind::Ankan, tile_type, -1, RelativeSource::None, aka)
    }

    pub fn kakan(pon: &Meld, added_tile_is_aka: bool) -> Result<Meld, String> {
        if pon.kind != MeldKind::Pon {
            return Err("KAKAN requires a PON meld".into());
        }
        if added_tile_is_aka && pon.contains_aka_tile() {
            return Err("KAKAN cannot contain two red fives".into());
        }
        let aka = if added_tile_is_aka { AkaSource::AddedKanTile } else { pon.aka_source };
        Meld::canonical(MeldKind::Kakan, pon.base_tile_type, pon.called_tile_type, pon.relative_source, aka)
    }

    pub fn kind(&self) -> MeldKind {
        self.kind
    }
    pub fn relative_source(&self) -> RelativeSource {
        self.relative_source
    }
    pub fn aka_source(&self) -> AkaSource {
        self.aka_source
    }
    pub fn base_tile_type(&self) -> i32 {
        self.base_tile_type
    }
    pub fn called_tile_type(&self) -> i32 {
        self.called_tile_type
    }
    pub fn tile_at(&self, index: i32) -> Result<i32, String> {
        if index < 0 || index >= self.kind.tile_count() {
            return Err(format!("index={index} size={}", self.kind.tile_count()));
        }
        Ok(if self.kind == MeldKind::Chi { self.base_tile_type + index } else { self.base_tile_type })
    }
    pub fn tile_type_mask(&self) -> u64 {
        if self.kind == MeldKind::Chi {
            0b111u64 << self.base_tile_type
        } else {
            1u64 << self.base_tile_type
        }
    }
    pub fn aka_tile_type(&self) -> i32 {
        if self.contains_aka_tile() {
            tile::M5 + tile::suit_of(self.base_tile_type) * tile::TILE_TYPES_PER_SUIT
        } else {
            -1
        }
    }
    pub fn contains_aka_tile(&self) -> bool {
        self.aka_source != AkaSource::None
    }
    pub fn consumed_hand_tile_is_aka(&self) -> bool {
        self.aka_source == AkaSource::ConsumedHandTile
    }
    pub fn added_tile_is_aka(&self) -> bool {
        self.aka_source == AkaSource::AddedKanTile
    }
    /// `isKakanUpgradeOf` (package-private in Java; used by `Hand::replace_pon_with_kakan`).
    pub fn is_kakan_upgrade_of(&self, pon: &Meld) -> bool {
        if self.kind != MeldKind::Kakan
            || pon.kind != MeldKind::Pon
            || self.base_tile_type != pon.base_tile_type
            || self.relative_source != pon.relative_source
        {
            return false;
        }
        if self.aka_source == AkaSource::AddedKanTile {
            return pon.aka_source == AkaSource::None;
        }
        self.aka_source == pon.aka_source
    }
    pub fn preserves_menzen(&self) -> bool {
        self.kind.preserves_menzen()
    }
    pub fn is_called_from_discard(&self) -> bool {
        self.kind.called_from_discard()
    }
    pub fn is_kan(&self) -> bool {
        self.kind.is_kan()
    }
    pub fn size(&self) -> i32 {
        self.kind.tile_count()
    }
    pub fn canonical_id(&self) -> i32 {
        self.canonical_index
    }
    pub fn from_canonical_id(id: i32) -> Result<Meld, String> {
        if id < 0 || id as usize >= CANONICAL_TABLE_SIZE {
            return Err(format!("canonical meld ID out of range: {id}"));
        }
        table()[id as usize].ok_or_else(|| format!("unused canonical meld ID: {id}"))
    }
    /// riichienv-core's meld type for this meld (CHI/PON/DAIMINKAN/ANKAN/KAKAN map one to one).
    pub fn riichienv_type(&self) -> RiichiMeldType {
        match self.kind {
            MeldKind::Chi => RiichiMeldType::Chi,
            MeldKind::Pon => RiichiMeldType::Pon,
            MeldKind::Daiminkan => RiichiMeldType::Daiminkan,
            MeldKind::Ankan => RiichiMeldType::Ankan,
            MeldKind::Kakan => RiichiMeldType::Kakan,
        }
    }
}

impl std::fmt::Display for Meld {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}[", self.kind.name())?;
        for i in 0..self.kind.tile_count() {
            if i > 0 {
                write!(f, ",")?;
            }
            write!(f, "{}", tile::name_of(self.tile_at(i).unwrap()))?;
        }
        write!(f, "]")
    }
}
