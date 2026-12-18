// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `core/Action.java`: the network's action space (372 codes). `to_index()` is the output-column order of the
//! policy head, so the encoding below must stay identical to Java; it has no riichienv-core counterpart
//! (riichienv-core's `Action` uses a different, mjai-shaped encoding).
use crate::tile;
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Group {
    Dahai,
    Meld,
    Kan,
    Riichi,
    Tsumo,
    Ron,
    Pass,
    Kyushu,
}

impl Group {
    pub fn name(self) -> &'static str {
        ["DAHAI", "MELD", "KAN", "RIICHI", "TSUMO", "RON", "PASS", "KYUSHU"][self as usize]
    }
    pub fn is_response(self) -> bool {
        matches!(self, Group::Meld | Group::Ron | Group::Pass)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ActionType {
    Dahai,
    Chi,
    Pon,
    Daiminkan,
    Ankan,
    Kakan,
    RiichiDahai,
    TsumoAgari,
    RonAgari,
    Pass,
    KyushuKyuhai,
}

impl ActionType {
    pub fn name(self) -> &'static str {
        [
            "DAHAI",
            "CHI",
            "PON",
            "DAIMINKAN",
            "ANKAN",
            "KAKAN",
            "RIICHI_DAHAI",
            "TSUMO_AGARI",
            "RON_AGARI",
            "PASS",
            "KYUSHU_KYUHAI",
        ][self as usize]
    }
    pub fn group(self) -> Group {
        use ActionType::*;
        match self {
            Dahai => Group::Dahai,
            Chi | Pon | Daiminkan => Group::Meld,
            Ankan | Kakan => Group::Kan,
            RiichiDahai => Group::Riichi,
            TsumoAgari => Group::Tsumo,
            RonAgari => Group::Ron,
            Pass => Group::Pass,
            KyushuKyuhai => Group::Kyushu,
        }
    }
    pub fn is_response(self) -> bool {
        self.group().is_response()
    }
    pub fn is_call(self) -> bool {
        self.group() == Group::Meld
    }
    pub fn is_kan(self) -> bool {
        matches!(self, ActionType::Daiminkan | ActionType::Ankan | ActionType::Kakan)
    }
    pub fn is_turn_kan(self) -> bool {
        self.group() == Group::Kan
    }
    pub fn requires_tile_selection(self) -> bool {
        matches!(self, ActionType::Dahai | ActionType::Chi | ActionType::Pon | ActionType::RiichiDahai)
    }
    pub fn creates_meld(self) -> bool {
        self.is_call() || self.is_turn_kan()
    }
    pub fn interrupts_ippatsu(self) -> bool {
        self.creates_meld()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TileSelection {
    NotApplicable,
    NonAka,
    Aka,
    Tsumogiri,
    TsumogiriAka,
}

impl TileSelection {
    pub const ALL: [TileSelection; 5] = [
        TileSelection::NotApplicable,
        TileSelection::NonAka,
        TileSelection::Aka,
        TileSelection::Tsumogiri,
        TileSelection::TsumogiriAka,
    ];
    pub fn name(self) -> &'static str {
        ["NOT_APPLICABLE", "NON_AKA", "AKA", "TSUMOGIRI", "TSUMOGIRI_AKA"][self as usize]
    }
    pub fn uses_aka_tile_from_hand(self) -> bool {
        matches!(self, TileSelection::Aka | TileSelection::TsumogiriAka)
    }
    pub fn is_tsumogiri(self) -> bool {
        matches!(self, TileSelection::Tsumogiri | TileSelection::TsumogiriAka)
    }
    pub fn for_discard(uses_aka_tile_from_hand: bool, is_tsumogiri: bool) -> TileSelection {
        match (is_tsumogiri, uses_aka_tile_from_hand) {
            (true, true) => TileSelection::TsumogiriAka,
            (true, false) => TileSelection::Tsumogiri,
            (false, true) => TileSelection::Aka,
            (false, false) => TileSelection::NonAka,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MeldAkaTileInclusion {
    NotApplicable,
    None,
    Guaranteed,
    DependsOnCalledTile,
}

impl MeldAkaTileInclusion {
    pub fn name(self) -> &'static str {
        ["NOT_APPLICABLE", "NONE", "GUARANTEED", "DEPENDS_ON_CALLED_TILE"][self as usize]
    }
    pub fn is_guaranteed(self) -> bool {
        self == MeldAkaTileInclusion::Guaranteed
    }
    pub fn may_contain_aka_tile(self) -> bool {
        matches!(self, MeldAkaTileInclusion::Guaranteed | MeldAkaTileInclusion::DependsOnCalledTile)
    }
    fn resolve(self, called_tile_is_aka: bool) -> Result<bool, String> {
        match self {
            MeldAkaTileInclusion::None => Ok(false),
            MeldAkaTileInclusion::Guaranteed => Ok(true),
            MeldAkaTileInclusion::DependsOnCalledTile => Ok(called_tile_is_aka),
            MeldAkaTileInclusion::NotApplicable => Err("Action does not create a meld".into()),
        }
    }
}

pub const DISCARD_IDENTITY_COUNT: i32 = 74;
pub const ACTION_SPACE_SIZE: i32 = DISCARD_IDENTITY_COUNT + 81 + 37 + 102 + DISCARD_IDENTITY_COUNT + 4;

const OFF_DAHAI: i32 = 0;
const OFF_DAHAI_TSUMOGIRI: i32 = 34;
const OFF_DAHAI_AKA: i32 = 68;
const OFF_DAHAI_TSUMOGIRI_AKA: i32 = 71;
const OFF_CHI: i32 = 74;
const OFF_CHI_AKA: i32 = 137;
const OFF_PON: i32 = 155;
const OFF_PON_AKA: i32 = 189;
const OFF_DAIMINKAN: i32 = 192;
const OFF_ANKAN: i32 = 226;
const OFF_KAKAN: i32 = 260;
const OFF_RIICHI: i32 = 294;
const OFF_RIICHI_TSUMOGIRI: i32 = 328;
const OFF_RIICHI_AKA: i32 = 362;
const OFF_RIICHI_TSUMOGIRI_AKA: i32 = 365;
const OFF_TSUMO: i32 = 368;
const OFF_RON: i32 = 369;
const OFF_PASS: i32 = 370;
const OFF_KYUSHU_KYUHAI: i32 = 371;

type Res<T> = Result<T, String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Action {
    action_type: ActionType,
    tile_type: i32,
    chi_tile_types: Option<[i32; 3]>,
    tile_selection: TileSelection,
    meld_aka_tile_inclusion: MeldAkaTileInclusion,
    action_index: i32,
}

fn cache() -> &'static Vec<Action> {
    static CACHE: OnceLock<Vec<Action>> = OnceLock::new();
    CACHE.get_or_init(|| (0..ACTION_SPACE_SIZE).map(|i| Action::decode_uncached(i).expect("valid action index")).collect())
}

impl Action {
    fn new(action_type: ActionType, tile_type: i32, chi: Option<[i32; 3]>, sel: TileSelection) -> Res<Action> {
        if (action_type == ActionType::Chi) != chi.is_some() {
            return Err(format!("CHI alone must carry chi tile types: {}", action_type.name()));
        }
        if action_type.requires_tile_selection() == (sel == TileSelection::NotApplicable) {
            return Err(format!("Tile selection does not match action type: {} / {}", action_type.name(), sel.name()));
        }
        let incl = classify_meld_aka_tile_inclusion(action_type, tile_type, sel);
        let mut a = Action {
            action_type,
            tile_type,
            chi_tile_types: chi,
            tile_selection: sel,
            meld_aka_tile_inclusion: incl,
            action_index: 0,
        };
        a.action_index = a.compute_index()?;
        Ok(a)
    }

    pub fn dahai(tile_type: i32, sel: TileSelection) -> Res<Action> {
        Action::from_index(dahai_index(tile_type, sel)?)
    }
    /// `Action.dahai(tileType, usesAkaTileFromHand, isTsumogiri)`.
    pub fn dahai_flags(tile_type: i32, uses_aka: bool, tsumogiri: bool) -> Res<Action> {
        Action::dahai(tile_type, TileSelection::for_discard(uses_aka, tsumogiri))
    }
    pub fn riichi_dahai(tile_type: i32, sel: TileSelection) -> Res<Action> {
        Action::from_index(riichi_dahai_index(tile_type, sel)?)
    }
    pub fn riichi_dahai_flags(tile_type: i32, uses_aka: bool, tsumogiri: bool) -> Res<Action> {
        Action::riichi_dahai(tile_type, TileSelection::for_discard(uses_aka, tsumogiri))
    }
    pub fn chi(chi_tile_types: [i32; 3], called: i32, consume_aka_from_hand: bool) -> Res<Action> {
        let n = normalize_chi_tile_types(chi_tile_types, called)?;
        let idx = if consume_aka_from_hand {
            OFF_CHI_AKA + encode_chi_index_aka(n[0], called - n[0])?
        } else {
            OFF_CHI + encode_chi_index(n[0], called - n[0])
        };
        Action::from_index(idx)
    }
    pub fn chi_sequence(sequence_base: i32, called: i32, consume_aka_from_hand: bool) -> Res<Action> {
        require_chi_sequence(sequence_base, called)?;
        let pos = called - sequence_base;
        let idx = if consume_aka_from_hand {
            OFF_CHI_AKA + encode_chi_index_aka(sequence_base, pos)?
        } else {
            OFF_CHI + encode_chi_index(sequence_base, pos)
        };
        Action::from_index(idx)
    }
    pub fn pon(tile_type: i32, consume_aka_from_hand: bool) -> Res<Action> {
        Action::from_index(pon_index(tile_type, consume_aka_from_hand)?)
    }
    pub fn daiminkan(tile_type: i32) -> Res<Action> {
        Action::from_index(kan_index(ActionType::Daiminkan, tile_type)?)
    }
    pub fn ankan(tile_type: i32) -> Res<Action> {
        Action::from_index(kan_index(ActionType::Ankan, tile_type)?)
    }
    pub fn kakan(tile_type: i32) -> Res<Action> {
        Action::from_index(kan_index(ActionType::Kakan, tile_type)?)
    }
    pub fn tsumo_agari() -> Action {
        cache()[OFF_TSUMO as usize]
    }
    pub fn ron_agari() -> Action {
        cache()[OFF_RON as usize]
    }
    pub fn pass() -> Action {
        cache()[OFF_PASS as usize]
    }
    pub fn kyushu_kyuhai() -> Action {
        cache()[OFF_KYUSHU_KYUHAI as usize]
    }

    pub fn action_type(&self) -> ActionType {
        self.action_type
    }
    pub fn tile_type(&self) -> i32 {
        self.tile_type
    }
    pub fn chi_tile_types(&self) -> Res<[i32; 3]> {
        self.chi_tile_types.ok_or_else(|| format!("Only CHI carries chi tile types: {}", self.action_type.name()))
    }
    pub fn chi_sequence_base_tile_type(&self) -> Res<i32> {
        self.chi_tile_types
            .map(|c| c[0])
            .ok_or_else(|| format!("Only CHI carries a sequence: {}", self.action_type.name()))
    }
    pub fn tile_selection(&self) -> TileSelection {
        self.tile_selection
    }
    pub fn meld_aka_tile_inclusion(&self) -> MeldAkaTileInclusion {
        self.meld_aka_tile_inclusion
    }
    pub fn meld_aka_tile_inclusion_of_index(action_index: i32) -> Res<MeldAkaTileInclusion> {
        Ok(Action::from_index(action_index)?.meld_aka_tile_inclusion)
    }
    pub fn resulting_meld_contains_aka_tile(&self, called_tile_is_aka: bool) -> Res<bool> {
        self.meld_aka_tile_inclusion.resolve(called_tile_is_aka)
    }
    pub fn uses_aka_tile_from_hand(&self) -> bool {
        self.tile_selection.uses_aka_tile_from_hand()
    }
    pub fn is_tsumogiri(&self) -> bool {
        self.tile_selection.is_tsumogiri()
    }
    pub fn discard_identity_index(&self) -> i32 {
        match self.action_type {
            ActionType::Dahai | ActionType::RiichiDahai => dahai_index(self.tile_type, self.tile_selection).unwrap_or(-1),
            _ => -1,
        }
    }
    pub fn to_index(&self) -> i32 {
        self.action_index
    }

    fn compute_index(&self) -> Res<i32> {
        Ok(match self.action_type {
            ActionType::Dahai => dahai_index(self.tile_type, self.tile_selection)?,
            ActionType::Chi => {
                let c = self.chi_tile_types.unwrap();
                if self.tile_selection.uses_aka_tile_from_hand() {
                    OFF_CHI_AKA + encode_chi_index_aka(c[0], self.tile_type - c[0])?
                } else {
                    OFF_CHI + encode_chi_index(c[0], self.tile_type - c[0])
                }
            }
            ActionType::Pon => pon_index(self.tile_type, self.tile_selection.uses_aka_tile_from_hand())?,
            ActionType::Daiminkan | ActionType::Ankan | ActionType::Kakan => kan_index(self.action_type, self.tile_type)?,
            ActionType::RiichiDahai => riichi_dahai_index(self.tile_type, self.tile_selection)?,
            ActionType::TsumoAgari => OFF_TSUMO,
            ActionType::RonAgari => OFF_RON,
            ActionType::Pass => OFF_PASS,
            ActionType::KyushuKyuhai => OFF_KYUSHU_KYUHAI,
        })
    }

    pub fn is_valid_index(action_index: i32) -> bool {
        (0..ACTION_SPACE_SIZE).contains(&action_index)
    }

    pub fn from_index(action_index: i32) -> Res<Action> {
        if !Action::is_valid_index(action_index) {
            return Err(format!("Invalid action index: {action_index}"));
        }
        Ok(cache()[action_index as usize])
    }

    fn decode_uncached(i: i32) -> Res<Action> {
        use ActionType as T;
        use TileSelection as S;
        let na = S::NotApplicable;
        if i < OFF_DAHAI_TSUMOGIRI {
            Action::new(T::Dahai, i - OFF_DAHAI, None, S::NonAka)
        } else if i < OFF_DAHAI_AKA {
            Action::new(T::Dahai, i - OFF_DAHAI_TSUMOGIRI, None, S::Tsumogiri)
        } else if i < OFF_DAHAI_TSUMOGIRI_AKA {
            Action::new(T::Dahai, aka_tile_type_from_index(i - OFF_DAHAI_AKA)?, None, S::Aka)
        } else if i < OFF_CHI {
            Action::new(T::Dahai, aka_tile_type_from_index(i - OFF_DAHAI_TSUMOGIRI_AKA)?, None, S::TsumogiriAka)
        } else if i < OFF_CHI_AKA {
            decode_chi_uncached(i - OFF_CHI, false)
        } else if i < OFF_PON {
            decode_chi_uncached(i - OFF_CHI_AKA, true)
        } else if i < OFF_PON_AKA {
            Action::new(T::Pon, i - OFF_PON, None, S::NonAka)
        } else if i < OFF_DAIMINKAN {
            Action::new(T::Pon, aka_tile_type_from_index(i - OFF_PON_AKA)?, None, S::Aka)
        } else if i < OFF_ANKAN {
            Action::new(T::Daiminkan, i - OFF_DAIMINKAN, None, na)
        } else if i < OFF_KAKAN {
            Action::new(T::Ankan, i - OFF_ANKAN, None, na)
        } else if i < OFF_RIICHI {
            Action::new(T::Kakan, i - OFF_KAKAN, None, na)
        } else if i < OFF_RIICHI_TSUMOGIRI {
            Action::new(T::RiichiDahai, i - OFF_RIICHI, None, S::NonAka)
        } else if i < OFF_RIICHI_AKA {
            Action::new(T::RiichiDahai, i - OFF_RIICHI_TSUMOGIRI, None, S::Tsumogiri)
        } else if i < OFF_RIICHI_TSUMOGIRI_AKA {
            Action::new(T::RiichiDahai, aka_tile_type_from_index(i - OFF_RIICHI_AKA)?, None, S::Aka)
        } else if i < OFF_TSUMO {
            Action::new(T::RiichiDahai, aka_tile_type_from_index(i - OFF_RIICHI_TSUMOGIRI_AKA)?, None, S::TsumogiriAka)
        } else if i == OFF_TSUMO {
            Action::new(T::TsumoAgari, -1, None, na)
        } else if i == OFF_RON {
            Action::new(T::RonAgari, -1, None, na)
        } else if i == OFF_PASS {
            Action::new(T::Pass, -1, None, na)
        } else {
            Action::new(T::KyushuKyuhai, -1, None, na)
        }
    }
}

impl std::fmt::Display for Action {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let n = tile::name_of;
        let t = if self.tile_selection.is_tsumogiri() { ",T" } else { "" };
        match self.action_type {
            ActionType::Dahai => write!(f, "Dahai({}{})", n(self.tile_type), t),
            ActionType::Chi => {
                let c = self.chi_tile_types.unwrap();
                write!(f, "Chi({}{}{})", n(c[0]), n(c[1]), n(c[2]))
            }
            ActionType::Pon => write!(f, "Pon({})", n(self.tile_type)),
            ActionType::Daiminkan => write!(f, "Daiminkan({})", n(self.tile_type)),
            ActionType::Ankan => write!(f, "Ankan({})", n(self.tile_type)),
            ActionType::Kakan => write!(f, "Kakan({})", n(self.tile_type)),
            ActionType::RiichiDahai => write!(f, "RiichiDahai({}{})", n(self.tile_type), t),
            ActionType::TsumoAgari => write!(f, "TsumoAgari"),
            ActionType::RonAgari => write!(f, "RonAgari"),
            ActionType::Pass => write!(f, "Pass"),
            ActionType::KyushuKyuhai => write!(f, "KyushuKyuhai"),
        }
    }
}

fn dahai_index(tile_type: i32, sel: TileSelection) -> Res<i32> {
    tile::require_valid_type(tile_type, "DAHAI tile")?;
    match sel {
        TileSelection::NonAka => Ok(OFF_DAHAI + tile_type),
        TileSelection::Aka => Ok(OFF_DAHAI_AKA + aka_tile_type_index(tile_type)?),
        TileSelection::Tsumogiri => Ok(OFF_DAHAI_TSUMOGIRI + tile_type),
        TileSelection::TsumogiriAka => Ok(OFF_DAHAI_TSUMOGIRI_AKA + aka_tile_type_index(tile_type)?),
        TileSelection::NotApplicable => Err("DAHAI requires a tile selection".into()),
    }
}

fn riichi_dahai_index(tile_type: i32, sel: TileSelection) -> Res<i32> {
    tile::require_valid_type(tile_type, "RIICHI_DAHAI tile")?;
    match sel {
        TileSelection::NonAka => Ok(OFF_RIICHI + tile_type),
        TileSelection::Aka => Ok(OFF_RIICHI_AKA + aka_tile_type_index(tile_type)?),
        TileSelection::Tsumogiri => Ok(OFF_RIICHI_TSUMOGIRI + tile_type),
        TileSelection::TsumogiriAka => Ok(OFF_RIICHI_TSUMOGIRI_AKA + aka_tile_type_index(tile_type)?),
        TileSelection::NotApplicable => Err("RIICHI_DAHAI requires a tile selection".into()),
    }
}

fn pon_index(tile_type: i32, consume_aka: bool) -> Res<i32> {
    tile::require_valid_type(tile_type, "PON tile")?;
    Ok(if consume_aka { OFF_PON_AKA + aka_tile_type_index(tile_type)? } else { OFF_PON + tile_type })
}

fn kan_index(action_type: ActionType, tile_type: i32) -> Res<i32> {
    if !tile::is_valid_type(tile_type) {
        return Err(format!("{} tile must be in [0, 33]: {tile_type}", action_type.name()));
    }
    match action_type {
        ActionType::Daiminkan => Ok(OFF_DAIMINKAN + tile_type),
        ActionType::Ankan => Ok(OFF_ANKAN + tile_type),
        ActionType::Kakan => Ok(OFF_KAKAN + tile_type),
        _ => Err(format!("Not a kan action type: {}", action_type.name())),
    }
}

fn aka_tile_type_index(tile_type: i32) -> Res<i32> {
    match tile_type {
        tile::M5 => Ok(0),
        tile::P5 => Ok(1),
        tile::S5 => Ok(2),
        _ => Err(format!("Aka tile selection requires an aka-capable tile type: {tile_type}")),
    }
}

fn aka_tile_type_from_index(i: i32) -> Res<i32> {
    match i {
        0 => Ok(tile::M5),
        1 => Ok(tile::P5),
        2 => Ok(tile::S5),
        _ => Err(format!("Invalid aka tile type index: {i}")),
    }
}

fn normalize_chi_tile_types(c: [i32; 3], called: i32) -> Res<[i32; 3]> {
    tile::require_valid_type(called, "CHI calledTileType")?;
    for t in c {
        tile::require_valid_type(t, "CHI tileType")?;
    }
    let lowest = c[0].min(c[1].min(c[2]));
    let highest = c[0].max(c[1].max(c[2]));
    let middle = c[0] + c[1] + c[2] - lowest - highest;
    let is_seq = tile::is_number_tile(lowest) && tile::number_of(lowest) <= 6 && middle == lowest + 1 && highest == lowest + 2;
    if !is_seq {
        return Err("CHI tiles must be a same-suit sequence".into());
    }
    if called != lowest && called != middle && called != highest {
        return Err(format!("CHI calledTileType must be present in chiTileTypes: {called}"));
    }
    Ok([lowest, middle, highest])
}

fn require_chi_sequence(base: i32, called: i32) -> Res<()> {
    tile::require_valid_type(base, "CHI sequenceBaseTileType")?;
    tile::require_valid_type(called, "CHI calledTileType")?;
    if !tile::is_number_tile(base) || tile::number_of(base) > 6 {
        return Err(format!("CHI sequenceBaseTileType must start a same-suit sequence: {base}"));
    }
    let pos = called - base;
    if !(0..=2).contains(&pos) {
        return Err(format!("CHI calledTileType must be in the sequence: {called}"));
    }
    Ok(())
}

fn encode_chi_index(base: i32, called_position: i32) -> i32 {
    tile::suit_of(base) * 21 + tile::number_of(base) * 3 + called_position
}

fn encode_chi_index_aka(base: i32, called_position: i32) -> Res<i32> {
    let start = tile::number_of(base);
    let pattern = match (start, called_position) {
        (2, 0) => 0,
        (2, 1) => 1,
        (3, 0) => 2,
        (3, 2) => 3,
        (4, 1) => 4,
        (4, 2) => 5,
        _ => {
            return Err(format!(
                "Aka CHI must consume the red five from hand: sequenceBaseTileType={base} calledPosition={called_position}"
            ))
        }
    };
    Ok(tile::suit_of(base) * 6 + pattern)
}

fn classify_meld_aka_tile_inclusion(t: ActionType, tile_type: i32, sel: TileSelection) -> MeldAkaTileInclusion {
    if !t.creates_meld() {
        return MeldAkaTileInclusion::NotApplicable;
    }
    if sel.uses_aka_tile_from_hand() || (t.is_kan() && tile::can_be_aka(tile_type)) {
        return MeldAkaTileInclusion::Guaranteed;
    }
    if (t == ActionType::Chi || t == ActionType::Pon) && tile::can_be_aka(tile_type) {
        return MeldAkaTileInclusion::DependsOnCalledTile;
    }
    MeldAkaTileInclusion::None
}

fn decode_chi_uncached(chi_index: i32, uses_aka: bool) -> Res<Action> {
    let (suit, start, pos) = if !uses_aka {
        let within = chi_index % 21;
        (chi_index / 21, within / 3, within % 3)
    } else {
        let (s, p) = match chi_index % 6 {
            0 => (2, 0),
            1 => (2, 1),
            2 => (3, 0),
            3 => (3, 2),
            4 => (4, 1),
            5 => (4, 2),
            _ => return Err(format!("Invalid aka chi index: {chi_index}")),
        };
        (chi_index / 6, s, p)
    };
    let base = suit * 9 + start;
    let seq = [base, base + 1, base + 2];
    Action::new(
        ActionType::Chi,
        seq[pos as usize],
        Some(seq),
        if uses_aka { TileSelection::Aka } else { TileSelection::NonAka },
    )
}
