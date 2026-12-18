// SPDX-License-Identifier: GPL-3.0-or-later
//! Ports of `prism/input/AfterHand.java`, `TransitionHands.java` and `ShapeAnalysis.java`: the observer's hand after
//! each candidate move, and its shanten, ukeire, waits and draw odds (cached per after-hand slot).
use super::facts::TileCounts;
use crate::action::{Action, ActionType};
use crate::aka_tile_mask;
use crate::hand::HandView;
use crate::meld::{AkaSource, Meld, MeldKind, RelativeSource};
use crate::observe::Observation;
use crate::shape::{HandShapeAnalysisBuffer, HandShapeAnalyzer, HandShapeState, HandShapeView, TileCountBuffer};
use crate::tile::{NUM_TILE_TYPES, TILES_PER_TYPE};

type Res<T> = Result<T, String>;

const MAX_MELDS: usize = 4;
/// Bits of one canonical meld id (`Limits.MELD_IDS` = 8160).
const MELD_ID_BITS: u32 = 32 - (crate::observe::schema::MELD_IDS as u32 - 1).leading_zeros();

/// `AfterHand`: a mutable hypothetical hand of the observer (a `HandView` the scorer can read).
#[derive(Clone, Default)]
pub struct AfterHand {
    shape: HandShapeState,
    melds: [Option<Meld>; MAX_MELDS],
    concealed_aka: i32,
    owned_aka: i32,
    kans: i32,
    meld_dora: i32,
    signature: i64,
    menzen: bool,
}

impl AfterHand {
    pub fn load_current(&mut self, o: &Observation, tiles: &TileCounts, events: &super::facts::EventTable) -> Res<()> {
        let counts: Vec<i32> = (0..NUM_TILE_TYPES as i32).map(|t| tiles.hand(t)).collect();
        self.shape.load_counts(&counts, 0)?;
        self.melds = [None; MAX_MELDS];
        self.concealed_aka = o.hand_aka_mask()?;
        self.owned_aka = self.concealed_aka;
        self.kans = 0;
        self.meld_dora = 0;
        self.signature = 0;
        self.menzen = true;
        for index in 0..events.meld_count(0) {
            self.add_meld(events.seat_meld(0, index), tiles)?;
        }
        Ok(())
    }

    pub fn copy_from(&mut self, source: &AfterHand) {
        self.clone_from(source);
    }

    pub fn apply(&mut self, action: &Action, o: &Observation, tiles: &TileCounts) -> Res<()> {
        let t = action.tile_type();
        match action.action_type() {
            ActionType::Dahai | ActionType::RiichiDahai => self.discard(action)?,
            ActionType::Chi => self.chi(action, o.last_event_tile()?, o.last_event_aka()?, tiles)?,
            ActionType::Pon => self.pon(t, action.uses_aka_tile_from_hand(), o.last_event_seat()?, o.last_event_aka()?, tiles)?,
            ActionType::Daiminkan => self.daiminkan(t, o.last_event_seat()?, o.last_event_aka()?, tiles)?,
            ActionType::Ankan => {
                let aka = self.remove_copies(t, TILES_PER_TYPE as i32)?;
                self.add_meld(Meld::ankan(t, aka)?, tiles)?;
            }
            ActionType::Kakan => self.kakan(t, tiles)?,
            ActionType::TsumoAgari | ActionType::RonAgari | ActionType::KyushuKyuhai | ActionType::Pass => {}
        }
        Ok(())
    }

    pub fn discard(&mut self, discard: &Action) -> Res<()> {
        let t = discard.tile_type();
        if self.has_aka_tile(t) && (discard.uses_aka_tile_from_hand() || !self.has_non_aka_tile(t)) {
            self.remove_aka(t)
        } else {
            self.shape.remove(t)
        }
    }

    pub fn shape(&self) -> &HandShapeState {
        &self.shape
    }

    pub fn dora(&self, tiles: &TileCounts) -> i32 {
        let mut dora = self.owned_aka.count_ones() as i32 + self.meld_dora;
        let mut rest = self.shape.concealed_tile_type_mask() & tiles.dora_tiles();
        while rest != 0 {
            let t = rest.trailing_zeros() as i32;
            dora += self.shape.count(t) * tiles.dora(t);
            rest &= rest - 1;
        }
        dora
    }

    fn has_non_aka_tile(&self, t: i32) -> bool {
        let n = self.count(t);
        if self.has_aka_tile(t) {
            n > 1
        } else {
            n > 0
        }
    }
    fn has_multiple_non_aka_tiles(&self, t: i32) -> bool {
        let n = self.count(t);
        if self.has_aka_tile(t) {
            n > 2
        } else {
            n > 1
        }
    }

    fn chi(&mut self, action: &Action, called: i32, called_aka: bool, tiles: &TileCounts) -> Res<()> {
        let base = action.chi_sequence_base_tile_type()?;
        let mut consumed_aka = false;
        for t in base..=base + 2 {
            if t == called {
                continue;
            }
            if self.has_aka_tile(t) && (action.uses_aka_tile_from_hand() || !self.has_non_aka_tile(t)) {
                self.remove_aka(t)?;
                consumed_aka = true;
            } else {
                self.shape.remove(t)?;
            }
        }
        self.add_meld(Meld::chi(base, called, AkaSource::for_call(called_aka, consumed_aka)?)?, tiles)
    }

    fn pon(&mut self, t: i32, uses_aka: bool, source: i32, called_aka: bool, tiles: &TileCounts) -> Res<()> {
        let consumed_aka = self.has_aka_tile(t) && (uses_aka || !self.has_multiple_non_aka_tiles(t));
        if consumed_aka {
            self.remove_aka(t)?;
        } else {
            self.shape.remove(t)?;
        }
        self.shape.remove(t)?;
        let meld = Meld::pon(t, RelativeSource::from_player_offset(source)?, AkaSource::for_call(called_aka, consumed_aka)?)?;
        self.add_meld(meld, tiles)
    }

    fn daiminkan(&mut self, t: i32, source: i32, called_aka: bool, tiles: &TileCounts) -> Res<()> {
        let consumed_aka = self.remove_copies(t, 3)?;
        let meld =
            Meld::daiminkan(t, RelativeSource::from_player_offset(source)?, AkaSource::for_call(called_aka, consumed_aka)?)?;
        self.add_meld(meld, tiles)
    }

    fn kakan(&mut self, t: i32, tiles: &TileCounts) -> Res<()> {
        let added_aka = self.has_aka_tile(t);
        if added_aka {
            self.remove_aka(t)?;
        } else {
            self.shape.remove(t)?;
        }
        for index in 0..self.shape.meld_count() as usize {
            let pon = self.melds[index].expect("meld");
            if pon.kind() == MeldKind::Pon && pon.base_tile_type() == t {
                let kakan = Meld::kakan(&pon, added_aka)?;
                self.melds[index] = Some(kakan);
                let shift = index as u32 * MELD_ID_BITS;
                let mask = ((1i64 << MELD_ID_BITS) - 1) << shift;
                self.signature = self.signature & !mask | (kakan.canonical_id() as i64) << shift;
                self.kans += 1;
                self.meld_dora += tiles.dora(t);
                if added_aka {
                    self.owned_aka = aka_tile_mask::include_tile(self.owned_aka, t)?;
                }
                return Ok(());
            }
        }
        Err(format!("kakan without its pon: tile {t}"))
    }

    fn remove_copies(&mut self, t: i32, mut copies: i32) -> Res<bool> {
        let aka = self.has_aka_tile(t);
        if aka {
            self.remove_aka(t)?;
            copies -= 1;
        }
        for _ in 0..copies {
            self.shape.remove(t)?;
        }
        Ok(aka)
    }

    fn remove_aka(&mut self, t: i32) -> Res<()> {
        self.shape.remove(t)?;
        self.concealed_aka = aka_tile_mask::exclude_tile(self.concealed_aka, t)?;
        self.owned_aka = aka_tile_mask::exclude_tile(self.owned_aka, t)?;
        Ok(())
    }

    fn add_meld(&mut self, meld: Meld, tiles: &TileCounts) -> Res<()> {
        let index = self.shape.meld_count() as usize;
        self.melds[index] = Some(meld);
        self.signature |= (meld.canonical_id() as i64) << (index as u32 * MELD_ID_BITS);
        self.shape.set_meld_count(index as i32 + 1)?;
        self.menzen &= meld.preserves_menzen();
        self.kans += meld.is_kan() as i32;
        for t in 0..meld.size() {
            self.meld_dora += tiles.dora(meld.tile_at(t)?);
        }
        if meld.contains_aka_tile() {
            self.owned_aka = aka_tile_mask::include_tile(self.owned_aka, meld.aka_tile_type())?;
        }
        Ok(())
    }
}

impl HandShapeView for AfterHand {
    fn copy_shape_into(&self, destination: &mut HandShapeState) {
        self.shape.copy_shape_into(destination);
    }
    fn copy_tile_counts_into(&self, destination: &mut TileCountBuffer) -> Result<(), String> {
        self.shape.copy_tile_counts_into(destination)
    }
    fn count(&self, tile_type: i32) -> i32 {
        self.shape.count(tile_type)
    }
    fn concealed_tile_count(&self) -> i32 {
        self.shape.concealed_tile_count()
    }
    fn meld_count(&self) -> i32 {
        self.shape.meld_count()
    }
    fn concealed_tile_type_mask(&self) -> u64 {
        self.shape.concealed_tile_type_mask()
    }
    fn concealed_pair_tile_type_mask(&self) -> u64 {
        self.shape.concealed_pair_tile_type_mask()
    }
}

impl HandView for AfterHand {
    fn has_aka_tile(&self, tile_type: i32) -> bool {
        aka_tile_mask::contains_tile(self.concealed_aka, tile_type)
    }
    fn concealed_aka_mask(&self) -> i32 {
        self.concealed_aka
    }
    fn owned_aka_mask(&self) -> i32 {
        self.owned_aka
    }
    fn meld(&self, meld_index: i32) -> Result<Meld, String> {
        if meld_index < 0 || meld_index >= self.meld_count() {
            return Err(format!("Index {meld_index} out of bounds for length {}", self.meld_count()));
        }
        Ok(self.melds[meld_index as usize].expect("meld"))
    }
    fn is_menzen(&self) -> bool {
        self.menzen
    }
    fn kan_count(&self) -> i32 {
        self.kans
    }
    fn canonical_meld_signature(&self) -> i64 {
        self.signature
    }
}

/// `TransitionHands`: the current hand, the hand after a chi/pon (shared by its call discards) and the after-hand of
/// the move being written.
#[derive(Default)]
pub struct TransitionHands {
    current: AfterHand,
    called: AfterHand,
    after: AfterHand,
    first_call_discard: Vec<i32>,
    discard: Option<Action>,
    slot: usize,
}

impl TransitionHands {
    pub fn load(&mut self, o: &Observation, tiles: &TileCounts, events: &super::facts::EventTable) -> Res<()> {
        self.current.load_current(o, tiles, events)?;
        self.first_call_discard.clear();
        let mut call_discards = 0;
        for action in 0..o.legal_actions() {
            self.first_call_discard.push(call_discards);
            call_discards += o.call_discards_of(action)?;
        }
        Ok(())
    }

    pub fn current(&self) -> &AfterHand {
        &self.current
    }

    /// The hand after transition `index` of legal action `action`; sets [`Self::discard`] and [`Self::slot`].
    pub fn advance(&mut self, o: &Observation, tiles: &TileCounts, action: i32, index: i32) -> Res<&AfterHand> {
        let chosen = o.action(action)?;
        self.discard = None;
        match chosen.action_type() {
            ActionType::Dahai | ActionType::RiichiDahai => {
                self.discard = Some(chosen);
                self.slot = chosen.tile_type() as usize;
                self.after.copy_from(&self.current);
                self.after.discard(&chosen)?;
            }
            ActionType::Chi | ActionType::Pon => {
                let discard = o.call_discard(self.first_call_discard[action as usize] + index)?;
                self.discard = Some(discard);
                self.slot = call_slot(&chosen, o.last_event_tile()?, discard.tile_type())?;
                if index == 0 {
                    self.called.copy_from(&self.current);
                    self.called.apply(&chosen, o, tiles)?;
                }
                self.after.copy_from(&self.called);
                self.after.discard(&discard)?;
            }
            ActionType::Pass => {
                self.slot = CURRENT;
                self.after.copy_from(&self.current);
            }
            ActionType::Daiminkan
            | ActionType::Ankan
            | ActionType::Kakan
            | ActionType::TsumoAgari
            | ActionType::RonAgari
            | ActionType::KyushuKyuhai => {
                self.slot = UNSHARED;
                self.after.copy_from(&self.current);
                self.after.apply(&chosen, o, tiles)?;
            }
        }
        Ok(&self.after)
    }

    pub fn after(&self) -> &AfterHand {
        &self.after
    }
    pub fn discard(&self) -> Option<Action> {
        self.discard
    }
    pub fn slot(&self) -> usize {
        self.slot
    }
}

/// `TransitionHands.terminal`: a move after which no hand remains to analyze.
pub fn terminal(t: ActionType) -> bool {
    matches!(t, ActionType::TsumoAgari | ActionType::RonAgari | ActionType::KyushuKyuhai)
}

pub const CURRENT: usize = NUM_TILE_TYPES;
const CALL_FIRST: usize = CURRENT + 1;
const CALL_GROUPS: usize = 4;
pub const UNSHARED: usize = CALL_FIRST + CALL_GROUPS * NUM_TILE_TYPES;
const DRAWS: usize = 3;
const SLOTS: usize = UNSHARED + 1;
const ALL_TILES: u64 = (1 << NUM_TILE_TYPES) - 1;

/// `ShapeAnalysis.callSlot`.
pub fn call_slot(call: &Action, called_tile: i32, discard_tile: i32) -> Res<usize> {
    let group = match call.action_type() {
        ActionType::Pon => 0,
        ActionType::Chi => 1 + called_tile - call.chi_sequence_base_tile_type()?,
        _ => return Err(format!("not a chi or pon: {call:?}")),
    };
    Ok(CALL_FIRST + group as usize * NUM_TILE_TYPES + discard_tile as usize)
}

/// `ShapeAnalysis`: shape results per after-hand slot (two moves with the same slot have the same after-hand shape).
pub struct ShapeAnalysis {
    analyzer: HandShapeAnalyzer,
    buffer: HandShapeAnalysisBuffer,
    minimum: [i32; SLOTS],
    standard: [i32; SLOTS],
    chiitoi: [i32; SLOTS],
    kokushi: [i32; SLOTS],
    special: [bool; SLOTS],
    ukeire: [u64; SLOTS],
    waits: [u64; SLOTS],
    live_ukeire: [i32; SLOTS],
    hits: [f32; SLOTS * DRAWS],
    analyzed: [bool; SLOTS],
    slot: usize,
}

impl Default for ShapeAnalysis {
    fn default() -> Self {
        ShapeAnalysis {
            analyzer: HandShapeAnalyzer::new(),
            buffer: HandShapeAnalysisBuffer::default(),
            minimum: [0; SLOTS],
            standard: [0; SLOTS],
            chiitoi: [0; SLOTS],
            kokushi: [0; SLOTS],
            special: [false; SLOTS],
            ukeire: [0; SLOTS],
            waits: [0; SLOTS],
            live_ukeire: [0; SLOTS],
            hits: [0.0; SLOTS * DRAWS],
            analyzed: [false; SLOTS],
            slot: 0,
        }
    }
}

impl ShapeAnalysis {
    pub fn reset(&mut self) {
        self.analyzed = [false; SLOTS];
    }

    pub fn analyze(&mut self, hand: &AfterHand, tiles: &TileCounts, slot: usize) -> Res<()> {
        self.slot = slot;
        if slot != UNSHARED && self.analyzed[slot] {
            return Ok(());
        }
        self.analyzer.analyze_into(hand.shape(), &mut self.buffer)?;
        let mut improving = self.buffer.ukeire_tile_type_mask;
        let mut agari = self.buffer.agari_tile_type_mask;
        if hand.meld_count() != 0 {
            let possible = possible_draws(hand.shape(), hand)?;
            improving &= possible;
            agari &= possible;
        }
        self.minimum[slot] = self.buffer.minimum_shanten;
        self.standard[slot] = self.buffer.standard_shanten;
        self.chiitoi[slot] = self.buffer.chiitoitsu_shanten;
        self.kokushi[slot] = self.buffer.kokushi_shanten;
        self.special[slot] = self.buffer.special_hands_available;
        self.ukeire[slot] = improving;
        self.waits[slot] = agari;
        let live = tiles.live_copies(improving);
        self.live_ukeire[slot] = live;
        self.load_hits(live, tiles.total_unseen());
        if slot != UNSHARED {
            self.analyzed[slot] = true;
        }
        Ok(())
    }

    pub fn minimum(&self) -> i32 {
        self.minimum[self.slot]
    }
    pub fn standard(&self) -> i32 {
        self.standard[self.slot]
    }
    pub fn chiitoi(&self) -> i32 {
        self.chiitoi[self.slot]
    }
    pub fn kokushi(&self) -> i32 {
        self.kokushi[self.slot]
    }
    pub fn special(&self) -> bool {
        self.special[self.slot]
    }
    pub fn ukeire(&self) -> u64 {
        self.ukeire[self.slot]
    }
    pub fn waits(&self) -> u64 {
        self.waits[self.slot]
    }
    pub fn live_ukeire(&self) -> i32 {
        self.live_ukeire[self.slot]
    }
    pub fn hit_within(&self, draws: usize) -> f32 {
        self.hits[self.slot * DRAWS + draws - 1]
    }

    /// The chance of drawing one of `targets` live tiles within 1..=3 draws from `total` unseen ones.
    fn load_hits(&mut self, targets: i32, total: i32) {
        let mut miss = 1.0f64;
        let mut certain = false;
        for draw in 0..DRAWS as i32 {
            let mut hit = 0f32;
            if targets != 0 && total != 0 {
                if !certain && draw < total {
                    let remaining = total - targets - draw;
                    if remaining <= 0 {
                        certain = true;
                    } else {
                        miss *= remaining as f64 / (total - draw) as f64;
                    }
                }
                hit = if certain { 1f32 } else { (1.0 - miss) as f32 };
            }
            self.hits[self.slot * DRAWS + draw as usize] = hit;
        }
    }
}

/// `ShapeAnalysis.possibleDraws`: tile types of which the hand and its melds do not already own all four.
pub fn possible_draws(shape: &HandShapeState, hand: &AfterHand) -> Res<u64> {
    let mut possible = ALL_TILES;
    let mut pairs = shape.concealed_pair_tile_type_mask();
    while pairs != 0 {
        let t = pairs.trailing_zeros() as i32;
        if shape.count(t) >= TILES_PER_TYPE as i32 {
            possible &= !(1 << t);
        }
        pairs &= pairs - 1;
    }
    let meld_count = hand.meld_count();
    let mut fixed = 0u64;
    for index in 0..meld_count {
        fixed |= hand.meld(index)?.tile_type_mask();
    }
    while fixed != 0 {
        let t = fixed.trailing_zeros() as i32;
        let bit = 1u64 << t;
        let mut owned = shape.count(t);
        for index in 0..meld_count {
            let meld = hand.meld(index)?;
            if meld.tile_type_mask() & bit != 0 {
                owned += if meld.kind() == MeldKind::Chi { 1 } else { meld.size() };
            }
        }
        if owned >= TILES_PER_TYPE as i32 {
            possible &= !bit;
        }
        fixed &= fixed - 1;
    }
    Ok(possible)
}
