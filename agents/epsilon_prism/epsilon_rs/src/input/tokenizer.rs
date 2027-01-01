// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `prism/input/Tokenizer.java`: turns one observation record O into the round, seat, tile, event, relation
//! and transition tokens, the action columns, the exact values and the priors of one row. Written for both inputs
//! ([`Format`]): v760's, and v4.0's, which gives a tedashi and a tsumogiri of the same tile a transition each and writes
//! what every discard leaves on the tile's own token.
use super::agari;
use super::facts::{
    open_suit, seat_wind_tile, yakuhai, EventTable, RoundFacts, ScoreLadder, SeatFacts, SuitCanonicalizer, TileCounts, PASS_COUNT,
};
use super::hands::{terminal, ShapeAnalysis, TransitionHands, CURRENT};
use super::schema::{
    discard_exact as de, furiten as fk, key_block, prior_shanten, prior_ukeire, relation as rf,
    riichi_exact, role, round as rdf, saturated, scalar, seat as sf, tile as tf, transition as xf, wait_class, win_exact, Axis,
    segment, tile4 as t4, Format, HAN_SATURATION, PROBABILITY_LEVELS, TRANSITION4_ABORTS, MAX_LEGAL_ACTIONS, SAFETIES, SEATS, STICK_SATURATION, TILES,
};
use super::waits::{Stance, WaitProjection, WaitScoring, WinFacts, WinningTile};
use super::writer::InputWriter;
use crate::action::{Action, ActionType};
use crate::engine::DecisionKind;
use crate::hand::HandView;
use crate::meld::MeldKind;
use crate::observe::{EventRecord, Observation};
use crate::scoring::{RiichiState, WinMethod};
use crate::shape::HandShapeView;
use crate::tile::TON;

type Res<T> = Result<T, String>;

const NONE: i32 = -1;
const THIRTEEN: i32 = 13;
const SOUTH_END_KYOKU: i32 = 7;
const WEST_END_KYOKU: i32 = 11;
const TOP_THRESHOLD: i32 = 30000;
const NUMBERS: i32 = crate::tile::TILE_TYPES_PER_SUIT;
/// `Tiles.GREEN`: 2s 3s 4s 6s 8s and hatsu.
const GREEN_TILES: u64 = (1 << 1 | 1 << 2 | 1 << 3 | 1 << 5 | 1 << 7) << (2 * NUMBERS) | 1 << (TON + 5);
/// `Variant.MAX_KANS`.
const MAX_KANS: i32 = 4;
/// `PassedAbort`.
const FOUR_WINDS: i32 = 0;
const FOUR_RIICHI: i32 = 1;
const FOUR_KANS: i32 = 2;
/// `ScoreLadder.Pass` fields, in pass order.
const PASS_FIELDS: [usize; PASS_COUNT] =
    [sf::PASS_BY_DIRECT_RON, sf::PASS_BY_OTHER_RON, sf::PASS_BY_TSUMO, sf::PASSED_BY_RON, sf::PASSED_BY_TSUMO];

/// `Tokenizer`.
pub struct Tokenizer {
    tiles: TileCounts,
    suits: SuitCanonicalizer,
    seats: SeatFacts,
    hands: TransitionHands,
    shapes: ShapeAnalysis,
    waits: WaitScoring,
    projection: WaitProjection,
    wins: WinFacts,
    first_transition: [usize; MAX_LEGAL_ACTIONS],
    prior_shanten: [i32; MAX_LEGAL_ACTIONS],
    prior_ukeire: [i32; MAX_LEGAL_ACTIONS],
    riichi_exact: [f32; MAX_LEGAL_ACTIONS * riichi_exact::COUNT],
    declared: [f32; de::COUNT],
    current_waits: u64,
    current_ukeire: u64,
    ron_legal: bool,
    pass_action: i32,
    self_riichi: RiichiState,
    furiten_temporary: bool,
    own_river: u64,
    /// the observer has not discarded and nobody called: a riichi now is a double riichi
    untouched: bool,
    /// v4: a response to a tile the hand waits for (not taking it makes the hand furiten)
    wait_offered: bool,
    /// v4: tiles whose discard is already on their token
    discard_written: u64,
    aborts: PassedAborts,
    /// v4: what the board says about each tile in each segment of the codes
    public_codes: [[u8; TILES]; segment::COUNT],
}

/// What `RowFacts.abortIfPassed` needs of the board (v4).
#[derive(Default)]
struct PassedAborts {
    call_made: bool,
    /// the first discards of the other three seats, when they are all there is and one wind: that wind
    wind: Option<i32>,
    others_in_riichi: i32,
    kans: i32,
    /// one seat made all four kans
    one_seat: bool,
}

impl PassedAborts {
    fn load(&mut self, o: &Observation, ev: &EventTable, seats: &SeatFacts) -> Res<()> {
        self.call_made = ev.call_made();
        self.wind = None;
        if !self.call_made && ev.events() == SEATS as i32 - 1 {
            let tile = |e| match o.read_event(e)? {
                EventRecord::Discard { tile, .. } => Ok::<_, String>(tile),
                _ => Ok(NONE),
            };
            let first = tile(0)?;
            if (TON..TON + SEATS as i32).contains(&first) && first == tile(1)? && first == tile(2)? {
                self.wind = Some(first);
            }
        }
        self.others_in_riichi = 0;
        for seat in 1..SEATS as i32 {
            self.others_in_riichi += (o.riichi(seat)? != RiichiState::None) as i32;
        }
        self.kans = ev.kans();
        self.one_seat = (0..SEATS).any(|seat| seats.kans(seat) == self.kans);
        Ok(())
    }

    /// The abortive draw `discard` causes if nobody wins on it.
    fn after(&self, chosen: &Action, discard: Option<Action>) -> i32 {
        let Some(discard) = discard else { return NONE };
        if discard == *chosen && self.wind == Some(discard.tile_type()) {
            FOUR_WINDS
        } else if chosen.action_type() == ActionType::RiichiDahai && self.others_in_riichi == SEATS as i32 - 1 {
            FOUR_RIICHI
        } else if self.kans == MAX_KANS && !self.one_seat {
            FOUR_KANS
        } else {
            NONE
        }
    }
}

impl Default for Tokenizer {
    fn default() -> Self {
        Tokenizer {
            tiles: TileCounts::default(),
            suits: SuitCanonicalizer::default(),
            seats: SeatFacts::default(),
            hands: TransitionHands::default(),
            shapes: ShapeAnalysis::default(),
            waits: WaitScoring::default(),
            projection: WaitProjection::default(),
            wins: WinFacts::default(),
            first_transition: [0; MAX_LEGAL_ACTIONS],
            prior_shanten: [0; MAX_LEGAL_ACTIONS],
            prior_ukeire: [0; MAX_LEGAL_ACTIONS],
            riichi_exact: [0.0; MAX_LEGAL_ACTIONS * riichi_exact::COUNT],
            declared: [0.0; de::COUNT],
            current_waits: 0,
            current_ukeire: 0,
            ron_legal: false,
            pass_action: NONE,
            self_riichi: RiichiState::None,
            furiten_temporary: false,
            own_river: 0,
            untouched: false,
            wait_offered: false,
            discard_written: 0,
            aborts: PassedAborts::default(),
            public_codes: [[0; TILES]; segment::COUNT],
        }
    }
}

/// `Action.Type` ordinal.
fn type_ordinal(t: ActionType) -> i32 {
    t as i32
}

impl Tokenizer {
    /// `BatchPlan.add` + `InputWriter.bind` + `write`: tokenizes `o`, an observation in round `round` of the
    /// stream `facts` belong to, into `out`'s one row.
    pub fn write<F: Format>(&mut self, o: &Observation, round: u64, facts: &mut RoundFacts, out: &mut InputWriter<F>) -> Res<()> {
        let mut transitions = o.transitions()? as usize;
        if F::V4 {
            for action in 0..o.legal_actions() {
                transitions += (o.representative(action)? != action) as usize;
            }
        }
        out.bind(o.public_events()? as usize, transitions, o.legal_actions() as usize)?;
        facts.events.load(o, round)?;
        facts.ladder.load(o)?;
        let ev = &facts.events;
        self.tiles.load(o, ev)?;
        self.suits.load(o, ev, &self.tiles)?;
        self.seats.load(o, ev, &self.tiles)?;
        self.projection.load(o)?;
        self.hands.load(o, &self.tiles, ev)?;
        self.own_river = ev.safety().river(0);
        self.untouched = ev.discards(0) == 0 && !ev.call_made();
        self.shapes.reset();
        self.self_riichi = o.riichi(0)?;
        self.furiten_temporary = o.furiten_temporary()?;
        let thirteen = self.hands.current().effective_tile_count() == THIRTEEN;
        self.current_waits = 0;
        self.current_ukeire = 0;
        if thirteen {
            self.shapes.analyze(self.hands.current(), &self.tiles, CURRENT)?;
            self.current_waits = self.shapes.waits();
            self.current_ukeire = self.shapes.ukeire();
        }
        self.write_round(o, ev, out)?;
        self.write_seats(o, ev, &facts.ladder, out)?;
        self.write_tiles(o, ev, out)?;
        ev.write::<F>(o, &self.suits, out.event_rows())?;
        if F::V4 {
            self.load_public_codes(o, ev)?;
            self.aborts.load(o, ev, &self.seats)?;
        }
        self.write_actions(o, out)?;
        out.commit(o.decision_kind()?)
    }

    /// `canonicalTile`.
    pub fn canonical_tile(&self, physical: i32) -> i32 {
        self.suits.tile(physical)
    }
    /// Whether the last row's suit order fell back to the physical suit.
    pub fn physical_tie(&self) -> bool {
        self.suits.physical_tie()
    }

    fn write_round<F: Format>(&mut self, o: &Observation, ev: &EventTable, out: &mut InputWriter<F>) -> Res<()> {
        let riichi = self.self_riichi != RiichiState::None;
        let mut round = out.round()?;
        round.value(rdf::DECISION_KIND, o.decision_kind()?.ordinal())?;
        round.value(rdf::ROUND_WIND, o.round_wind_tile()? - TON)?;
        round.id(rdf::KYOKU, o.kyoku()?)?;
        round.count(rdf::HONBA, saturated(o.honba()?, STICK_SATURATION)?)?;
        round.count(rdf::KYOTAKU, saturated(o.kyotaku()?, STICK_SATURATION)?)?;
        round.count(rdf::DRAWS_LEFT, draws_left(o)?)?;
        round.count(rdf::KANS, ev.kans())?;
        round.flag(rdf::LAST_LIVE_TILE, o.remaining_wall()? == 0)?;
        round.flag(rdf::FIRST_CYCLE, ev.first_cycle())?;
        round.flag(rdf::CALL_MADE, ev.call_made())?;
        round.flag(rdf::WEST_POSSIBLE, west_possible(o)?)?;
        round.flag(rdf::FURITEN_DISCARD, self.current_waits & self.own_river != 0)?;
        round.flag(rdf::FURITEN_TEMPORARY, self.furiten_temporary && !riichi)?;
        round.flag(rdf::FURITEN_RIICHI, self.furiten_temporary && riichi)?;
        round.value(rdf::LAST_EVENT, o.last_event()?.map_or(-1, |e| e as i32))?;
        round.id(rdf::LAST_EVENT_SEAT, o.last_event_seat()?)?;
        round.id(rdf::LAST_EVENT_TILE, self.suits.tile(o.last_event_tile()?))?;
        round.flag(rdf::LAST_EVENT_AKA, o.last_event_aka()?)?;
        round.flag(rdf::LAST_EVENT_RINSHAN, o.last_event_rinshan()?)?;
        round.value(rdf::LAST_KAN_KIND, o.last_kan_kind()?.map_or(-1, |k| k as i32))?;
        round.flag(rdf::DEFERRED_DORA, o.deferred_dora()?)?;
        out.round_scalar(o.remaining_wall()? as f32)?;
        out.relation(Axis::Row, 0)?.id(rf::EVENT, ev.public_events())?;
        Ok(())
    }

    fn write_seats<F: Format>(&mut self, o: &Observation, ev: &EventTable, ladder: &ScoreLadder, out: &mut InputWriter<F>) -> Res<()> {
        let own = o.score(0)?;
        for seat in 0..SEATS {
            let s = seat as i32;
            let mut token = out.seat(seat)?;
            token.id(sf::RELATIVE_SEAT, s)?;
            token.value(sf::WIND, (s - o.dealer()?).rem_euclid(SEATS as i32))?;
            token.id(sf::RANK, self.seats.rank(seat))?;
            token.value(sf::RIICHI, o.riichi(s)? as i32)?;
            token.flag(sf::IPPATSU, o.ippatsu(s)?)?;
            token.flag(sf::MENZEN, self.seats.menzen(seat))?;
            token.flag(sf::BEFORE_FIRST_DISCARD, ev.discards(seat) == 0)?;
            token.count(sf::MELDS, ev.meld_count(seat) as i32)?;
            token.count(sf::KANS, self.seats.kans(seat))?;
            token.count(sf::DISCARDS, ev.discards(seat))?;
            if !F::V4 {
                token.count(sf::OPEN_YAKUHAI_HAN, self.seats.yakuhai_han(seat))?;
                token.value(sf::OPEN_SUIT, open_suit(self.seats.open_suit(seat), &self.suits))?;
                token.flag(sf::OPEN_TANYAO, self.seats.tanyao(seat))?;
                token.flag(sf::OPEN_TRIPLETS, self.seats.triplets(seat))?;
                token.count(sf::OPEN_DORA, self.seats.open_dora(seat))?;
            }
            token.flag(sf::NAGASHI - F::SEAT_SKIPPED, self.seats.nagashi(seat))?;
            if seat != 0 {
                for (pass, &field) in PASS_FIELDS.iter().enumerate() {
                    token.value(field - F::SEAT_SKIPPED, ladder.grade(seat, pass))?;
                }
            }
            let score = o.score(s)?;
            out.seat_scalar(seat, scalar::SEAT_SCORE, score as f32)?;
            out.seat_scalar(seat, scalar::SEAT_GAP_TO_SELF, (score - own) as f32)?;
            let mut relation = out.relation(Axis::Seat, seat)?;
            relation.id(rf::OWNER, s)?;
            relation.id(rf::OWNER_RIICHI_EVENT, ev.position(ev.riichi_declaration(seat)))?;
            relation.id(rf::OWNER_LAST_DISCARD_EVENT, ev.position(ev.last_discard(seat)))?;
        }
        Ok(())
    }

    fn write_tiles<F: Format>(&mut self, o: &Observation, ev: &EventTable, out: &mut InputWriter<F>) -> Res<()> {
        for canonical in 0..TILES {
            let t = self.suits.physical(canonical);
            let mut token = out.tile(canonical)?;
            if F::V4 {
                // (an honor is its own canonical tile)
                let (group, number) = (t / NUMBERS, canonical as i32 % NUMBERS);
                if t < TON {
                    token.id(t4::RANK, number)?;
                    token.id(t4::SUIT, canonical as i32 / NUMBERS)?;
                } else {
                    token.id(t4::SUIT, group + (crate::tile::is_dragon(t)) as i32)?;
                    token.id(t4::HONOR, t - TON)?;
                }
            } else {
                token.id(tf::TILE, canonical as i32)?;
            }
            token.count(tf::HAND - F::TILE_SKIPPED, self.tiles.hand(t))?;
            token.count(tf::VISIBLE - F::TILE_SKIPPED, self.tiles.visible(t))?;
            token.count(tf::UNSEEN - F::TILE_SKIPPED, self.tiles.unseen(t))?;
            token.count(tf::DORA - F::TILE_SKIPPED, self.tiles.dora(t))?;
            out.relation(Axis::Tile, canonical)?.id(rf::TILE, if F::V4 { t } else { canonical as i32 })?;
        }
        let drawn = o.drawn_tile()?;
        self.flags(out, tf::HAND_AKA - F::TILE_SKIPPED, super::facts::aka_tiles(o.hand_aka_mask()?))?;
        self.flags(out, tf::DRAWN - F::TILE_SKIPPED, if drawn < 0 { 0 } else { 1 << drawn })?;
        self.flags(out, tf::UNSEEN_AKA - F::TILE_SKIPPED, self.tiles.unseen_aka())?;
        self.flags(out, tf::OWN_RIVER - F::TILE_SKIPPED, self.own_river)?;
        self.flags(out, tf::CURRENT_WAIT - F::TILE_SKIPPED, self.current_waits)?;
        self.flags(out, tf::CURRENT_UKEIRE - F::TILE_SKIPPED, self.current_ukeire)?;
        for seat in 1..SEATS {
            for safe in 0..SAFETIES {
                let mut rest = self.suits.mask(ev.safety().mask(seat, safe));
                while rest != 0 {
                    let canonical = rest.trailing_zeros() as usize;
                    out.tile(canonical)?.value_at(tf::SAFETY - F::TILE_SKIPPED, seat - 1, safe as i32)?;
                    out.relation(Axis::Tile, canonical)?.value_at(rf::SAFETY, seat - 1, safe as i32)?;
                    rest &= rest - 1;
                }
            }
        }
        let round_wind = o.round_wind_tile()?;
        for seat in 0..SEATS {
            let seat_wind = seat_wind_tile(o, seat as i32)?;
            for honor in TON..TILES as i32 {
                let han = yakuhai(honor, seat_wind, round_wind);
                if han != 0 {
                    out.tile(self.suits.tile(honor) as usize)?.count_at(tf::YAKUHAI - F::TILE_SKIPPED, seat, han)?;
                }
            }
        }
        if F::V4 {
            self.flags(out, t4::GREEN, GREEN_TILES)?;
            for seat in 1..SEATS {
                let mut rest = self.suits.mask(ev.safety().passed_since_change(seat));
                while rest != 0 {
                    out.tile(rest.trailing_zeros() as usize)?.flag_at(t4::PASSED_SINCE_CHANGE, seat - 1, true)?;
                    rest &= rest - 1;
                }
            }
            for seat in 0..SEATS {
                let (mut chi, mut pon, mut kan) = (0u64, 0u64, 0u64);
                for index in 0..ev.meld_count(seat) {
                    let meld = ev.seat_meld(seat, index);
                    *match meld.kind() {
                        MeldKind::Chi => &mut chi,
                        MeldKind::Pon => &mut pon,
                        _ => &mut kan,
                    } |= meld.tile_type_mask();
                }
                let mut rest = chi | pon | kan;
                while rest != 0 {
                    let t = rest.trailing_zeros() as i32;
                    let value = chi >> t & 1 | (pon >> t & 1) << 1 | (kan >> t & 1) << 2;
                    out.tile(self.suits.tile(t) as usize)?.count_at(t4::MELDS, seat, value as i32)?;
                    rest &= rest - 1;
                }
            }
        }
        Ok(())
    }

    /// `CandidateWriter.publicCodes` (v4).
    fn load_public_codes(&mut self, o: &Observation, ev: &EventTable) -> Res<()> {
        let safety = ev.safety();
        for canonical in 0..TILES {
            let t = self.suits.physical(canonical);
            self.public_codes[segment::RIVER][canonical] = (self.own_river >> t & 1) as u8;
            self.public_codes[segment::DORA][canonical] = self.tiles.dora(t) as u8;
        }
        for seat in 0..SEATS {
            let codes = &mut self.public_codes[segment::SEAT + seat];
            codes.fill((o.riichi(seat as i32)? != RiichiState::None) as u8);
            // (the observer's own tokens carry no safety: its strongest grade is taken, an opponent's last one written)
            let mut taken = 0u64;
            for step in 0..SAFETIES {
                let grade = if seat == 0 { step } else { SAFETIES - 1 - step };
                let tiles = safety.mask(seat, grade) & !taken;
                taken |= tiles;
                let mut rest = self.suits.mask(tiles);
                while rest != 0 {
                    codes[rest.trailing_zeros() as usize] += (grade as u8 + 1) * segment::SEAT_SAFETY;
                    rest &= rest - 1;
                }
            }
        }
        Ok(())
    }

    fn flags<F: Format>(&self, out: &mut InputWriter<F>, field: usize, physical_tiles: u64) -> Res<()> {
        let mut rest = self.suits.mask(physical_tiles);
        while rest != 0 {
            out.tile(rest.trailing_zeros() as usize)?.flag(field, true)?;
            rest &= rest - 1;
        }
        Ok(())
    }

    fn write_actions<F: Format>(&mut self, o: &Observation, out: &mut InputWriter<F>) -> Res<()> {
        let actions = o.legal_actions();
        self.ron_legal = false;
        self.pass_action = NONE;
        for action in 0..actions {
            let t = o.action(action)?.action_type();
            self.ron_legal |= t == ActionType::RonAgari;
            if t == ActionType::Pass {
                self.pass_action = action;
            }
        }
        let kind = o.decision_kind()?;
        let response = kind == DecisionKind::Response || kind == DecisionKind::Chankan;
        self.wait_offered = F::V4 && response && self.current_waits >> o.last_event_tile()? & 1 != 0;
        self.discard_written = 0;
        let mut transition = 0usize;
        for action in 0..actions {
            let chosen = o.action(action)?;
            let twin_of = o.representative(action)?;
            let representative = if F::V4 { action } else { twin_of };
            let count = match (representative == action, twin_of == action) {
                (true, true) => o.transitions_of(action)?,
                (true, false) => 1,
                _ => 0,
            };
            if representative == action {
                self.first_transition[action as usize] = transition;
                for index in 0..count {
                    self.write_transition(o, out, action, &chosen, index, transition)?;
                    transition += 1;
                }
            }
            let r = role::of(chosen.action_type());
            let mut base = if response && action != self.pass_action { self.pass_action } else { NONE };
            if chosen.action_type() == ActionType::RiichiDahai {
                base = dama_of::<F>(o, &chosen)?;
            }
            out.action(action as usize, r, self.first_transition[representative as usize], count as usize, base, representative as usize)?;
            self.write_action_exact(o, out, action, &chosen, representative)?;
            if !F::V4 && (r == role::DISCARD || r == role::RIICHI) {
                let rep = representative as usize;
                out.prior(action as usize, prior_shanten(self.prior_shanten[rep]), prior_ukeire(self.prior_ukeire[rep]))?;
            }
        }
        if F::V4 {
            if let Some((action, verdict)) = agari::verdict(o, &self.tiles, &mut self.wins)? {
                out.verdict(action, verdict)?;
            }
        }
        Ok(())
    }

    fn write_action_exact<F: Format>(&mut self, o: &Observation, out: &mut InputWriter<F>, action: i32, chosen: &Action, representative: i32) -> Res<()> {
        match chosen.action_type() {
            ActionType::RonAgari | ActionType::TsumoAgari => {
                self.wins.load::<F>(o, o.win_of(action)?)?;
                for field in 0..win_exact::COUNT {
                    out.action_exact(action as usize, field, self.wins.value(field), win_exact::SCALES[field])?;
                }
            }
            ActionType::RiichiDahai => {
                let at = representative as usize * riichi_exact::COUNT;
                for field in 0..riichi_exact::COUNT {
                    let scale = de::SCALES[riichi_exact::SOURCE[field]];
                    out.action_exact(action as usize, field, self.riichi_exact[at + field], scale)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn write_transition<F: Format>(&mut self, o: &Observation, out: &mut InputWriter<F>, action: i32, chosen: &Action, index: i32, transition: usize) -> Res<()> {
        let t = chosen.action_type();
        self.hands.advance(o, &self.tiles, action, index)?;
        let after = self.hands.after();
        let discard = self.hands.discard();
        let discarded = discard.map_or(NONE, |d| d.tile_type());
        let dora = after.dora(&self.tiles);
        let menzen = after.is_menzen();
        let mut token = out.transition(transition)?;
        token.value(xf::ACTION, type_ordinal(t))?;
        token.id(xf::MAIN_TILE, self.suits.tile(chosen.tile_type()))?;
        token.value(xf::TILE_SELECTION, chosen.tile_selection() as i32)?;
        if let Some(d) = discard {
            // a chi/pon's call discard is another action than the call itself
            if d != *chosen {
                token.id(xf::CALL_DISCARD, self.suits.tile(discarded))?;
                token.flag(xf::CALL_DISCARD_AKA, d.uses_aka_tile_from_hand())?;
            }
        }
        token.flag(xf::MENZEN, menzen)?;
        token.count(xf::DORA, dora)?;
        if F::V4 {
            token.value(TRANSITION4_ABORTS, self.aborts.after(chosen, discard))?;
        }
        let mut ukeire = 0u64;
        let mut wait_mask = 0u64;
        let mut stance = Stance::Dama;
        if terminal(t) {
            write_win(o, out, transition, action, t)?;
        } else {
            self.shapes.analyze(self.hands.after(), &self.tiles, self.hands.slot())?;
            let shapes = &self.shapes;
            ukeire = shapes.ukeire();
            wait_mask = shapes.waits();
            let furiten = self.furiten::<F>(t, discard, wait_mask);
            let mut token = out.transition(transition)?;
            token.id(xf::SHANTEN, shapes.minimum())?;
            token.id(xf::STANDARD_SHANTEN, shapes.standard())?;
            if shapes.special() {
                token.id(xf::CHIITOI_SHANTEN, shapes.chiitoi())?;
                token.id(xf::KOKUSHI_SHANTEN, shapes.kokushi())?;
            }
            token.count(xf::UKEIRE_KINDS, ukeire.count_ones() as i32)?;
            token.count(xf::WAIT_KINDS, wait_mask.count_ones() as i32)?;
            token.value(xf::FURITEN, furiten)?;
            let live = shapes.live_ukeire();
            out.transition_scalar(transition, scalar::LIVE_UKEIRE, live as f32)?;
            for draws in 1..=3 {
                out.transition_scalar(transition, scalar::HIT_WITHIN_1 + draws - 1, shapes.hit_within(draws))?;
            }
            // v4: what a discard leaves, on the tile's token (a red five's only if it is the only five to discard)
            let mut tile = None;
            let bit = 1u64 << chosen.tile_type().max(0);
            if F::V4 && t == ActionType::Dahai && o.representative(action)? == action {
                if !chosen.uses_aka_tile_from_hand() || self.discard_written & bit == 0 {
                    self.discard_written |= bit;
                    tile = Some(self.suits.tile(chosen.tile_type()) as usize);
                }
            } else if F::V4 && t == ActionType::RiichiDahai {
                out.tile(self.suits.tile(chosen.tile_type()) as usize)?.flag(t4::DISCARD_RIICHI, true)?;
            }
            if let Some(tile) = tile {
                let mut token = out.tile(tile)?;
                token.id(t4::DISCARD_SHANTEN, shapes.minimum())?;
                token.count(t4::DISCARD_UKEIRE_KINDS, ukeire.count_ones() as i32)?;
                token.count(t4::DISCARD_WAIT_KINDS, wait_mask.count_ones() as i32)?;
                token.value(t4::DISCARD_FURITEN, furiten)?;
                token.count(t4::DISCARD_DORA, dora)?;
                token.flag(t4::DISCARD_TENPAI, wait_mask != 0)?;
                for draws in 1..=3 {
                    let level = (shapes.hit_within(draws) * PROBABILITY_LEVELS as f32 + 0.5).floor() as i32;
                    token.level_at(t4::DISCARD_HIT_WITHIN, draws - 1, level)?;
                }
                token.level(t4::DISCARD_LIVE_WAITS, self.tiles.live_copies(wait_mask))?;
            }
            if index == 0 {
                self.prior_shanten[action as usize] = shapes.minimum();
                self.prior_ukeire[action as usize] = live;
            }
            if wait_mask != 0 {
                let riichi = self.transition_riichi(t);
                stance = if riichi == RiichiState::None { Stance::Dama } else { Stance::Riichi };
                self.waits.score(self.hands.after(), wait_mask, &self.tiles, seat_wind_tile(o, 0)?, o.round_wind_tile()?, riichi)?;
                let (ron, tsumo) = (self.live_yaku_waits(WinMethod::Ron)?, self.live_yaku_waits(WinMethod::Tsumo)?);
                out.transition_scalar(transition, scalar::LIVE_RON_YAKU_WAITS, ron as f32)?;
                out.transition_scalar(transition, scalar::LIVE_TSUMO_YAKU_WAITS, tsumo as f32)?;
                if let Some(tile) = tile {
                    let mut token = out.tile(tile)?;
                    token.level(t4::DISCARD_LIVE_RON_YAKU_WAITS, ron)?;
                    token.level(t4::DISCARD_LIVE_TSUMO_YAKU_WAITS, tsumo)?;
                }
                let ron_blocked = furiten == fk::DISCARD || furiten == fk::RIICHI_PERSISTENT;
                let declares = t == ActionType::RiichiDahai;
                self.projection.project::<F>(&self.waits, stance, declares, ron_blocked, &self.tiles, wait_mask)?;
                for field in 0..de::COUNT {
                    let value = self.projection.value(field);
                    out.discard_exact(transition, field, value)?;
                    self.declared[field] = value;
                }
                if declares {
                    self.projection.project::<F>(&self.waits, Stance::Dama, false, ron_blocked, &self.tiles, wait_mask)?;
                    let at = action as usize * riichi_exact::COUNT;
                    for field in 0..riichi_exact::COUNT {
                        let source = riichi_exact::SOURCE[field];
                        self.riichi_exact[at + field] = self.declared[source] - self.projection.value(source);
                    }
                }
            } else if t == ActionType::RiichiDahai {
                let at = action as usize * riichi_exact::COUNT;
                self.riichi_exact[at..at + riichi_exact::COUNT].fill(0.0);
            }
        }
        self.write_codes(o, out, transition, t, discarded, ukeire, wait_mask, stance)
    }

    fn furiten<F: Format>(&self, t: ActionType, discard: Option<Action>, wait_mask: u64) -> i32 {
        let mut river = self.own_river;
        if let Some(d) = discard {
            river |= 1 << d.tile_type();
        }
        if wait_mask & river != 0 {
            return fk::DISCARD;
        }
        let riichi = self.self_riichi != RiichiState::None;
        if discard.is_some() {
            return if riichi && self.furiten_temporary { fk::RIICHI_PERSISTENT } else { NONE };
        }
        if self.furiten_temporary || if F::V4 { self.wait_offered } else { self.ron_legal && t != ActionType::RonAgari } {
            return if riichi { fk::RIICHI_PERSISTENT } else { fk::TEMPORARY };
        }
        NONE
    }

    fn transition_riichi(&self, t: ActionType) -> RiichiState {
        match t {
            ActionType::RiichiDahai if self.untouched => RiichiState::DoubleRiichi,
            ActionType::RiichiDahai => RiichiState::Riichi,
            _ => self.self_riichi,
        }
    }

    fn live_yaku_waits(&self, method: WinMethod) -> Res<i32> {
        let mut yaku = 0u64;
        for wait in 0..self.waits.waits() {
            if self.waits.available(wait, Stance::Dama, method, WinningTile::Plain)? {
                yaku |= 1 << self.waits.wait_tile(wait);
            }
        }
        Ok(self.tiles.live_copies(yaku))
    }

    #[allow(clippy::too_many_arguments)]
    fn write_codes<F: Format>(
        &self,
        o: &Observation,
        out: &mut InputWriter<F>,
        transition: usize,
        t: ActionType,
        discarded: i32,
        ukeire: u64,
        wait_mask: u64,
        stance: Stance,
    ) -> Res<()> {
        out.codes(transition, key_block::ROUND_FIRST_KEY, &[key_block::ROUND_FIRST_CODE as u8])?;
        let source = match t {
            ActionType::Chi | ActionType::Pon | ActionType::Daiminkan | ActionType::RonAgari => o.last_event_seat()?,
            _ => NONE,
        };
        let seat_codes: [u8; SEATS] = std::array::from_fn(|seat| key_block::seat_code(seat, seat as i32 == source));
        out.codes(transition, key_block::SEAT_FIRST_KEY, &seat_codes)?;
        let after = self.hands.after();
        let mut tile_codes = [key_block::tile_code(0, false, NONE, false)?; TILES];
        let mut with_code = after.concealed_tile_type_mask() | ukeire | wait_mask;
        if discarded >= 0 {
            with_code |= 1 << discarded;
        }
        // v4: bit 0 ukeire, 1 wait, 2 discarded
        let mut digits = [0u8; TILES];
        while with_code != 0 {
            let tile = with_code.trailing_zeros() as i32;
            with_code &= with_code - 1;
            let bit = 1u64 << tile;
            let wait = if wait_mask & bit != 0 { self.wait_class(tile, stance)? } else { NONE };
            digits[self.suits.tile(tile) as usize] =
                (ukeire & bit != 0) as u8 | ((wait != NONE) as u8) << 1 | ((tile == discarded) as u8) << 2;
            tile_codes[self.suits.tile(tile) as usize] = key_block::tile_code(after.count(tile), ukeire & bit != 0, wait, tile == discarded)?;
        }
        if F::V4 {
            out.segment_codes(transition, &self.public_codes, &digits)?;
        }
        out.codes(transition, key_block::TILE_FIRST_KEY, &tile_codes)
    }

    fn wait_class(&self, tile: i32, stance: Stance) -> Res<i32> {
        for wait in 0..self.waits.waits() {
            if self.waits.wait_tile(wait) != tile {
                continue;
            }
            if self.waits.available(wait, stance, WinMethod::Ron, WinningTile::Plain)? {
                let han = self.waits.han(wait, stance, WinMethod::Ron, WinningTile::Plain)?;
                if han == 0 || han >= 6 {
                    return Ok(wait_class::HAN_6_PLUS);
                }
                return Ok(if han >= 3 { wait_class::HAN_3_5 } else { wait_class::HAN_1_2 });
            }
            return Ok(if self.waits.available(wait, stance, WinMethod::Tsumo, WinningTile::Plain)? {
                wait_class::TSUMO_ONLY
            } else {
                NONE
            });
        }
        Err(format!("tile {tile} is not a scored wait"))
    }
}

fn draws_left(o: &Observation) -> Res<i32> {
    let mut wall = o.remaining_wall()?;
    let ahead = match o.decision_kind()? {
        DecisionKind::Turn | DecisionKind::PostCallDahai => SEATS as i32,
        DecisionKind::Response => (-o.last_event_seat()?).rem_euclid(SEATS as i32),
        DecisionKind::Chankan => {
            wall -= 1;
            (-o.last_event_seat()?).rem_euclid(SEATS as i32)
        }
    };
    Ok(if wall < ahead { 0 } else { (wall - ahead) / SEATS as i32 + 1 })
}

fn west_possible(o: &Observation) -> Res<bool> {
    let kyoku = o.kyoku()?;
    if !(SOUTH_END_KYOKU..WEST_END_KYOKU).contains(&kyoku) {
        return Ok(false);
    }
    let mut top = i32::MIN;
    for seat in 0..SEATS as i32 {
        top = top.max(o.score(seat)?);
    }
    Ok(top < TOP_THRESHOLD)
}

/// The plain discard of a riichi's tile (v4: the same copy of it, drawn or from the hand).
fn dama_of<F: Format>(o: &Observation, riichi: &Action) -> Res<i32> {
    let identity = riichi.discard_identity_index();
    for action in 0..o.legal_actions() {
        let candidate = o.action(action)?;
        if candidate.action_type() == ActionType::Dahai && candidate.discard_identity_index() == identity
            && (!F::V4 || candidate.tile_selection() == riichi.tile_selection())
        {
            return Ok(action);
        }
    }
    Err(format!("riichi discard has no dama discard: {riichi:?}"))
}

fn write_win<F: Format>(o: &Observation, out: &mut InputWriter<F>, transition: usize, action: i32, t: ActionType) -> Res<()> {
    if t == ActionType::KyushuKyuhai {
        return Ok(());
    }
    let win = o.win_of(action)?;
    let mut token = out.transition(transition)?;
    token.count(xf::WIN_HAN, saturated(o.win_han(win)?, HAN_SATURATION)?)?;
    token.count(xf::WIN_FU, o.win_fu_code(win)?)?;
    token.count(xf::WIN_YAKUMAN, o.win_yakuman(win)?)?;
    token.count(xf::URA_INDICATORS, if o.win_ura_eligible(win)? { o.win_ura_indicators(win)? } else { 0 })?;
    Ok(())
}
