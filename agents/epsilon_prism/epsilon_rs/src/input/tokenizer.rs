// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `prism/input/Tokenizer.java`: turns one observation record O into the round, seat, tile, event, relation
//! and transition tokens, the action columns, the exact values and the priors of one row.
use super::facts::{
    open_suit, seat_wind_tile, yakuhai, EventTable, ScoreLadder, SeatFacts, SuitCanonicalizer, TileCounts, TileSafety, PASS_COUNT,
};
use super::hands::{terminal, ShapeAnalysis, TransitionHands, CURRENT};
use super::schema::{
    discard_exact as de, event as ef, furiten as fk, key_block, prior_shanten, prior_ukeire, public_event, relation as rf,
    riichi_exact, role, round as rdf, saturated, scalar, seat as sf, tile as tf, transition as xf, wait_class, win_exact, Axis,
    HAN_SATURATION, MAX_LEGAL_ACTIONS, SAFETIES, SEATS, STICK_SATURATION, TILES,
};
use super::waits::{Stance, WaitProjection, WaitScoring, WinFacts, WinningTile};
use super::writer::InputWriter;
use crate::action::{Action, ActionType};
use crate::engine::DecisionKind;
use crate::hand::HandView;
use crate::observe::Observation;
use crate::scoring::{RiichiState, WinMethod};
use crate::shape::HandShapeView;
use crate::tile::TON;

type Res<T> = Result<T, String>;

const NONE: i32 = -1;
const THIRTEEN: i32 = 13;
const SOUTH_END_KYOKU: i32 = 7;
const WEST_END_KYOKU: i32 = 11;
const TOP_THRESHOLD: i32 = 30000;
/// `ScoreLadder.Pass` fields, in pass order.
const PASS_FIELDS: [usize; PASS_COUNT] =
    [sf::PASS_BY_DIRECT_RON, sf::PASS_BY_OTHER_RON, sf::PASS_BY_TSUMO, sf::PASSED_BY_RON, sf::PASSED_BY_TSUMO];

/// `Tokenizer`.
pub struct Tokenizer {
    events: EventTable,
    tiles: TileCounts,
    suits: SuitCanonicalizer,
    seats: SeatFacts,
    safety: TileSafety,
    ladder: ScoreLadder,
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
}

impl Default for Tokenizer {
    fn default() -> Self {
        Tokenizer {
            events: EventTable::default(),
            tiles: TileCounts::default(),
            suits: SuitCanonicalizer::default(),
            seats: SeatFacts::default(),
            safety: TileSafety::default(),
            ladder: ScoreLadder::default(),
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
        }
    }
}

/// `Action.Type` ordinal.
fn type_ordinal(t: ActionType) -> i32 {
    t as i32
}

impl Tokenizer {
    /// `BatchPlan.add` + `InputWriter.bind` + `write`: tokenizes `o` into `out`'s one row.
    pub fn write(&mut self, o: &Observation, out: &mut InputWriter) -> Res<()> {
        out.bind(o.public_events()? as usize, o.transitions()? as usize, o.legal_actions() as usize)?;
        self.events.load(o)?;
        self.tiles.load(o, &self.events)?;
        self.suits.load(o, &self.events, &self.tiles)?;
        self.seats.load(o, &self.events, &self.tiles)?;
        self.safety.load(&self.events);
        self.ladder.load(o)?;
        self.projection.load(o)?;
        self.hands.load(o, &self.tiles, &self.events)?;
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
        self.write_round(o, out)?;
        self.write_seats(o, out)?;
        self.write_tiles(o, out)?;
        self.write_events(o, out)?;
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

    fn write_round(&mut self, o: &Observation, out: &mut InputWriter) -> Res<()> {
        let riichi = self.self_riichi != RiichiState::None;
        let round = out.round()?;
        round.value(rdf::DECISION_KIND, o.decision_kind()?.ordinal())?;
        round.value(rdf::ROUND_WIND, o.round_wind_tile()? - TON)?;
        round.id(rdf::KYOKU, o.kyoku()?)?;
        round.count(rdf::HONBA, saturated(o.honba()?, STICK_SATURATION)?)?;
        round.count(rdf::KYOTAKU, saturated(o.kyotaku()?, STICK_SATURATION)?)?;
        round.count(rdf::DRAWS_LEFT, draws_left(o)?)?;
        round.count(rdf::KANS, self.events.kans())?;
        round.flag(rdf::LAST_LIVE_TILE, o.remaining_wall()? == 0)?;
        round.flag(rdf::FIRST_CYCLE, o.first_cycle())?;
        round.flag(rdf::CALL_MADE, o.call_made())?;
        round.flag(rdf::WEST_POSSIBLE, west_possible(o)?)?;
        round.flag(rdf::FURITEN_DISCARD, self.current_waits & self.safety.river(0) != 0)?;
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
        out.relation(Axis::Row, 0)?.id(rf::EVENT, self.events.public_events())?;
        Ok(())
    }

    fn write_seats(&mut self, o: &Observation, out: &mut InputWriter) -> Res<()> {
        let own = o.score(0)?;
        for seat in 0..SEATS {
            let s = seat as i32;
            let token = out.seat(seat)?;
            token.id(sf::RELATIVE_SEAT, s)?;
            token.value(sf::WIND, (s - o.dealer()?).rem_euclid(SEATS as i32))?;
            token.id(sf::RANK, self.seats.rank(seat))?;
            token.value(sf::RIICHI, o.riichi(s)? as i32)?;
            token.flag(sf::IPPATSU, o.ippatsu(s)?)?;
            token.flag(sf::MENZEN, self.seats.menzen(seat))?;
            token.flag(sf::BEFORE_FIRST_DISCARD, o.before_first_discard(s)?)?;
            token.count(sf::MELDS, self.events.meld_count(seat) as i32)?;
            token.count(sf::KANS, self.seats.kans(seat))?;
            token.count(sf::DISCARDS, self.events.discards(seat))?;
            token.count(sf::OPEN_YAKUHAI_HAN, self.seats.yakuhai_han(seat))?;
            token.value(sf::OPEN_SUIT, open_suit(self.seats.open_suit(seat), &self.suits))?;
            token.flag(sf::OPEN_TANYAO, self.seats.tanyao(seat))?;
            token.flag(sf::OPEN_TRIPLETS, self.seats.triplets(seat))?;
            token.count(sf::OPEN_DORA, self.seats.open_dora(seat))?;
            token.flag(sf::NAGASHI, self.seats.nagashi(seat))?;
            if seat != 0 {
                for (pass, &field) in PASS_FIELDS.iter().enumerate() {
                    token.value(field, self.ladder.grade(seat, pass))?;
                }
            }
            let score = o.score(s)?;
            out.seat_scalar(seat, scalar::SEAT_SCORE, score as f32)?;
            out.seat_scalar(seat, scalar::SEAT_GAP_TO_SELF, (score - own) as f32)?;
            let relation = out.relation(Axis::Seat, seat)?;
            relation.id(rf::OWNER, s)?;
            relation.id(rf::OWNER_RIICHI_EVENT, self.events.position(self.events.riichi_declaration(seat)))?;
            relation.id(rf::OWNER_LAST_DISCARD_EVENT, self.events.position(self.events.last_discard(seat)))?;
        }
        Ok(())
    }

    fn write_tiles(&mut self, o: &Observation, out: &mut InputWriter) -> Res<()> {
        for canonical in 0..TILES {
            let t = self.suits.physical(canonical);
            let token = out.tile(canonical)?;
            token.id(tf::TILE, canonical as i32)?;
            token.count(tf::HAND, self.tiles.hand(t))?;
            token.count(tf::VISIBLE, self.tiles.visible(t))?;
            token.count(tf::UNSEEN, self.tiles.unseen(t))?;
            token.count(tf::DORA, self.tiles.dora(t))?;
            out.relation(Axis::Tile, canonical)?.id(rf::TILE, canonical as i32)?;
        }
        let drawn = o.drawn_tile()?;
        self.flags(out, tf::HAND_AKA, super::facts::aka_tiles(o.hand_aka_mask()?))?;
        self.flags(out, tf::DRAWN, if drawn < 0 { 0 } else { 1 << drawn })?;
        self.flags(out, tf::UNSEEN_AKA, self.tiles.unseen_aka())?;
        self.flags(out, tf::OWN_RIVER, self.safety.river(0))?;
        self.flags(out, tf::CURRENT_WAIT, self.current_waits)?;
        self.flags(out, tf::CURRENT_UKEIRE, self.current_ukeire)?;
        for seat in 1..SEATS {
            for safe in 0..SAFETIES {
                let mut rest = self.suits.mask(self.safety.mask(seat, safe));
                while rest != 0 {
                    let canonical = rest.trailing_zeros() as usize;
                    out.tile(canonical)?.value_at(tf::SAFETY, seat - 1, safe as i32)?;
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
                    out.tile(self.suits.tile(honor) as usize)?.count_at(tf::YAKUHAI, seat, han)?;
                }
            }
        }
        Ok(())
    }

    fn flags(&self, out: &mut InputWriter, field: usize, physical_tiles: u64) -> Res<()> {
        let mut rest = self.suits.mask(physical_tiles);
        while rest != 0 {
            out.tile(rest.trailing_zeros() as usize)?.flag(field, true)?;
            rest &= rest - 1;
        }
        Ok(())
    }

    fn write_events(&mut self, o: &Observation, out: &mut InputWriter) -> Res<()> {
        let ev = &self.events;
        let count = ev.public_events();
        for position in 0..count {
            let p = position as usize;
            out.relation(Axis::Event, p)?.id(rf::EVENT, position)?;
            out.event_scalar(p, (count - 1 - position) as f32)?;
            let e = ev.entity(position);
            if e < 0 {
                let kan = -1 - e;
                let indicator = self.suits.tile(o.indicator_tile(kan + 1)?);
                let token = out.event(p)?;
                token.value(ef::KIND, public_event::DORA_INDICATOR)?;
                token.id(ef::TILE, indicator)?;
                let relation = out.relation(Axis::Event, p)?;
                relation.id(rf::TILE, indicator)?;
                relation.id(rf::LINK, ev.position(ev.kan_event(kan)))?;
                continue;
            }
            let author = ev.author(e);
            let t = self.suits.tile(ev.tile(e));
            let declaration = ev.riichi_declaration(author as usize);
            let token = out.event(p)?;
            token.value(ef::KIND, ev.kind(e))?;
            token.id(ef::AUTHOR, author)?;
            token.id(ef::TILE, t)?;
            token.flag(ef::AUTHOR_IN_RIICHI, declaration >= 0 && declaration < e)?;
            match ev.meld(e) {
                None => {
                    token.flag(ef::AKA, ev.aka(e))?;
                    token.flag(ef::TSUMOGIRI, ev.tsumogiri(e))?;
                    token.flag(ef::RIICHI_DECLARATION, ev.riichi(e))?;
                    token.id(ef::CALLED_BY, ev.called_by(e))?;
                    token.id(ef::DISCARD_INDEX, ev.discard_index(e))?;
                }
                Some(meld) => {
                    let offset = meld.relative_source().player_offset();
                    token.id(ef::CALLED_TILE, self.suits.tile(meld.called_tile_type()))?;
                    token.id(ef::SOURCE, if offset < 0 { NONE } else { (author + offset) % SEATS as i32 })?;
                    token.value(ef::AKA_SOURCE, meld.aka_source().ordinal())?;
                }
            }
            let relation = out.relation(Axis::Event, p)?;
            relation.id(rf::TILE, t)?;
            relation.id(rf::OWNER, author)?;
            relation.id(rf::OWNER_RIICHI_EVENT, ev.position(declaration))?;
            relation.id(rf::OWNER_LAST_DISCARD_EVENT, ev.position(ev.last_discard(author as usize)))?;
            relation.id(rf::LINK, ev.position(ev.link(e)))?;
        }
        Ok(())
    }

    fn write_actions(&mut self, o: &Observation, out: &mut InputWriter) -> Res<()> {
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
        let mut transition = 0usize;
        for action in 0..actions {
            let chosen = o.action(action)?;
            let representative = o.representative(action)?;
            let count = if representative == action { o.transitions_of(action)? } else { 0 };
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
                base = dama_of(o, &chosen)?;
            }
            out.action(action as usize, r, self.first_transition[representative as usize], count as usize, base, representative as usize)?;
            self.write_action_exact(o, out, action, &chosen, representative)?;
            if r == role::DISCARD || r == role::RIICHI {
                let rep = representative as usize;
                out.prior(action as usize, prior_shanten(self.prior_shanten[rep]), prior_ukeire(self.prior_ukeire[rep]))?;
            }
        }
        Ok(())
    }

    fn write_action_exact(&mut self, o: &Observation, out: &mut InputWriter, action: i32, chosen: &Action, representative: i32) -> Res<()> {
        match chosen.action_type() {
            ActionType::RonAgari | ActionType::TsumoAgari => {
                self.wins.load(o, o.win_of(action)?)?;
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

    fn write_transition(&mut self, o: &Observation, out: &mut InputWriter, action: i32, chosen: &Action, index: i32, transition: usize) -> Res<()> {
        let t = chosen.action_type();
        self.hands.advance(o, &self.tiles, action, index)?;
        let after = self.hands.after();
        let discard = self.hands.discard();
        let discarded = discard.map_or(NONE, |d| d.tile_type());
        let dora = after.dora(&self.tiles);
        let menzen = after.is_menzen();
        let token = out.transition(transition)?;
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
            let furiten = self.furiten(t, discard, wait_mask);
            let token = out.transition(transition)?;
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
            if index == 0 {
                self.prior_shanten[action as usize] = shapes.minimum();
                self.prior_ukeire[action as usize] = live;
            }
            if wait_mask != 0 {
                let riichi = transition_riichi(o, t, self.self_riichi)?;
                stance = if riichi == RiichiState::None { Stance::Dama } else { Stance::Riichi };
                self.waits.score(self.hands.after(), wait_mask, &self.tiles, seat_wind_tile(o, 0)?, o.round_wind_tile()?, riichi)?;
                out.transition_scalar(transition, scalar::LIVE_RON_YAKU_WAITS, self.live_yaku_waits(WinMethod::Ron)? as f32)?;
                out.transition_scalar(transition, scalar::LIVE_TSUMO_YAKU_WAITS, self.live_yaku_waits(WinMethod::Tsumo)? as f32)?;
                let ron_blocked = furiten == fk::DISCARD || furiten == fk::RIICHI_PERSISTENT;
                let declares = t == ActionType::RiichiDahai;
                self.projection.project(&self.waits, stance, declares, ron_blocked, &self.tiles, wait_mask)?;
                for field in 0..de::COUNT {
                    let value = self.projection.value(field);
                    out.discard_exact(transition, field, value)?;
                    self.declared[field] = value;
                }
                if declares {
                    self.projection.project(&self.waits, Stance::Dama, false, ron_blocked, &self.tiles, wait_mask)?;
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

    fn furiten(&self, t: ActionType, discard: Option<Action>, wait_mask: u64) -> i32 {
        let mut river = self.safety.river(0);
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
        if self.furiten_temporary || self.ron_legal && t != ActionType::RonAgari {
            return if riichi { fk::RIICHI_PERSISTENT } else { fk::TEMPORARY };
        }
        NONE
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
    fn write_codes(
        &self,
        o: &Observation,
        out: &mut InputWriter,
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
        while with_code != 0 {
            let tile = with_code.trailing_zeros() as i32;
            with_code &= with_code - 1;
            let bit = 1u64 << tile;
            let wait = if wait_mask & bit != 0 { self.wait_class(tile, stance)? } else { NONE };
            tile_codes[self.suits.tile(tile) as usize] = key_block::tile_code(after.count(tile), ukeire & bit != 0, wait, tile == discarded)?;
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

fn dama_of(o: &Observation, riichi: &Action) -> Res<i32> {
    let identity = riichi.discard_identity_index();
    for action in 0..o.legal_actions() {
        let candidate = o.action(action)?;
        if candidate.action_type() == ActionType::Dahai && candidate.discard_identity_index() == identity {
            return Ok(action);
        }
    }
    Err(format!("riichi discard has no dama discard: {riichi:?}"))
}

fn write_win(o: &Observation, out: &mut InputWriter, transition: usize, action: i32, t: ActionType) -> Res<()> {
    if t == ActionType::KyushuKyuhai {
        return Ok(());
    }
    let win = o.win_of(action)?;
    let token = out.transition(transition)?;
    token.count(xf::WIN_HAN, saturated(o.win_han(win)?, HAN_SATURATION)?)?;
    token.count(xf::WIN_FU, o.win_fu_code(win)?)?;
    token.count(xf::WIN_YAKUMAN, o.win_yakuman(win)?)?;
    token.count(xf::URA_INDICATORS, if o.win_ura_eligible(win)? { o.win_ura_indicators(win)? } else { 0 })?;
    Ok(())
}

fn transition_riichi(o: &Observation, t: ActionType, current: RiichiState) -> Res<RiichiState> {
    if t == ActionType::RiichiDahai {
        return Ok(if o.before_first_discard(0)? && !o.call_made() { RiichiState::DoubleRiichi } else { RiichiState::Riichi });
    }
    Ok(current)
}
