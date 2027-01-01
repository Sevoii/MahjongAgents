// SPDX-License-Identifier: GPL-3.0-or-later
//! Ports of `prism/observe/ObservationWriter.java` and `ObservationArena.java`: the public observation and the legal
//! actions of one decision into the record O (layout in [`super::schema`]).
//!
//! The writer reads rule facts from the engine and does not analyse anything itself: the decision kind comes from the
//! caller, the discards allowed after each chi/pon from `PostCallDiscards` on the projected hand, and each immediate
//! win's public consequences from `WinSettlementProjection`. Events are copied from the engine's public event log.
//! The record starts zeroed and a zero field reads its minimum, so minimums are never written (Java's `header` /
//! `write` / `flag` helpers); one-word records are packed and stored whole.
use super::event_records::{relative, EventRecords};
use super::public::PublicObservation;
use super::reader::Observation;
use super::schema::{
    self, call_discard as cd_bits, hand as hand_bits, header, legal as legal_bits, schema, seat as seat_bits,
    win as win_bits, LastEvent, Section, MAX_CALL_DISCARDS, MAX_LEGAL_ACTIONS,
};
use crate::action::Action;
use crate::engine::{post_call_discards, DecisionKind, WinSettlementProjection};
use crate::hand::Hand;
use crate::round::{TurnEvent, NUM_PLAYERS};
use crate::scoring::{HandScoreEvaluator, RiichiState};
use crate::shape::HandShapeView;

type Res<T> = Result<T, String>;

/// `ObservationArena`: a growing run of words that records are allocated from (zeroed on allocation).
#[derive(Default)]
pub struct ObservationArena {
    words: Vec<u64>,
    size: usize,
}

impl ObservationArena {
    pub fn new(initial_longs: usize) -> Self {
        ObservationArena { words: vec![0; initial_longs.max(1)], size: 0 }
    }
    /// Allocates `longs` zeroed words; returns their start.
    pub fn allocate(&mut self, longs: usize) -> usize {
        let at = self.size;
        let end = at + longs;
        if end > self.words.len() {
            let grown = end.max(self.words.len() * 2);
            self.words.resize(grown, 0);
        }
        self.words[at..end].fill(0);
        self.size = end;
        at
    }
    pub fn words(&self) -> &[u64] {
        &self.words
    }
    pub fn size(&self) -> usize {
        self.size
    }
    pub fn clear(&mut self) {
        self.size = 0;
    }
}

/// `ObservationWriter`: one per thread (it keeps scratch buffers).
#[derive(Default)]
pub struct ObservationWriter {
    after_call: Hand,
    discards: Vec<Action>,
    scores: HandScoreEvaluator,
    projection: WinSettlementProjection,
    call_discard_counts: [u8; MAX_LEGAL_ACTIONS],
    call_discard_actions: Vec<i32>,
    header_draft: [u64; 2],
    start: [usize; 7],
    observer: i32,
}

impl ObservationWriter {
    pub fn new() -> Self {
        Self::default()
    }

    /// `capture`: writes O for `o` and `legal` (engine order, 1 to 32 actions) into `into`; returns its start.
    /// `events` are the observer's records of the round so far.
    pub fn capture(
        &mut self,
        o: &PublicObservation,
        kind: DecisionKind,
        legal: &[Action],
        events: &mut EventRecords,
        into: &mut ObservationArena,
    ) -> Res<usize> {
        if legal.is_empty() {
            return Err("no legal action".into());
        }
        if legal.len() > MAX_LEGAL_ACTIONS {
            return Err(format!("legal actions exceed the O field: {}", legal.len()));
        }
        self.observer = o.observer();
        let call_discards = self.project_calls(o, legal)?;
        let wins = legal.iter().filter(|a| schema::has_win(a.action_type())).count() as i32;
        self.write_header(o, kind, legal, call_discards, wins)?;
        let longs = schema::place(&self.header_draft, 0, &mut self.start)?;
        let base = into.allocate(longs);
        let words = &mut into.words[..];
        words[base..base + 2].copy_from_slice(&self.header_draft);
        self.write_seats(o, words, base)?;
        self.write_hand(o, words, base)?;
        events.write(o.events(), self.observer, &mut words[self.at(base, Section::Event)..])?;
        self.write_legal(legal, words, base)?;
        self.write_wins(o, legal, words, base)?;

        let (transitions, kans) = {
            let written = Observation::bind(into.words(), base)?;
            (written.count_transitions()?, written.kan_dora_indicators()?)
        };
        write(&mut into.words, base, 0, header::TRANSITIONS, transitions, &schema().header)?;
        if kans > 0 {
            let written = Observation::bind(into.words(), base)?;
            for kan in 0..kans {
                written.kan_dora_event(kan)?;
            }
        }
        Ok(base)
    }

    fn at(&self, base: usize, section: Section) -> usize {
        base + self.start[section as usize]
    }

    fn relative(&self, player: i32) -> i32 {
        relative(player, self.observer)
    }

    fn absolute(&self, seat: i32) -> i32 {
        (self.observer + seat) % NUM_PLAYERS
    }

    /// The header goes to a draft first (the event and action counts size the record).
    fn write_header(
        &mut self,
        o: &PublicObservation,
        kind: DecisionKind,
        legal: &[Action],
        call_discards: i32,
        wins: i32,
    ) -> Res<()> {
        self.header_draft = [0; 2];
        self.header(header::DECISION_KIND, kind.ordinal())?;
        self.header(header::OBSERVER, self.observer)?;
        self.header(header::DEALER, self.relative(o.dealer()))?;
        self.header(header::KYOKU, o.round_index())?;
        self.header(header::HONBA, o.honba())?;
        self.header(header::KYOTAKU, o.riichi_sticks())?;
        self.header(header::WALL, o.remaining_wall_tiles())?;
        self.flag(header::FURITEN_TEMPORARY, o.is_temporary_furiten(self.observer)?)?;
        match o.turn_event() {
            TurnEvent::Draw(d) => {
                self.last_event(LastEvent::Draw, d.player, d.tile_type(), d.is_aka_tile())?;
                self.flag(header::LAST_EVENT_RINSHAN, d.is_rinshan_draw())?;
                self.flag(header::DEFERRED_DORA, d.dora_reveal_pending)?;
            }
            TurnEvent::Discard(d) => self.last_event(LastEvent::Discard, d.player, d.tile_type, d.aka)?,
            TurnEvent::Kan(k) => {
                self.last_event(LastEvent::KanAttempt, k.player, k.tile_type, k.aka)?;
                self.header(header::LAST_KAN_KIND, k.kind as i32)?;
                self.flag(header::DEFERRED_DORA, k.dora_reveal_pending)?;
            }
            TurnEvent::None => {}
        }
        self.header(header::HAND_AKA, o.own_hand().concealed_aka_mask())?;
        let dora = o.dora_state();
        let indicators = dora.indicator_count();
        self.header(header::INDICATORS, indicators)?;
        for index in 0..indicators {
            schema().header.put_at(&mut self.header_draft, 0, 0, header::INDICATOR, index, dora.indicator_tile_type(index)?)?;
        }
        self.header(header::INDICATOR_AKA, dora.visible_indicator_aka_mask())?;
        self.header(header::EVENTS, o.events().size())?;
        self.header(header::LEGAL_ACTIONS, legal.len() as i32)?;
        self.header(header::CALL_DISCARDS, call_discards)?;
        self.header(header::WINS, wins)
    }

    fn last_event(&mut self, kind: LastEvent, player: i32, tile: i32, aka: bool) -> Res<()> {
        self.header(header::LAST_EVENT, kind as i32)?;
        self.header(header::LAST_EVENT_SEAT, self.relative(player))?;
        self.header(header::LAST_EVENT_TILE, tile)?;
        self.flag(header::LAST_EVENT_AKA, aka)
    }

    fn write_seats(&self, o: &PublicObservation, words: &mut [u64], base: usize) -> Res<()> {
        let s = &schema().seat;
        let at = self.at(base, Section::Seat);
        for seat in 0..NUM_PLAYERS {
            let player = self.absolute(seat);
            let riichi = if o.is_double_riichi(player) {
                RiichiState::DoubleRiichi
            } else if o.is_riichi(player) {
                RiichiState::Riichi
            } else {
                RiichiState::None
            };
            let mut record = s.with(0, seat_bits::SCORE, schema::encode_points(o.score(player))?)?;
            record = s.with(record, seat_bits::RIICHI, riichi as i32)?;
            record = s.with(record, seat_bits::IPPATSU, o.is_ippatsu(player) as i32)?;
            s.put_record(words, at, seat as usize, record)?;
        }
        Ok(())
    }

    /// Counts of the tile types in the concealed hand.
    fn write_hand(&self, o: &PublicObservation, words: &mut [u64], base: usize) -> Res<()> {
        let at = self.at(base, Section::Hand);
        let hand = o.own_hand();
        let mut tiles = hand.concealed_tile_type_mask();
        while tiles != 0 {
            let t = tiles.trailing_zeros() as i32;
            schema().hand.put_at(words, at, 0, hand_bits::COUNT, t, hand.count(t))?;
            tiles &= tiles - 1;
        }
        Ok(())
    }

    /// Each chi/pon's discards (in `PostCallDiscards` order) into the scratch lists; returns their total.
    fn project_calls(&mut self, o: &PublicObservation, legal: &[Action]) -> Res<i32> {
        self.call_discard_actions.clear();
        let mut total = 0;
        for (i, call) in legal.iter().enumerate() {
            if !schema::has_call_discards(call.action_type()) {
                self.call_discard_counts[i] = 0;
                continue;
            }
            let meld = o.project_call(call, &mut self.after_call)?;
            let count = post_call_discards(&self.after_call, &meld, &mut self.discards)? as i32;
            if count < 1 {
                return Err(format!("call has no discard after it: {call:?}"));
            }
            if count > MAX_CALL_DISCARDS {
                return Err(format!("call discards exceed the O field: {count}"));
            }
            for d in &self.discards {
                self.call_discard_actions.push(d.to_index());
            }
            self.call_discard_counts[i] = count as u8;
            total += count;
        }
        Ok(total)
    }

    fn write_legal(&self, legal: &[Action], words: &mut [u64], base: usize) -> Res<()> {
        let s = schema();
        let at = self.at(base, Section::Legal);
        let discards_at = self.at(base, Section::CallDiscard);
        let mut next = 0;
        for (i, chosen) in legal.iter().enumerate() {
            let mut record = s.legal.with(0, legal_bits::ACTION, chosen.to_index())?;
            if schema::has_call_discards(chosen.action_type()) {
                let count = self.call_discard_counts[i] as i32;
                record = s.legal.with(record, legal_bits::CALL_DISCARDS, count)?;
                for _ in 0..count {
                    write(words, discards_at, next, cd_bits::ACTION, self.call_discard_actions[next], &s.call_discard)?;
                    next += 1;
                }
            }
            s.legal.put_record(words, at, i, record)?;
        }
        Ok(())
    }

    /// Each immediate win's public projection.
    fn write_wins(&mut self, o: &PublicObservation, legal: &[Action], words: &mut [u64], base: usize) -> Res<()> {
        let w = &schema().win;
        let at = self.at(base, Section::Win);
        let mut win = 0;
        for chosen in legal {
            if !schema::has_win(chosen.action_type()) {
                continue;
            }
            o.project_win(chosen, &mut self.scores, &mut self.projection)?;
            let p = &self.projection;
            let score = p.visible_score();
            write(words, at, win, win_bits::HAN, score.visible_han, w)?;
            write(words, at, win, win_bits::FU_CODE, schema::encode_fu(score.visible_han, score.fu)?, w)?;
            write(words, at, win, win_bits::YAKUMAN, score.yakuman_multiplier(), w)?;
            write(words, at, win, win_bits::PAO, (p.pao_applies() && !(o.is_v4() && p.liable_dealt_in())) as i32, w)?;
            write(words, at, win, win_bits::URA_ELIGIBLE, p.ura_eligible() as i32, w)?;
            write(words, at, win, win_bits::URA_INDICATORS, p.ura_indicator_count(), w)?;
            write(words, at, win, win_bits::SETTLEMENT, p.settlement_assumption() as i32, w)?;
            for seat in 0..NUM_PLAYERS {
                let player = self.absolute(seat);
                write_at(words, at, win, win_bits::RANK, seat, p.projected_rank(player), w)?;
                write_at(words, at, win, win_bits::PAYMENT, seat, schema::encode_points(p.payment_floor(player))?, w)?;
            }
            win += 1;
        }
        Ok(())
    }

    /// Writes a header field to the draft unless it is the minimum.
    fn header(&mut self, field: usize, value: i32) -> Res<()> {
        let h = &schema().header;
        if value != h.min(field) {
            h.put(&mut self.header_draft, 0, 0, field, value)?;
        }
        Ok(())
    }

    fn flag(&mut self, field: usize, value: bool) -> Res<()> {
        if value {
            schema().header.put(&mut self.header_draft, 0, 0, field, 1)?;
        }
        Ok(())
    }
}

/// Writes a field unless it is the minimum (a zero field reads the minimum).
fn write(
    words: &mut [u64],
    at: usize,
    record: usize,
    field: usize,
    value: i32,
    layout: &super::codec::BitLayout,
) -> Res<()> {
    if value != layout.min(field) {
        layout.put(words, at, record, field, value)?;
    }
    Ok(())
}

/// Writes one repeat of a repeated field unless it is the minimum.
fn write_at(
    words: &mut [u64],
    at: usize,
    record: usize,
    field: usize,
    index: i32,
    value: i32,
    layout: &super::codec::BitLayout,
) -> Res<()> {
    if value != layout.min(field) {
        layout.put_at(words, at, record, field, index, value)?;
    }
    Ok(())
}
