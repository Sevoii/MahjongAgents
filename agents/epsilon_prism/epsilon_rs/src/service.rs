// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of the stream logic of `java/oracle/EpsilonService.java` (`Stream`, `applyEvent`, `decide`, `toMjai`, `compareServer`,
//! `stepStream`): one seat's mjai events in, the decision they open out (none / forced / decision / error) with the
//! legal actions in Epsilon's order and their mjai replies. A decision also carries its observation record O (slice 4,
//! the front half of Java's `Encoder.encode`) and the decision kind the record was written with, which must agree with
//! the kind the stepping expects; the tokenizer and view blocks are slice 5.
use crate::action::{Action, ActionType};
use crate::engine::{post_call_discards, ActionGenerator, RonStatus, RIICHI_COST};
use crate::hand::Hand;
use crate::input::facts::RoundFacts;
use crate::input::schema::{Generation, V2, V4};
use crate::input::{view_block, InputWriter, Tokenizer};
use crate::observe::{EventRecords, Observation, ObservationArena, ObservationWriter, PublicObservation};
use crate::round::event::{self, Body, Consumed, Event, EventKind, Events, Move, MoveKind};
use crate::round::mjai::{get_str, marker_type, str_of};
use crate::round::{GameState, MjaiRoundState, ResponseSource, TurnEvent};
use crate::shape::HandShapeView;
use crate::tile;
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as _;

type Res<T> = Result<T, String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trigger {
    None = 0,
    Turn = 1,
    PostCall = 2,
    Response = 3,
}

pub use crate::engine::DecisionKind;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Legal {
    pub action: Action,
    pub mjai: Move,
    /// The discard that follows a `reach` reply.
    pub followup: Option<Move>,
}

/// `EpsilonService.Result`.
#[derive(Clone, Debug, Default)]
pub struct StepResult {
    pub stream: String,
    /// none | forced | decision | error
    pub kind: &'static str,
    pub dkind: Option<DecisionKind>,
    pub error: Option<String>,
    pub legal: Option<Vec<Legal>>,
    pub reach_followup: bool,
    pub events: i32,
    /// -1 when not set (an error before any event).
    pub consumed: i32,
    pub repairs: i32,
    pub possible_diff: Option<Value>,
    /// A decision's raw view block (`Encoder.block`, docs/encoding-format.md).
    pub block: Option<Vec<u8>>,
}

impl StepResult {
    fn new(stream: &str, events: i32) -> Self {
        StepResult { stream: stream.to_string(), events, consumed: -1, ..Default::default() }
    }

    /// An "error" result (a stream broken by `message`).
    pub fn error(stream: &str, message: String) -> Self {
        StepResult { kind: "error", error: Some(message), ..StepResult::new(stream, 0) }
    }
}

/// Options of one step item (`StepItem` on the Python side).
#[derive(Clone, Debug, Default)]
pub struct StepOptions {
    pub reach_allowed: bool,
    pub assume_reach_accepted: bool,
    pub possible_actions: Option<Vec<Value>>,
}

/// `EpsilonService.Stream`.
pub struct Stream {
    pub id: String,
    pub seat: i32,
    pub st: MjaiRoundState,
    pub event_count: i32,
    pub trigger: Trigger,
    pub cause_index: i32,
    pub reach_followup: bool,
    pub pending_ron: Option<RonStatus>,
    pub pending_offered: bool,
    pub broken: bool,
    pub error: Option<String>,
    /// index of the event being applied, in the run it came with
    at: usize,
    pub replay_state: bool,
    pub kan_actor: i32,
    pub repair_tsumogiri: bool,
    pub repairs: i32,
    pub pending_reach: i32,
    pub assumed_accept: i32,
    /// what the encoder keeps of the round between this seat's decisions
    records: EventRecords,
    facts: RoundFacts,
}

impl Stream {
    pub fn new(id: &str, seat: i32, replay_state: bool, repair_tsumogiri: bool) -> Stream {
        Stream {
            id: id.to_string(),
            seat,
            st: MjaiRoundState::new(seat),
            event_count: 0,
            trigger: Trigger::None,
            cause_index: -1,
            reach_followup: false,
            pending_ron: None,
            pending_offered: false,
            broken: false,
            error: None,
            at: 0,
            replay_state,
            kan_actor: -1,
            repair_tsumogiri,
            repairs: 0,
            pending_reach: -1,
            assumed_accept: -1,
            records: EventRecords::default(),
            facts: RoundFacts::default(),
        }
    }

    /// Forget the round (after an error), as if the stream had just been opened.
    fn start_over(&mut self) {
        let (events, repairs) = (self.event_count, self.repairs);
        let id = std::mem::take(&mut self.id);
        *self = Stream::new(&id, self.seat, self.replay_state, self.repair_tsumogiri);
        (self.event_count, self.repairs) = (events, repairs);
    }

    pub fn state(&self) -> &GameState {
        self.st.round().state()
    }

    fn set(&mut self, trigger: Trigger, index: i32) {
        self.trigger = trigger;
        self.cause_index = index;
    }

    /// `applyEvent`, with the tsumogiri repair: an own discard of the only copy, just drawn, is a tsumogiri whatever the
    /// event says.
    fn apply_event(&mut self, ev: &Event) -> Res<()> {
        let (kind, actor) = (ev.kind, ev.actor);
        if let Some(ron) = self.pending_ron.take() {
            // the window the previous decision answered is over: a non-ron reply declined the ron
            let self_ron = kind == EventKind::Hora && actor == self.seat;
            if !self_ron {
                let offered = self.pending_offered;
                self.st.round_mut().complete_response(ron, offered, Action::pass());
            }
        }
        let mut repaired = None;
        if let (Body::Discard { pai, tsumogiri: false }, true, TurnEvent::Draw(dr)) =
            (&ev.body, actor == self.seat && self.repair_tsumogiri, self.state().turn_event())
        {
            if dr.player == self.seat && dr.physical_tile_id >= 0 {
                let h = self.st.round().state().hand(self.seat);
                let t = dr.tile_type();
                let others = if dr.is_aka_tile() { 0 } else { h.count(t) - i32::from(h.has_aka_tile(t)) - 1 };
                if *pai == event::code(t, dr.is_aka_tile()) && others == 0 {
                    repaired = Some(Event::new(kind, actor, Body::Discard { pai: *pai, tsumogiri: true }));
                    self.repairs += 1;
                }
            }
        }
        let ev = repaired.as_ref().unwrap_or(ev);
        if kind == EventKind::Reach {
            self.pending_reach = actor;
        }
        let kan_actor = self.kan_actor;
        if kind == EventKind::ReachAccepted && self.assumed_accept == actor {
            self.assumed_accept = -1; // already applied for the response window
            self.pending_reach = -1;
            self.event_count += 1;
            return Ok(());
        }
        match kind {
            EventKind::ReachAccepted => self.pending_reach = -1,
            EventKind::StartKyoku | EventKind::Hora | EventKind::Ryukyoku | EventKind::EndKyoku => {
                self.pending_reach = -1;
                self.assumed_accept = -1;
            }
            _ => {}
        }
        if !matches!(kind, EventKind::Dora | EventKind::None | EventKind::ReachAccepted) {
            self.kan_actor = if matches!(kind, EventKind::Daiminkan | EventKind::Kakan) { actor } else { -1 };
        }
        match &ev.body {
            Body::Marker { pai } if self.replay_state => {
                // MjaiRoundState drops the red identity of the indicator; the replay path keeps it
                self.st.round_mut().state_mut().reveal_dora_indicator(marker_type(*pai)?, event::is_red(*pai))?;
            }
            body => {
                self.st.apply(ev)?;
                if let (Body::Start(k), true) = (body, self.replay_state) {
                    if event::is_red(k.dora_marker) {
                        let st = self.st.round_mut().state_mut();
                        st.initialize_wall_for_reconstruction(&[], 52)?;
                        st.reveal_dora_indicator(marker_type(k.dora_marker)?, true)?;
                    }
                }
            }
        }
        if kind == EventKind::Tsumo && self.replay_state && kan_actor == actor {
            if let TurnEvent::Draw(d) = self.state().turn_event() {
                if d.is_rinshan_draw() {
                    // rinshan draw after daiminkan / kakan: the new dora shows only after the discard
                    self.st.round_mut().state_mut().record_draw(d.player, d.physical_tile_id, d.source, true);
                }
            }
        }
        let index = self.event_count;
        self.event_count += 1;
        let me = actor == self.seat;
        match kind {
            EventKind::Dora | EventKind::ReachAccepted | EventKind::None | EventKind::StartGame => {}
            EventKind::Tsumo => self.set(if me { Trigger::Turn } else { Trigger::None }, index),
            EventKind::Dahai => {
                if me {
                    self.reach_followup = false;
                }
                self.set(if me { Trigger::None } else { Trigger::Response }, index);
            }
            EventKind::Chi | EventKind::Pon => self.set(if me { Trigger::PostCall } else { Trigger::None }, index),
            EventKind::Kakan | EventKind::Ankan => self.set(if me { Trigger::None } else { Trigger::Response }, index),
            EventKind::Reach => {
                if me {
                    self.reach_followup = true;
                }
                self.set(Trigger::None, index);
            }
            EventKind::StartKyoku => {
                self.reach_followup = false;
                self.set(Trigger::None, index);
            }
            _ => self.set(Trigger::None, index),
        }
        Ok(())
    }
}

// ---------------------------------------------------------------- mjai replies
fn dahai(seat: i32, a: &Action) -> Move {
    Move { pai: event::code(a.tile_type(), a.uses_aka_tile_from_hand()), tsumogiri: a.is_tsumogiri(), ..Move::new(MoveKind::Dahai, seat) }
}

/// `toMjai`: Epsilon action -> mjai reply. A riichi discard becomes `reach`, its discard goes to `followup`.
pub fn to_mjai(a: &Action, seat: i32, hand: &Hand, turn: &TurnEvent, followup: &mut Option<Move>) -> Res<Move> {
    let ty = a.tile_type();
    // a reply to another seat's tile
    let answer = |kind: MoveKind| -> Res<Move> {
        let src = turn.as_response_source().ok_or("turn event is not a response source")?;
        Ok(Move { target: src.player(), pai: event::code(src.tile_type(), src.is_aka_tile()), ..Move::new(kind, seat) })
    };
    let physical = |t: i32, aka: bool, ordinal: i32| -> Res<u8> { Ok(event::code_of_physical(hand.physical_tile_id(t, aka, ordinal)?)) };
    Ok(match a.action_type() {
        ActionType::Dahai => dahai(seat, a),
        ActionType::RiichiDahai => {
            *followup = Some(dahai(seat, a));
            Move::new(MoveKind::Reach, seat)
        }
        ActionType::Chi => {
            let mut m = answer(MoveKind::Chi)?;
            let consume_aka = a.uses_aka_tile_from_hand();
            let (mut aka_selected, mut called_skipped) = (false, false);
            let base = a.chi_sequence_base_tile_type()?;
            for t in base..base + 3 {
                if t == ty && !called_skipped {
                    called_skipped = true;
                    continue;
                }
                let aka = consume_aka && !aka_selected && tile::can_be_aka(t);
                m.consumed.push(physical(t, aka, 0)?)?;
                aka_selected |= aka;
            }
            m
        }
        ActionType::Pon => {
            let mut m = answer(MoveKind::Pon)?;
            let aka = a.uses_aka_tile_from_hand();
            m.consumed.push(physical(ty, aka, 0)?)?;
            m.consumed.push(physical(ty, false, if aka { 0 } else { 1 })?)?;
            m
        }
        ActionType::Daiminkan => Move { consumed: kan_consumed(hand, ty, 3)?, ..answer(MoveKind::Daiminkan)? },
        ActionType::Ankan => Move { consumed: kan_consumed(hand, ty, 4)?, ..Move::new(MoveKind::Ankan, seat) },
        ActionType::Kakan => {
            let pon = hand.require_pon(ty)?;
            let mut m = Move { pai: event::code(ty, hand.has_aka_tile(ty)), ..Move::new(MoveKind::Kakan, seat) };
            for i in 0..3 {
                m.consumed.push(event::code(ty, i == 0 && pon.contains_aka_tile()))?;
            }
            m
        }
        ActionType::RonAgari => answer(MoveKind::Hora)?,
        ActionType::TsumoAgari => {
            let d = turn.as_draw().ok_or("tsumo without a draw")?;
            Move { target: seat, pai: event::code(d.tile_type(), d.is_aka_tile()), ..Move::new(MoveKind::Hora, seat) }
        }
        ActionType::KyushuKyuhai => Move::new(MoveKind::Ryukyoku, seat),
        ActionType::Pass => Move::new(MoveKind::None, -1),
    })
}

fn kan_consumed(hand: &Hand, ty: i32, n: usize) -> Res<Consumed> {
    let mut consumed = Consumed::default();
    let aka = hand.has_aka_tile(ty);
    if aka {
        consumed.push(event::code_of_physical(hand.physical_tile_id(ty, true, 0)?))?;
    }
    for i in 0..n - usize::from(aka) {
        consumed.push(event::code_of_physical(hand.physical_tile_id(ty, false, i as i32)?))?;
    }
    Ok(consumed)
}

/// `akey`: normalised action key (type, pai, sorted consumed).
fn akey(m: &Value) -> Res<String> {
    let t = get_str(m, "type")?;
    let mut b = t.to_string();
    if let Some(p) = m.get("pai") {
        if t != "hora" {
            b.push('|');
            b.push_str(str_of(p)?);
        }
    }
    if let Some(c) = m.get("consumed") {
        let mut v: Vec<String> = c.as_array().ok_or("consumed is not an array")?.iter().map(|x| str_of(x).map(str::to_string)).collect::<Res<_>>()?;
        v.sort();
        b.push('|');
        b.push_str(&v.join(","));
    }
    Ok(b)
}

/// `compareServer`: service legal set vs the server's possible_actions; None when equal.
pub fn compare_server(legal: &[Legal], server: &[Value]) -> Res<Option<Value>> {
    let mut mine = BTreeSet::new();
    let mut theirs = BTreeSet::new();
    let mut server_dahai = false;
    for e in server {
        server_dahai |= get_str(e, "type")? == "dahai";
    }
    for e in legal {
        if e.mjai.kind == MoveKind::None || (e.mjai.kind == MoveKind::Dahai && !server_dahai) {
            continue;
        }
        mine.insert(akey(&e.mjai.to_json())?);
    }
    for e in server {
        if get_str(e, "type")? == "none" {
            continue;
        }
        theirs.insert(akey(e)?);
    }
    if mine == theirs {
        return Ok(None);
    }
    let a: Vec<&String> = mine.iter().filter(|x| !theirs.contains(*x)).collect();
    let b: Vec<&String> = theirs.iter().filter(|x| !mine.contains(*x)).collect();
    Ok(Some(json!({"service_only": a, "server_only": b})))
}

/// The service: streams by id, and the scratch encoder that steps them (one per thread for a parallel step).
pub struct Service {
    pub streams: HashMap<String, Stream>,
    pub(crate) generation: Generation,
    pub(crate) ws: Workspace,
    /// extra workspaces for the threads of a parallel step (kept, so their buffers are allocated once)
    pub(crate) pool: Vec<Workspace>,
}

/// The scratch state of stepping one stream: one generator for every stream (as in Java) and the encoder. Streams
/// share nothing else, so disjoint streams can be stepped on different threads, each with its own workspace.
pub struct Workspace {
    gen: ActionGenerator,
    actions: Vec<Action>,
    riichi_extra: Vec<Action>,
    /// The encoder (`Encoder`): O is captured into the cleared arena, then tokenized into the one-row input writer.
    writer: ObservationWriter,
    arena: ObservationArena,
    tokenizer: Tokenizer,
    input: Input,
}

/// The input writer of the network the workspace encodes for.
enum Input {
    V2(InputWriter<V2>),
    V4(InputWriter<V4>),
}

impl Workspace {
    pub fn new(generation: Generation) -> Self {
        Workspace {
            gen: Default::default(),
            actions: Vec::new(),
            riichi_extra: Vec::new(),
            writer: Default::default(),
            arena: Default::default(),
            tokenizer: Default::default(),
            input: match generation {
                Generation::V2 => Input::V2(Default::default()),
                Generation::V4 => Input::V4(Default::default()),
            },
        }
    }

    /// The observation record of the last encoded decision.
    pub fn record(&self) -> &[u64] {
        let words = self.arena.words();
        &words[..crate::observe::schema::longs(words, 0).unwrap_or(0)]
    }
}

impl Service {
    /// A service for Epsilon-Prism v760.
    pub fn new() -> Self {
        Self::of(Generation::V2)
    }

    pub fn of(generation: Generation) -> Self {
        Service { streams: HashMap::new(), generation, ws: Workspace::new(generation), pool: Vec::new() }
    }

    pub fn open(&mut self, id: &str, seat: i32, replay_state: bool, repair_tsumogiri: bool) -> Res<()> {
        if !(0..=3).contains(&seat) {
            return Err(format!("seat {seat}"));
        }
        if self.streams.contains_key(id) {
            return Err(format!("stream already open: {id}"));
        }
        self.streams.insert(id.to_string(), Stream::new(id, seat, replay_state, repair_tsumogiri));
        Ok(())
    }

    /// The observation record of the last decision `step_stream` encoded.
    pub fn record(&self) -> &[u64] {
        self.ws.record()
    }

    pub fn close(&mut self, id: &str) {
        self.streams.remove(id);
    }

    /// `stepStream`: apply events until a decision window is crossed with events left over (answer it and report how
    /// many were consumed) or the events run out (answer whatever is pending).
    pub fn step_stream(&mut self, id: &str, events: &[Value], opts: &StepOptions) -> StepResult {
        let Some(mut s) = self.streams.remove(id) else {
            let mut r = StepResult::new(id, 0);
            r.kind = "error";
            r.error = Some(format!("unknown stream {id}"));
            r.events = 0;
            return r;
        };
        let r = self.ws.step_inner(&mut s, events, opts);
        self.streams.insert(id.to_string(), s);
        r
    }
}

impl Workspace {
    pub(crate) fn step_inner<E: Events + ?Sized>(&mut self, s: &mut Stream, events: &E, opts: &StepOptions) -> StepResult {
        // a broken stream starts over with the next round: its start_kyoku carries everything
        let round_from = |from: usize| (from..events.len()).rev().find(|&i| events.kind(i) == Ok(EventKind::StartKyoku));
        let mut from = 0;
        if s.broken {
            if let Some(i) = round_from(0) {
                s.start_over();
                from = i;
            }
        }
        if s.broken {
            let mut r = StepResult::new(&s.id, 0);
            r.kind = "error";
            r.error = Some(format!("stream broken: {}", s.error.as_deref().unwrap_or("")));
            return r;
        }
        let mut result = self.step_events(s, events, from, opts);
        if let (Err(e), Some(i)) = (&result, round_from(s.at + 1)) {
            let error = e.clone();
            s.start_over();
            s.error = Some(error);
            result = self.step_events(s, events, i, opts);
        }
        match result {
            Ok(r) => r,
            Err(e) => {
                s.broken = true;
                s.error = Some(e.clone());
                let mut r = StepResult::new(&s.id, s.event_count);
                r.kind = "error";
                r.error = Some(e);
                r.repairs = s.repairs;
                r
            }
        }
    }

    fn step_events<E: Events + ?Sized>(&mut self, s: &mut Stream, events: &E, from: usize, opts: &StepOptions) -> Res<StepResult> {
        let n = events.len();
        for i in from..n {
            s.at = i;
            let ev = events.event(i, s.seat)?;
            s.apply_event(&ev)?;
            if i + 1 == n {
                break;
            }
            let next = events.kind(i + 1)?;
            let keeper = next == EventKind::None
                || (ev.kind == EventKind::Dahai && matches!(next, EventKind::Dora | EventKind::ReachAccepted));
            if keeper {
                continue;
            }
            let own_reach = ev.kind == EventKind::Reach && ev.actor == s.seat;
            if s.trigger == Trigger::None && !own_reach {
                continue;
            }
            let w = self.decide(s, opts);
            s.trigger = Trigger::None;
            let mut w = w?;
            if w.kind == "none" && !w.reach_followup {
                continue;
            }
            w.consumed = (i + 1) as i32;
            w.repairs = s.repairs;
            return Ok(w);
        }
        let w = self.decide(s, opts);
        s.trigger = Trigger::None; // a decision point is answered once; an empty step never re-asks
        let mut w = w?;
        w.consumed = n as i32;
        w.repairs = s.repairs;
        Ok(w)
    }

    fn decide(&mut self, s: &mut Stream, opts: &StepOptions) -> Res<StepResult> {
        let mut r = StepResult::new(&s.id, s.event_count);
        let turn = s.state().turn_event();
        let expect;
        match s.trigger {
            Trigger::Turn => {
                let draw = turn.as_draw().ok_or("turn decision without a draw")?;
                let state = s.st.round().state();
                self.gen.generate_turn_actions_into(&mut self.actions, state, s.seat, &draw)?;
                let hand = state.hand(s.seat);
                // (v4.0 never declares riichi below 1000 points, and its network was not trained on that choice)
                if opts.reach_allowed
                    && matches!(self.input, Input::V2(_))
                    && state.score(s.seat) < RIICHI_COST
                    && !state.is_riichi(s.seat)
                    && hand.is_menzen()
                    && state.remaining_wall_tiles() >= 4
                    && !self.actions.iter().any(|a| a.action_type() == ActionType::RiichiDahai)
                {
                    // the server allows the declaration although points < 1000
                    self.gen.generate_riichi_dahai_actions_into(&mut self.riichi_extra, hand, &draw)?;
                    for a in self.riichi_extra.clone() {
                        if self.actions.len() == crate::engine::MAX_ACTIONS {
                            return Err("legal action capacity exceeded: 32".into());
                        }
                        self.actions.push(a);
                    }
                }
                expect = DecisionKind::Turn;
            }
            Trigger::PostCall => {
                let hand = s.st.round().state().hand(s.seat);
                if hand.meld_count() == 0 {
                    return Err("post-call decision without a meld".into());
                }
                let call = hand.meld(hand.meld_count() - 1)?;
                post_call_discards(hand, &call, &mut self.actions)?;
                expect = DecisionKind::PostCallDahai;
            }
            Trigger::Response => {
                let src = turn.as_response_source().ok_or("response without source")?;
                if opts.assume_reach_accepted {
                    if let ResponseSource::Discard(dd) = src {
                        if s.pending_reach == dd.player && s.assumed_accept != dd.player {
                            s.st.round_mut().reach_accepted(dd.player, None);
                            s.assumed_accept = dd.player;
                        }
                    }
                }
                let ron = self.gen.generate_response_actions_into(&mut self.actions, s.st.round().state(), s.seat, &src)?;
                // v4.0 offers no call on the discard that ends the round by the fourth kan (`Steps.respond`)
                let state = s.st.round().state();
                let kans = state.public_state().total_kan_count();
                if matches!(self.input, Input::V4(_)) && kans == 4 && (0..4).all(|p| state.public_state().kan_count(p) < kans) {
                    self.actions.retain(|a| matches!(a.action_type(), ActionType::RonAgari | ActionType::Pass));
                    if self.actions == [Action::pass()] {
                        self.actions.clear();
                    }
                }
                if self.actions.is_empty() {
                    r.kind = "none";
                    return Ok(r);
                }
                s.pending_ron = Some(ron);
                s.pending_offered = self.actions.contains(&Action::ron_agari());
                expect = if matches!(src, ResponseSource::Discard(_)) { DecisionKind::Response } else { DecisionKind::Chankan };
            }
            Trigger::None => {
                r.kind = "none";
                r.reach_followup = s.reach_followup;
                return Ok(r);
            }
        }
        if self.actions.is_empty() {
            return Err("no legal action at a decision point".into());
        }
        let hand = s.st.round().state().hand(s.seat);
        let mut legal = Vec::with_capacity(self.actions.len());
        for a in &self.actions {
            let mut follow = None;
            let mjai = to_mjai(a, s.seat, hand, &turn, &mut follow)?;
            legal.push(Legal { action: *a, mjai, followup: follow });
        }
        if let Some(pa) = &opts.possible_actions {
            r.possible_diff = compare_server(&legal, pa)?;
        }
        r.legal = Some(legal);
        if self.actions.len() == 1 {
            r.kind = "forced";
            return Ok(r);
        }
        // Encoder.encode: SnapshotScorer.request (the decision kind), then capture into the cleared arena
        let state = s.st.round().state();
        let kind = DecisionKind::of(state, s.seat, &self.actions);
        self.arena.clear();
        if kind != expect {
            return Err(format!("decision kind {} != expected {}", kind.name(), expect.name()));
        }
        let v4 = matches!(self.input, Input::V4(_));
        let before;
        let mut shown = state;
        if let (true, Some(ResponseSource::Discard(d))) = (v4, turn.as_response_source()) {
            if state.is_riichi(d.player) && state.events().riichi(state.events().size() - 1)? {
                before = state.before_riichi(d.player, s.pending_reach != d.player || s.assumed_accept == d.player);
                shown = &before;
            }
        }
        let seen = if v4 { PublicObservation::v4(shown, s.seat) } else { PublicObservation::new(shown, s.seat) };
        let base = self.writer.capture(&seen, kind, &self.actions, &mut s.records, &mut self.arena)?;
        let observation = Observation::bind(self.arena.words(), base)?;
        let codes: Vec<i32> = self.actions.iter().map(|a| a.to_index()).collect();
        let (round, index, honba) = (state.events().round(), state.round_index(), state.honba());
        r.block = Some(match &mut self.input {
            Input::V2(input) => {
                self.tokenizer.write(&observation, round, &mut s.facts, input)?;
                view_block(input, s.seat, kind, s.cause_index, index, honba, &codes)?
            }
            Input::V4(input) => {
                self.tokenizer.write(&observation, round, &mut s.facts, input)?;
                view_block(input, s.seat, kind, s.cause_index, index, honba, &codes)?
            }
        });
        r.dkind = Some(kind);
        r.kind = "decision";
        Ok(r)
    }
}

// ---------------------------------------------------------------- oracle digest (java/oracle/ServiceOracle.java)
fn b(x: bool) -> &'static str {
    if x {
        "1"
    } else {
        "0"
    }
}

fn turn_digest(e: &TurnEvent) -> String {
    match e {
        TurnEvent::Draw(d) => format!("D{},{},{},{}", d.player, d.physical_tile_id, d.source as i32, b(d.dora_reveal_pending)),
        TurnEvent::Discard(d) => format!("X{},{},{}", d.player, d.tile_type, b(d.aka)),
        TurnEvent::Kan(k) => format!("K{},{},{},{},{}", k.player, k.tile_type, b(k.aka), k.kind as i32, b(k.dora_reveal_pending)),
        TurnEvent::None => "N".into(),
    }
}

impl Stream {
    /// The state digest `ServiceOracle.digest` builds from the Java objects, field for field.
    pub fn oracle_digest(&self) -> Res<String> {
        let mut o = String::with_capacity(4096);
        let w = &mut o;
        write!(
            w,
            "s:{},{},{},{},{},{},{},{},{},{}",
            self.event_count,
            self.trigger as i32,
            self.cause_index,
            b(self.reach_followup),
            self.pending_ron.map(RonStatus::name).unwrap_or("-"),
            b(self.pending_offered),
            self.kan_actor,
            self.repairs,
            self.pending_reach,
            self.assumed_accept
        )
        .unwrap();
        let m = &self.st;
        let r = m.round();
        write!(w, "|m:{},{},{},{}", m.round_number(), b(m.self_reach_declared()), r.continuation() as i32, r.reach_discard_player()).unwrap();
        let g = r.state();
        write!(
            w,
            "|g:{},{},{},{},{},{},{},{},{},{},{}",
            g.round_index(),
            g.dealer(),
            g.honba(),
            g.riichi_sticks(),
            g.current_player(),
            g.dahai_count(),
            g.remaining_wall_tiles(),
            b(g.is_wall_exhausted()),
            b(g.can_kan()),
            b(g.is_first_turn_call_occurred()),
            turn_digest(&g.turn_event())
        )
        .unwrap();
        for p in 0..4 {
            write!(
                w,
                "|p{p}:{},{}{}{}{}",
                g.score(p),
                b(g.is_riichi(p)),
                b(g.is_double_riichi(p)),
                b(g.is_ippatsu(p)),
                b(g.is_temporary_furiten(p))
            )
            .unwrap();
            let h = g.hand(p);
            w.push_str(",h");
            for t in 0..34 {
                write!(w, "{}", h.count(t)).unwrap();
            }
            write!(w, ",{},{},{},{},{}", h.concealed_aka_mask(), h.owned_aka_mask(), h.canonical_meld_signature(), b(h.is_menzen()), h.kan_count()).unwrap();
            for i in 0..h.meld_count() {
                write!(
                    w,
                    ",M{}/{}/{}/{}/{}",
                    h.meld(i)?.canonical_id(),
                    h.meld_creation_event(i)?,
                    h.meld_kakan_event(i)?,
                    g.meld_call_after_river_index(p, i)?,
                    g.meld_kan_after_river_index(p, i)?
                )
                .unwrap();
            }
            if p == self.seat {
                w.push_str(",phys:");
                for id in 0..136 {
                    if h.contains_physical_tile(id) {
                        write!(w, "{id}.").unwrap();
                    }
                }
            }
            let rv = g.river(p);
            write!(
                w,
                ",r{}/{}/{}/{}/{}/{}",
                rv.size(),
                rv.discarded_tile_type_mask(),
                rv.riichi_declaration_index(),
                rv.riichi_declaration_sequence(),
                rv.post_riichi_discard_count(),
                rv.post_riichi_tsumogiri_count()
            )
            .unwrap();
        }
        let d = g.dora_state();
        write!(w, "|d:{},{}", d.indicator_count(), d.visible_indicator_aka_mask()).unwrap();
        for i in 0..d.indicator_count() {
            write!(w, ",{}/{}", d.indicator_tile_type(i)?, g.dora_indicator_physical_tile_id(i)?).unwrap();
        }
        let x = g.public_state();
        write!(w, "|x:{},{},{},v", x.total_discard_count(), x.total_kan_count(), x.visible_discard_or_meld_aka_mask()).unwrap();
        for t in 0..34 {
            write!(w, "{}.", x.visible_tile_count(t)).unwrap();
        }
        for p in 0..4 {
            write!(
                w,
                ",{}/{}/{}/{}/{}/{}/{}",
                x.river_tile_type_mask(p),
                x.riichi_genbutsu_tile_type_mask(p),
                x.kan_count(p),
                x.riichi_declaration_index(p),
                x.riichi_declaration_sequence(p),
                x.discards_after_riichi(p),
                x.post_riichi_tsumogiri_count(p)
            )
            .unwrap();
        }
        let log = g.events();
        write!(w, "|l:{}", log.size()).unwrap();
        for e in 0..log.size() {
            write!(w, ";{}", log.seat(e)?).unwrap();
            if log.is_discard(e)? {
                write!(
                    w,
                    "d{},{}{}{},{},{},{}",
                    log.tile(e)?,
                    b(log.aka(e)?),
                    b(log.tsumogiri(e)?),
                    b(log.riichi(e)?),
                    log.called_by(e)?,
                    log.turn(e)?,
                    log.sequence(e)?
                )
                .unwrap();
            } else {
                write!(w, "m{},{},{}", log.meld(e)?.ok_or("meld event")?.canonical_id(), log.after_river(e)?, log.pon_event(e)?).unwrap();
            }
        }
        Ok(o)
    }
}

/// FNV-1a 64 of a string, lower-case hex without leading zeros (`Long.toHexString`).
pub fn fnv_hex(s: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in s.as_bytes() {
        h ^= x as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:x}")
}
