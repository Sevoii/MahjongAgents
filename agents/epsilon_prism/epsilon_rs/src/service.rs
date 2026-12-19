// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of the stream logic of `java/oracle/EpsilonService.java` (`Stream`, `applyEvent`, `decide`, `toMjai`, `compareServer`,
//! `stepStream`): one seat's mjai events in, the decision they open out (none / forced / decision / error) with the
//! legal actions in Epsilon's order and their mjai replies. A decision also carries its observation record O (slice 4,
//! the front half of Java's `Encoder.encode`) and the decision kind the record was written with, which must agree with
//! the kind the stepping expects; the tokenizer and view blocks are slice 5.
use crate::action::{Action, ActionType};
use crate::engine::{post_call_discards, ActionGenerator, RonStatus, RIICHI_COST};
use crate::hand::Hand;
use crate::input::{view_block, InputWriter, Tokenizer};
use crate::observe::{Observation, ObservationArena, ObservationWriter, PublicObservation};
use crate::round::mjai::{get_bool, get_str, physical_name, str_of, tile_name};
use crate::round::{GameState, MjaiRoundState, ResponseSource, TurnEvent};
use crate::shape::HandShapeView;
use crate::tile;
use serde_json::{json, Map, Value};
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

#[derive(Clone, Debug, PartialEq)]
pub struct Legal {
    pub action: Action,
    pub mjai: Value,
    /// The discard that follows a `reach` reply.
    pub followup: Option<Value>,
}

/// `EpsilonService.Result`.
#[derive(Clone, Debug, Default)]
pub struct StepResult {
    pub stream: String,
    /// none | forced | decision | error
    pub kind: String,
    pub dkind: Option<DecisionKind>,
    pub error: Option<String>,
    pub legal: Option<Vec<Legal>>,
    pub reach_followup: bool,
    pub events: i32,
    /// -1 when not set (an error before any event).
    pub consumed: i32,
    pub repairs: i32,
    pub possible_diff: Option<Value>,
    /// A decision's observation record O (the words `ObservationWriter.capture` wrote).
    pub record: Option<Vec<u64>>,
    /// A decision's raw view block (`Encoder.block`, docs/encoding-format.md).
    pub block: Option<Vec<u8>>,
}

impl StepResult {
    fn new(stream: &str, events: i32) -> Self {
        StepResult { stream: stream.to_string(), kind: String::new(), events, consumed: -1, ..Default::default() }
    }

    /// An "error" result (a stream broken by `message`).
    pub fn error(stream: &str, message: String) -> Self {
        StepResult { kind: "error".into(), error: Some(message), ..StepResult::new(stream, 0) }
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
    pub replay_state: bool,
    pub kan_actor: i32,
    pub repair_tsumogiri: bool,
    pub repairs: i32,
    pub pending_reach: i32,
    pub assumed_accept: i32,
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
            replay_state,
            kan_actor: -1,
            repair_tsumogiri,
            repairs: 0,
            pending_reach: -1,
            assumed_accept: -1,
        }
    }

    pub fn state(&self) -> &GameState {
        self.st.round().state()
    }

    fn set(&mut self, trigger: Trigger, index: i32) {
        self.trigger = trigger;
        self.cause_index = index;
    }

    /// `applyEvent`. `ev` may be rewritten (the tsumogiri repair), as in Java.
    fn apply_event(&mut self, ev: &mut Value) -> Res<()> {
        let ty = get_str(ev, "type")?.to_string();
        let actor = match ev.get("actor") {
            Some(a) => a.as_i64().ok_or("actor is not an integer")? as i32,
            None => -1,
        };
        if let Some(ron) = self.pending_ron.take() {
            // the window the previous decision answered is over: a non-ron reply declined the ron
            let self_ron = ty == "hora" && actor == self.seat;
            if !self_ron {
                let offered = self.pending_offered;
                self.st.round_mut().complete_response(ron, offered, Action::pass());
            }
        }
        if ty == "dahai" && actor == self.seat && self.repair_tsumogiri && !get_bool(ev, "tsumogiri")? {
            if let TurnEvent::Draw(dr) = self.state().turn_event() {
                if dr.player == self.seat && dr.physical_tile_id >= 0 {
                    let h = self.st.round().state().hand(self.seat);
                    let t = dr.tile_type();
                    let same = get_str(ev, "pai")? == tile_name(t, dr.is_aka_tile());
                    let others = if dr.is_aka_tile() { 0 } else { h.count(t) - i32::from(h.has_aka_tile(t)) - 1 };
                    if same && others == 0 {
                        ev.as_object_mut().ok_or("event is not an object")?.insert("tsumogiri".into(), Value::Bool(true));
                        self.repairs += 1;
                    }
                }
            }
        }
        if ty == "reach" {
            self.pending_reach = actor;
        }
        let kan_actor = self.kan_actor;
        if ty == "reach_accepted" && self.assumed_accept == actor {
            self.assumed_accept = -1; // already applied for the response window
            self.pending_reach = -1;
            self.event_count += 1;
            return Ok(());
        }
        if ty == "reach_accepted" || ty == "start_kyoku" {
            self.pending_reach = -1;
        }
        if matches!(ty.as_str(), "start_kyoku" | "hora" | "ryukyoku" | "end_kyoku") {
            self.pending_reach = -1;
            self.assumed_accept = -1;
        }
        if !matches!(ty.as_str(), "dora" | "none" | "reach_accepted") {
            self.kan_actor = if ty == "daiminkan" || ty == "kakan" { actor } else { -1 };
        }
        if ty == "dora" && self.replay_state {
            // MjaiRoundState drops the red identity of the indicator; the replay path keeps it
            let marker = get_str(ev, "dora_marker")?.to_string();
            self.st.round_mut().state_mut().reveal_dora_indicator(marker_type(&marker)?, marker.ends_with('r'))?;
        } else {
            self.st.apply(ev)?;
            if ty == "start_kyoku" && self.replay_state {
                let marker = get_str(ev, "dora_marker")?.to_string();
                if marker.ends_with('r') {
                    let st = self.st.round_mut().state_mut();
                    st.initialize_wall_for_reconstruction(&[], 52)?;
                    st.reveal_dora_indicator(marker_type(&marker)?, true)?;
                }
            }
        }
        if ty == "tsumo" && self.replay_state && kan_actor == actor {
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
        match ty.as_str() {
            "dora" | "reach_accepted" | "none" | "start_game" => {}
            "tsumo" => self.set(if me { Trigger::Turn } else { Trigger::None }, index),
            "dahai" => {
                if me {
                    self.reach_followup = false;
                }
                self.set(if me { Trigger::None } else { Trigger::Response }, index);
            }
            "chi" | "pon" => self.set(if me { Trigger::PostCall } else { Trigger::None }, index),
            "kakan" | "ankan" => self.set(if me { Trigger::None } else { Trigger::Response }, index),
            "reach" => {
                if me {
                    self.reach_followup = true;
                }
                self.set(Trigger::None, index);
            }
            "start_kyoku" => {
                self.reach_followup = false;
                self.set(Trigger::None, index);
            }
            _ => self.set(Trigger::None, index),
        }
        Ok(())
    }
}

/// `markerType`: tile type of a dora marker string.
fn marker_type(marker: &str) -> Res<i32> {
    const HON: &str = "ESWNPFC";
    let b = marker.as_bytes();
    let first = *b.first().ok_or("empty dora marker")?;
    if let Some(i) = HON.bytes().position(|c| c == first) {
        if b.len() == 1 {
            return Ok(27 + i as i32);
        }
    }
    let suit = "mps".bytes().position(|c| Some(&c) == b.get(1)).map(|x| x as i32).unwrap_or(-1);
    let ty = suit * 9 + (first as i32 - b'1' as i32);
    if !tile::is_valid_type(ty) || b.len() < 2 {
        // Java computes a bogus type here and fails later in DoraState; either way the stream breaks
        return Err(format!("invalid dora marker {marker}"));
    }
    Ok(ty)
}

// ---------------------------------------------------------------- mjai replies
fn msg(ty: &str, actor: i32) -> Map<String, Value> {
    let mut o = Map::new();
    o.insert("type".into(), json!(ty));
    if actor >= 0 {
        o.insert("actor".into(), json!(actor));
    }
    o
}

fn dahai_msg(seat: i32, a: &Action) -> Value {
    let mut o = msg("dahai", seat);
    o.insert("pai".into(), json!(tile_name(a.tile_type(), a.uses_aka_tile_from_hand())));
    o.insert("tsumogiri".into(), json!(a.is_tsumogiri()));
    Value::Object(o)
}

fn source_of(turn: &TurnEvent) -> Res<ResponseSource> {
    turn.as_response_source().ok_or_else(|| "turn event is not a response source".to_string())
}

/// `toMjai`: Epsilon action -> mjai reply. A riichi discard becomes `reach`, its discard goes to `followup`.
pub fn to_mjai(a: &Action, seat: i32, hand: &Hand, turn: &TurnEvent, followup: &mut Option<Value>) -> Res<Value> {
    let ty = a.tile_type();
    let o = match a.action_type() {
        ActionType::Dahai => return Ok(dahai_msg(seat, a)),
        ActionType::RiichiDahai => {
            *followup = Some(dahai_msg(seat, a));
            msg("reach", seat)
        }
        ActionType::Chi => {
            let src = source_of(turn)?;
            let consume_aka = a.uses_aka_tile_from_hand();
            let (mut aka_selected, mut called_skipped) = (false, false);
            let mut consumed = Vec::new();
            let base = a.chi_sequence_base_tile_type()?;
            for t in base..base + 3 {
                if t == ty && !called_skipped {
                    called_skipped = true;
                    continue;
                }
                let aka = consume_aka && !aka_selected && tile::can_be_aka(t);
                consumed.push(physical_name(hand.physical_tile_id(t, aka, 0)?));
                if aka {
                    aka_selected = true;
                }
            }
            let mut o = msg("chi", seat);
            o.insert("target".into(), json!(src.player()));
            o.insert("pai".into(), json!(tile_name(src.tile_type(), src.is_aka_tile())));
            o.insert("consumed".into(), json!(consumed));
            o
        }
        ActionType::Pon => {
            let src = source_of(turn)?;
            let (first, second) = if a.uses_aka_tile_from_hand() {
                (physical_name(hand.physical_tile_id(ty, true, 0)?), physical_name(hand.physical_tile_id(ty, false, 0)?))
            } else {
                (physical_name(hand.physical_tile_id(ty, false, 0)?), physical_name(hand.physical_tile_id(ty, false, 1)?))
            };
            let mut o = msg("pon", seat);
            o.insert("target".into(), json!(src.player()));
            o.insert("pai".into(), json!(tile_name(src.tile_type(), src.is_aka_tile())));
            o.insert("consumed".into(), json!([first, second]));
            o
        }
        ActionType::Daiminkan => {
            let src = source_of(turn)?;
            let consumed = kan_consumed(hand, ty, 3)?;
            let mut o = msg("daiminkan", seat);
            o.insert("target".into(), json!(src.player()));
            o.insert("pai".into(), json!(tile_name(src.tile_type(), src.is_aka_tile())));
            o.insert("consumed".into(), json!(consumed));
            o
        }
        ActionType::Ankan => {
            let consumed = kan_consumed(hand, ty, 4)?;
            let mut o = msg("ankan", seat);
            o.insert("consumed".into(), json!(consumed));
            o
        }
        ActionType::Kakan => {
            let aka = hand.has_aka_tile(ty);
            let pon = hand.require_pon(ty)?;
            let mut o = msg("kakan", seat);
            o.insert("pai".into(), json!(tile_name(ty, aka)));
            let mut consumed = Vec::new();
            if pon.contains_aka_tile() {
                consumed.push(tile_name(ty, true));
            }
            while consumed.len() < 3 {
                consumed.push(tile_name(ty, false));
            }
            o.insert("consumed".into(), json!(consumed));
            o
        }
        ActionType::RonAgari => {
            let src = source_of(turn)?;
            let mut o = msg("hora", seat);
            o.insert("target".into(), json!(src.player()));
            o.insert("pai".into(), json!(tile_name(src.tile_type(), src.is_aka_tile())));
            o
        }
        ActionType::TsumoAgari => {
            let d = turn.as_draw().ok_or("tsumo without a draw")?;
            let mut o = msg("hora", seat);
            o.insert("target".into(), json!(seat));
            o.insert("pai".into(), json!(tile_name(d.tile_type(), d.is_aka_tile())));
            o
        }
        ActionType::KyushuKyuhai => msg("ryukyoku", seat),
        ActionType::Pass => msg("none", -1),
    };
    Ok(Value::Object(o))
}

fn kan_consumed(hand: &Hand, ty: i32, n: usize) -> Res<Vec<String>> {
    let mut consumed = Vec::new();
    if hand.has_aka_tile(ty) {
        consumed.push(physical_name(hand.physical_tile_id(ty, true, 0)?));
    }
    let mut i = 0;
    while consumed.len() < n {
        consumed.push(physical_name(hand.physical_tile_id(ty, false, i)?));
        i += 1;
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
        let t = get_str(&e.mjai, "type")?;
        if t == "none" || (t == "dahai" && !server_dahai) {
            continue;
        }
        mine.insert(akey(&e.mjai)?);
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
#[derive(Default)]
pub struct Service {
    pub streams: HashMap<String, Stream>,
    pub(crate) ws: Workspace,
    /// extra workspaces for the threads of a parallel step (kept, so their buffers are allocated once)
    pub(crate) pool: Vec<Workspace>,
}

/// The scratch state of stepping one stream: one generator for every stream (as in Java) and the encoder. Streams
/// share nothing else, so disjoint streams can be stepped on different threads, each with its own workspace.
#[derive(Default)]
pub struct Workspace {
    gen: ActionGenerator,
    actions: Vec<Action>,
    riichi_extra: Vec<Action>,
    /// The encoder (`Encoder`): O is captured into the cleared arena, then tokenized into the one-row input writer.
    writer: ObservationWriter,
    arena: ObservationArena,
    tokenizer: Tokenizer,
    input: InputWriter,
}

impl Service {
    pub fn new() -> Self {
        Self::default()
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

    pub fn close(&mut self, id: &str) {
        self.streams.remove(id);
    }

    /// `stepStream`: apply events until a decision window is crossed with events left over (answer it and report how
    /// many were consumed) or the events run out (answer whatever is pending).
    pub fn step_stream(&mut self, id: &str, events: &[Value], opts: &StepOptions) -> StepResult {
        let Some(mut s) = self.streams.remove(id) else {
            let mut r = StepResult::new(id, 0);
            r.kind = "error".into();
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
    pub(crate) fn step_inner(&mut self, s: &mut Stream, events: &[Value], opts: &StepOptions) -> StepResult {
        self.step_inner_mut(s, &mut events.to_vec(), opts)
    }

    /// `step_inner` on events the caller owns: they are applied in place (the tsumogiri repair rewrites the applied
    /// ones; events past the returned `consumed` are untouched).
    pub(crate) fn step_inner_mut(&mut self, s: &mut Stream, events: &mut [Value], opts: &StepOptions) -> StepResult {
        if s.broken {
            let mut r = StepResult::new(&s.id, 0);
            r.kind = "error".into();
            r.error = Some(format!("stream broken: {}", s.error.as_deref().unwrap_or("")));
            return r;
        }
        match self.step_events(s, events, opts) {
            Ok(r) => r,
            Err(e) => {
                s.broken = true;
                s.error = Some(e.clone());
                let mut r = StepResult::new(&s.id, s.event_count);
                r.kind = "error".into();
                r.error = Some(e);
                r.repairs = s.repairs;
                r
            }
        }
    }

    fn step_events(&mut self, s: &mut Stream, events: &mut [Value], opts: &StepOptions) -> Res<StepResult> {
        let n = events.len();
        for i in 0..n {
            let (head, tail) = events.split_at_mut(i + 1);
            let ev = &mut head[i];
            if !ev.is_object() {
                return Err("event is not an object".into());
            }
            s.apply_event(ev)?;
            if i + 1 == n {
                break;
            }
            let next = get_str(&tail[0], "type")?;
            let ty = get_str(&ev, "type")?;
            let keeper = next == "none" || (ty == "dahai" && (next == "dora" || next == "reach_accepted"));
            if keeper {
                continue;
            }
            let own_reach = ty == "reach" && ev.get("actor").and_then(Value::as_i64) == Some(s.seat as i64);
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
                if opts.reach_allowed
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
                if self.actions.is_empty() {
                    r.kind = "none".into();
                    return Ok(r);
                }
                s.pending_ron = Some(ron);
                s.pending_offered = self.actions.contains(&Action::ron_agari());
                expect = if matches!(src, ResponseSource::Discard(_)) { DecisionKind::Response } else { DecisionKind::Chankan };
            }
            Trigger::None => {
                r.kind = "none".into();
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
            r.kind = "forced".into();
            return Ok(r);
        }
        // Encoder.encode: SnapshotScorer.request (the decision kind), then capture into the cleared arena
        let state = s.st.round().state();
        let kind = DecisionKind::of(state, s.seat, &self.actions);
        self.arena.clear();
        let base = self.writer.capture(&PublicObservation::new(state, s.seat), kind, &self.actions, &mut self.arena)?;
        let longs = Observation::bind(self.arena.words(), base)?.longs();
        if kind != expect {
            return Err(format!("decision kind {} != expected {}", kind.name(), expect.name()));
        }
        let observation = Observation::bind(self.arena.words(), base)?;
        self.tokenizer.write(&observation, &mut self.input)?;
        let codes: Vec<i32> = self.actions.iter().map(|a| a.to_index()).collect();
        r.block = Some(view_block(&self.input, s.seat, kind, s.cause_index, state.round_index(), state.honba(), &codes)?);
        r.record = Some(self.arena.words()[base..base + longs].to_vec());
        r.dkind = Some(kind);
        r.kind = "decision".into();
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
