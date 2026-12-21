// SPDX-License-Identifier: GPL-3.0-or-later
//! Epsilon driven straight from `riichienv_ext.VecEnv` polls: the port of `mjagents_epsilon_prism.vecenv`
//! (`poll_events`, `EpsilonVecEnvAgent.act / _decide`, `legal_entry`, `mortal_pick`) and of the parts of
//! `agent.BatchedAgent.step` it used (held events, the riichi follow-up discard), without mjai JSON text or Python.
//!
//! One poll is three calls:
//! * `observe(poll, controlled)`: every controlled stream's new engine events become the service's event objects (scores
//!   tracked like an mjai server's), our last discard / call is checked against what the engine played, and rows with
//!   one engine action (or a kan-select row) are answered. The other rows become requests.
//! * `encode(i0, i1)`: requests `i0 .. i1` are stepped (disjoint streams on parallel threads); rows answered without the
//!   network (forced in Epsilon's legal list, the riichi follow-up, errors) are resolved, the others return their
//!   decision blocks merged into one multi-decision view block, rows sorted by event count (the order `finish` takes).
//! * `finish(picks)`: the network's pick (an index into Epsilon's legal list) of every block row, in order, becomes the
//!   engine's exact legal entry; `out` / `exact` then hold the poll's answers.
use crate::input::{merge_blocks, writer::{pack_blocks_into, PackedBatchInfo}};
use crate::service::{Legal, StepOptions, StepResult, Stream, Workspace};
use serde_json::{json, Map, Value};
use std::panic::{catch_unwind, AssertUnwindSafe};

type Res<T> = Result<T, String>;

const HIDDEN: u8 = 255;
const TILES: [&str; 37] = [
    "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "1s", "2s",
    "3s", "4s", "5s", "6s", "7s", "8s", "9s", "E", "S", "W", "N", "P", "F", "C", "5mr", "5pr", "5sr",
];
const BAKAZE: [&str; 4] = ["E", "S", "W", "N"];
// VecEnv event row types
const T_START_GAME: u8 = 0;
const T_START_KYOKU: u8 = 1;
const T_TSUMO: u8 = 2;
const T_DAHAI: u8 = 3;
const T_CHI: u8 = 4;
const T_PON: u8 = 5;
const T_DAIMINKAN: u8 = 6;
const T_KAKAN: u8 = 7;
const T_ANKAN: u8 = 8;
const T_DORA: u8 = 9;
const T_REACH: u8 = 10;
const T_REACH_ACC: u8 = 11;
const T_HORA: u8 = 12;
const T_RYUKYOKU: u8 = 13;
const T_END_KYOKU: u8 = 14;
const T_END_GAME: u8 = 15;
// riichienv ActionType codes of the legal lists
const L_DISCARD: u8 = 0;
const L_CHI: u8 = 1;
const L_PON: u8 = 2;
const L_DAIMINKAN: u8 = 3;
const L_RON: u8 = 4;
const L_RIICHI: u8 = 5;
const L_TSUMO: u8 = 6;
const L_PASS: u8 = 7;
const L_ANKAN: u8 = 8;
const L_KAKAN: u8 = 9;
const L_KYUSHU: u8 = 10;

fn tname(x: u8) -> &'static str {
    TILES.get(x as usize).copied().unwrap_or("?")
}

/// 136-id -> mjai name (red fives 16 / 52 / 88 -> 5mr / 5pr / 5sr).
fn name136(t: u8) -> &'static str {
    match t {
        16 => "5mr",
        52 => "5pr",
        88 => "5sr",
        _ => TILES[(t / 4) as usize],
    }
}

/// Tile name -> type 0-33 (red fives -> their five).
fn name_kind(t: &str) -> Option<usize> {
    let i = TILES.iter().position(|x| *x == t)?;
    Some(match i {
        34 => 4,
        35 => 13,
        36 => 22,
        _ => i,
    })
}

/// The poll arrays the agent reads (`riichienv_ext.VecEnv.poll()`, perspective streams `k = 4 * game + seat`).
pub struct Poll {
    pub ev_offsets: Vec<i64>,
    pub ev_type: Vec<u8>,
    pub ev_actor: Vec<u8>,
    pub ev_target: Vec<u8>,
    pub ev_pai: Vec<u8>,
    pub ev_flags: Vec<u8>,
    pub ev_consumed: Vec<u8>, // [rows, 4]
    pub ky_offsets: Vec<i64>,
    pub ky_bakaze: Vec<u8>,
    pub ky_kyoku: Vec<u8>,
    pub ky_honba: Vec<u8>,
    pub ky_kyotaku: Vec<u8>,
    pub ky_oya: Vec<u8>,
    pub ky_dora_marker: Vec<u8>,
    pub ky_scores: Vec<i32>, // [rows, 4]
    pub ky_tehais: Vec<u8>,  // [rows, 4, 13]
    pub oc_offsets: Vec<i64>,
    pub oc_deltas: Vec<i32>,      // [rows, 4]
    pub oc_ura_markers: Vec<u8>,  // [rows, 5]
    pub new_game: Vec<u8>,
    pub game_idx: Vec<i32>,
    pub seat: Vec<u8>,
    pub mask: Vec<u64>,
    pub kan_select: Vec<u8>,
    pub leg_offsets: Vec<i32>,
    pub leg_type: Vec<u8>,
    pub leg_tile: Vec<u8>,
    pub leg_consumed: Vec<u8>, // [rows, 4]
    pub leg_tsumogiri: Vec<u8>,
    pub leg_idx: Vec<u8>,
    pub leg_kan_tile: Vec<u8>,
    pub controlled: Vec<u8>, // [games, 4]
}

/// Borrowed poll slices matching `Poll`, used by Python bindings to avoid copying u8 arrays.
pub struct PollRef<'a> {
    pub ev_offsets: &'a [i64],
    pub ev_type: &'a [u8],
    pub ev_actor: &'a [u8],
    pub ev_target: &'a [u8],
    pub ev_pai: &'a [u8],
    pub ev_flags: &'a [u8],
    pub ev_consumed: &'a [u8], // [rows, 4]
    pub ky_offsets: &'a [i64],
    pub ky_bakaze: &'a [u8],
    pub ky_kyoku: &'a [u8],
    pub ky_honba: &'a [u8],
    pub ky_kyotaku: &'a [u8],
    pub ky_oya: &'a [u8],
    pub ky_dora_marker: &'a [u8],
    pub ky_scores: &'a [i32], // [rows, 4]
    pub ky_tehais: &'a [u8],  // [rows, 4, 13]
    pub oc_offsets: &'a [i64],
    pub oc_deltas: &'a [i32],     // [rows, 4]
    pub oc_ura_markers: &'a [u8], // [rows, 5]
    pub new_game: &'a [u8],
    pub game_idx: &'a [i32],
    pub seat: &'a [u8],
    pub mask: &'a [u64],
    pub kan_select: &'a [u8],
    pub leg_offsets: &'a [i32],
    pub leg_type: &'a [u8],
    pub leg_tile: &'a [u8],
    pub leg_consumed: &'a [u8], // [rows, 4]
    pub leg_tsumogiri: &'a [u8],
    pub leg_idx: &'a [u8],
    pub leg_kan_tile: &'a [u8],
    pub controlled: &'a [u8], // [games, 4]
}

impl Poll {
    pub fn as_ref(&self) -> PollRef<'_> {
        PollRef {
            ev_offsets: &self.ev_offsets,
            ev_type: &self.ev_type,
            ev_actor: &self.ev_actor,
            ev_target: &self.ev_target,
            ev_pai: &self.ev_pai,
            ev_flags: &self.ev_flags,
            ev_consumed: &self.ev_consumed,
            ky_offsets: &self.ky_offsets,
            ky_bakaze: &self.ky_bakaze,
            ky_kyoku: &self.ky_kyoku,
            ky_honba: &self.ky_honba,
            ky_kyotaku: &self.ky_kyotaku,
            ky_oya: &self.ky_oya,
            ky_dora_marker: &self.ky_dora_marker,
            ky_scores: &self.ky_scores,
            ky_tehais: &self.ky_tehais,
            oc_offsets: &self.oc_offsets,
            oc_deltas: &self.oc_deltas,
            oc_ura_markers: &self.oc_ura_markers,
            new_game: &self.new_game,
            game_idx: &self.game_idx,
            seat: &self.seat,
            mask: &self.mask,
            kan_select: &self.kan_select,
            leg_offsets: &self.leg_offsets,
            leg_type: &self.leg_type,
            leg_tile: &self.leg_tile,
            leg_consumed: &self.leg_consumed,
            leg_tsumogiri: &self.leg_tsumogiri,
            leg_idx: &self.leg_idx,
            leg_kan_tile: &self.leg_kan_tile,
            controlled: &self.controlled,
        }
    }
}

/// One engine legal action as `EpsilonVecEnvAgent._legal` sees it.
#[derive(Clone, Debug, PartialEq)]
struct EngineLegal {
    ty: u8,
    tile: Option<&'static str>,
    cons: Vec<&'static str>, // sorted
    tsumogiri: bool,
}

/// `vecenv.ScoreTracker`.
#[derive(Clone)]
struct Scores {
    scores: [i64; 4],
    kyotaku: i64,
}

impl Default for Scores {
    fn default() -> Self {
        Scores { scores: [25000; 4], kyotaku: 0 }
    }
}

/// One controlled (game, seat): the service stream plus what `EpsilonVecEnvAgent` / `BatchedAgent` kept for it.
struct Seat {
    stream: Stream,
    scores: Scores,
    events: Vec<Value>,
    riichi_pending: bool,
    sent: Option<Value>,
    pending_discard: Option<Value>,
}

impl Seat {
    fn new(id: String, seat: i32) -> Seat {
        Seat {
            stream: Stream::new(&id, seat, true, true),
            scores: Scores::default(),
            events: Vec::new(),
            riichi_pending: false,
            sent: None,
            pending_discard: None,
        }
    }
}

/// What a request's service step came to.
enum Reply {
    Pending,
    /// error, or a window Epsilon does not see ("none"): fallback
    Fail { error: bool },
    /// an mjai move to play (forced in Epsilon's list, or the riichi follow-up discard)
    Move(Value),
    /// needs the network: Epsilon's legal list (the block went into the merged block)
    Net(Vec<Legal>),
}

struct Request {
    row: usize,
    key: usize,
    mask: u64,
    lo: usize,
    legal: Vec<EngineLegal>,
    reply: Reply,
    block: Option<Vec<u8>>,
}

#[derive(Default, Clone, Debug)]
pub struct Stats {
    pub decisions: u64,
    pub forced: u64,
    pub asked: u64,
    pub fallback: u64,
    pub events: u64,
    pub new_games: u64,
    pub errors: u64,
    pub stale_windows: u64,
    pub no_window: u64,
    pub kan_select: u64,
    pub inexact: u64,
    pub moves_checked: u64,
    pub move_mismatch: u64,
    pub beyond_mortal: u64,
}

pub struct NativeAgent {
    seats: Vec<Option<Seat>>,
    gen: u64,
    ws: Workspace,
    pool: Vec<Workspace>,
    /// `1` (default) = single-threaded; `0` = auto `min(available_parallelism, 16)`; `>1` = explicit count.
    pub encode_threads: usize,
    reqs: Vec<Request>,
    net: Vec<usize>, // requests waiting for a network pick, in block-row order
    leg_idx: Vec<u8>,
    leg_kan: Vec<u8>,
    pub out: Vec<i16>,
    pub exact: Vec<i32>,
    pub stats: Stats,
    pub strict: bool,
}

impl Default for NativeAgent {
    fn default() -> Self {
        Self {
            seats: Vec::new(),
            gen: 0,
            ws: Workspace::default(),
            pool: Vec::new(),
            encode_threads: 1,
            reqs: Vec::new(),
            net: Vec::new(),
            leg_idx: Vec::new(),
            leg_kan: Vec::new(),
            out: Vec::new(),
            exact: Vec::new(),
            stats: Stats::default(),
            strict: false,
        }
    }
}

/// `fallback`: win > pass > lowest legal bit (kan-select rows: lowest bit).
fn fallback(mask: u64, kan_select: bool) -> i16 {
    if !kan_select {
        for p in [43u32, 45] {
            if mask >> p & 1 == 1 {
                return p as i16;
            }
        }
    }
    mask.trailing_zeros() as i16
}

fn s(v: &Value, k: &str) -> Option<String> {
    v.get(k).and_then(Value::as_str).map(str::to_string)
}

fn sorted_names(v: Option<&Value>) -> Vec<String> {
    let mut c: Vec<String> = v.and_then(Value::as_array).map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
    c.sort();
    c
}

/// `legal_entry`: the engine action that is exactly the mjai `m`.
fn legal_entry(m: &Value, legal: &[EngineLegal]) -> Option<usize> {
    let t = s(m, "type")?;
    let types: &[u8] = match t.as_str() {
        "dahai" => &[L_DISCARD],
        "chi" => &[L_CHI],
        "pon" => &[L_PON],
        "daiminkan" => &[L_DAIMINKAN],
        "ankan" => &[L_ANKAN],
        "kakan" => &[L_KAKAN],
        "reach" => &[L_RIICHI],
        "hora" => &[L_RON, L_TSUMO],
        "ryukyoku" => &[L_KYUSHU],
        "none" => &[L_PASS],
        _ => return None,
    };
    let pai = s(m, "pai");
    for (i, e) in legal.iter().enumerate() {
        if !types.contains(&e.ty) {
            continue;
        }
        match t.as_str() {
            "dahai" => {
                let ts = m.get("tsumogiri").and_then(Value::as_bool).unwrap_or(false);
                if e.tile.map(str::to_string) == pai && e.tsumogiri == ts {
                    return Some(i);
                }
            }
            "chi" | "pon" => {
                let cons: Vec<String> = e.cons.iter().map(|x| x.to_string()).collect();
                if e.tile.map(str::to_string) == pai && cons == sorted_names(m.get("consumed")) {
                    return Some(i);
                }
            }
            "daiminkan" | "kakan" => {
                if e.tile.and_then(name_kind).is_some() && e.tile.and_then(name_kind) == pai.as_deref().and_then(name_kind) {
                    return Some(i);
                }
            }
            "ankan" => {
                let mc = m.get("consumed").and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_str);
                if let (Some(c0), Some(mc)) = (e.cons.first(), mc) {
                    if name_kind(c0).is_some() && name_kind(c0) == name_kind(mc) {
                        return Some(i);
                    }
                }
            }
            _ => return Some(i),
        }
    }
    None
}

/// `mortal_pick`: the entry riichienv_ext's Mortal-46 path would play for entry `e`'s id.
fn mortal_pick(legal: &[EngineLegal], lidx: &[u8], lkan: &[u8], e: usize) -> usize {
    let mut best = e;
    let mut score: Option<(usize, bool)> = None;
    for (i, x) in legal.iter().enumerate() {
        if lidx[i] != lidx[e] || lkan[i] != lkan[e] {
            continue;
        }
        let reds = x.cons.iter().chain(x.tile.iter()).filter(|t| t.ends_with('r')).count();
        let sc = (reds, x.tsumogiri);
        if score.map_or(true, |s0| sc > s0) {
            best = i;
            score = Some(sc);
        }
    }
    best
}

/// `_same_move`.
fn same_move(m: &Value, ev: &Value) -> bool {
    if s(m, "type").as_deref() == Some("dahai") {
        return s(ev, "pai") == s(m, "pai")
            && ev.get("tsumogiri").and_then(Value::as_bool).unwrap_or(false) == m.get("tsumogiri").and_then(Value::as_bool).unwrap_or(false);
    }
    s(ev, "pai") == s(m, "pai") && sorted_names(ev.get("consumed")) == sorted_names(m.get("consumed"))
}

fn names(xs: &[u8]) -> Value {
    Value::Array(xs.iter().filter(|&&x| x != HIDDEN).map(|&x| json!(tname(x))).collect())
}

/// `poll_events`: the new rows of perspective stream `k` as the service's event objects.
fn poll_events(p: &PollRef<'_>, k: usize, sc: &mut Scores) -> Res<Vec<Value>> {
    let (r0, r1) = (p.ev_offsets[k] as usize, p.ev_offsets[k + 1] as usize);
    let (mut ki, mut oi) = (p.ky_offsets[k] as usize, p.oc_offsets[k] as usize);
    let mut out = Vec::with_capacity(r1 - r0);
    for r in r0..r1 {
        let (a, g, pai) = (p.ev_actor[r] as i64, p.ev_target[r] as i64, p.ev_pai[r]);
        let cons = &p.ev_consumed[4 * r..4 * r + 4];
        let e = match p.ev_type[r] {
            T_TSUMO => json!({"type": "tsumo", "actor": a, "pai": tname(pai)}),
            T_DAHAI => json!({"type": "dahai", "actor": a, "pai": tname(pai), "tsumogiri": p.ev_flags[r] & 1 == 1}),
            T_START_KYOKU => {
                let scores: Vec<i64> = p.ky_scores[4 * ki..4 * ki + 4].iter().map(|&x| x as i64).collect();
                let tehais: Vec<Value> = (0..4)
                    .map(|j| Value::Array(p.ky_tehais[52 * ki + 13 * j..52 * ki + 13 * j + 13].iter().map(|&x| json!(tname(x))).collect()))
                    .collect();
                let kyotaku = p.ky_kyotaku[ki] as i64;
                sc.scores.copy_from_slice(&scores);
                sc.kyotaku = kyotaku;
                let e = json!({"type": "start_kyoku", "bakaze": BAKAZE[p.ky_bakaze[ki] as usize], "dora_marker": tname(p.ky_dora_marker[ki]),
                    "kyoku": p.ky_kyoku[ki] as i64, "honba": p.ky_honba[ki] as i64, "kyotaku": kyotaku, "oya": p.ky_oya[ki] as i64,
                    "scores": scores, "tehais": tehais});
                ki += 1;
                e
            }
            t @ (T_CHI | T_PON | T_DAIMINKAN) => {
                let ty = ["chi", "pon", "daiminkan"][(t - T_CHI) as usize];
                json!({"type": ty, "actor": a, "target": g, "pai": tname(pai), "consumed": names(cons)})
            }
            T_KAKAN => json!({"type": "kakan", "actor": a, "pai": tname(pai), "consumed": names(cons)}),
            T_ANKAN => json!({"type": "ankan", "actor": a, "consumed": names(cons)}),
            T_DORA => json!({"type": "dora", "dora_marker": tname(pai)}),
            T_REACH => json!({"type": "reach", "actor": a}),
            T_REACH_ACC => {
                sc.scores[a as usize] -= 1000;
                sc.kyotaku += 1;
                let deltas: Vec<i64> = (0..4).map(|i| if i == a { -1000 } else { 0 }).collect();
                json!({"type": "reach_accepted", "actor": a, "deltas": deltas, "scores": sc.scores.to_vec()})
            }
            t @ (T_HORA | T_RYUKYOKU) => {
                let deltas: Vec<i64> = p.oc_deltas[4 * oi..4 * oi + 4].iter().map(|&x| x as i64).collect();
                let ura = names(&p.oc_ura_markers[5 * oi..5 * oi + 5]);
                oi += 1;
                for i in 0..4 {
                    sc.scores[i] += deltas[i];
                }
                if deltas.iter().any(|&d| d > 0) {
                    sc.kyotaku = 0;
                }
                if t == T_HORA {
                    json!({"type": "hora", "actor": a, "target": g, "deltas": deltas, "ura_markers": ura, "scores": sc.scores.to_vec()})
                } else {
                    json!({"type": "ryukyoku", "deltas": deltas, "scores": sc.scores.to_vec()})
                }
            }
            T_START_GAME => json!({"type": "start_game", "names": ["p0", "p1", "p2", "p3"]}),
            T_END_KYOKU => json!({"type": "end_kyoku"}),
            T_END_GAME => json!({"type": "end_game"}),
            t => return Err(format!("unknown event type {t}")),
        };
        out.push(e);
    }
    Ok(out)
}

/// `BatchedAgent.step` + `_decide`'s held-window loop for one stream: step its buffered events, re-step the events
/// left over after a window until none are left; the last reply counts. Returns (reply, stale windows).
fn step_seat(ws: &mut Workspace, seat: &mut Seat) -> (Reply, Option<Vec<u8>>, u64) {
    let opts = StepOptions::default();
    let mut todo = std::mem::take(&mut seat.events);
    let mut stale = 0;
    loop {
        let r: StepResult = match catch_unwind(AssertUnwindSafe(|| ws.step_inner_mut(&mut seat.stream, &mut todo, &opts))) {
            Ok(r) => r,
            Err(_) => {
                let (id, st) = (seat.stream.id.clone(), seat.stream.seat);
                seat.stream = Stream::new(&id, st, true, true);
                seat.stream.broken = true;
                seat.stream.error = Some("panic".into());
                StepResult::error(&id, "panic".into())
            }
        };
        let rest: Vec<Value> = if r.kind != "error" {
            let c = (r.consumed.max(0) as usize).min(todo.len());
            todo.drain(..c);
            std::mem::take(&mut todo)
        } else {
            Vec::new()
        };
        let (reply, block) = match r.kind.as_str() {
            "error" => {
                seat.pending_discard = None;
                (Reply::Fail { error: true }, None)
            }
            "none" => match if r.reach_followup { seat.pending_discard.take() } else { None } {
                Some(m) => (Reply::Move(m), None),
                None => (Reply::Fail { error: false }, None),
            },
            "forced" => {
                let e = &r.legal.as_ref().expect("forced reply has a legal list")[0];
                seat.pending_discard = e.followup.clone();
                (Reply::Move(e.mjai.clone()), None)
            }
            _ => (Reply::Net(r.legal.clone().unwrap_or_default()), r.block),
        };
        if rest.is_empty() {
            return (reply, block, stale);
        }
        // a window the engine went past: its answer is never played. (BatchedAgent ran the network on a stale decision
        // and kept a reach pick's follow-up discard; here no follow-up is kept: the engine moved on from that window.)
        stale += 1;
        if matches!(reply, Reply::Net(_)) {
            seat.pending_discard = None;
        }
        todo = rest;
    }
}

impl NativeAgent {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        self.seats.clear();
        self.reqs.clear();
        self.net.clear();
    }

    fn check_moves(stats: &mut Stats, seat: &mut Seat, events: &[Value], strict: bool) -> Res<()> {
        let Some(sent) = seat.sent.as_ref() else { return Ok(()) };
        let me = seat.stream.seat as i64;
        for ev in events {
            let ty = s(ev, "type").unwrap_or_default();
            if ev.get("actor").and_then(Value::as_i64) != Some(me) || ty == "reach" || ty == "reach_accepted" {
                continue;
            }
            if Some(ty.as_str()) == s(sent, "type").as_deref() {
                stats.moves_checked += 1;
                if !same_move(sent, ev) {
                    stats.move_mismatch += 1;
                    if strict {
                        return Err(format!("sent {sent}, engine played {ev}"));
                    }
                }
            }
            seat.sent = None;
            return Ok(());
        }
        Ok(())
    }

    /// Events of every controlled stream, then the poll's rows: forced / kan-select rows answered, the rest requested.
    /// Returns the number of requests.
    pub fn observe(&mut self, p: &Poll) -> Res<usize> {
        self.observe_ref(&p.as_ref())
    }

    /// Borrowed variant of `observe` (avoids cloning poll `u8` slices in Python bindings).
    pub fn observe_ref(&mut self, p: &PollRef<'_>) -> Res<usize> {
        let games = p.new_game.len();
        if self.seats.len() < 4 * games {
            self.seats.resize_with(4 * games, || None);
        }
        for g in 0..games {
            for s_ in 0..4 {
                let key = 4 * g + s_;
                if p.controlled[key] == 0 {
                    continue;
                }
                if p.new_game[g] != 0 || self.seats[key].is_none() {
                    if p.new_game[g] != 0 {
                        self.stats.new_games += 1;
                    }
                    self.gen += 1;
                    self.seats[key] = Some(Seat::new(format!("{g}_{s_}_{}", self.gen), s_ as i32));
                }
                let seat = self.seats[key].as_mut().unwrap();
                let evs = poll_events(p, key, &mut seat.scores)?;
                self.stats.events += evs.len() as u64;
                Self::check_moves(&mut self.stats, seat, &evs, self.strict)?;
                seat.events.extend(evs);
            }
        }
        let n = p.game_idx.len();
        self.out = vec![-1; n];
        self.exact = vec![-1; n];
        self.reqs.clear();
        self.net.clear();
        self.leg_idx.clear();
        self.leg_idx.extend_from_slice(p.leg_idx);
        self.leg_kan.clear();
        self.leg_kan.extend_from_slice(p.leg_kan_tile);
        for i in 0..n {
            let (g, st) = (p.game_idx[i] as usize, p.seat[i] as usize);
            let key = 4 * g + st;
            if p.controlled[key] == 0 {
                continue;
            }
            self.stats.decisions += 1;
            let (lo, hi) = (p.leg_offsets[i] as usize, p.leg_offsets[i + 1] as usize);
            let ksel = p.kan_select[i] != 0;
            let legal: Vec<EngineLegal> = if ksel {
                Vec::new()
            } else {
                (lo..hi)
                    .map(|j| {
                        let mut cons: Vec<&'static str> =
                            p.leg_consumed[4 * j..4 * j + 4].iter().filter(|&&c| c != HIDDEN).map(|&c| name136(c)).collect();
                        cons.sort();
                        EngineLegal {
                            ty: p.leg_type[j],
                            tile: (p.leg_tile[j] != HIDDEN).then(|| name136(p.leg_tile[j])),
                            cons,
                            tsumogiri: p.leg_tsumogiri[j] != 0,
                        }
                    })
                    .collect()
            };
            let riichi_pending = self.seats[key].as_ref().map_or(false, |x| x.riichi_pending);
            if ksel || (legal.len() == 1 && !riichi_pending) {
                if ksel {
                    self.stats.kan_select += 1;
                    self.out[i] = fallback(p.mask[i], true);
                } else {
                    self.out[i] = p.leg_idx[lo] as i16;
                    self.exact[i] = 0;
                }
                self.stats.forced += 1;
                continue;
            }
            self.reqs.push(Request { row: i, key, mask: p.mask[i], lo, legal, reply: Reply::Pending, block: None });
        }
        self.stats.asked += self.reqs.len() as u64;
        Ok(self.reqs.len())
    }

    fn step_range(&mut self, i0: usize, i1: usize) -> Res<Vec<Vec<u8>>> {
        let i1 = i1.min(self.reqs.len());
        if i0 >= i1 {
            return Ok(Vec::new());
        }
        let mut work: Vec<(usize, Seat)> = (i0..i1).map(|r| (r, self.seats[self.reqs[r].key].take().expect("requested stream"))).collect();
        let wanted = match self.encode_threads {
            0 => std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(16),
            t => t,
        };
        let n_threads = wanted.min(work.len() / 8).max(1);
        let results: Vec<(Reply, Option<Vec<u8>>, u64)> = if n_threads <= 1 {
            work.iter_mut().map(|(_, seat)| step_seat(&mut self.ws, seat)).collect()
        } else {
            let need_extra = n_threads - 1;
            while self.pool.len() < need_extra {
                self.pool.push(Workspace::default());
            }
            let chunk = work.len().div_ceil(n_threads);
            let mut wss: Vec<&mut Workspace> = std::iter::once(&mut self.ws).chain(self.pool.iter_mut().take(need_extra)).collect();
            let mut out: Vec<Option<(Reply, Option<Vec<u8>>, u64)>> = (0..work.len()).map(|_| None).collect();
            std::thread::scope(|sc| {
                let mut rest_work = work.as_mut_slice();
                let mut rest_out = out.as_mut_slice();
                for ws in wss.drain(..) {
                    if rest_work.is_empty() {
                        break;
                    }
                    let take = chunk.min(rest_work.len());
                    let (w_chunk, w_tail) = rest_work.split_at_mut(take);
                    let (o_chunk, o_tail) = rest_out.split_at_mut(take);
                    rest_work = w_tail;
                    rest_out = o_tail;
                    sc.spawn(move || {
                        for ((_, seat), slot) in w_chunk.iter_mut().zip(o_chunk.iter_mut()) {
                            *slot = Some(step_seat(ws, seat));
                        }
                    });
                }
            });
            out.into_iter().map(|x| x.expect("thread result")).collect()
        };
        for ((r, seat), res) in work.into_iter().zip(results) {
            let key = self.reqs[r].key;
            self.seats[key] = Some(seat);
            self.stats.stale_windows += res.2;
            self.reqs[r].reply = res.0;
            self.reqs[r].block = res.1;
        }
        let mut net = Vec::new();
        for r in i0..i1 {
            if matches!(self.reqs[r].reply, Reply::Net(_)) {
                let block = self.reqs[r].block.take().ok_or("decision without a block")?;
                let events = i32::from_le_bytes(block.get(12..16).ok_or("short block")?.try_into().unwrap());
                net.push((events, r, block));
            } else {
                self.resolve(r, None)?;
            }
        }
        // rows by event count (stable): groups similar lengths for better warp/tile efficiency
        net.sort_by_key(|x| x.0);
        let mut blocks = Vec::with_capacity(net.len());
        for (_, r, block) in net {
            self.net.push(r);
            blocks.push(block);
        }
        Ok(blocks)
    }

    /// Step requests `i0 .. i1` (disjoint streams; spawns scoped worker threads across pooled `Workspace`s when
    /// `encode_threads != 1` and the batch is large enough). Resolves the ones that need no network; returns the
    /// merged block of the others (empty: none) and their count.
    pub fn encode(&mut self, i0: usize, i1: usize) -> Res<(Vec<u8>, usize)> {
        let blocks = self.step_range(i0, i1)?;
        let count = blocks.len();
        Ok((if count > 0 { merge_blocks(&blocks)? } else { Vec::new() }, count))
    }

    /// Step requests `i0 .. i1` and write surviving network blocks straight into a 256-byte-aligned native `BatchPlan`
    /// buffer (`dst[..cap]`). Returns `Ok(None)` when every request resolved without the network.
    ///
    /// # Safety
    /// `dst` must be valid for writes of `cap` bytes for the duration of this call.
    pub unsafe fn encode_packed(&mut self, i0: usize, i1: usize, dst: *mut u8, cap: usize) -> Res<Option<PackedBatchInfo>> {
        let blocks = self.step_range(i0, i1)?;
        if blocks.is_empty() {
            return Ok(None);
        }
        Ok(Some(pack_blocks_into(&blocks, dst, cap)?))
    }

    /// The poll row of every block row so far, in block-row order (the order `finish` takes picks in).
    pub fn net_rows(&self) -> Vec<usize> {
        self.net.iter().map(|&r| self.reqs[r].row).collect()
    }

    /// The network's picks (Epsilon legal-list index) of every block row so far, in order.
    pub fn finish(&mut self, picks: &[i64]) -> Res<()> {
        if picks.len() != self.net.len() {
            return Err(format!("{} picks for {} network rows", picks.len(), self.net.len()));
        }
        let net = std::mem::take(&mut self.net);
        for (r, &pk) in net.iter().zip(picks) {
            self.resolve(*r, Some(pk as usize))?;
        }
        Ok(())
    }

    /// `_decide`'s tail and `act`'s answer for request `r` (`pick`: the network's choice for a Net reply).
    fn resolve(&mut self, r: usize, pick: Option<usize>) -> Res<()> {
        let key = self.reqs[r].key;
        let seat = self.seats[key].as_mut().expect("stream");
        seat.riichi_pending = false;
        let reply = std::mem::replace(&mut self.reqs[r].reply, Reply::Pending);
        let mv = match reply {
            Reply::Fail { error } => {
                if error {
                    self.stats.errors += 1;
                } else {
                    self.stats.no_window += 1;
                }
                None
            }
            Reply::Move(m) => Some(m),
            Reply::Net(legal) => {
                let e = legal.get(pick.ok_or("network row without a pick")?).ok_or("pick outside the legal list")?;
                seat.pending_discard = e.followup.clone();
                Some(e.mjai.clone())
            }
            Reply::Pending => return Err("request was not stepped".into()),
        };
        let rq = &self.reqs[r];
        let mut e = None;
        if let Some(m) = &mv {
            e = legal_entry(m, &rq.legal);
            match e {
                None => self.stats.inexact += 1,
                Some(_) => {
                    let ty = s(m, "type").unwrap_or_default();
                    seat.riichi_pending = ty == "reach";
                    seat.sent = matches!(ty.as_str(), "dahai" | "chi" | "pon").then(|| m.clone());
                }
            }
        }
        let e = match e {
            Some(e) => e,
            None => {
                self.stats.fallback += 1;
                if self.strict {
                    return Err(format!("no legal engine action for {mv:?} at stream {key}"));
                }
                let a = fallback(rq.mask, false) as u8;
                (0..rq.legal.len()).find(|&j| self.leg_idx[rq.lo + j] == a).ok_or("fallback action not in the legal list")?
            }
        };
        self.out[rq.row] = self.leg_idx[rq.lo + e] as i16;
        self.exact[rq.row] = e as i32;
        let m = mortal_pick(&rq.legal, &self.leg_idx[rq.lo..], &self.leg_kan[rq.lo..], e);
        let (a, b) = (&rq.legal[m], &rq.legal[e]);
        if (a.tile, &a.cons, a.tsumogiri) != (b.tile, &b.cons, b.tsumogiri) {
            self.stats.beyond_mortal += 1;
        }
        Ok(())
    }

    pub fn stats_json(&self) -> Value {
        let s = &self.stats;
        let mut m = Map::new();
        for (k, v) in [
            ("decisions", s.decisions), ("forced", s.forced), ("asked", s.asked), ("fallback", s.fallback), ("events", s.events),
            ("new_games", s.new_games), ("errors", s.errors), ("stale_windows", s.stale_windows), ("no_window", s.no_window),
            ("kan_select", s.kan_select), ("inexact", s.inexact), ("moves_checked", s.moves_checked),
            ("move_mismatch", s.move_mismatch), ("beyond_mortal", s.beyond_mortal),
        ] {
            m.insert(k.into(), json!(v));
        }
        Value::Object(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_poll(n_games: usize) -> Poll {
        let n_streams = n_games * 4;
        let mut ev_offsets = vec![0i64];
        let mut ev_type = Vec::new();
        let mut ev_actor = Vec::new();
        let mut ev_target = Vec::new();
        let mut ev_pai = Vec::new();
        let mut ev_flags = Vec::new();
        let mut ev_consumed = Vec::new();
        let mut ky_offsets = vec![0i64];
        let mut ky_bakaze = Vec::new();
        let mut ky_kyoku = Vec::new();
        let mut ky_honba = Vec::new();
        let mut ky_kyotaku = Vec::new();
        let mut ky_oya = Vec::new();
        let mut ky_dora_marker = Vec::new();
        let mut ky_scores = Vec::new();
        let mut ky_tehais = Vec::new();
        let mut oc_offsets = vec![0i64];
        let mut game_idx = Vec::new();
        let mut seat = Vec::new();
        let mut mask = Vec::new();
        let mut kan_select = Vec::new();
        let mut leg_offsets = vec![0i32];
        let mut leg_type = Vec::new();
        let mut leg_tile = Vec::new();
        let mut leg_consumed = Vec::new();
        let mut leg_tsumogiri = Vec::new();
        let mut leg_idx = Vec::new();
        let mut leg_kan_tile = Vec::new();

        // Standard 13-tile hand: 1m 2m 3m 4m 5m 6m 7m 8m 9m 1p 2p 3p 4p, draw 5p (all dealer seat 0)
        let hand13: [u8; 13] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let draw_tile: u8 = 13;

        for g in 0..n_games {
            for s_ in 0..4 {
                ev_type.push(T_START_GAME);
                ev_actor.push(0);
                ev_target.push(0);
                ev_pai.push(HIDDEN);
                ev_flags.push(0);
                ev_consumed.extend_from_slice(&[HIDDEN; 4]);

                ev_type.push(T_START_KYOKU);
                ev_actor.push(0);
                ev_target.push(0);
                ev_pai.push(HIDDEN);
                ev_flags.push(0);
                ev_consumed.extend_from_slice(&[HIDDEN; 4]);
                ky_bakaze.push(0);
                ky_kyoku.push(1);
                ky_honba.push(0);
                ky_kyotaku.push(0);
                ky_oya.push(0);
                ky_dora_marker.push(31);
                ky_scores.extend_from_slice(&[25000; 4]);
                for h_s in 0..4 {
                    if h_s == s_ {
                        ky_tehais.extend_from_slice(&hand13);
                    } else {
                        ky_tehais.extend_from_slice(&[HIDDEN; 13]);
                    }
                }
                ky_offsets.push(ky_bakaze.len() as i64);

                ev_type.push(T_TSUMO);
                ev_actor.push(0);
                ev_target.push(0);
                ev_pai.push(if s_ == 0 { draw_tile } else { HIDDEN });
                ev_flags.push(0);
                ev_consumed.extend_from_slice(&[HIDDEN; 4]);

                ev_offsets.push(ev_type.len() as i64);
                oc_offsets.push(0);
            }
            // Seat 0 decision row: 14 discard choices
            game_idx.push(g as i32);
            seat.push(0);
            mask.push(0x3FFF);
            kan_select.push(0);
            let tile136 = |t: u8| if t == 4 || t == 13 || t == 22 { t * 4 + 1 } else { t * 4 };
            for &t in hand13.iter() {
                leg_type.push(L_DISCARD);
                leg_tile.push(tile136(t));
                leg_consumed.extend_from_slice(&[HIDDEN; 4]);
                leg_tsumogiri.push(0);
                leg_idx.push(t);
                leg_kan_tile.push(HIDDEN);
            }
            leg_type.push(L_DISCARD);
            leg_tile.push(tile136(draw_tile));
            leg_consumed.extend_from_slice(&[HIDDEN; 4]);
            leg_tsumogiri.push(1);
            leg_idx.push(draw_tile);
            leg_kan_tile.push(HIDDEN);
            leg_offsets.push(leg_type.len() as i32);
        }

        Poll {
            ev_offsets, ev_type, ev_actor, ev_target, ev_pai, ev_flags, ev_consumed,
            ky_offsets, ky_bakaze, ky_kyoku, ky_honba, ky_kyotaku, ky_oya, ky_dora_marker, ky_scores, ky_tehais,
            oc_offsets, oc_deltas: Vec::new(), oc_ura_markers: Vec::new(),
            new_game: vec![1; n_games],
            game_idx, seat, mask, kan_select,
            leg_offsets, leg_type, leg_tile, leg_consumed, leg_tsumogiri, leg_idx, leg_kan_tile,
            controlled: vec![1; n_streams],
        }
    }

    #[test]
    fn parallel_encode_matches_single_threaded() {
        let poll = make_synthetic_poll(16);
        let mut a1 = NativeAgent::new();
        a1.encode_threads = 1;
        let mut a4 = NativeAgent::new();
        a4.encode_threads = 4;

        let n1 = a1.observe_ref(&poll.as_ref()).expect("observe a1");
        let n4 = a4.observe_ref(&poll.as_ref()).expect("observe a4");
        assert_eq!(n1, 16);
        assert_eq!(n4, 16);

        let (blk1, rows1) = a1.encode(0, n1).expect("encode a1");
        let (blk4, rows4) = a4.encode(0, n4).expect("encode a4");
        assert_eq!(rows1, 16);
        assert_eq!(rows4, 16);
        assert_eq!(blk1, blk4, "parallel encode block bytes differ from single-threaded");
        assert_eq!(a1.net_rows(), a4.net_rows());

        let picks = vec![0i64; rows1];
        a1.finish(&picks).expect("finish a1");
        a4.finish(&picks).expect("finish a4");
        assert_eq!(a1.out, a4.out);
        assert_eq!(a1.exact, a4.exact);
    }

    #[test]
    fn encode_packed_matches_layout_and_rebases() {
        let poll = make_synthetic_poll(12);
        let mut a = NativeAgent::new();
        a.encode_threads = 4;
        let n = a.observe_ref(&poll.as_ref()).expect("observe");
        assert_eq!(n, 12);
        let mut buf = vec![0u8; 4 * 1024 * 1024];
        let info = unsafe { a.encode_packed(0, n, buf.as_mut_ptr(), buf.len()) }
            .expect("encode_packed")
            .expect("non-empty batch");
        assert_eq!(info.rows, 12);
        assert_eq!(info.row_first_action.len(), 12);
        assert_eq!(info.row_actions.len(), 12);
        assert!(info.bytes <= buf.len());
        for &off in &info.sections {
            assert_eq!(off % 256, 0, "section offset {off} not 256-byte aligned");
            assert!(off <= info.bytes);
        }
        // Check ROW_COLUMN (section 14) cumulative offsets match events/actions/transitions.
        let rc_off = info.sections[14];
        let (mut ev, mut ac, mut tr) = (0i32, 0i32, 0i32);
        for r in 0..info.rows {
            let base = rc_off + r * 7 * 4;
            let rd = |c: usize| i32::from_le_bytes(buf[base + c * 4..base + (c + 1) * 4].try_into().unwrap());
            assert_eq!(rd(0), ev);
            assert_eq!(rd(2), ac);
            assert_eq!(rd(4), tr);
            assert_eq!(info.row_first_action[r], ac);
            assert_eq!(info.row_actions[r], rd(3));
            ev += rd(1);
            ac += rd(3);
            tr += rd(5);
        }
        assert_eq!(ev as usize, info.events);
        assert_eq!(ac as usize, info.actions);
        assert_eq!(tr as usize, info.transitions);
        // Check ACTION_COLUMN (section 12) ROW field matches owning row and BASE stays -1 or in-range.
        let ac_off = info.sections[12];
        for r in 0..info.rows {
            let a0 = info.row_first_action[r] as usize;
            let na = info.row_actions[r] as usize;
            for j in 0..na {
                let off = ac_off + (a0 + j) * 6 * 4;
                let rd = |c: usize| i32::from_le_bytes(buf[off + c * 4..off + (c + 1) * 4].try_into().unwrap());
                assert_eq!(rd(0), r as i32);
                let base_id = rd(4);
                assert!(base_id == -1 || (base_id >= a0 as i32 && base_id < (a0 + na) as i32));
                let rep = rd(5);
                assert!(rep >= a0 as i32 && rep < (a0 + na) as i32);
            }
        }
    }
}
