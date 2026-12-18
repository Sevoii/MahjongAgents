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
use crate::input::merge_blocks;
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

#[derive(Default)]
pub struct NativeAgent {
    seats: Vec<Option<Seat>>,
    gen: u64,
    ws: Workspace,
    pool: Vec<Workspace>,
    reqs: Vec<Request>,
    net: Vec<usize>, // requests waiting for a network pick, in block-row order
    leg_idx: Vec<u8>,
    leg_kan: Vec<u8>,
    pub out: Vec<i16>,
    pub exact: Vec<i32>,
    pub stats: Stats,
    pub strict: bool,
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
fn poll_events(p: &Poll, k: usize, sc: &mut Scores) -> Res<Vec<Value>> {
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
        let r: StepResult = match catch_unwind(AssertUnwindSafe(|| ws.step_inner(&mut seat.stream, &todo, &opts))) {
            Ok(r) => r,
            Err(_) => {
                let (id, st) = (seat.stream.id.clone(), seat.stream.seat);
                seat.stream = Stream::new(&id, st, true, true);
                seat.stream.broken = true;
                seat.stream.error = Some("panic".into());
                StepResult::error(&id, "panic".into())
            }
        };
        let rest: Vec<Value> = if r.kind != "error" { todo.get(r.consumed.max(0) as usize..).unwrap_or(&[]).to_vec() } else { Vec::new() };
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
        self.leg_idx = p.leg_idx.clone();
        self.leg_kan = p.leg_kan_tile.clone();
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

    /// Step requests `i0 .. i1` (disjoint streams, on up to `available_parallelism` threads). Resolves the ones that need
    /// no network; returns the merged block of the others (empty: none) and their count.
    pub fn encode(&mut self, i0: usize, i1: usize) -> Res<(Vec<u8>, usize)> {
        let i1 = i1.min(self.reqs.len());
        if i0 >= i1 {
            return Ok((Vec::new(), 0));
        }
        let mut work: Vec<(usize, Seat)> = (i0..i1).map(|r| (r, self.seats[self.reqs[r].key].take().expect("requested stream"))).collect();
        let n = work.len();
        let threads = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(1).min(n / 8).max(1);
        while self.pool.len() < threads.saturating_sub(1) {
            self.pool.push(Workspace::default());
        }
        let results: Vec<(Reply, Option<Vec<u8>>, u64)> = if threads == 1 {
            work.iter_mut().map(|(_, seat)| step_seat(&mut self.ws, seat)).collect()
        } else {
            let per = n.div_ceil(threads);
            let (ws, pool) = (&mut self.ws, &mut self.pool);
            std::thread::scope(|sc| {
                let hs: Vec<_> = work
                    .chunks_mut(per)
                    .zip(std::iter::once(ws).chain(pool.iter_mut()))
                    .map(|(chunk, w)| sc.spawn(move || chunk.iter_mut().map(|(_, seat)| step_seat(w, seat)).collect::<Vec<_>>()))
                    .collect();
                hs.into_iter().flat_map(|h| h.join().expect("step thread")).collect()
            })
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
        // rows by event count (stable): the backbone replays group rows of similar length, so little is padded
        net.sort_by_key(|x| x.0);
        let mut blocks = Vec::with_capacity(net.len());
        for (_, r, block) in net {
            self.net.push(r);
            blocks.push(block);
        }
        let count = blocks.len();
        Ok((if count > 0 { merge_blocks(&blocks)? } else { Vec::new() }, count))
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
