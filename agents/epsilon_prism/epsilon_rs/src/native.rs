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
use crate::input::schema::Generation;
use crate::service::{Legal, StepOptions, StepResult, Stream, Workspace};
use crate::round::event::{self, Body, CallKind, Consumed, Event, EventKind, Move, MoveKind, StartKyoku, HIDDEN};
use serde_json::{json, Map, Value};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Mutex;

type Res<T> = Result<T, String>;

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

/// 136-id -> tile code (red fives 16 / 52 / 88).
fn code136(t: u8) -> u8 {
    match t {
        HIDDEN => HIDDEN,
        16 => 34,
        52 => 35,
        88 => 36,
        _ => t / 4,
    }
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
#[derive(Clone, Copy, Debug, PartialEq)]
struct EngineLegal {
    ty: u8,
    tile: u8,      // code; HIDDEN: none
    cons: [u8; 4], // codes, sorted, padded with HIDDEN
    tsumogiri: bool,
}

/// One controlled (game, seat): the service stream plus what `EpsilonVecEnvAgent` / `BatchedAgent` kept for it.
struct Seat {
    stream: Stream,
    /// `vecenv.ScoreTracker`
    scores: [i32; 4],
    events: Vec<Event>,
    riichi_pending: bool,
    sent: Option<Move>,
    pending_discard: Option<Move>,
    /// nothing played yet this round
    opening: bool,
}

impl Seat {
    fn new(id: String, seat: i32) -> Seat {
        Seat {
            stream: Stream::new(&id, seat, true, true),
            scores: [25000; 4],
            events: Vec::new(),
            riichi_pending: false,
            sent: None,
            pending_discard: None,
            opening: false,
        }
    }
}

/// What a request's service step came to.
enum Reply {
    Pending,
    /// error, or a window Epsilon does not see ("none"): fallback
    Fail { error: bool },
    /// an mjai move to play (forced in Epsilon's list, or the riichi follow-up discard)
    Move(Move),
    /// needs the network: Epsilon's legal list (the block went into the merged block)
    Net(Vec<Legal>),
}

struct Request {
    row: usize,
    key: usize,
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
    pub fallback_examples: Vec<Value>,
    pub error_examples: Vec<Value>,
    pub mismatch_examples: Vec<Value>,
}

/// Keep the first few of a kind.
fn example(list: &mut Vec<Value>, make: impl FnOnce() -> Value) {
    if list.len() < 10 {
        list.push(make());
    }
}

#[derive(Default)]
pub struct NativeAgent {
    seats: Vec<Option<Box<Seat>>>, // boxed: `encode` takes them out and puts them back
    gen: u64,
    /// one per encoding thread
    workspaces: Vec<Workspace>,
    pub generation: Generation,
    reqs: Vec<Request>,
    net: Vec<usize>, // requests waiting for a network pick, in block-row order
    leg_idx: Vec<u8>,
    leg_kan: Vec<u8>,
    pub out: Vec<i16>,
    pub exact: Vec<i32>,
    pub stats: Stats,
    pub strict: bool,
}

/// Requests below which another thread costs more than it saves.
const MIN_PER_THREAD: usize = 8;
/// Requests a thread takes at a time.
const CHUNK: usize = 4;

/// `mjagents.stream.fallback_entry`: win > pass > the drawn tile > lowest Mortal-46 id.
fn fallback(legal: &[EngineLegal], idx: &[u8]) -> Option<usize> {
    let find = |id: u8| idx.iter().position(|&a| a == id);
    let drawn = || (0..legal.len()).find(|&j| idx[j] < 37 && legal[j].tsumogiri);
    find(43).or_else(|| find(45)).or_else(drawn).or_else(|| (0..legal.len()).min_by_key(|&j| idx[j]))
}

/// `legal_entry`: the engine action that is exactly the mjai `m`.
fn legal_entry(m: &Move, legal: &[EngineLegal]) -> Option<usize> {
    let types: &[u8] = match m.kind {
        MoveKind::Dahai => &[L_DISCARD],
        MoveKind::Chi => &[L_CHI],
        MoveKind::Pon => &[L_PON],
        MoveKind::Daiminkan => &[L_DAIMINKAN],
        MoveKind::Ankan => &[L_ANKAN],
        MoveKind::Kakan => &[L_KAKAN],
        MoveKind::Reach => &[L_RIICHI],
        MoveKind::Hora => &[L_RON, L_TSUMO],
        MoveKind::Ryukyoku => &[L_KYUSHU],
        MoveKind::None => &[L_PASS],
    };
    let cons = m.consumed.sorted();
    let same_kind = |a: u8, b: u8| a != HIDDEN && b != HIDDEN && event::kind_of(a) == event::kind_of(b);
    legal.iter().position(|e| {
        types.contains(&e.ty)
            && match m.kind {
                MoveKind::Dahai => e.tile == m.pai && e.tsumogiri == m.tsumogiri,
                MoveKind::Chi | MoveKind::Pon => e.tile == m.pai && e.cons == cons,
                MoveKind::Daiminkan | MoveKind::Kakan => same_kind(e.tile, m.pai),
                MoveKind::Ankan => same_kind(e.cons[0], cons[0]),
                _ => true,
            }
    })
}

/// `mortal_pick`: the entry riichienv_ext's Mortal-46 path would play for entry `e`'s id.
fn mortal_pick(legal: &[EngineLegal], lidx: &[u8], lkan: &[u8], e: usize) -> usize {
    let mut best = e;
    let mut score: Option<(usize, bool)> = None;
    for (i, x) in legal.iter().enumerate() {
        if lidx[i] != lidx[e] || lkan[i] != lkan[e] {
            continue;
        }
        let reds = x.cons.iter().chain([&x.tile]).filter(|&&t| event::is_red(t)).count();
        let sc = (reds, x.tsumogiri);
        if score.map_or(true, |s0| sc > s0) {
            best = i;
            score = Some(sc);
        }
    }
    best
}

/// `_same_move`: `ev` is what the engine played for our `m` (of the same kind).
/// `opening`: it is the seat's first move of the round, where Mahjong Soul's rule shows the dealer's drawn tile as tedashi.
fn same_move(m: &Move, ev: &Event, opening: bool) -> bool {
    match &ev.body {
        Body::Discard { pai, tsumogiri } => *pai == m.pai && (*tsumogiri == m.tsumogiri || (opening && m.tsumogiri)),
        Body::Call { pai, consumed, .. } => *pai == m.pai && consumed.sorted() == m.consumed.sorted(),
        _ => false,
    }
}

/// `poll_events`: the new rows of perspective stream `k` (seat `k % 4`) as the service's events, appended to `out`.
fn poll_events(p: &Poll, k: usize, sc: &mut [i32; 4], out: &mut Vec<Event>) -> Res<()> {
    let (r0, r1) = (p.ev_offsets[k] as usize, p.ev_offsets[k + 1] as usize);
    let (mut ki, mut oi) = (p.ky_offsets[k] as usize, p.oc_offsets[k] as usize);
    out.reserve(r1 - r0);
    for r in r0..r1 {
        let (a, g, pai) = (p.ev_actor[r] as i32, p.ev_target[r] as i32, p.ev_pai[r]);
        let call = |kind: CallKind| Body::Call { kind, target: g, pai, consumed: Consumed::of_row(&p.ev_consumed[4 * r..4 * r + 4]) };
        out.push(match p.ev_type[r] {
            T_TSUMO => Event::new(EventKind::Tsumo, a, Body::Draw { pai }),
            T_DAHAI => Event::new(EventKind::Dahai, a, Body::Discard { pai, tsumogiri: p.ev_flags[r] & 1 == 1 }),
            T_START_KYOKU => {
                sc.copy_from_slice(&p.ky_scores[4 * ki..4 * ki + 4]);
                let hand = 52 * ki + 13 * (k % 4);
                let start = StartKyoku {
                    bakaze: 27 + p.ky_bakaze[ki],
                    kyoku: p.ky_kyoku[ki] as i32,
                    honba: p.ky_honba[ki] as i32,
                    kyotaku: p.ky_kyotaku[ki] as i32,
                    oya: p.ky_oya[ki] as i32,
                    dora_marker: p.ky_dora_marker[ki],
                    scores: *sc,
                    hand: p.ky_tehais[hand..hand + 13].to_vec(),
                };
                ki += 1;
                Event::new(EventKind::StartKyoku, -1, Body::Start(Box::new(start)))
            }
            T_CHI => Event::new(EventKind::Chi, a, call(CallKind::Chi)),
            T_PON => Event::new(EventKind::Pon, a, call(CallKind::Pon)),
            T_DAIMINKAN => Event::new(EventKind::Daiminkan, a, call(CallKind::Daiminkan)),
            T_KAKAN => Event::new(EventKind::Kakan, a, call(CallKind::Kakan)),
            T_ANKAN => Event::new(EventKind::Ankan, a, call(CallKind::Ankan)),
            T_DORA => Event::new(EventKind::Dora, -1, Body::Marker { pai }),
            T_REACH => Event::new(EventKind::Reach, a, Body::Empty),
            T_REACH_ACC => {
                sc[a as usize] -= 1000;
                Event::new(EventKind::ReachAccepted, a, Body::Scores(Some(*sc)))
            }
            t @ (T_HORA | T_RYUKYOKU) => {
                for (s, d) in sc.iter_mut().zip(&p.oc_deltas[4 * oi..4 * oi + 4]) {
                    *s += d;
                }
                oi += 1;
                let (kind, actor) = if t == T_HORA { (EventKind::Hora, a) } else { (EventKind::Ryukyoku, -1) };
                Event::new(kind, actor, Body::Scores(Some(*sc)))
            }
            T_START_GAME => Event::new(EventKind::StartGame, -1, Body::Empty),
            T_END_KYOKU => Event::new(EventKind::EndKyoku, -1, Body::Empty),
            T_END_GAME => Event::new(EventKind::Other, -1, Body::Empty),
            t => return Err(format!("unknown event type {t}")),
        });
    }
    Ok(())
}

/// `BatchedAgent.step` + `_decide`'s held-window loop for one stream: step its buffered events, re-step the events
/// left over after a window until none are left; the last reply counts. Returns (reply, stale windows).
fn step_seat(ws: &mut Workspace, seat: &mut Seat) -> (Reply, Option<Vec<u8>>, u64) {
    let opts = StepOptions::default();
    let mut events = std::mem::take(&mut seat.events);
    let mut from = 0;
    let mut stale = 0;
    loop {
        let mut r: StepResult = match catch_unwind(AssertUnwindSafe(|| ws.step_inner(&mut seat.stream, &events[from..], &opts))) {
            Ok(r) => r,
            Err(_) => {
                let (id, st) = (seat.stream.id.clone(), seat.stream.seat);
                seat.stream = Stream::new(&id, st, true, true);
                seat.stream.broken = true;
                seat.stream.error = Some("panic".into());
                StepResult::error(&id, "panic".into())
            }
        };
        from = if r.kind == "error" { events.len() } else { (from + r.consumed.max(0) as usize).min(events.len()) };
        let (reply, block) = match r.kind {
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
                seat.pending_discard = e.followup;
                (Reply::Move(e.mjai), None)
            }
            _ => (Reply::Net(r.legal.take().unwrap_or_default()), r.block.take()),
        };
        if from == events.len() {
            events.clear();
            seat.events = events; // (its capacity)
            return (reply, block, stale);
        }
        // a window the engine went past: its answer is never played. (BatchedAgent ran the network on a stale decision
        // and kept a reach pick's follow-up discard; here no follow-up is kept: the engine moved on from that window.)
        stale += 1;
        if matches!(reply, Reply::Net(_)) {
            seat.pending_discard = None;
        }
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

    /// Our last discard / chi / pon against what the engine played (the seat's new events are `seat.events[from..]`).
    fn check_moves(stats: &mut Stats, seat: &mut Seat, from: usize, strict: bool) -> Res<()> {
        let me = seat.stream.seat;
        let played = |ev: &Event| {
            ev.actor == me && !matches!(ev.kind, EventKind::Tsumo | EventKind::Reach | EventKind::ReachAccepted)
        };
        let new = &seat.events[from..];
        let opening = seat.opening;
        for ev in new {
            if ev.kind == EventKind::StartKyoku {
                seat.opening = true;
            } else if played(ev) {
                seat.opening = false;
            }
        }
        let Some(sent) = seat.sent else { return Ok(()) };
        let Some(ev) = new.iter().find(|ev| ev.actor == me && !matches!(ev.kind, EventKind::Reach | EventKind::ReachAccepted))
        else {
            return Ok(());
        };
        seat.sent = None;
        let same_kind = matches!(
            (sent.kind, ev.kind),
            (MoveKind::Dahai, EventKind::Dahai) | (MoveKind::Chi, EventKind::Chi) | (MoveKind::Pon, EventKind::Pon)
        );
        if same_kind {
            stats.moves_checked += 1;
            if !same_move(&sent, ev, opening) {
                stats.move_mismatch += 1;
                example(&mut stats.mismatch_examples, || json!({"sent": sent.to_json(), "event": format!("{ev:?}")}));
                if strict {
                    return Err(format!("sent {}, engine played {ev:?}", sent.to_json()));
                }
            }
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
                    self.seats[key] = Some(Box::new(Seat::new(format!("{g}_{s_}_{}", self.gen), s_ as i32)));
                }
                let seat = self.seats[key].as_mut().unwrap();
                let from = seat.events.len();
                poll_events(p, key, &mut seat.scores, &mut seat.events)?;
                self.stats.events += (seat.events.len() - from) as u64;
                Self::check_moves(&mut self.stats, seat, from, self.strict)?;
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
                        let mut cons: [u8; 4] = std::array::from_fn(|c| code136(p.leg_consumed[4 * j + c]));
                        cons.sort_unstable();
                        EngineLegal { ty: p.leg_type[j], tile: code136(p.leg_tile[j]), cons, tsumogiri: p.leg_tsumogiri[j] != 0 }
                    })
                    .collect()
            };
            let riichi_pending = self.seats[key].as_ref().map_or(false, |x| x.riichi_pending);
            if ksel || (legal.len() == 1 && !riichi_pending) {
                if ksel {
                    self.stats.kan_select += 1;
                    self.out[i] = p.mask[i].trailing_zeros() as i16;
                } else {
                    self.out[i] = p.leg_idx[lo] as i16;
                    self.exact[i] = 0;
                }
                self.stats.forced += 1;
                continue;
            }
            self.reqs.push(Request { row: i, key, lo, legal, reply: Reply::Pending, block: None });
        }
        self.stats.asked += self.reqs.len() as u64;
        Ok(self.reqs.len())
    }

    /// Step requests `i0 .. i1` (disjoint streams) on `threads` threads, this one included. Resolves the ones that need no
    /// network; returns the merged block of the others (empty: none) and their count, the same for any number of threads.
    pub fn encode(&mut self, i0: usize, i1: usize, threads: usize) -> Res<(Vec<u8>, usize)> {
        let i1 = i1.min(self.reqs.len());
        if i0 >= i1 {
            return Ok((Vec::new(), 0));
        }
        type Stepped = (Reply, Option<Vec<u8>>, u64);
        let mut work: Vec<(usize, Box<Seat>, Option<Stepped>)> =
            (i0..i1).map(|r| (r, self.seats[self.reqs[r].key].take().expect("requested stream"), None)).collect();
        let threads = threads.min(work.len() / MIN_PER_THREAD).max(1);
        self.workspaces.resize_with(threads.max(self.workspaces.len()), || Workspace::new(self.generation));
        {
            // a few requests at a time, as threads get to them: hands differ a lot in cost
            let parts = Mutex::new(work.chunks_mut(if threads > 1 { CHUNK } else { i1 - i0 }));
            let run = |ws: &mut Workspace| loop {
                let Some(part) = parts.lock().expect("step_seat catches panics").next() else { return };
                part.iter_mut().for_each(|(_, seat, out)| *out = Some(step_seat(ws, seat)));
            };
            let (own, others) = self.workspaces.split_first_mut().expect("at least one thread");
            std::thread::scope(|s| {
                others.iter_mut().take(threads - 1).for_each(|ws| {
                    s.spawn(|| run(ws));
                });
                run(own);
            });
        }
        for (r, seat, out) in work {
            let (reply, block, stale) = out.expect("every request was stepped");
            self.seats[self.reqs[r].key] = Some(seat);
            self.stats.stale_windows += stale;
            self.reqs[r].reply = reply;
            self.reqs[r].block = block;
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
        Ok((if count > 0 { merge_blocks(&blocks, self.generation)? } else { Vec::new() }, count))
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
                    let s = &seat.stream;
                    example(&mut self.stats.error_examples, || json!({"stream": s.id, "events": s.event_count, "error": s.error}));
                } else {
                    self.stats.no_window += 1;
                }
                None
            }
            Reply::Move(m) => Some(m),
            Reply::Net(legal) => {
                let e = legal.get(pick.ok_or("network row without a pick")?).ok_or("pick outside the legal list")?;
                seat.pending_discard = e.followup;
                Some(e.mjai)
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
                    seat.riichi_pending = m.kind == MoveKind::Reach;
                    seat.sent = matches!(m.kind, MoveKind::Dahai | MoveKind::Chi | MoveKind::Pon).then_some(*m);
                }
            }
        }
        let e = match e {
            Some(e) => e,
            None => {
                self.stats.fallback += 1;
                example(&mut self.stats.fallback_examples, || {
                    let legal: Vec<String> = rq.legal.iter().map(|x| format!("{x:?}")).collect();
                    json!({"stream": seat.stream.id, "move": mv.as_ref().map(Move::to_json), "legal": legal})
                });
                if self.strict {
                    return Err(format!("no legal engine action for {mv:?} at stream {key}"));
                }
                fallback(&rq.legal, &self.leg_idx[rq.lo..rq.lo + rq.legal.len()]).ok_or("a decision without legal actions")?
            }
        };
        self.out[rq.row] = self.leg_idx[rq.lo + e] as i16;
        self.exact[rq.row] = e as i32;
        let m = mortal_pick(&rq.legal, &self.leg_idx[rq.lo..], &self.leg_kan[rq.lo..], e);
        let (a, b) = (&rq.legal[m], &rq.legal[e]);
        if (a.tile, a.cons, a.tsumogiri) != (b.tile, b.cons, b.tsumogiri) {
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
        for (k, v) in [
            ("fallback_examples", &s.fallback_examples),
            ("error_examples", &s.error_examples),
            ("mismatch_examples", &s.mismatch_examples),
        ] {
            m.insert(k.into(), json!(v));
        }
        Value::Object(m)
    }
}
