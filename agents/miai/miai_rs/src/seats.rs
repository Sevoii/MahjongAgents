// SPDX-License-Identifier: MIT
//! Every seat of a batched `riichienv_ext.VecEnv`: poll arrays in, network frames and engine moves out, without a
//! Python object per event, frame or move. The same steps as the agent's dict path (`vecenv.py`, `json=True`), which
//! stays as the reference.

use crate::event::*;
use crate::session::{MikiriEncoder, MjaiAction};
use crate::state::{ACTIONS, KEYS, SLOTS};

const CELLS: usize = KEYS * SLOTS;
const NO_TILE: u8 = 255;

/// The event arrays of a poll (perspective streams, `4 * game + seat`); see riichienv_ext's README for the columns.
pub struct EventRows {
    pub ev_offsets: Vec<i64>,
    pub ty: Vec<u8>,
    pub actor: Vec<u8>,
    pub target: Vec<u8>,
    pub pai: Vec<u8>,
    pub flags: Vec<u8>,
    pub consumed: Vec<u8>, // [n, 4]
    pub ky_offsets: Vec<i64>,
    pub ky_bakaze: Vec<u8>,
    pub ky_kyoku: Vec<u8>,
    pub ky_honba: Vec<u8>,
    pub ky_kyotaku: Vec<u8>,
    pub ky_oya: Vec<u8>,
    pub ky_dora_marker: Vec<u8>,
    pub ky_scores: Vec<i32>, // [n, 4]
    pub ky_tehais: Vec<u8>,  // [n, 4, 13]
    pub oc_offsets: Vec<i64>,
    pub oc_deltas: Vec<i32>, // [n, 4]
}

#[inline]
fn tile(x: u8) -> i32 {
    if x < 37 { x as i32 } else { -1 }
}

#[inline]
fn seat_of(x: u8) -> i32 {
    if x < 4 { x as i32 } else { -1 }
}

impl EventRows {
    /// Array lengths and offsets are consistent for `n` streams (so that `stream` cannot index out of range).
    pub fn check(&self, n: usize) -> Result<(), String> {
        let ne = self.ty.len();
        let nk = self.ky_oya.len();
        let ends = |o: &[i64], len: usize| {
            o.len() == n + 1 && o[0] >= 0 && o.windows(2).all(|w| w[0] <= w[1]) && o[n] as usize <= len
        };
        let ok = [&self.actor, &self.target, &self.pai, &self.flags].iter().all(|a| a.len() == ne)
            && self.consumed.len() == 4 * ne
            && [&self.ky_bakaze, &self.ky_kyoku, &self.ky_honba, &self.ky_kyotaku, &self.ky_dora_marker]
                .iter()
                .all(|a| a.len() == nk)
            && self.ky_scores.len() == 4 * nk
            && self.ky_tehais.len() == 52 * nk
            && ends(&self.ev_offsets, ne)
            && ends(&self.ky_offsets, nk)
            && ends(&self.oc_offsets, self.oc_deltas.len() / 4);
        if ok { Ok(()) } else { Err("miai: the poll's event arrays do not fit together".into()) }
    }

    /// The new events of stream `k`, handed to `f` in order.
    fn stream(&self, k: usize, mut f: impl FnMut(Event) -> Result<(), String>) -> Result<(), String> {
        let mut ky = self.ky_offsets[k] as usize;
        let mut oc = self.oc_offsets[k] as usize;
        for r in self.ev_offsets[k] as usize..self.ev_offsets[k + 1] as usize {
            let ty = match self.ty[r] {
                0 => EvType::StartGame,
                1 => EvType::StartKyoku,
                2 => EvType::Tsumo,
                3 => EvType::Dahai,
                4 => EvType::Chi,
                5 => EvType::Pon,
                6 => EvType::Daiminkan,
                7 => EvType::Kakan,
                8 => EvType::Ankan,
                9 => EvType::Dora,
                10 => EvType::Reach,
                11 => EvType::ReachAccepted,
                12 => EvType::Hora,
                13 => EvType::Ryukyoku,
                14 => EvType::EndKyoku,
                15 => EvType::EndGame,
                t => return Err(format!("miai: unknown event type {t}")),
            };
            let mut e = Event::new(ty);
            match ty {
                EvType::StartKyoku => {
                    if ky >= self.ky_offsets[k + 1] as usize {
                        return Err("miai: start_kyoku without its row".into());
                    }
                    e.bakaze = self.ky_bakaze[ky] as i32;
                    e.kyoku = self.ky_kyoku[ky] as i32;
                    e.honba = self.ky_honba[ky] as i32;
                    e.kyotaku = self.ky_kyotaku[ky] as i32;
                    e.oya = self.ky_oya[ky] as i32;
                    e.dora_marker = tile(self.ky_dora_marker[ky]);
                    e.scores = Some(self.ky_scores[4 * ky..4 * ky + 4].to_vec());
                    let hands = &self.ky_tehais[52 * ky..52 * ky + 52];
                    e.tehais = Some(hands.chunks(13).map(|h| Some(h.iter().map(|&t| tile(t)).collect())).collect());
                    ky += 1;
                }
                EvType::Dora => e.dora_marker = tile(self.pai[r]),
                EvType::Hora | EvType::Ryukyoku => {
                    if oc >= self.oc_offsets[k + 1] as usize {
                        return Err("miai: hora / ryukyoku without its row".into());
                    }
                    if ty == EvType::Hora {
                        e.actor = seat_of(self.actor[r]);
                        e.target = seat_of(self.target[r]);
                    }
                    e.deltas = Some(self.oc_deltas[4 * oc..4 * oc + 4].to_vec());
                    oc += 1;
                }
                EvType::StartGame | EvType::EndKyoku | EvType::EndGame => {}
                _ => {
                    e.actor = seat_of(self.actor[r]);
                    if matches!(ty, EvType::Chi | EvType::Pon | EvType::Daiminkan) {
                        e.target = seat_of(self.target[r]);
                    }
                    if !matches!(ty, EvType::Reach | EvType::ReachAccepted | EvType::Ankan) {
                        e.pai = Some(tile(self.pai[r]));
                    }
                    e.tsumogiri = ty == EvType::Dahai && self.flags[r] & 1 != 0;
                    if matches!(ty, EvType::Chi | EvType::Pon | EvType::Daiminkan | EvType::Ankan) {
                        for &c in self.consumed[4 * r..4 * r + 4].iter().filter(|&&c| c != NO_TILE) {
                            e.consumed[e.n_consumed] = tile(c);
                            e.n_consumed += 1;
                        }
                    }
                }
            }
            f(e)?;
        }
        Ok(())
    }
}

/// The decision arrays of a poll.
pub struct DecisionRows {
    pub game: Vec<i32>,
    pub seat: Vec<u8>,
    pub kan_select: Vec<bool>,
    pub leg_offsets: Vec<i32>,
    pub leg_type: Vec<u8>,
    pub leg_tile: Vec<u8>,
    pub leg_consumed: Vec<u8>, // [n, 4]
    pub leg_tsumogiri: Vec<bool>,
    pub leg_idx: Vec<u8>,
}

impl DecisionRows {
    fn check(&self, games: usize) -> Result<(), String> {
        let (n, nl) = (self.game.len(), self.leg_type.len());
        let ok = self.seat.len() == n
            && self.kan_select.len() == n
            && self.leg_offsets.len() == n + 1
            && self.leg_offsets[0] >= 0
            && self.leg_offsets.windows(2).all(|w| w[0] <= w[1])
            && self.leg_offsets[n] as usize <= nl
            && self.leg_tile.len() == nl
            && self.leg_consumed.len() == 4 * nl
            && self.leg_tsumogiri.len() == nl
            && self.leg_idx.len() == nl
            && self.game.iter().all(|&g| g >= 0 && (g as usize) < games)
            && self.seat.iter().all(|&s| s < 4);
        if ok { Ok(()) } else { Err("miai: the poll's decision arrays do not fit together".into()) }
    }

    /// Whether legal entry `j` is exactly the move `mv` (`vecenv.move_key` / `entry_key`): tile copies apart only by
    /// red / plain and tsumogiri, a kan by its tile type, anything else by its type.
    fn is_move(&self, j: usize, mv: &MjaiAction) -> bool {
        let t = self.leg_type[j];
        let pai = || tile136(self.leg_tile[j]);
        let cons = || self.leg_consumed[4 * j..4 * j + 4].iter().filter(|&&c| c != NO_TILE).map(|&c| tile136(c));
        match (mv.ty, t) {
            ("dahai", 0) => mv.pai == Some(pai()) && mv.tsumogiri.unwrap_or(false) == self.leg_tsumogiri[j],
            ("chi", 1) | ("pon", 2) => mv.pai == Some(pai()) && same_tiles(mv.consumed.as_deref(), cons()),
            ("daiminkan", 3) | ("kakan", 9) => mv.pai.map(tile37_to_type) == Some(tile37_to_type(pai())),
            ("ankan", 8) => {
                let kind = mv.consumed.as_ref().and_then(|c| c.first()).map(|&c| tile37_to_type(c));
                kind.is_some() && kind == cons().next().map(tile37_to_type)
            }
            ("hora", 4 | 6) | ("reach", 5) | ("none", 7) | ("ryukyoku", 10) => true,
            _ => false,
        }
    }
}

/// 136-tile id -> tile37 (red fives are 16 / 52 / 88), -1 for a padding id.
fn tile136(t: u8) -> i32 {
    match t {
        16 => 34,
        52 => 35,
        88 => 36,
        t if t < 136 => (t / 4) as i32,
        _ => -1,
    }
}

fn same_tiles(a: Option<&[i32]>, b: impl Iterator<Item = i32>) -> bool {
    let (mut a, mut b) = (a.unwrap_or(&[]).to_vec(), b.collect::<Vec<_>>());
    a.sort_unstable();
    b.sort_unstable();
    a == b
}

/// The move an own event stands for, as far as `Seat::sent` is compared with it.
fn played(e: &Event) -> MjaiAction {
    let ty = match e.ty {
        EvType::Dahai => "dahai",
        EvType::Chi => "chi",
        EvType::Pon => "pon",
        _ => "other",
    };
    MjaiAction {
        ty,
        actor: Some(e.actor),
        target: None,
        pai: e.pai,
        tsumogiri: (e.ty == EvType::Dahai).then_some(e.tsumogiri),
        consumed: (e.n_consumed > 0).then(|| e.consumed[..e.n_consumed].to_vec()),
        reason: None,
    }
}

#[derive(Clone, Copy)]
struct FrameInfo {
    reset: bool,
    acted: bool,
}

struct Seat {
    enc: MikiriEncoder,
    /// this poll's frames: `cells` / `mask` hold `frames.len()` of them back to back
    cells: Vec<i16>,
    mask: Vec<u8>,
    frames: Vec<FrameInfo>,
    /// the moves behind the policy ids of the poll's last decision frame, and that frame's row among the logits
    table: Vec<(i32, MjaiAction)>,
    logits_row: Option<usize>,
    /// the discard of the riichi we chose, until our own `reach` event arrives
    pending: Option<MjaiAction>,
    /// that discard once released: answered on the next row
    riichi: Option<MjaiAction>,
    /// our last dahai / chi / pon, to compare with the seat's next own event
    sent: Option<MjaiAction>,
    /// nothing played yet this round
    opening: bool,
    checked: u64,
    mismatch: Option<(MjaiAction, MjaiAction)>,
}

impl Seat {
    fn new(seat: usize, bot: &str, east_only: bool) -> Result<Seat, String> {
        Ok(Seat {
            enc: MikiriEncoder::new(seat, bot, east_only)?,
            cells: Vec::new(),
            mask: Vec::new(),
            frames: Vec::new(),
            table: Vec::new(),
            logits_row: None,
            pending: None,
            riichi: None,
            sent: None,
            opening: false,
            checked: 0,
            mismatch: None,
        })
    }

    fn clear_poll(&mut self) {
        self.cells.clear();
        self.mask.clear();
        self.frames.clear();
        self.table.clear();
        self.logits_row = None;
        self.checked = 0;
        self.mismatch = None;
    }

    fn apply(&mut self, e: &Event) -> Result<(), String> {
        let own = e.actor == self.enc.seat as i32;
        let opening = self.opening;
        if e.ty == EvType::StartKyoku {
            self.opening = true;
        } else if own && !matches!(e.ty, EvType::Tsumo | EvType::Reach | EvType::ReachAccepted) {
            self.opening = false;
        }
        if own && !matches!(e.ty, EvType::Reach | EvType::ReachAccepted) {
            if let Some(sent) = self.sent.take() {
                let got = played(e);
                if got.ty == sent.ty {
                    self.checked += 1;
                    let same = got.pai == sent.pai
                        // Mahjong Soul's rule shows the dealer's drawn tile as tedashi on the first discard
                        && (got.tsumogiri == sent.tsumogiri || (opening && sent.tsumogiri == Some(true)))
                        && same_tiles(got.consumed.as_deref(), sent.consumed.iter().flatten().copied());
                    if !same {
                        self.mismatch = Some((sent, got));
                    }
                }
            }
        }
        let n = self.frames.len();
        self.cells.resize((n + 1) * CELLS, 0);
        self.mask.resize((n + 1) * ACTIONS, 0);
        let mask = &mut self.mask[n * ACTIONS..];
        let a = self.enc.apply_into(e, &mut self.cells[n * CELLS..], mask)?;
        if own && e.ty == EvType::Reach && self.pending.is_some() {
            self.riichi = self.pending.take();
        }
        if a.reset_event || a.frame {
            // a frame: the seat moved on without our riichi (it would have shown up as its own reach)
            self.pending = None;
        }
        if a.frame {
            if a.acted {
                self.table = self.enc.action_table(mask);
            }
            self.frames.push(FrameInfo { reset: a.frame_reset, acted: a.acted });
        }
        Ok(())
    }

    /// Mikiri's move for the seat's current decision, or None when its poll held no decision frame.
    fn pick(&mut self, logits: &[f32]) -> Result<Option<MjaiAction>, String> {
        if let Some(mv) = self.riichi.take() {
            self.logits_row = None;
            return Ok(Some(mv)); // the discard that goes with our riichi: nothing to compute
        }
        let Some(r) = self.logits_row.take() else { return Ok(None) };
        let row = &logits[r * ACTIONS..(r + 1) * ACTIONS];
        let mut best = 0;
        for (i, &x) in row.iter().enumerate() {
            if x > row[best] {
                best = i;
            }
        }
        if row.iter().any(|x| x.is_nan()) {
            return Err("miai: the network returned NaN".into());
        }
        let at = self
            .table
            .iter()
            .position(|(id, _)| *id == best as i32)
            .ok_or_else(|| format!("miai: policy id {best} has no move on this frame"))?;
        let mut mv = self.table.swap_remove(at).1;
        if mv.ty == "reach_dahai" {
            let reach = MjaiAction { ty: "reach", pai: None, tsumogiri: None, ..mv.clone() };
            mv.ty = "dahai";
            self.pending = Some(mv);
            return Ok(Some(reach));
        }
        Ok(Some(mv))
    }
}

/// One network step: rows `start..start + n` of the poll's frames, the first `acted` of which need logits.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub start: usize,
    pub n: usize,
    pub acted: usize,
}

/// A decision row that has no exact engine move.
pub struct Problem {
    pub row: usize,
    pub kan_select: bool,
    pub mv: Option<MjaiAction>,
}

#[derive(Default)]
pub struct Counts {
    pub decisions: u64,
    pub asked: u64,
    pub forced: u64,
    pub kan_select: u64,
    pub no_window: u64,
    pub inexact: u64,
    pub forced_disagree: u64,
    pub forced_no_frame: u64,
}

pub struct Decisions {
    pub action: Vec<i16>,
    pub exact: Vec<i32>,
    pub problems: Vec<Problem>,
    pub counts: Counts,
}

pub struct Seats {
    bot: String,
    east_only: bool,
    games: usize,
    seats: Vec<Option<Box<Seat>>>,
    ctrl: Vec<bool>,
    /// (stream, its frame) per row of the poll's frames
    rows: Vec<(u32, u32)>,
    steps: Vec<Step>,
    logits: usize,
    pool: Option<rayon::ThreadPool>,
}

impl Seats {
    pub fn new(games: usize, bot: &str, threads: usize, east_only: bool) -> Result<Seats, String> {
        crate::state::bot_weights(bot)?;
        let pool = if threads > 1 {
            Some(rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| e.to_string())?)
        } else {
            None
        };
        Ok(Seats {
            bot: bot.to_string(),
            east_only,
            games,
            seats: (0..4 * games).map(|_| None).collect(),
            ctrl: vec![false; 4 * games],
            rows: Vec::new(),
            steps: Vec::new(),
            logits: 0,
            pool,
        })
    }

    pub fn games(&self) -> usize {
        self.games
    }
    pub fn rows(&self) -> usize {
        self.rows.len()
    }
    pub fn steps(&self) -> &[Step] {
        &self.steps
    }
    /// decision frames of the poll: the rows `decide` wants logits for, in step order
    pub fn logits(&self) -> usize {
        self.logits
    }

    /// Apply a poll's events to the seats of `ctrl` and order their frames into network steps: step `t` holds the
    /// `t`-th frame of every seat that has one, decision frames first.
    pub fn observe(&mut self, ev: &EventRows, new_game: &[bool], ctrl: &[bool]) -> Result<(), String> {
        let n = 4 * self.games;
        if new_game.len() != self.games || ctrl.len() != n {
            return Err(format!("miai: a poll of {} games for {} games' seats", new_game.len(), self.games));
        }
        ev.check(n)?;
        self.ctrl.copy_from_slice(ctrl);
        for k in 0..n {
            let events = ev.ev_offsets[k + 1] > ev.ev_offsets[k];
            if ctrl[k] && new_game[k / 4] {
                self.seats[k] = Some(Box::new(Seat::new(k % 4, &self.bot, self.east_only)?));
            } else if !ctrl[k] && events {
                self.seats[k] = None; // it misses these events: it cannot play on in this game
            } else if ctrl[k] && events && self.seats[k].is_none() {
                let (g, s) = (k / 4, k % 4);
                return Err(format!("miai: seat {s} of game {g} joined in the middle of the game (a seat can only start with one)"));
            }
        }
        let one = |(k, s): (usize, &mut Option<Box<Seat>>)| -> Result<(), String> {
            let Some(s) = s else { return Ok(()) };
            s.clear_poll();
            if !ctrl[k] {
                return Ok(());
            }
            ev.stream(k, |e| s.apply(&e))
        };
        match &self.pool {
            None => self.seats.iter_mut().enumerate().try_for_each(one)?,
            Some(pool) => {
                use rayon::prelude::*;
                let seats = &mut self.seats;
                pool.install(|| seats.par_iter_mut().enumerate().with_min_len(8).try_for_each(one))?
            }
        }
        self.rows.clear();
        self.steps.clear();
        self.logits = 0;
        for t in 0.. {
            let start = self.rows.len();
            for (k, s) in self.seats.iter_mut().enumerate() {
                let Some(s) = s else { continue };
                if s.frames.get(t).is_some_and(|f| f.acted) {
                    s.logits_row = Some(self.logits);
                    self.logits += 1;
                    self.rows.push((k as u32, t as u32));
                }
            }
            let acted = self.rows.len() - start;
            for (k, s) in self.seats.iter().enumerate() {
                if s.as_ref().and_then(|s| s.frames.get(t)).is_some_and(|f| !f.acted) {
                    self.rows.push((k as u32, t as u32));
                }
            }
            let n = self.rows.len() - start;
            if n == 0 {
                break;
            }
            self.steps.push(Step { start, n, acted });
        }
        Ok(())
    }

    /// Copy the poll's frames out: `cells [rows, 39, 72]`, `mask [rows, 684]`, the stream and reset flag of each row.
    pub fn write(&self, cells: &mut [i16], mask: &mut [u8], stream: &mut [i32], reset: &mut [u8]) -> Result<(), String> {
        let n = self.rows.len();
        if cells.len() != n * CELLS || mask.len() != n * ACTIONS || stream.len() != n || reset.len() != n {
            return Err(format!("miai: the frame arrays are not for {n} rows"));
        }
        for (i, &(k, t)) in self.rows.iter().enumerate() {
            let (s, t) = (self.seats[k as usize].as_ref().unwrap(), t as usize);
            cells[i * CELLS..(i + 1) * CELLS].copy_from_slice(&s.cells[t * CELLS..(t + 1) * CELLS]);
            mask[i * ACTIONS..(i + 1) * ACTIONS].copy_from_slice(&s.mask[t * ACTIONS..(t + 1) * ACTIONS]);
            stream[i] = k as i32;
            reset[i] = s.frames[t].reset as u8;
        }
        Ok(())
    }

    /// `(checked, [(stream, sent, played)])`: our moves that came back as events in this poll, and those that differ.
    #[allow(clippy::type_complexity)]
    pub fn checked(&self) -> (u64, Vec<(usize, &MjaiAction, &MjaiAction)>) {
        let mut n = 0;
        let mut bad = Vec::new();
        for (k, s) in self.seats.iter().enumerate() {
            let Some(s) = s else { continue };
            n += s.checked;
            if let Some((a, b)) = &s.mismatch {
                bad.push((k, a, b));
            }
        }
        (n, bad)
    }

    /// Answer the poll's decision rows from its masked logits `[self.logits(), 684]`.
    pub fn decide(&mut self, d: &DecisionRows, logits: &[f32]) -> Result<Decisions, String> {
        d.check(self.games)?;
        if logits.len() != self.logits * ACTIONS {
            return Err(format!("miai: {} logits for {} rows", logits.len(), self.logits));
        }
        let n = d.game.len();
        let mut out = Decisions {
            action: vec![-1; n],
            exact: vec![-1; n],
            problems: Vec::new(),
            counts: Counts::default(),
        };
        let c = &mut out.counts;
        for i in 0..n {
            let k = 4 * d.game[i] as usize + d.seat[i] as usize;
            if !self.ctrl[k] {
                continue;
            }
            c.decisions += 1;
            if d.kan_select[i] {
                c.kan_select += 1;
                out.problems.push(Problem { row: i, kan_select: true, mv: None });
                continue;
            }
            let s = self.seats[k].as_mut().unwrap();
            let (lo, hi) = (d.leg_offsets[i] as usize, d.leg_offsets[i + 1] as usize);
            if lo == hi {
                return Err(format!("miai: decision row {i} has no legal entries"));
            }
            let mv = s.pick(logits)?;
            let mut at = mv.as_ref().and_then(|mv| (lo..hi).find(|&j| d.is_move(j, mv)));
            if hi - lo == 1 {
                // a single legal action: nothing to choose, but the pick keeps the seat in step
                c.forced += 1;
                if mv.is_none() {
                    c.forced_no_frame += 1;
                } else if at.is_none() {
                    c.forced_disagree += 1;
                }
                if at.is_some() {
                    s.remember(mv);
                }
                at = Some(lo);
            } else {
                c.asked += 1;
                if at.is_none() {
                    if mv.is_none() {
                        c.no_window += 1;
                    } else {
                        c.inexact += 1;
                    }
                    out.problems.push(Problem { row: i, kan_select: false, mv });
                    continue;
                }
                s.remember(mv);
            }
            let j = at.unwrap();
            out.action[i] = d.leg_idx[j] as i16;
            out.exact[i] = (j - lo) as i32;
        }
        Ok(out)
    }
}

impl Seat {
    fn remember(&mut self, mv: Option<MjaiAction>) {
        if let Some(mv) = mv.filter(|m| matches!(m.ty, "dahai" | "chi" | "pon")) {
            self.sent = Some(mv);
        }
    }
}
