//! The policy's batch from the seats' own views, with no `GameState`: per decision the seat's masked mjai events since
//! its last decision and its legal actions, as yamawake's observation lane gives them; the batch in the engine's layout
//! (`engine::Row`), the chosen index back as the legal action's place in the decision's list.
//!
//! Every seat's log has every line of the game (others' draws masked), so the public part of a game (its `Kyoku`, the
//! scores, rivers, melds and dora indicators) is fed once, from whichever of its seats shows a line first, and the
//! others' copies of a line are checked against it (its public fields, `print`); a seat's own tiles come from its own
//! lines.  Tiles named in mjai become 136 ids of their kind (a red five its own id), which is all that a decision's
//! arrays read of them (`Board`).
//!
//! A seat's start_game begins its lines again: it joins the game under that index if its lines from there on hold
//! every line of it so far (another of its seats started it), else a new game starts there (an index used again, as a
//! loop's slot or RiichiEnv's one game is, whichever seats play it).

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use rayon::prelude::*;
use serde::Deserialize;
use riichienv_core::action::Action;
use riichienv_core::types::{Meld, MeldType};

use super::actions::{self, pick, red_of};
use super::batch::{self as b, Layout, Out, Sizes};
use super::engine::{Counts, Row, event_items, index};
use super::inputs::{Board, View};
use super::kyoku::{Kyoku, LIVE_WALL};
use super::sched::Step;
use crate::rules::tiles::FIVES;

/// The fields of an mjai event that the seats read (the others are skipped).
#[derive(Deserialize, Default)]
pub(super) struct Event<'a> {
    #[serde(rename = "type")]
    pub typ: &'a str,
    pub actor: Option<usize>,
    pub target: Option<usize>,
    #[serde(borrow)]
    pub pai: Option<&'a str>,
    #[serde(default, borrow)]
    pub consumed: Vec<&'a str>,
    pub tsumogiri: Option<bool>,
    #[serde(borrow)]
    pub dora_marker: Option<&'a str>,
}

/// A start_kyoku's fields.
#[derive(Deserialize)]
pub(super) struct Start<'a> {
    pub bakaze: &'a str,
    pub honba: u8,
    pub kyotaku: u32,
    pub oya: u8,
    pub scores: [i32; 4],
    pub dora_marker: &'a str,
    #[serde(borrow)]
    pub tehais: Vec<Vec<&'a str>>,
}

/// A seat's event, read from its mjai line or from a poll's arrays (`super::poll`); `start`: a start_kyoku's fields.
pub(super) struct Line<'a> {
    pub ev: Event<'a>,
    pub start: Option<Start<'a>>,
}

impl<'a> Line<'a> {
    fn parse(line: &'a str) -> Result<Self, String> {
        let err = |e| format!("{e}: {line}");
        let ev: Event = serde_json::from_str(line).map_err(err)?;
        let start = (ev.typ == "start_kyoku").then(|| serde_json::from_str(line)).transpose().map_err(err)?;
        Ok(Line { ev, start })
    }

    fn start(&self) -> Result<&Start<'a>, String> {
        self.start.as_ref().ok_or_else(|| "a start_kyoku without its fields".into())
    }
}

/// The kind (0..33) of an mjai tile and whether it is a red five.
fn tile(s: &str) -> Result<(u8, bool), String> {
    let bad = || format!("not an mjai tile: {s:?}");
    if let Some(i) = ["E", "S", "W", "N", "P", "F", "C"].iter().position(|&h| h == s) {
        return Ok((27 + i as u8, false));
    }
    let (n, suit, red) = match *s.as_bytes() {
        [n, x] => (n, x, false),
        [n, x, b'r'] => (n, x, true),
        _ => return Err(bad()),
    };
    let suit = match suit {
        b'm' => 0,
        b'p' => 1,
        b's' => 2,
        _ => return Err(bad()),
    };
    if !(b'1'..=b'9').contains(&n) || red && n != b'5' {
        return Err(bad());
    }
    Ok((9 * suit + n - b'1', red))
}

/// A 136 id of an mjai tile: a red five's own, else one of the kind's black ones.
fn id(s: &str) -> Result<u8, String> {
    let (k, red) = tile(s)?;
    Ok(4 * k + u8::from(!red))
}

/// A 136 id of an mjai tile that `ids` does not hold yet: a red five's own, else the kind's first free black one.  A
/// fourth black five (in rules without red fives) shares the last black id: the inputs read only kinds and red-ness.
fn fresh_id(ids: &[u8], s: &str) -> Result<u8, String> {
    let (k, red) = tile(s)?;
    if red {
        return Ok(4 * k);
    }
    let five = FIVES.contains(&usize::from(k));
    (4 * k + u8::from(five)..4 * k + 4)
        .find(|t| !ids.contains(t))
        .or_else(|| (five && !ids.contains(&(4 * k))).then_some(4 * k + 3))
        .ok_or_else(|| format!("a fifth {s}"))
}

/// Take a copy of an mjai tile out of `ids`.
fn take(ids: &mut Vec<u8>, s: &str) -> Result<(), String> {
    let (k, red) = tile(s)?;
    let i = ids
        .iter()
        .position(|&t| t / 4 == k && red_of(t).is_some() == red)
        .ok_or_else(|| format!("no {s} in the hand"))?;
    ids.swap_remove(i);
    Ok(())
}

/// The seat of an event's field.
fn seat_of(v: Option<usize>, what: &str) -> Result<usize, String> {
    v.filter(|&s| s < 4).ok_or_else(|| format!("an event without its {what}"))
}

/// A line's public fields, the same in every seat's copy (not a draw's tile nor the others' starting tiles), hashed.
fn print(line: &Line) -> Result<u64, String> {
    let ev = &line.ev;
    let mut h = DefaultHasher::new();
    (ev.typ, ev.actor, ev.target, ev.consumed.as_slice(), ev.tsumogiri, ev.dora_marker).hash(&mut h);
    match ev.typ {
        "tsumo" => {}
        "start_kyoku" => {
            let s = line.start()?;
            (s.bakaze, s.honba, s.kyotaku, s.oya, s.scores, s.dora_marker).hash(&mut h);
        }
        _ => ev.pai.hash(&mut h),
    }
    Ok(h.finish())
}

/// One seat of a game: the game's lines it has shown, its concealed tiles, and the discard slot after its riichi
/// declaration.
#[derive(Default)]
struct Seat {
    seen: usize,
    hand: Vec<u8>,
    riichi: Option<u8>,
}

impl Seat {
    /// The seat's own part of one of its lines.
    fn own(&mut self, line: &Line, seat: usize) -> Result<(), String> {
        let ev = &line.ev;
        let mine = ev.actor == Some(seat);
        match ev.typ {
            "start_game" => *self = Seat::default(),
            "start_kyoku" => {
                let s = line.start()?;
                self.hand.clear();
                for t in s.tehais.get(seat).ok_or("start_kyoku without the seat's tiles")? {
                    let t = fresh_id(&self.hand, t)?;
                    self.hand.push(t);
                }
            }
            "tsumo" if mine => {
                let t = fresh_id(&self.hand, ev.pai.ok_or("a draw without its tile")?)?;
                self.hand.push(t);
            }
            "dahai" | "kakan" if mine => take(&mut self.hand, ev.pai.ok_or("an event without its tile")?)?,
            "chi" | "pon" | "daiminkan" | "ankan" if mine => {
                for c in &ev.consumed {
                    take(&mut self.hand, c)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// A decision that waits for the batch.
struct Pending {
    seat: usize,
    legal: Vec<Action>,
    mask: u128,
    drawn: Option<u8>,
    /// Its number among the round's decisions.
    number: usize,
}

/// A game as its seats show it.
struct Table {
    /// The slot of its carried state.
    slot: i32,
    /// The game's lines absorbed, and each one's public fields (`print`).
    seen: usize,
    prints: Vec<u64>,
    /// The current kyoku (none before the first start_kyoku) and its lines so far, its start_kyoku the first.
    kyoku: Option<Kyoku>,
    lines: usize,
    scores: [i32; 4],
    sticks: u32,
    honba: u8,
    oya: u8,
    round: u8,
    doras: Vec<u8>,
    live: u8,
    discards: [Vec<u8>; 4],
    melds: [Vec<Meld>; 4],
    seats: [Seat; 4],
    /// The decisions for the batch, the line they are at and the tile drawn then; once placed in a batch (`size`),
    /// the public events since the game's last batch and the number of the first one in the kyoku.
    rows: Vec<Pending>,
    at: usize,
    drawn: Option<u8>,
    size: Option<Sizes>,
    win: Vec<Step>,
    t0: usize,
    /// The round of its last decision.
    last: u64,
}

impl Board for Table {
    fn hand(&self, seat: usize) -> &[u8] {
        &self.seats[seat].hand
    }
    fn melds(&self, seat: usize) -> &[Meld] {
        &self.melds[seat]
    }
    fn discards(&self, seat: usize) -> &[u8] {
        &self.discards[seat]
    }
    fn drawn(&self) -> Option<u8> {
        self.drawn
    }
    fn score(&self, seat: usize) -> i32 {
        self.scores[seat]
    }
    fn oya(&self) -> u8 {
        self.oya
    }
    fn round_wind(&self) -> u8 {
        self.round
    }
    fn honba(&self) -> u8 {
        self.honba
    }
    fn sticks(&self) -> u32 {
        self.sticks
    }
    fn doras(&self) -> &[u8] {
        &self.doras
    }
    fn live(&self) -> u8 {
        self.live
    }
}

impl Table {
    fn new(slot: i32) -> Self {
        Table {
            slot,
            seen: 0,
            prints: Vec::new(),
            kyoku: None,
            lines: 0,
            scores: [0; 4],
            sticks: 0,
            honba: 0,
            oya: 0,
            round: 0,
            doras: Vec::new(),
            live: 0,
            discards: Default::default(),
            melds: Default::default(),
            seats: Default::default(),
            rows: Vec::new(),
            at: 0,
            drawn: None,
            size: None,
            win: Vec::new(),
            t0: 0,
            last: 0,
        }
    }

    /// A seat's lines since its last decision: from its last start_game on (if it shows one) in the game it joins or
    /// starts there, each into the game's public part if no seat has shown it before (else checked against it) and into
    /// the seat's own.
    fn lines(&mut self, seat: usize, lines: &[Line]) -> Result<(), String> {
        let prints = lines.iter().map(print).collect::<Result<Vec<_>, String>>()?;
        let from = lines.iter().rposition(|l| l.ev.typ == "start_game").unwrap_or(0);
        if from > 0 || lines.first().is_some_and(|l| l.ev.typ == "start_game") {
            // the lines before belong to an earlier game
            let mine = &prints[from..];
            if !(self.seen > 0 && mine.len() >= self.seen && mine[..self.seen] == self.prints[..]) {
                if !self.rows.is_empty() {
                    return Err("a new game while the last one's decisions wait for the batch".into());
                }
                *self = Table {
                    last: self.last,
                    ..Table::new(self.slot)
                };
            }
            self.seats[seat] = Seat::default();
        }
        for (line, p) in lines.iter().zip(prints).skip(from) {
            let at = self.seats[seat].seen;
            if at == self.seen {
                self.absorb(line)?;
                self.prints.push(p);
                self.seen += 1;
            } else if at > self.seen {
                return Err(format!("seat {seat} shows line {at}, the game has {}", self.seen));
            } else if self.prints[at] != p {
                return Err(format!("seat {seat}'s line {at} is not the game's: {}", line.ev.typ));
            }
            let s = &mut self.seats[seat];
            s.own(line, seat)?;
            s.seen += 1;
        }
        Ok(())
    }

    /// A line into the game's public part.
    fn absorb(&mut self, line: &Line) -> Result<(), String> {
        let ev = &line.ev;
        if ev.typ == "start_kyoku" {
            let s = line.start()?;
            let round = ["E", "S", "W", "N"]
                .iter()
                .position(|&w| w == s.bakaze)
                .ok_or_else(|| format!("bakaze {}", s.bakaze))? as u8;
            let marker = id(s.dora_marker)?;
            (self.round, self.oya, self.honba, self.sticks, self.scores) =
                (round, s.oya, s.honba, s.kyotaku, s.scores);
            self.doras = vec![marker];
            self.live = LIVE_WALL as u8;
            self.discards = Default::default();
            self.melds = Default::default();
            self.kyoku = Some(Kyoku::start(round, s.oya, s.honba, s.kyotaku, s.scores, marker));
            self.lines = 1;
            return Ok(());
        }
        self.lines += 1;
        let Some(k) = self.kyoku.as_mut() else {
            return Ok(());
        };
        let pai = || ev.pai.ok_or_else(|| format!("an event without its tile: {}", ev.typ));
        match ev.typ {
            "tsumo" => {
                self.live = self.live.checked_sub(1).ok_or("a draw from an empty wall")?;
                k.drew();
            }
            "dahai" => {
                let (a, t) = (seat_of(ev.actor, "actor")?, id(pai()?)?);
                self.discards[a].push(t);
                k.dahai(a, t, ev.tsumogiri.unwrap_or(false));
            }
            "reach" => k.declare(seat_of(ev.actor, "actor")?),
            "reach_accepted" => {
                self.scores[seat_of(ev.actor, "actor")?] -= 1000;
                self.sticks += 1;
            }
            "chi" | "pon" | "daiminkan" => {
                let a = seat_of(ev.actor, "actor")?;
                let mut tiles = Vec::with_capacity(4);
                for c in &ev.consumed {
                    tiles.push(fresh_id(&tiles, c)?);
                }
                let called = fresh_id(&tiles, pai()?)?;
                tiles.push(called);
                tiles.sort_unstable();
                let meld_type = match ev.typ {
                    "chi" => MeldType::Chi,
                    "pon" => MeldType::Pon,
                    _ => MeldType::Daiminkan,
                };
                let from = seat_of(ev.target, "target")? as i8;
                let m = Meld::new(meld_type, tiles, true, from, Some(called));
                k.meld(a, &m);
                self.melds[a].push(m);
            }
            "ankan" => {
                let a = seat_of(ev.actor, "actor")?;
                let mut tiles = Vec::with_capacity(4);
                for c in &ev.consumed {
                    tiles.push(fresh_id(&tiles, c)?);
                }
                let m = Meld::new(MeldType::Ankan, tiles, false, -1, None);
                k.meld(a, &m);
                self.melds[a].push(m);
            }
            "kakan" => {
                let (a, t) = (seat_of(ev.actor, "actor")?, id(pai()?)?);
                let m = self.melds[a]
                    .iter_mut()
                    .find(|m| m.meld_type == MeldType::Pon && m.tiles[0] / 4 == t / 4)
                    .ok_or_else(|| String::from("a kakan without its pon"))?;
                m.meld_type = MeldType::Kakan;
                let added = fresh_id(&m.tiles, pai()?)?;
                m.tiles.push(added);
                m.tiles.sort_unstable();
                let used = ev.consumed.iter().map(|c| id(c)).collect::<Result<Vec<_>, _>>()?;
                k.kakan(a, t, &used);
            }
            "dora" => {
                let t = id(ev.dora_marker.ok_or("a dora event without its marker")?)?;
                self.doras.push(t);
                k.dora(t);
            }
            _ => {}
        }
        Ok(())
    }

    /// The views of the decisions for the batch.
    fn views(&self) -> impl Iterator<Item = View<'_, Table>> {
        let k = self.kyoku.as_ref().expect("a kyoku with decisions");
        self.rows
            .iter()
            .map(move |r| View::new(self, k, r.seat, &r.legal, r.mask))
    }

    /// Step the kyoku's bookkeeping over the events since the last batch: the game's size in the batch.
    fn prepare(&mut self) {
        let k = self.kyoku.as_mut().expect("a kyoku with decisions");
        self.t0 = k.stepped;
        self.win = k.advance();
        let t = self.views().map(|v| v.transitions()).sum();
        self.size = Some(Sizes {
            m: self.rows.len(),
            u: 1,
            e: self.win.len(),
            t,
        });
    }

    /// The game's part of the batch, its rows from `p` on, its events at `items`.
    ///
    /// # Safety
    /// As `Out::at`: the rows from `p` on and the items are this game's.
    unsafe fn write(&self, id: i32, out: &Out, p: &Sizes, items: &[usize]) -> Result<(), String> {
        let row = Row {
            kyoku: self.kyoku.as_ref().expect("a kyoku with decisions"),
            slot: self.slot,
            win: &self.win,
            t0: self.t0,
            id,
            lines: self.lines,
        };
        unsafe { row.write(out, p, items, self.views()) }
    }
}

/// The games of seats played from their own views, and their batch.
pub struct Seats {
    /// The threads that write a batch (none: the caller's thread alone).
    pool: Option<rayon::ThreadPool>,
    games: HashMap<i32, Box<Table>>,
    /// Free slots, the last one first, and one past the highest slot given out (a game with none free takes this one:
    /// the slots grow past the first ones).
    free: Vec<i32>,
    top: i32,
    /// The games with decisions for the batch, in the order of their first one, and those of the open batch with their
    /// first rows and the items of their new events.
    order: Vec<i32>,
    placed: Vec<i32>,
    places: Vec<Sizes>,
    items: Vec<usize>,
    open: bool,
    broken: bool,
    /// The decisions added in the round (since the last `collect` with nothing left), the round's number, and the
    /// rounds after which a game without a decision is dropped.
    added: usize,
    round: u64,
    evict: u64,
}

impl Seats {
    /// Slots `slot0..slot0 + slots` for the games' carried states at first (more games held at once take the next
    /// numbers: `top`); `threads` write the batch (one: the caller's thread, which spares the small batches a pool's
    /// wake-up); a game without a decision for `evict` rounds is dropped (its slot freed).
    ///
    /// # Errors
    /// No slots or threads, or no thread pool.
    pub fn new(slots: usize, threads: usize, slot0: i32, evict: u64) -> Result<Self, String> {
        if slots == 0 || threads == 0 {
            return Err("slots and threads must be positive".into());
        }
        let pool = (threads > 1)
            .then(|| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .thread_name(|i| format!("pxr-seats-{i}"))
                    .build()
            })
            .transpose()
            .map_err(|e| e.to_string())?;
        Ok(Seats {
            pool,
            games: HashMap::new(),
            free: (slot0..slot0 + slots as i32).rev().collect(),
            top: slot0 + slots as i32,
            order: Vec::new(),
            placed: Vec::new(),
            places: Vec::new(),
            items: Vec::new(),
            open: false,
            broken: false,
            added: 0,
            round: 0,
            evict,
        })
    }

    /// The games held.
    pub fn games(&self) -> usize {
        self.games.len()
    }

    /// One past the highest slot given out: the carried states must have room for the slots below it.
    pub fn top(&self) -> i32 {
        self.top
    }

    /// Whether an earlier error has stopped the seats.
    fn stopped(&self) -> Result<(), String> {
        if self.broken {
            return Err("the seats have stopped at an earlier error".into());
        }
        Ok(())
    }

    /// What `f` makes of the seats, for good if it fails.
    pub(super) fn guarded<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, String>) -> Result<T, String> {
        self.stopped()?;
        let r = f(self);
        self.broken = r.is_err();
        r
    }

    /// A decision of `seat` in `game`: its mjai events since its last decision (`lines`), its legal actions and the
    /// tile it has just drawn (the observation's).  The place in `legal` of the action it plays without a choice (as
    /// the engine), else None: a row of the next batch.  The round's decisions are numbered in this order.
    ///
    /// # Errors
    /// A batch waiting for its actions, an event that does not follow the game's, no legal action, a decision of the
    /// game at another point than its others for the batch.
    pub fn add<S: AsRef<str>>(
        &mut self,
        game: i32,
        seat: usize,
        lines: &[S],
        legal: Vec<Action>,
        drawn: Option<u8>,
    ) -> Result<Option<usize>, String> {
        let lines = lines.iter().map(|l| Line::parse(l.as_ref())).collect::<Result<Vec<_>, _>>();
        self.guarded(|s| {
            s.feed(game, seat, &lines.map_err(|e| format!("game {game} seat {seat}: {e}"))?)?;
            s.decide(game, seat, legal, drawn)
        })
    }

    /// New events of `seat` in `game` (which begins with them if it is not held).
    pub(super) fn feed(&mut self, game: i32, seat: usize, lines: &[Line]) -> Result<(), String> {
        if self.open {
            return Err("the last batch has no actions yet (apply)".into());
        }
        if seat >= 4 {
            return Err(format!("seat {seat}"));
        }
        let t = match self.games.entry(game) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let slot = self.free.pop().unwrap_or_else(|| {
                    self.top += 1;
                    self.top - 1
                });
                e.insert(Box::new(Table::new(slot)))
            }
        };
        t.last = self.round;
        if t.size.is_some() {
            return Err(format!("game {game} waits for a batch (collect)"));
        }
        t.lines(seat, lines).map_err(|e| format!("game {game} seat {seat}: {e}"))
    }

    /// A decision of `seat` in `game`, whose events are all in (`feed`); as `add`.
    pub(super) fn decide(
        &mut self,
        game: i32,
        seat: usize,
        legal: Vec<Action>,
        drawn: Option<u8>,
    ) -> Result<Option<usize>, String> {
        let err = |e: String| format!("game {game} seat {seat}: {e}");
        let number = self.added;
        let t = self.games.get_mut(&game).ok_or_else(|| err("no such game".into()))?;
        t.last = self.round;
        if t.seats[seat].seen != t.seen {
            return Err(err(format!("its events end at line {} of {}", t.seats[seat].seen, t.seen)));
        }
        if t.kyoku.is_none() || legal.is_empty() {
            return Err(err("no kyoku or no legal action".into()));
        }
        let riichi = t.seats[seat].riichi.take();
        let hand = &t.seats[seat].hand;
        let mask = match actions::forced(&legal, riichi, drawn, hand, t.melds[seat].len()) {
            Ok(Ok(k)) => {
                self.added += 1;
                return Ok(Some(k));
            }
            Ok(Err(mask)) => mask,
            Err(e) => return Err(err(e)),
        };
        if t.rows.is_empty() {
            (t.at, t.drawn) = (t.seen, drawn);
            self.order.push(game);
        } else if (t.at, t.drawn) != (t.seen, drawn) || t.rows.iter().any(|r| r.seat == seat) {
            return Err(err("another decision of the game for the batch is at another point".into()));
        }
        t.rows.push(Pending {
            seat,
            legal,
            mask,
            drawn,
            number,
        });
        self.added += 1;
        Ok(None)
    }

    /// Write the decisions waiting for the batch to the buffer at `base`, laid out by `layout`: as many games as it has
    /// room for, those of the others in the next batch.  None when none is left, which ends the round (and drops the
    /// games without a decision for `evict` rounds).
    ///
    /// # Safety
    /// `base` points to `layout.bytes` writable bytes aligned to 4 that nothing else uses during the call.
    ///
    /// # Errors
    /// The last batch has no actions yet, a game does not fit in the buffer alone, or a decision's.
    pub unsafe fn collect(&mut self, base: *mut u8, layout: &Layout) -> Result<Option<Counts>, String> {
        self.stopped()?;
        if self.open {
            return Err("the last batch has no actions yet (apply)".into());
        }
        self.guarded(|s| {
            if s.order.is_empty() {
                s.end_round();
                return Ok(None);
            }
            for g in &s.order {
                let t = s.games.get_mut(g).expect("a game with decisions");
                if t.size.is_none() {
                    t.prepare();
                }
            }
            let room = &layout.sizes;
            let mut c = Counts::default();
            let (mut rest, placed) = (Vec::new(), &mut s.placed);
            s.places.clear();
            for &g in &s.order {
                let t = &s.games[&g];
                let size = t.size.expect("prepared");
                let with = c.sizes.plus(&size);
                if !room.holds(&with) {
                    if !room.holds(&size) {
                        return Err(format!("game {g} alone needs {size:?} of {room:?}"));
                    }
                    rest.push(g);
                    continue;
                }
                s.places.push(c.sizes);
                c.sizes = with;
                c.fresh += usize::from(t.t0 == 0);
                placed.push(g);
            }
            s.order = rest;
            let tables: Vec<(i32, &Table)> = s.placed.iter().map(|&g| (g, &*s.games[&g])).collect();
            c.window = event_items(tables.iter().map(|(_, t)| t.win.len()), &mut s.items);
            let out = unsafe { Out::new(base, layout) };
            let fresh = tables.iter().zip(&s.places).filter(|((_, t), _)| t.t0 == 0);
            fresh
                .enumerate()
                .for_each(|(i, (_, p))| unsafe { out.at(b::C_FRESH, i)[0] = p.u as i32 });
            let (places, items) = (&s.places, &s.items);
            let write = |((g, t), p): (&(i32, &Table), &Sizes)| unsafe {
                t.write(*g, &out, p, &items[p.e..p.e + t.win.len()])
            };
            match &s.pool {
                Some(pool) => pool.install(|| tables.par_iter().zip(places).with_max_len(2).try_for_each(write)),
                None => tables.iter().zip(places).try_for_each(write),
            }?;
            s.open = true;
            Ok(Some(c))
        })
    }

    /// Give the batch's rows their action indices: per row its decision's number in the round and the place of its
    /// action in the decision's legal actions.
    ///
    /// # Errors
    /// No batch open, another number of actions, or an index that is not legal.
    pub fn apply(&mut self, actions: &[i32]) -> Result<Vec<(usize, usize)>, String> {
        self.stopped()?;
        if !self.open {
            return Err("no batch to act on (collect)".into());
        }
        let m: usize = self.placed.iter().map(|g| self.games[g].rows.len()).sum();
        if actions.len() != m {
            return Err(format!("{} actions for {m} decisions", actions.len()));
        }
        let actions = actions.iter().map(|&i| index(i)).collect::<Result<Vec<_>, _>>()?;
        self.guarded(|s| {
            let mut out = Vec::with_capacity(m);
            let mut i = actions.iter();
            for g in std::mem::take(&mut s.placed) {
                let t = s.games.get_mut(&g).expect("a placed game");
                for r in std::mem::take(&mut t.rows) {
                    let (k, then) = pick(&r.legal, *i.next().expect("counted"), r.drawn)
                        .map_err(|e| format!("game {g} seat {}: {e}", r.seat))?;
                    if then.is_some() {
                        t.seats[r.seat].riichi = then;
                    }
                    out.push((r.number, k));
                }
                (t.size, t.drawn) = (None, None);
                t.win.clear();
            }
            s.open = false;
            Ok(out)
        })
    }

    /// Drop a game (its slot freed): whether it was held.
    ///
    /// # Errors
    /// It has decisions waiting for the batch.
    pub fn end(&mut self, game: i32) -> Result<bool, String> {
        if self.games.get(&game).is_some_and(|t| !t.rows.is_empty()) {
            return Err(format!("game {game} has decisions waiting for the batch"));
        }
        Ok(self.games.remove(&game).map(|t| self.free.push(t.slot)).is_some())
    }

    /// The round is over: its decisions are numbered from 0 again, and the games without a decision for `evict`
    /// rounds are dropped.
    fn end_round(&mut self) {
        self.added = 0;
        self.round += 1;
        let (round, evict) = (self.round, self.evict);
        let stale: Vec<i32> = self
            .games
            .iter()
            .filter(|(_, t)| round - t.last > evict)
            .map(|(&g, _)| g)
            .collect();
        for g in stale {
            let t = self.games.remove(&g).expect("held");
            self.free.push(t.slot);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mjai_tiles() {
        assert_eq!(tile("1m"), Ok((0, false)));
        assert_eq!(tile("5pr"), Ok((13, true)));
        assert_eq!(tile("9s"), Ok((26, false)));
        assert_eq!(tile("C"), Ok((33, false)));
        assert!(tile("5m ").is_err() && tile("4mr").is_err() && tile("0m").is_err() && tile("?").is_err());
        assert_eq!((id("5mr"), id("5m"), id("E")), (Ok(16), Ok(17), Ok(109)));
        let mut ids = Vec::new();
        for t in ["5m", "5mr", "5m", "5m", "1m", "1m", "1m", "1m"] {
            ids.push(fresh_id(&ids, t).unwrap());
        }
        assert_eq!(ids, [17, 16, 18, 19, 0, 1, 2, 3]);
        assert!(fresh_id(&ids, "5m").is_err() && fresh_id(&ids, "1m").is_err());
        let black: Vec<u8> = [17, 18, 19].into();
        assert_eq!(fresh_id(&black, "5m"), Ok(19)); // no red five: a fourth black one
        take(&mut ids, "5mr").unwrap();
        assert!(take(&mut ids, "5mr").is_err() && !ids.contains(&16));
    }
}
