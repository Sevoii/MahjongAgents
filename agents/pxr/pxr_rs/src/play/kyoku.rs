//! A kyoku's public events and what follows from them, read off riichienv's state after each step (no logs), or fed
//! one mjai event at a time (`seats`) through the same steps.

use riichienv_core::action::{Action, ActionType, Phase};
use riichienv_core::state::GameState;
use riichienv_core::types::{Meld, MeldType};

use super::actions::red_of;
use super::sched::{
    ANKAN, CHI, DAHAI, DAIMINKAN, DORA, KAKAN, PON, REACH, Row, START, Sched, Step,
};
use crate::rules::tiles::Counts;

/// The live wall's draws in a kyoku.
pub const LIVE_WALL: i32 = 70;

/// The event a reaction answers: the last discard, kakan or ankan.
#[derive(Clone, Copy, Debug)]
pub struct Target {
    pub actor: usize,
    pub kind: usize,
    pub red: bool,
    pub kan: bool,
}

/// What a step is read against: the state before it.
pub struct Before {
    phase: Phase,
    actor: usize,
    drawn: Option<u8>,
    melds: [usize; 4],
    pub doras: usize,
    pub live: u8,
}

impl Before {
    pub fn of(st: &GameState) -> Self {
        Before {
            phase: st.phase,
            actor: usize::from(st.current_player),
            drawn: st.drawn_tile,
            melds: std::array::from_fn(|i| st.players[i].melds.len()),
            doras: st.wall.dora_indicators.len(),
            live: st.wall.drawable_count,
        }
    }
}

/// The current kyoku of a game.
#[derive(Clone)]
pub struct Kyoku {
    /// features.events.start_ctx: round wind, kyoku (1..4), honba, sticks, dealer, 4 scores, the dora indicator's kind.
    pub ctx: [i32; 10],
    /// The public events, the start first.
    pub ev: Vec<Row>,
    /// Copies per kind that everybody sees, and whether the red fives are among them.
    pub vis: Counts,
    pub red_seen: [bool; 3],
    /// Chi, pon, daiminkan and ankan per seat.
    pub calls: [u8; 4],
    /// The seats with an open meld.
    pub opened: [bool; 4],
    /// The seats that declared riichi.
    pub reach: [bool; 4],
    /// Per seat, the others' discards since its own last one.
    pub since: [Counts; 4],
    pub target: Option<Target>,
    /// The type of the last event, 0 a draw.
    pub last: i8,
    pub sched: Sched,
    /// The events `sched` has absorbed.
    pub stepped: usize,
}

impl Kyoku {
    /// The kyoku just dealt in `st`.
    pub fn new(st: &GameState) -> Self {
        let scores = std::array::from_fn(|i| st.players[i].score);
        let marker = st.wall.dora_indicators[0];
        Self::start(st.round_wind, st.oya, st.honba, st.riichi_sticks, scores, marker)
    }

    /// A kyoku dealt with these round wind, dealer, honba, riichi sticks and scores; `marker`: the dora indicator.
    pub fn start(round: u8, oya: u8, honba: u8, sticks: u32, scores: [i32; 4], marker: u8) -> Self {
        let mut ctx = [0i32; 10];
        ctx[..5].copy_from_slice(&[
            i32::from(round),
            i32::from(oya) + 1,
            i32::from(honba),
            sticks as i32,
            i32::from(oya),
        ]);
        ctx[5..9].copy_from_slice(&scores);
        ctx[9] = i32::from(marker / 4);
        let mut k = Kyoku {
            ctx,
            ev: Vec::with_capacity(128),
            vis: [0; 34],
            red_seen: [false; 3],
            calls: [0; 4],
            opened: [false; 4],
            reach: [false; 4],
            since: [[0; 34]; 4],
            target: None,
            last: 0,
            sched: Sched::new(marker / 4),
            stepped: 0,
        };
        k.ev.push([START, oya as i8, -1, 0, 0, -1, -1, -1, -1]);
        k.see(marker);
        k
    }

    fn see(&mut self, id: u8) {
        self.vis[usize::from(id / 4)] += 1;
        if let Some(i) = red_of(id) {
            self.red_seen[i] = true;
        }
    }

    /// One event: the tile `id` (None: a riichi) and the tiles consumed.
    fn push(
        &mut self,
        typ: i8,
        actor: i8,
        id: Option<u8>,
        tsumogiri: bool,
        target: i8,
        used: &[u8],
    ) {
        let mut row = [typ, actor, -1, 0, i8::from(tsumogiri), target, -1, -1, -1];
        if let Some(t) = id {
            row[2] = (t / 4) as i8;
            row[3] = i8::from(red_of(t).is_some());
        }
        for (r, &t) in row[6..].iter_mut().zip(used) {
            *r = (t / 4) as i8;
        }
        self.ev.push(row);
        self.last = typ;
    }

    /// Seat `a` discards `id`.
    pub fn dahai(&mut self, a: usize, id: u8, tsumogiri: bool) {
        self.push(DAHAI, a as i8, Some(id), tsumogiri, -1, &[]);
        self.see(id);
        let k = usize::from(id / 4);
        for (s, n) in self.since.iter_mut().enumerate() {
            if s == a {
                *n = [0; 34];
            } else {
                n[k] += 1;
            }
        }
        self.target = Some(Target {
            actor: a,
            kind: k,
            red: red_of(id).is_some(),
            kan: false,
        });
    }

    fn kan_target(&mut self, a: usize, id: u8) {
        self.target = Some(Target {
            actor: a,
            kind: usize::from(id / 4),
            red: red_of(id).is_some(),
            kan: true,
        });
    }

    /// Seat `a` declares riichi.
    pub fn declare(&mut self, a: usize) {
        self.push(REACH, a as i8, None, false, -1, &[]);
        self.reach[a] = true;
    }

    /// Seat `a` adds `tile` to its pon (`used`: the action's consumed tiles).
    pub fn kakan(&mut self, a: usize, tile: u8, used: &[u8]) {
        self.push(KAKAN, a as i8, Some(tile), false, -1, used);
        self.see(tile);
        self.kan_target(a, tile);
    }

    /// A dora indicator turned over.
    pub fn dora(&mut self, t: u8) {
        self.push(DORA, -1, Some(t), false, -1, &[]);
        self.see(t);
    }

    /// A seat has drawn.
    pub fn drew(&mut self) {
        self.last = 0;
    }

    /// A meld just made by seat `a`.
    pub fn meld(&mut self, a: usize, m: &Meld) {
        let seat = a as i8;
        self.calls[a] += 1;
        if m.meld_type == MeldType::Ankan {
            self.push(ANKAN, seat, Some(m.tiles[0]), false, -1, &m.tiles);
            m.tiles.iter().for_each(|&t| self.see(t));
            self.kan_target(a, m.tiles[0]);
            return;
        }
        let typ = match m.meld_type {
            MeldType::Chi => CHI,
            MeldType::Pon => PON,
            _ => DAIMINKAN,
        };
        let mut used = m.tiles.clone();
        if let Some(i) = m
            .called_tile
            .and_then(|c| used.iter().position(|&t| t == c))
        {
            used.remove(i);
        }
        self.push(typ, seat, m.called_tile, false, m.from_who, &used);
        used.iter().for_each(|&t| self.see(t));
        self.opened[a] = true;
    }

    fn doras(&mut self, st: &GameState, from: usize) {
        for &t in &st.wall.dora_indicators[from..] {
            self.dora(t);
        }
    }

    /// Absorb a step that did not end the kyoku: `act`: the acting seat's action on its own turn.
    ///
    /// The order is the log's: the dora indicators a discard turns over come before it, those of a kan after it.
    pub fn absorb(&mut self, before: &Before, act: Option<&Action>, st: &GameState) {
        if before.phase == Phase::WaitAct
            && let Some(a) = act
        {
            let (p, tile) = (before.actor, a.tile.unwrap_or(0));
            match a.action_type {
                ActionType::Discard => {
                    self.doras(st, before.doras);
                    self.dahai(p, tile, before.drawn == Some(tile));
                }
                ActionType::Riichi => self.declare(p),
                ActionType::Kakan => {
                    self.kakan(p, tile, &a.consume_tiles);
                    self.doras(st, before.doras);
                }
                _ => self.new_meld(before, st),
            }
        } else {
            self.new_meld(before, st);
        }
        if st.wall.drawable_count < before.live {
            self.drew();
        }
    }

    fn new_meld(&mut self, before: &Before, st: &GameState) {
        for (a, p) in st.players.iter().enumerate() {
            if p.melds.len() > before.melds[a] {
                self.meld(a, &p.melds[p.melds.len() - 1]);
            }
        }
        self.doras(st, before.doras);
    }

    /// The bookkeeping stepped over the events since the last call: the state before each of them.
    pub fn advance(&mut self) -> Vec<Step> {
        let t0 = self.stepped;
        self.stepped = self.ev.len();
        (t0..self.ev.len())
            .map(|t| self.sched.step(&self.ev[t], t))
            .collect()
    }
}
