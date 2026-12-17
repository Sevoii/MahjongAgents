// SPDX-License-Identifier: Apache-2.0
//! Starting a round from a given wall, and resuming one from its event prefix.
//!
//! * [`GameState::start_round`] deals any round from a [`WallLayout`].
//! * [`GameState::start_from_events`] takes the mjai events of the current round so far
//!   plus the tiles that are still in the wall, and builds the state the round would
//!   have after those events. The tiles that the events show are given identities from
//!   the 136 tiles that the remaining wall leaves over, and the whole round is then
//!   replayed through the engine, so the result is an ordinary playable state. It
//!   replaces the zero placeholder tiles that `apply_mjai_event` keeps for the wall.

use serde_json::Value;

use crate::action::{Action, ActionType, Phase};
use crate::decision_point;
use crate::parser::{mjai_to_tid, tid_to_mjai};
use crate::replay::MjaiEvent;
use crate::state::GameState;
use crate::state::legal_actions::GameStateLegalActions;
use crate::state::wall::{LIVE_WALL_SIZE, StableWall, WALL_SIZE, WallLayout, WallLayoutError};

use std::collections::HashMap;

/// The tiles still in the wall in the middle of a round, in the order they come out.
///
/// With `k` kans declared, `k` of the 4 rinshan tiles are gone and the last `k`
/// entries of the original live wall can no longer be drawn; they stay in `live` so
/// that `live.len() == 70 - (live tiles drawn so far)` always holds.
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(module = "riichienv._riichienv", from_py_object, eq, frozen)
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemainingWall {
    /// Live wall tiles not drawn yet, in draw order.
    pub live: Vec<u8>,
    /// Rinshan tiles not drawn yet, in draw order.
    pub rinshan: Vec<u8>,
    /// Dora indicators not revealed yet, in reveal order.
    pub dora_ind: Vec<u8>,
    /// All five ura indicators; `ura_ind[i]` lies under dora indicator `i`.
    pub ura_ind: [u8; 5],
    /// With `GameRule::stable_wall`: the tiles each seat will draw next (absolute seat,
    /// next first), unreachable tiles left out. Then `live` holds the same tiles in the
    /// canonical interleaved order followed by the unreachable ones (see
    /// `StableWall::canonical_live`), which is not the draw order. `None` otherwise.
    pub seat_queues: Option<[Vec<u8>; 4]>,
}

impl GameState {
    /// Start a round from `layout`, like `reset` with the equivalent `load_wall`
    /// permutation. Scores, round and honba are as given; oya is the seat of the dealer
    /// (and `kyoku - 1`). The game seed is left alone.
    pub fn start_round(
        &mut self,
        layout: &WallLayout,
        scores: [i32; 4],
        round_wind: u8,
        oya: u8,
        honba: u8,
        kyotaku: u32,
    ) -> Result<(), String> {
        if oya >= 4 {
            return Err(format!("oya must be 0..4, got {oya}"));
        }
        let perm = layout.to_permutation().map_err(|e| e.to_string())?;
        self.reset();
        self._initialize_round(
            oya,
            round_wind,
            honba,
            kyotaku,
            Some(perm),
            Some(scores.to_vec()),
        );
        Ok(())
    }

    /// The tiles still in the wall. Only meaningful in a round that was dealt from a
    /// full wall, not in event mode.
    pub fn remaining_wall(&self) -> RemainingWall {
        let k = (self.wall.rinshan_draw_count as usize).min(4);
        let tiles = &self.wall.tiles;
        let dead = 14 - k;
        let shown = self.wall.dora_indicators.len();
        let at = |i: usize| tiles.get(i).copied().unwrap_or(0);
        let (live, seat_queues) = match &self.wall.stable {
            Some(st) => (st.canonical_live(), Some(st.seat_queues())),
            None => (tiles.iter().skip(dead).rev().copied().collect(), None),
        };
        RemainingWall {
            live,
            seat_queues,
            rinshan: (0..4 - k).map(at).collect(),
            dora_ind: (shown..5).map(|i| at(4 - k + 2 * i)).collect(),
            ura_ind: std::array::from_fn(|i| at(5 - k + 2 * i)),
        }
    }

    /// Resume a round from the events seen so far (`start_kyoku` first, hands and draws
    /// unmasked) and the wall that is left. `remaining` and the events must account for
    /// each of the 136 tiles exactly once; otherwise an error names the first tile that
    /// does not fit. The events are replayed through the engine and each must be what
    /// the engine does; the first mismatch is an error.
    ///
    /// The state ends at the next decision: a pending claim decision when the last event
    /// is a discard somebody can claim, otherwise the action of the seat on turn (after
    /// the engine's own draw). A prefix may end between `reach` and its `dahai`: the
    /// riichi discard is then the pending decision. It may not end after the round ended.
    ///
    /// On an error `self` is left exactly as it was: the round is built on a copy.
    pub fn start_from_events(
        &mut self,
        events: &[Value],
        remaining: &RemainingWall,
    ) -> Result<(), String> {
        let mut next = self.clone();
        next.start_from_events_in_place(events, remaining)?;
        *self = next;
        Ok(())
    }

    fn start_from_events_in_place(
        &mut self,
        events: &[Value],
        remaining: &RemainingWall,
    ) -> Result<(), String> {
        if self.skip_mjai_logging {
            return Err("start_from_events needs mjai logging".to_string());
        }
        let ty = |e: &Value| {
            e.get("type")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string()
        };
        let first = events
            .iter()
            .position(|e| ty(e) == "start_kyoku")
            .ok_or("events must contain a start_kyoku")?;
        let events = &events[first..];
        let sk = &events[0];

        let int = |v: &Value, k: &str| {
            v.get(k)
                .and_then(Value::as_i64)
                .ok_or_else(|| format!("start_kyoku has no integer {k}"))
        };
        let oya = u8::try_from(int(sk, "oya")?)
            .ok()
            .filter(|&o| o < 4)
            .ok_or("start_kyoku has an invalid oya")?;
        let honba =
            u8::try_from(int(sk, "honba")?).map_err(|_| "start_kyoku has an invalid honba")?;
        let kyotaku = match sk.get("kyotaku").or_else(|| sk.get("kyoutaku")) {
            Some(v) => v
                .as_i64()
                .and_then(|k| u32::try_from(k).ok())
                .ok_or("start_kyoku has an invalid kyotaku")?,
            None => return Err("start_kyoku has no kyotaku".to_string()),
        };
        let round_wind = match sk.get("bakaze").and_then(Value::as_str) {
            Some("E") => 0,
            Some("S") => 1,
            Some("W") => 2,
            Some("N") => 3,
            _ => return Err("start_kyoku has an invalid bakaze".to_string()),
        };
        let raw_scores = sk
            .get("scores")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 4)
            .ok_or("start_kyoku needs exactly 4 scores")?;
        let mut scores = [0i32; 4];
        for (slot, v) in scores.iter_mut().zip(raw_scores) {
            *slot = v
                .as_i64()
                .and_then(|x| i32::try_from(x).ok())
                .ok_or_else(|| format!("start_kyoku score {v} is not a 32-bit integer"))?;
        }
        let tehais = sk
            .get("tehais")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 4)
            .ok_or("start_kyoku needs 4 tehais")?;

        // Tiles the events show, by the place they will take in the layout.
        let norm = |v: &Value, what: &str| -> Result<String, String> {
            let s = v.as_str().ok_or_else(|| format!("{what}: not a tile"))?;
            mjai_to_tid(s)
                .map(tid_to_mjai)
                .ok_or_else(|| format!("{what}: unknown or hidden tile {s:?}"))
        };
        let mut hands: Vec<Vec<String>> = Vec::new();
        for (seat, t) in tehais.iter().enumerate() {
            let arr = t
                .as_array()
                .filter(|a| a.len() == 13)
                .ok_or_else(|| format!("tehais of seat {seat} must have 13 tiles"))?;
            hands.push(
                arr.iter()
                    .map(|v| norm(v, &format!("tehais of seat {seat}")))
                    .collect::<Result<_, _>>()?,
            );
        }
        let mut live_seen = Vec::new();
        let mut rinshan_seen = Vec::new();
        let mut dora_seen = vec![norm(
            sk.get("dora_marker").unwrap_or(&Value::Null),
            "start_kyoku dora_marker",
        )?];
        let mut after_kan = false;
        for (i, e) in events.iter().enumerate().skip(1) {
            match ty(e).as_str() {
                "tsumo" => {
                    let t = norm(
                        e.get("pai").unwrap_or(&Value::Null),
                        &format!("event {i} tsumo"),
                    )?;
                    if after_kan {
                        rinshan_seen.push(t);
                    } else {
                        live_seen.push(t);
                    }
                    after_kan = false;
                }
                "dahai" => after_kan = false,
                "ankan" | "kakan" | "kan" | "daiminkan" => after_kan = true,
                "dora" => dora_seen.push(norm(
                    e.get("dora_marker").unwrap_or(&Value::Null),
                    &format!("event {i} dora"),
                )?),
                "hora" | "ryukyoku" | "end_kyoku" | "end_game" => {
                    return Err(format!("event {i} ends the round; nothing to resume"));
                }
                "start_kyoku" | "start_game" => {
                    return Err(format!("event {i} starts a new round; give one round only"));
                }
                _ => {}
            }
        }
        for (what, seen, left, total) in [
            (
                "live",
                live_seen.len(),
                remaining.live.len(),
                LIVE_WALL_SIZE,
            ),
            ("rinshan", rinshan_seen.len(), remaining.rinshan.len(), 4),
            ("dora", dora_seen.len(), remaining.dora_ind.len(), 5),
        ] {
            if seen + left != total {
                return Err(format!(
                    "{what}: the events show {seen} tiles and the remaining wall has {left}, \
                     which must add up to {total}"
                ));
            }
        }

        // With the stable wall the queues must be the live tiles left, minus the kans' share.
        let stable = self.rule.stable_wall;
        match (&remaining.seat_queues, stable) {
            (None, true) => {
                return Err("the stable wall needs RemainingWall.seat_queues".to_string());
            }
            (Some(_), false) => {
                return Err("seat_queues is only for a game with GameRule.stable_wall".to_string());
            }
            (Some(q), true) => {
                let k = rinshan_seen.len();
                let reachable = remaining
                    .live
                    .len()
                    .checked_sub(k)
                    .ok_or("live has fewer tiles than there were kans")?;
                // The queues, in the order given, must interleave (plus the tiles the
                // kans took, in order) to exactly the `live` sequence.
                let mut st = StableWall::new(oya, &[]);
                for (s, tiles) in q.iter().enumerate() {
                    st.queues[s] = tiles.iter().copied().collect();
                }
                st.unreachable = remaining.live[reachable..].to_vec();
                if st.canonical_live() != remaining.live {
                    return Err(
                        "seat_queues must interleave to exactly RemainingWall.live (see StableWall::canonical_live)"
                            .to_string(),
                    );
                }
            }
            (None, false) => {}
        }

        // The tiles of the remaining wall; everything else is the history.
        let mut taken = [false; WALL_SIZE];
        let rest = remaining
            .live
            .iter()
            .chain(&remaining.rinshan)
            .chain(&remaining.dora_ind)
            .chain(&remaining.ura_ind);
        for &t in rest {
            let slot = taken
                .get_mut(t as usize)
                .ok_or(WallLayoutError::OutOfRange(t));
            let slot = slot.map_err(|e| e.to_string())?;
            if std::mem::replace(slot, true) {
                return Err(WallLayoutError::Duplicate(t).to_string());
            }
        }
        let mut assign = |s: &str, what: &str| -> Result<u8, String> {
            (0..WALL_SIZE as u8)
                .find(|&t| !taken[t as usize] && tid_to_mjai(t) == s)
                .inspect(|&t| taken[t as usize] = true)
                .ok_or_else(|| {
                    format!("{what}: no tile {s} left for the events after the remaining wall")
                })
        };
        let mut layout = WallLayout {
            haipai: [[0; 13]; 4],
            live: Vec::new(),
            rinshan: [0; 4],
            dora_ind: [0; 5],
            ura_ind: remaining.ura_ind,
        };
        for j in 0..4 {
            let seat = (oya as usize + j) % 4;
            for (n, s) in hands[seat].iter().enumerate() {
                layout.haipai[j][n] = assign(s, &format!("haipai of seat {seat}"))?;
            }
        }
        for s in &live_seen {
            let t = assign(s, "a live draw")?;
            layout.live.push(t);
        }
        layout.live.extend(remaining.live.iter().copied());
        for (i, s) in rinshan_seen.iter().enumerate() {
            layout.rinshan[i] = assign(s, "a rinshan draw")?;
        }
        for (i, &t) in remaining.rinshan.iter().enumerate() {
            layout.rinshan[rinshan_seen.len() + i] = t;
        }
        for (i, s) in dora_seen.iter().enumerate() {
            layout.dora_ind[i] = assign(s, "a revealed dora indicator")?;
        }
        for (i, &t) in remaining.dora_ind.iter().enumerate() {
            layout.dora_ind[dora_seen.len() + i] = t;
        }
        layout.validate().map_err(|e| e.to_string())?;

        // Deal the round and replay the events through the engine. With the stable wall
        // the replay runs on the plain wall, whose draw order is the one the events show,
        // and the queues are put in afterwards: they only matter for the draws to come.
        self.rule.stable_wall = false;
        let res = self
            .start_round(&layout, scores, round_wind, oya, honba, kyotaku)
            .and_then(|()| self.replay_prefix(events));
        self.rule.stable_wall = stable;
        res?;
        if let Some(q) = &remaining.seat_queues {
            let k = rinshan_seen.len();
            let mut st = StableWall::new(oya, &[]);
            for (s, tiles) in q.iter().enumerate() {
                st.queues[s] = tiles.iter().copied().collect();
            }
            st.unreachable = remaining.live[remaining.live.len() - k..].to_vec();
            self.wall.stable = Some(st);
        }
        Ok(())
    }

    fn replay_prefix(&mut self, events: &[Value]) -> Result<(), String> {
        let parse_log = |s: &String| serde_json::from_str::<Value>(s).unwrap_or(Value::Null);
        let log_start = self
            .mjai_log
            .iter()
            .position(|s| parse_log(s).get("type").and_then(Value::as_str) == Some("start_kyoku"))
            .ok_or("engine produced no start_kyoku")?;
        let mut log_idx = log_start;
        let mut i = 0usize;
        let mut guard = 0usize;
        loop {
            // Pair the engine's events with the given ones.
            while log_idx < self.mjai_log.len() && i < events.len() {
                same_event(&parse_log(&self.mjai_log[log_idx]), &events[i])
                    .map_err(|m| format!("event {i}: {m}"))?;
                log_idx += 1;
                i += 1;
            }
            if i >= events.len() {
                return Ok(());
            }
            guard += 1;
            if guard > 4 * events.len() + 16 || self.is_done {
                return Err(format!("event {i} cannot be replayed: the round is over"));
            }
            // A `dora` (or `reach_accepted`) comes out of the step of the action after it.
            let i = (i..events.len())
                .find(|&j| !matches!(type_of(&events[j]), "dora" | "reach_accepted"))
                .ok_or_else(|| {
                    format!(
                        "the events end with a {} that no action has caused",
                        type_of(&events[i])
                    )
                })?;
            let kind = type_of(&events[i]);
            let actions = self
                .actions_for(events, i, kind)
                .map_err(|m| format!("event {i} ({kind}): {m}"))?;
            self.step(&actions);
            if let Some(err) = &self.last_error {
                return Err(format!("event {i} ({kind}): the engine rejected it: {err}"));
            }
        }
    }

    /// The step actions that make the engine produce `events[i]`.
    fn actions_for(
        &self,
        events: &[Value],
        i: usize,
        kind: &str,
    ) -> Result<HashMap<u8, Action>, String> {
        let ev = &events[i];
        let actor = ev.get("actor").and_then(Value::as_u64).map(|a| a as u8);
        let mut out = HashMap::new();
        let is_claim = matches!(kind, "chi" | "pon" | "kan" | "daiminkan" | "hora");
        if self.phase == Phase::WaitResponse && !is_claim {
            return Ok(out); // everyone passed
        }
        let actor = actor.ok_or("no actor")?;
        let legals = self._get_legal_actions_internal(actor);
        let parsed: MjaiEvent = serde_json::from_value(ev.clone()).map_err(|e| e.to_string())?;
        let pick = |want: &dyn Fn(&Action) -> bool| -> Result<Action, String> {
            legals
                .iter()
                .find(|a| want(a))
                .cloned()
                .ok_or_else(|| format!("seat {actor} has no such legal action"))
        };
        match kind {
            "dahai" => {
                let pai = ev.get("pai").and_then(Value::as_str).ok_or("no pai")?;
                let tsumogiri = ev.get("tsumogiri").and_then(Value::as_bool);
                let act = pick(&|a| {
                    a.action_type == ActionType::Discard
                        && a.tile.is_some_and(|t| {
                            mjai_to_tid(pai).map(tid_to_mjai) == Some(tid_to_mjai(t))
                                && tsumogiri.is_none_or(|g| g == (self.drawn_tile == Some(t)))
                        })
                })?;
                out.insert(actor, act);
            }
            "chi" | "pon" | "kan" | "daiminkan" | "ankan" | "kakan" | "reach" => {
                out.insert(actor, pick(&|a| decision_point::matches(a, &parsed))?);
            }
            "hora" => {
                // Consecutive hora events are one multiple ron.
                for e in events[i..]
                    .iter()
                    .take_while(|e| e.get("type").and_then(Value::as_str) == Some("hora"))
                {
                    let p: MjaiEvent =
                        serde_json::from_value(e.clone()).map_err(|x| x.to_string())?;
                    let who = e.get("actor").and_then(Value::as_u64).ok_or("no actor")? as u8;
                    let want = if self.phase == Phase::WaitAct {
                        ActionType::Tsumo
                    } else {
                        ActionType::Ron
                    };
                    let act = self
                        ._get_legal_actions_internal(who)
                        .into_iter()
                        .find(|a| a.action_type == want && decision_point::matches(a, &p))
                        .ok_or_else(|| format!("seat {who} cannot win"))?;
                    out.insert(who, act);
                }
            }
            "ryukyoku" => {
                out.insert(actor, pick(&|a| a.action_type == ActionType::KyushuKyuhai)?);
            }
            _ => return Err("the engine is waiting for an action, not for this event".to_string()),
        }
        Ok(out)
    }
}

fn type_of(e: &Value) -> &str {
    e.get("type").and_then(Value::as_str).unwrap_or("")
}

/// Whether the engine's event `ours` is the given event `given`, on the fields both carry.
fn same_event(ours: &Value, given: &Value) -> Result<(), String> {
    let kind = |v: &Value| match v.get("type").and_then(Value::as_str) {
        Some("kan") => "daiminkan".to_string(),
        Some(t) => t.to_string(),
        None => String::new(),
    };
    if kind(ours) != kind(given) {
        return Err(format!(
            "the engine did {:?} where the events have {:?}",
            kind(ours),
            kind(given)
        ));
    }
    let tile = |v: &Value| -> Option<String> {
        v.as_str().map(|s| {
            mjai_to_tid(s)
                .map(tid_to_mjai)
                .unwrap_or_else(|| s.to_string())
        })
    };
    let tiles = |v: &Value| -> Option<Vec<String>> {
        v.as_array().map(|a| a.iter().filter_map(tile).collect())
    };
    let sorted = |v: Option<Vec<String>>| {
        v.map(|mut x| {
            x.sort();
            x
        })
    };
    for key in [
        "actor",
        "target",
        "oya",
        "honba",
        "bakaze",
        "kyoku",
        "scores",
        "tsumogiri",
    ] {
        if let (Some(a), Some(b)) = (ours.get(key), given.get(key))
            && a != b
        {
            return Err(format!("{key} differs: engine {a}, events {b}"));
        }
    }
    for key in ["pai", "dora_marker"] {
        if let (Some(a), Some(b)) = (ours.get(key), given.get(key))
            && tile(a) != tile(b)
        {
            return Err(format!("{key} differs: engine {a}, events {b}"));
        }
    }
    if let (Some(a), Some(b)) = (ours.get("consumed"), given.get("consumed"))
        && sorted(tiles(a)) != sorted(tiles(b))
    {
        return Err(format!("consumed differs: engine {a}, events {b}"));
    }
    if let (Some(a), Some(b)) = (ours.get("tehais"), given.get("tehais")) {
        let hands = |v: &Value| -> Option<Vec<Option<Vec<String>>>> {
            v.as_array()
                .map(|h| h.iter().map(|x| sorted(tiles(x))).collect())
        };
        if hands(a) != hands(b) {
            return Err("tehais differ".to_string());
        }
    }
    Ok(())
}

#[cfg(feature = "python")]
#[pyo3::pymethods]
impl RemainingWall {
    #[new]
    #[pyo3(signature = (live, rinshan, dora_ind, ura_ind, seat_queues=None))]
    fn py_new(
        live: Vec<u8>,
        rinshan: Vec<u8>,
        dora_ind: Vec<u8>,
        ura_ind: Vec<u8>,
        seat_queues: Option<Vec<Vec<u8>>>,
    ) -> pyo3::PyResult<Self> {
        let seat_queues = seat_queues
            .map(|q| {
                let n = q.len();
                <[Vec<u8>; 4]>::try_from(q).map_err(|_| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "seat_queues needs 4 queues, got {n}"
                    ))
                })
            })
            .transpose()?;
        let ura_ind = <[u8; 5]>::try_from(ura_ind).map_err(|v| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "ura_ind needs 5 tiles, got {}",
                v.len()
            ))
        })?;
        Ok(Self {
            live,
            rinshan,
            dora_ind,
            ura_ind,
            seat_queues,
        })
    }

    #[getter]
    fn seat_queues(&self) -> Option<Vec<Vec<u32>>> {
        self.seat_queues.as_ref().map(|q| {
            q.iter()
                .map(|v| v.iter().map(|&t| t as u32).collect())
                .collect()
        })
    }

    #[getter]
    fn live(&self) -> Vec<u32> {
        self.live.iter().map(|&t| t as u32).collect()
    }

    #[getter]
    fn rinshan(&self) -> Vec<u32> {
        self.rinshan.iter().map(|&t| t as u32).collect()
    }

    #[getter]
    fn dora_ind(&self) -> Vec<u32> {
        self.dora_ind.iter().map(|&t| t as u32).collect()
    }

    #[getter]
    fn ura_ind(&self) -> Vec<u32> {
        self.ura_ind.iter().map(|&t| t as u32).collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "RemainingWall(live=<{} tiles>, rinshan={:?}, dora_ind={:?}, ura_ind={:?})",
            self.live.len(),
            self.rinshan,
            self.dora_ind,
            self.ura_ind
        )
    }
}
