// SPDX-License-Identifier: GPL-3.0-or-later
//! Ports of `client/riichi/MjaiRoundState.java` and `client/riichi/MjaiTiles.java`: one seat's mjai events applied to
//! an [`ObservedRoundState`]. Tile codes map to Epsilon physical ids the way `MjaiTiles` does (a plain five is copy
//! 1, the red five copy 0, other plain tiles start at copy 0 and take the next copy the hand does not hold).
use super::event::{self, Body, CallKind, Consumed, Event, EventKind, StartKyoku};
use super::game_state::NUM_PLAYERS;
use super::observed::{MeldResult, ObservedRoundState};
use super::turn_event::ResponseSource;
use crate::engine::{ActionGenerator, RonStatus};
use crate::hand::Hand;
use crate::meld::{AkaSource, Meld, RelativeSource};
use crate::tile::{self, NUM_TILE_TYPES, TON};
use serde_json::Value;

type Res<T> = Result<T, String>;

fn next_physical_tile(hand: &Hand, t: u8) -> Res<i32> {
    let first = event::representative(t);
    if first < 0 || tile::is_aka(first) {
        return Ok(first);
    }
    let limit = (tile::type_of(first) + 1) * 4;
    (first..limit)
        .find(|&c| !hand.contains_physical_tile(c))
        .ok_or_else(|| format!("MJAI draw exceeds four copies: {}", event::name(t)))
}

fn initial_hand(tiles: &[u8]) -> Res<Vec<i32>> {
    let mut copies = [0i32; NUM_TILE_TYPES];
    let mut out = Vec::with_capacity(tiles.len());
    for &t in tiles {
        let first = event::representative(t);
        if first < 0 {
            return Err("Own MJAI hand is masked".into());
        }
        let ty = tile::type_of(first);
        let id = if tile::is_aka(first) {
            first
        } else {
            let id = first + copies[ty as usize];
            copies[ty as usize] += 1;
            id
        };
        if tile::type_of(id) != ty {
            return Err("MJAI hand exceeds four copies".into());
        }
        out.push(id);
    }
    Ok(out)
}

/// The physical tiles of `consumed` in `hand`; returns how many of `out` are set.
fn consumed_ids(hand: &Hand, consumed: &Consumed, out: &mut [i32; 4]) -> Res<usize> {
    let tiles = consumed.tiles();
    for (i, &t) in tiles.iter().enumerate() {
        let ordinal = tiles[..i].iter().filter(|&&p| p == t).count() as i32;
        let rep = event::representative(t);
        if rep < 0 {
            return Err("consumed tile is masked".into());
        }
        out[i] = hand.physical_tile_id(tile::type_of(rep), tile::is_aka(rep), ordinal)?;
    }
    Ok(tiles.len())
}

// ---------------------------------------------------------------- JSON helpers (Java: Gson getAs* on a missing field throws)
pub(crate) fn field<'a>(ev: &'a Value, k: &str) -> Res<&'a Value> {
    ev.get(k).ok_or_else(|| format!("missing field {k}"))
}
pub(crate) fn str_of(v: &Value) -> Res<&str> {
    v.as_str().ok_or_else(|| format!("not a string: {v}"))
}
pub(crate) fn int_of(v: &Value) -> Res<i32> {
    v.as_i64().map(|x| x as i32).ok_or_else(|| format!("not an integer: {v}"))
}
pub(crate) fn arr_of(v: &Value) -> Res<&Vec<Value>> {
    v.as_array().ok_or_else(|| format!("not an array: {v}"))
}
pub(crate) fn get_str<'a>(ev: &'a Value, k: &str) -> Res<&'a str> {
    str_of(field(ev, k)?)
}
pub(crate) fn get_int(ev: &Value, k: &str) -> Res<i32> {
    int_of(field(ev, k)?)
}
pub(crate) fn get_bool(ev: &Value, k: &str) -> Res<bool> {
    field(ev, k)?.as_bool().ok_or_else(|| format!("not a boolean: {k}"))
}
/// `MjaiRoundState`.
pub struct MjaiRoundState {
    round: ObservedRoundState,
    action_generator: ActionGenerator,
    round_number: i32,
    self_reach_declared: bool,
}

impl MjaiRoundState {
    pub fn new(self_seat: i32) -> Self {
        MjaiRoundState {
            round: ObservedRoundState::new(self_seat),
            action_generator: ActionGenerator::new(),
            round_number: 0,
            self_reach_declared: false,
        }
    }
    pub fn round(&self) -> &ObservedRoundState {
        &self.round
    }
    pub fn round_mut(&mut self) -> &mut ObservedRoundState {
        &mut self.round
    }
    pub fn round_number(&self) -> i32 {
        self.round_number
    }
    pub fn self_reach_declared(&self) -> bool {
        self.self_reach_declared
    }

    pub fn apply(&mut self, ev: &Event) -> Res<()> {
        let actor = ev.actor;
        match (&ev.body, ev.kind) {
            (Body::Start(k), _) => self.start_round(k),
            (Body::Draw { pai }, _) => {
                let physical = if actor == self.round.self_seat() {
                    next_physical_tile(self.round.state().hand(actor), *pai)?
                } else {
                    -1
                };
                self.round.draw(actor, physical)?;
                Ok(())
            }
            (Body::Discard { pai, tsumogiri }, _) => {
                if *pai == event::HIDDEN {
                    return Err("discard of a hidden tile".into());
                }
                let d = self.round.discard(actor, event::kind_of(*pai), event::is_red(*pai), *tsumogiri)?;
                self.observe(ResponseSource::Discard(d))
            }
            (Body::Call { kind, target, pai, consumed }, _) => self.apply_meld(actor, *kind, *target, *pai, consumed),
            (_, EventKind::Reach) => {
                self.round.reach_declared(actor);
                if actor == self.round.self_seat() {
                    self.self_reach_declared = true;
                }
                Ok(())
            }
            (Body::Scores(scores), EventKind::ReachAccepted) => {
                self.round.reach_accepted(actor, scores.as_ref().map(|s| &s[..]));
                Ok(())
            }
            (Body::Marker { pai }, _) => self.round.reveal_dora(marker_type(*pai)?),
            (Body::Scores(scores), _) => {
                self.round.apply_scores(scores.as_ref().map(|s| &s[..]));
                Ok(())
            }
            (Body::Deltas(d), _) => {
                for seat in 0..NUM_PLAYERS {
                    self.round.state_mut().add_score(seat, d[seat as usize]);
                }
                Ok(())
            }
            (Body::Empty, _) => Ok(()),
        }
    }

    fn start_round(&mut self, k: &StartKyoku) -> Res<()> {
        let round_index = (marker_type(k.bakaze)? - TON) * 4 + k.kyoku - 1;
        let own = initial_hand(&k.hand)?;
        self.round.start_round(round_index, k.oya, k.honba, k.kyotaku, marker_type(k.dora_marker)?, &own, &k.scores)?;
        self.round_number += 1;
        self.self_reach_declared = false;
        Ok(())
    }

    fn apply_meld(&mut self, actor: i32, kind: CallKind, target: i32, pai: u8, consumed: &Consumed) -> Res<()> {
        let used = consumed.tiles();
        let t = if kind == CallKind::Ankan { *used.first().ok_or("empty consumed")? } else { pai };
        if t == event::HIDDEN || used.contains(&event::HIDDEN) {
            return Err("meld of a hidden tile".into());
        }
        let (tt, aka) = (event::kind_of(t), event::is_red(t));
        let consumed_aka = used.iter().any(|&c| event::is_red(c));
        let source = || RelativeSource::from_player_offset((target - actor + 4) % 4);
        let meld = match kind {
            CallKind::Chi => {
                let [c0, c1, ..] = used else { return Err("short consumed".into()) };
                let base = tt.min(event::kind_of(*c0).min(event::kind_of(*c1)));
                Meld::chi(base, tt, AkaSource::for_call(aka, consumed_aka)?)?
            }
            CallKind::Pon => Meld::pon(tt, source()?, AkaSource::for_call(aka, consumed_aka)?)?,
            CallKind::Daiminkan => Meld::daiminkan(tt, source()?, AkaSource::for_call(aka, consumed_aka)?)?,
            CallKind::Ankan => Meld::ankan(tt, consumed_aka)?,
            CallKind::Kakan => Meld::kakan(&self.round.state().hand(actor).require_pon(tt)?, aka)?,
        };
        let own = actor == self.round.self_seat();
        let mut physical = [0; 4];
        let n = if !own {
            0 // (another seat's concealed tiles are unknown)
        } else if kind == CallKind::Kakan {
            physical[0] = self.round.state().hand(actor).physical_tile_id(tt, aka, 0)?;
            1
        } else {
            consumed_ids(self.round.state().hand(actor), consumed, &mut physical)?
        };
        if let MeldResult::Kan(k) = self.round.meld(actor, meld, &physical[..n])? {
            self.observe(ResponseSource::Kan(k))?;
        }
        Ok(())
    }

    fn observe(&mut self, source: ResponseSource) -> Res<()> {
        let me = self.round.self_seat();
        if source.player() != me {
            let status = self.action_generator.ron_status(self.round.state(), me, &source)?;
            self.round.observe_response(status);
            self.round.state_mut().open_window(status != RonStatus::Unavailable);
        }
        Ok(())
    }
}

/// Tile type of an indicator (or a round wind).
pub(crate) fn marker_type(marker: u8) -> Res<i32> {
    if marker == event::HIDDEN { Err("hidden dora marker".into()) } else { Ok(event::kind_of(marker)) }
}
