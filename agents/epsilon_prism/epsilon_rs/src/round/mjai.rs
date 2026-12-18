// SPDX-License-Identifier: GPL-3.0-or-later
//! Ports of `client/riichi/MjaiRoundState.java` and `client/riichi/MjaiTiles.java`: one seat's mjai events applied to
//! an [`ObservedRoundState`]. Tile strings map to Epsilon physical ids the way `MjaiTiles` does (a plain five is copy
//! 1, the red five copy 0, other plain tiles start at copy 0 and take the next copy the hand does not hold).
use super::game_state::NUM_PLAYERS;
use super::observed::{MeldResult, ObservedRoundState};
use super::turn_event::ResponseSource;
use crate::engine::ActionGenerator;
use crate::hand::Hand;
use crate::meld::{AkaSource, Meld, RelativeSource};
use crate::tile::{self, NUM_TILE_TYPES, TON};
use serde_json::Value;

type Res<T> = Result<T, String>;

const HONORS: [&str; 7] = ["E", "S", "W", "N", "P", "F", "C"];

/// `MjaiTiles.parse`: representative physical id, the red copy for "5xr", -1 for "?".
pub fn parse_tile(t: &str) -> Res<i32> {
    if let Some(i) = HONORS.iter().position(|h| *h == t) {
        return Ok((27 + i as i32) * 4);
    }
    if t == "?" {
        return Ok(-1);
    }
    let b = t.as_bytes();
    if b.len() < 2 || b.len() > 3 {
        return Err(format!("Invalid MJAI tile: {t}"));
    }
    let number = b[0] as i32 - b'1' as i32;
    let suit = match b[1] {
        b'm' => 0,
        b'p' => 1,
        b's' => 2,
        _ => -1,
    };
    let red = b.len() == 3;
    if !(0..=8).contains(&number) || suit < 0 || (red && (number != 4 || b[2] != b'r')) {
        return Err(format!("Invalid MJAI tile: {t}"));
    }
    Ok((suit * 9 + number) * 4 + if number == 4 && !red { 1 } else { 0 })
}

/// `MjaiTiles.format` / `EpsilonService.tile`: mjai name of a tile type (+ red flag).
pub fn tile_name(tile_type: i32, aka: bool) -> String {
    if tile_type >= 27 {
        return HONORS[(tile_type - 27) as usize].to_string();
    }
    format!("{}{}{}", tile_type % 9 + 1, ["m", "p", "s"][(tile_type / 9) as usize], if aka { "r" } else { "" })
}

pub fn physical_name(id: i32) -> String {
    tile_name(tile::type_of(id), tile::is_aka(id))
}

fn next_physical_tile(hand: &Hand, t: &str) -> Res<i32> {
    let first = parse_tile(t)?;
    if first < 0 || tile::is_aka(first) {
        return Ok(first);
    }
    let limit = (tile::type_of(first) + 1) * 4;
    for c in first..limit {
        if !hand.contains_physical_tile(c) {
            return Ok(c);
        }
    }
    Err(format!("MJAI draw exceeds four copies: {t}"))
}

fn initial_hand(tiles: &[Value]) -> Res<Vec<i32>> {
    let mut copies = [0i32; NUM_TILE_TYPES];
    let mut out = Vec::with_capacity(tiles.len());
    for v in tiles {
        let first = parse_tile(str_of(v)?)?;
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

fn consumed_ids(hand: &Hand, tiles: &[Value]) -> Res<Vec<i32>> {
    let mut out: Vec<i32> = Vec::with_capacity(tiles.len());
    for v in tiles {
        let rep = parse_tile(str_of(v)?)?;
        let ordinal = out
            .iter()
            .filter(|&&p| tile::type_of(p) == tile::type_of(rep) && tile::is_aka(p) == tile::is_aka(rep))
            .count() as i32;
        out.push(hand.physical_tile_id(tile::type_of(rep), tile::is_aka(rep), ordinal)?);
    }
    Ok(out)
}

fn contains_aka(tiles: &[Value]) -> Res<bool> {
    for v in tiles {
        if tile::is_aka(parse_tile(str_of(v)?)?) {
            return Ok(true);
        }
    }
    Ok(false)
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
fn integers(v: &Value) -> Res<Vec<i32>> {
    arr_of(v)?.iter().map(int_of).collect()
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

    pub fn apply(&mut self, ev: &Value) -> Res<()> {
        let ty = get_str(ev, "type")?;
        match ty {
            "start_kyoku" => self.start_round(ev),
            "tsumo" => {
                let actor = get_int(ev, "actor")?;
                let physical = if actor == self.round.self_seat() {
                    next_physical_tile(self.round.state().hand(actor), get_str(ev, "pai")?)?
                } else {
                    -1
                };
                self.round.draw(actor, physical)?;
                Ok(())
            }
            "dahai" => {
                let t = parse_tile(get_str(ev, "pai")?)?;
                if t < 0 {
                    return Err("discard of a hidden tile".into());
                }
                let d = self.round.discard(get_int(ev, "actor")?, tile::type_of(t), tile::is_aka(t), get_bool(ev, "tsumogiri")?)?;
                self.observe(ResponseSource::Discard(d))
            }
            "chi" | "pon" | "daiminkan" | "ankan" | "kakan" => self.apply_meld(ty, ev),
            "reach" => {
                let actor = get_int(ev, "actor")?;
                self.round.reach_declared(actor);
                if actor == self.round.self_seat() {
                    self.self_reach_declared = true;
                }
                Ok(())
            }
            "reach_accepted" => {
                let scores = match ev.get("scores") {
                    Some(v) => Some(integers(v)?),
                    None => None,
                };
                self.round.reach_accepted(get_int(ev, "actor")?, scores.as_deref());
                Ok(())
            }
            "dora" => {
                let t = parse_tile(get_str(ev, "dora_marker")?)?;
                self.round.reveal_dora(tile::type_of(t))
            }
            "hora" | "ryukyoku" | "end_kyoku" => {
                if let Some(s) = ev.get("scores") {
                    let s = integers(s)?;
                    self.round.apply_scores(Some(&s));
                } else if let Some(d) = ev.get("deltas") {
                    let d = arr_of(d)?;
                    for seat in 0..NUM_PLAYERS {
                        let delta = int_of(d.get(seat as usize).ok_or("short deltas")?)?;
                        self.round.state_mut().add_score(seat, delta);
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn start_round(&mut self, ev: &Value) -> Res<()> {
        let tehais = arr_of(field(ev, "tehais")?)?;
        let scores = integers(field(ev, "scores")?)?;
        if tehais.len() != 4 || scores.len() != 4 {
            return Err("Riichi play requires a four-player game".into());
        }
        let wind = tile::type_of(parse_tile(get_str(ev, "bakaze")?)?) - TON;
        let round_index = wind * 4 + get_int(ev, "kyoku")? - 1;
        let self_seat = self.round.self_seat();
        let own = initial_hand(arr_of(&tehais[self_seat as usize])?)?;
        let dora = tile::type_of(parse_tile(get_str(ev, "dora_marker")?)?);
        self.round.start_round(
            round_index,
            get_int(ev, "oya")?,
            get_int(ev, "honba")?,
            get_int(ev, "kyotaku")?,
            dora,
            &own,
            &scores,
        )?;
        self.round_number += 1;
        self.self_reach_declared = false;
        Ok(())
    }

    fn apply_meld(&mut self, ty: &str, ev: &Value) -> Res<()> {
        let actor = get_int(ev, "actor")?;
        let consumed = arr_of(field(ev, "consumed")?)?;
        let t = parse_tile(str_of(if ty == "ankan" { consumed.first().ok_or("empty consumed")? } else { field(ev, "pai")? })?)?;
        let tt = tile::type_of(t);
        let consumed_aka = contains_aka(consumed)?;
        let source = |ev: &Value| -> Res<RelativeSource> { RelativeSource::from_player_offset((get_int(ev, "target")? - actor + 4) % 4) };
        let meld = match ty {
            "chi" => {
                let c0 = tile::type_of(parse_tile(str_of(consumed.first().ok_or("short consumed")?)?)?);
                let c1 = tile::type_of(parse_tile(str_of(consumed.get(1).ok_or("short consumed")?)?)?);
                Meld::chi(tt.min(c0.min(c1)), tt, AkaSource::for_call(tile::is_aka(t), consumed_aka)?)?
            }
            "pon" => Meld::pon(tt, source(ev)?, AkaSource::for_call(tile::is_aka(t), consumed_aka)?)?,
            "daiminkan" => Meld::daiminkan(tt, source(ev)?, AkaSource::for_call(tile::is_aka(t), consumed_aka)?)?,
            "ankan" => Meld::ankan(tt, consumed_aka)?,
            _ => Meld::kakan(&self.round.state().hand(actor).require_pon(tt)?, tile::is_aka(t))?,
        };
        let self_seat = self.round.self_seat();
        let physical = if ty == "kakan" {
            vec![if actor == self_seat { self.round.state().hand(actor).physical_tile_id(tt, tile::is_aka(t), 0)? } else { t }]
        } else if actor == self_seat {
            consumed_ids(self.round.state().hand(actor), consumed)?
        } else {
            Vec::new()
        };
        if let MeldResult::Kan(k) = self.round.meld(actor, meld, &physical)? {
            self.observe(ResponseSource::Kan(k))?;
        }
        Ok(())
    }

    fn observe(&mut self, source: ResponseSource) -> Res<()> {
        let me = self.round.self_seat();
        if source.player() != me {
            let status = self.action_generator.ron_status(self.round.state(), me, &source)?;
            self.round.observe_response(status);
        }
        Ok(())
    }
}
