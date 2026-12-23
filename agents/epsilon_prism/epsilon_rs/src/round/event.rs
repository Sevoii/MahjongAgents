// SPDX-License-Identifier: GPL-3.0-or-later
//! mjai events and moves as plain values: what the round state, the stepping and `native` work on. JSON exists only at
//! the service boundary ([`Event::from_json`], [`Move::to_json`]); the VecEnv path never builds any.
use super::mjai::{arr_of, field, get_bool, get_int, get_str, int_of, str_of};
use serde_json::{json, Map, Value};
use std::borrow::Cow;

type Res<T> = Result<T, String>;

/// mjai tile names by tile code: 0-33 the tile types, 34-36 the red fives.
pub const TILE_NAMES: [&str; 37] = [
    "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "1s", "2s",
    "3s", "4s", "5s", "6s", "7s", "8s", "9s", "E", "S", "W", "N", "P", "F", "C", "5mr", "5pr", "5sr",
];
/// The code of "?" and of an absent tile.
pub const HIDDEN: u8 = 255;

pub fn code_of(name: &str) -> Res<u8> {
    if name == "?" {
        return Ok(HIDDEN);
    }
    TILE_NAMES.iter().position(|x| *x == name).map(|x| x as u8).ok_or_else(|| format!("Invalid MJAI tile: {name}"))
}
pub fn code(tile_type: i32, aka: bool) -> u8 {
    (if aka && tile_type < 27 { 34 + tile_type / 9 } else { tile_type }) as u8
}
pub fn code_of_physical(id: i32) -> u8 {
    code(crate::tile::type_of(id), crate::tile::is_aka(id))
}
pub fn is_red(code: u8) -> bool {
    (34..37).contains(&code)
}
/// Tile type 0-33 of a visible tile code.
pub fn kind_of(code: u8) -> i32 {
    if is_red(code) { (code as i32 - 34) * 9 + 4 } else { code as i32 }
}
/// `MjaiTiles.parse`: representative physical id: the red copy for a red five, copy 1 for a plain five, -1 for "?".
pub fn representative(code: u8) -> i32 {
    match code {
        HIDDEN => -1,
        c if is_red(c) => kind_of(c) * 4,
        c => c as i32 * 4 + i32::from(c < 27 && c % 9 == 4),
    }
}
pub fn name(code: u8) -> &'static str {
    TILE_NAMES.get(code as usize).copied().unwrap_or("?")
}

/// Up to four tiles used from the hand, in the order given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Consumed {
    tiles: [u8; 4],
    len: u8,
}

impl Default for Consumed {
    fn default() -> Self {
        Consumed { tiles: [HIDDEN; 4], len: 0 }
    }
}

impl Consumed {
    pub fn push(&mut self, code: u8) -> Res<()> {
        *self.tiles.get_mut(self.len as usize).ok_or("more than four consumed tiles")? = code;
        self.len += 1;
        Ok(())
    }
    pub fn tiles(&self) -> &[u8] {
        &self.tiles[..self.len as usize]
    }
    /// As a multiset: sorted, padded with [`HIDDEN`].
    pub fn sorted(&self) -> [u8; 4] {
        let mut t = self.tiles;
        t.sort_unstable();
        t
    }
    /// The visible tiles of an engine row.
    pub fn of_row(row: &[u8]) -> Consumed {
        let mut c = Consumed::default();
        for &t in row.iter().filter(|&&t| t != HIDDEN).take(4) {
            c.tiles[c.len as usize] = t;
            c.len += 1;
        }
        c
    }
}

/// Points per seat (absolute scores, or deltas).
pub type Points = [i32; 4];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallKind {
    Chi,
    Pon,
    Daiminkan,
    Ankan,
    Kakan,
}

/// `start_kyoku`. Other seats' hands are not kept.
#[derive(Clone, Debug, PartialEq)]
pub struct StartKyoku {
    pub bakaze: u8,
    pub kyoku: i32,
    pub honba: i32,
    pub kyotaku: i32,
    pub oya: i32,
    pub dora_marker: u8,
    pub scores: Points,
    pub hand: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventKind {
    StartGame,
    StartKyoku,
    Tsumo,
    Dahai,
    Chi,
    Pon,
    Daiminkan,
    Ankan,
    Kakan,
    Reach,
    ReachAccepted,
    Dora,
    Hora,
    Ryukyoku,
    EndKyoku,
    None,
    Other,
}

impl EventKind {
    pub fn of_name(name: &str) -> EventKind {
        match name {
            "start_game" => EventKind::StartGame,
            "start_kyoku" => EventKind::StartKyoku,
            "tsumo" => EventKind::Tsumo,
            "dahai" => EventKind::Dahai,
            "chi" => EventKind::Chi,
            "pon" => EventKind::Pon,
            "daiminkan" => EventKind::Daiminkan,
            "ankan" => EventKind::Ankan,
            "kakan" => EventKind::Kakan,
            "reach" => EventKind::Reach,
            "reach_accepted" => EventKind::ReachAccepted,
            "dora" => EventKind::Dora,
            "hora" => EventKind::Hora,
            "ryukyoku" => EventKind::Ryukyoku,
            "end_kyoku" => EventKind::EndKyoku,
            "none" => EventKind::None,
            _ => EventKind::Other,
        }
    }
}

/// What an event carries beyond its kind and actor.
#[derive(Clone, Debug, PartialEq)]
pub enum Body {
    Empty,
    Start(Box<StartKyoku>),
    /// `pai`: [`HIDDEN`] for another seat's draw.
    Draw { pai: u8 },
    Discard { pai: u8, tsumogiri: bool },
    /// `target` / `pai`: -1 / [`HIDDEN`] where the kind has none.
    Call { kind: CallKind, target: i32, pai: u8, consumed: Consumed },
    Marker { pai: u8 },
    /// The scores after the event, or only its deltas.
    Scores(Option<Points>),
    Deltas(Points),
}

/// One mjai event as seat `seat` sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub kind: EventKind,
    /// -1: none
    pub actor: i32,
    pub body: Body,
}

fn tile_field(ev: &Value, k: &str) -> Res<u8> {
    code_of(get_str(ev, k)?)
}

fn points(v: &Value) -> Res<Points> {
    let a = arr_of(v)?;
    if a.len() < 4 {
        return Err(format!("{} points for four seats", a.len()));
    }
    let mut out = [0; 4];
    for (o, x) in out.iter_mut().zip(a) {
        *o = int_of(x)?;
    }
    Ok(out)
}

impl Event {
    pub fn new(kind: EventKind, actor: i32, body: Body) -> Event {
        Event { kind, actor, body }
    }

    /// The event of a JSON object, for a stream of `seat` (fields the seat has no use for are not read).
    pub fn from_json(ev: &Value, seat: i32) -> Res<Event> {
        if !ev.is_object() {
            return Err("event is not an object".into());
        }
        let kind = EventKind::of_name(get_str(ev, "type")?);
        let actor = match ev.get("actor") {
            Some(a) => a.as_i64().ok_or("actor is not an integer")? as i32,
            None => -1,
        };
        let need_actor = || -> Res<()> {
            if (0..4).contains(&actor) { Ok(()) } else { Err(format!("invalid or missing actor in {ev}")) }
        };
        let body = match kind {
            EventKind::StartKyoku => {
                let tehais = arr_of(field(ev, "tehais")?)?;
                let scores = arr_of(field(ev, "scores")?)?;
                if tehais.len() != 4 || scores.len() != 4 {
                    return Err("Riichi play requires a four-player game".into());
                }
                let hand = arr_of(&tehais[seat as usize])?.iter().map(|t| code_of(str_of(t)?)).collect::<Res<_>>()?;
                Body::Start(Box::new(StartKyoku {
                    bakaze: tile_field(ev, "bakaze")?,
                    kyoku: get_int(ev, "kyoku")?,
                    honba: get_int(ev, "honba")?,
                    kyotaku: get_int(ev, "kyotaku")?,
                    oya: get_int(ev, "oya")?,
                    dora_marker: tile_field(ev, "dora_marker")?,
                    scores: points(field(ev, "scores")?)?,
                    hand,
                }))
            }
            EventKind::Tsumo => {
                need_actor()?;
                Body::Draw { pai: if actor == seat { tile_field(ev, "pai")? } else { HIDDEN } }
            }
            EventKind::Dahai => {
                need_actor()?;
                Body::Discard { pai: tile_field(ev, "pai")?, tsumogiri: get_bool(ev, "tsumogiri")? }
            }
            EventKind::Chi | EventKind::Pon | EventKind::Daiminkan | EventKind::Ankan | EventKind::Kakan => {
                need_actor()?;
                let call = match kind {
                    EventKind::Chi => CallKind::Chi,
                    EventKind::Pon => CallKind::Pon,
                    EventKind::Daiminkan => CallKind::Daiminkan,
                    EventKind::Ankan => CallKind::Ankan,
                    _ => CallKind::Kakan,
                };
                let mut consumed = Consumed::default();
                for t in arr_of(field(ev, "consumed")?)? {
                    consumed.push(code_of(str_of(t)?)?)?;
                }
                let target = if matches!(call, CallKind::Pon | CallKind::Daiminkan) { get_int(ev, "target")? } else { -1 };
                let pai = if call == CallKind::Ankan { HIDDEN } else { tile_field(ev, "pai")? };
                Body::Call { kind: call, target, pai, consumed }
            }
            EventKind::Reach => {
                need_actor()?;
                Body::Empty
            }
            EventKind::ReachAccepted => {
                need_actor()?;
                Body::Scores(ev.get("scores").map(points).transpose()?)
            }
            EventKind::Dora => Body::Marker { pai: tile_field(ev, "dora_marker")? },
            EventKind::Hora | EventKind::Ryukyoku | EventKind::EndKyoku => match (ev.get("scores"), ev.get("deltas")) {
                (Some(s), _) => Body::Scores(Some(points(s)?)),
                (None, Some(d)) => Body::Deltas(points(d)?),
                (None, None) => Body::Empty,
            },
            EventKind::StartGame | EventKind::None | EventKind::Other => Body::Empty,
        };
        Ok(Event { kind, actor, body })
    }
}

/// A run of events to step: parsed ones, or JSON read one by one as they are applied (so a malformed event fails when
/// its turn comes, after the ones before it took effect).
pub trait Events {
    fn len(&self) -> usize;
    fn kind(&self, i: usize) -> Res<EventKind>;
    fn event(&self, i: usize, seat: i32) -> Res<Cow<'_, Event>>;
}

impl Events for [Event] {
    fn len(&self) -> usize {
        <[Event]>::len(self)
    }
    fn kind(&self, i: usize) -> Res<EventKind> {
        Ok(self[i].kind)
    }
    fn event(&self, i: usize, _seat: i32) -> Res<Cow<'_, Event>> {
        Ok(Cow::Borrowed(&self[i]))
    }
}

impl Events for [Value] {
    fn len(&self) -> usize {
        <[Value]>::len(self)
    }
    fn kind(&self, i: usize) -> Res<EventKind> {
        Ok(EventKind::of_name(get_str(&self[i], "type")?))
    }
    fn event(&self, i: usize, seat: i32) -> Res<Cow<'_, Event>> {
        Event::from_json(&self[i], seat).map(Cow::Owned)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveKind {
    Dahai,
    Reach,
    Chi,
    Pon,
    Daiminkan,
    Ankan,
    Kakan,
    Hora,
    Ryukyoku,
    None,
}

/// An mjai reply. `target` is -1, `pai` [`HIDDEN`] and `consumed` empty where the kind has none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Move {
    pub kind: MoveKind,
    pub actor: i32,
    pub target: i32,
    pub pai: u8,
    pub consumed: Consumed,
    pub tsumogiri: bool,
}

impl Move {
    pub fn new(kind: MoveKind, actor: i32) -> Move {
        Move { kind, actor, target: -1, pai: HIDDEN, consumed: Consumed::default(), tsumogiri: false }
    }

    pub fn to_json(&self) -> Value {
        let ty = match self.kind {
            MoveKind::Dahai => "dahai",
            MoveKind::Reach => "reach",
            MoveKind::Chi => "chi",
            MoveKind::Pon => "pon",
            MoveKind::Daiminkan => "daiminkan",
            MoveKind::Ankan => "ankan",
            MoveKind::Kakan => "kakan",
            MoveKind::Hora => "hora",
            MoveKind::Ryukyoku => "ryukyoku",
            MoveKind::None => "none",
        };
        let mut o = Map::new();
        o.insert("type".into(), json!(ty));
        if self.actor >= 0 {
            o.insert("actor".into(), json!(self.actor));
        }
        if self.target >= 0 {
            o.insert("target".into(), json!(self.target));
        }
        if self.pai != HIDDEN {
            o.insert("pai".into(), json!(name(self.pai)));
        }
        if self.kind == MoveKind::Dahai {
            o.insert("tsumogiri".into(), json!(self.tsumogiri));
        }
        if !self.consumed.tiles().is_empty() {
            o.insert("consumed".into(), self.consumed.tiles().iter().map(|&t| name(t)).collect());
        }
        Value::Object(o)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_codes() {
        for (i, n) in TILE_NAMES.iter().enumerate() {
            let c = code_of(n).unwrap();
            assert_eq!((c as usize, name(c)), (i, *n));
            let id = representative(c);
            assert_eq!((crate::tile::type_of(id), crate::tile::is_aka(id)), (kind_of(c), is_red(c)), "{n}");
            assert_eq!(code_of_physical(id), c);
        }
        assert_eq!((code_of("?").unwrap(), representative(HIDDEN)), (HIDDEN, -1));
        for bad in ["", "5", "0m", "5x", "4mr", "5mx", "Z", "10m"] {
            assert!(code_of(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn json_events_fail_like_their_fields() {
        let parse = |v: Value| Event::from_json(&v, 0);
        assert!(parse(json!(5)).is_err());
        assert!(parse(json!({"actor": 1})).is_err());
        assert!(parse(json!({"type": "tsumo", "actor": 0})).is_err(), "own draw without a tile");
        assert_eq!(parse(json!({"type": "tsumo", "actor": 1})).unwrap().body, Body::Draw { pai: HIDDEN });
        assert!(parse(json!({"type": "dahai", "actor": 1, "pai": "1m"})).is_err(), "no tsumogiri");
        assert!(parse(json!({"type": "pon", "actor": 1, "pai": "1m", "consumed": ["1m", "1m"]})).is_err(), "no target");
        assert_eq!(parse(json!({"type": "end_game"})).unwrap(), Event::new(EventKind::Other, -1, Body::Empty));
    }
}
