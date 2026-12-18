// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `core/TurnEvent.java`: the tile event the current decision answers (a draw, a discard or a kan
//! declaration). Java keeps one mutable instance per kind inside `GameState` and hands out references; here it is a
//! `Copy` value.
use crate::tile;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawSource {
    Wall,
    Rinshan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KanKind {
    Ankan,
    Kakan,
    Daiminkan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Draw {
    pub player: i32,
    /// -1 for a hidden draw (another seat's tile).
    pub physical_tile_id: i32,
    pub source: DrawSource,
    pub dora_reveal_pending: bool,
}

impl Draw {
    pub fn tile_type(&self) -> i32 {
        if self.physical_tile_id >= 0 {
            tile::type_of(self.physical_tile_id)
        } else {
            -1
        }
    }
    pub fn is_aka_tile(&self) -> bool {
        self.physical_tile_id >= 0 && tile::is_aka(self.physical_tile_id)
    }
    pub fn is_rinshan_draw(&self) -> bool {
        self.source == DrawSource::Rinshan
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Discard {
    pub player: i32,
    pub tile_type: i32,
    pub aka: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KanAttempt {
    pub player: i32,
    pub tile_type: i32,
    pub aka: bool,
    pub kind: KanKind,
    pub dora_reveal_pending: bool,
}

/// `TurnEvent.ResponseSource`: what other seats may respond to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResponseSource {
    Discard(Discard),
    Kan(KanAttempt),
}

impl ResponseSource {
    pub fn player(&self) -> i32 {
        match self {
            ResponseSource::Discard(d) => d.player,
            ResponseSource::Kan(k) => k.player,
        }
    }
    pub fn tile_type(&self) -> i32 {
        match self {
            ResponseSource::Discard(d) => d.tile_type,
            ResponseSource::Kan(k) => k.tile_type,
        }
    }
    pub fn is_aka_tile(&self) -> bool {
        match self {
            ResponseSource::Discard(d) => d.aka,
            ResponseSource::Kan(k) => k.aka,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TurnEvent {
    #[default]
    None,
    Draw(Draw),
    Discard(Discard),
    Kan(KanAttempt),
}

impl TurnEvent {
    pub fn as_draw(&self) -> Option<Draw> {
        match self {
            TurnEvent::Draw(d) => Some(*d),
            _ => None,
        }
    }
    pub fn as_response_source(&self) -> Option<ResponseSource> {
        match self {
            TurnEvent::Discard(d) => Some(ResponseSource::Discard(*d)),
            TurnEvent::Kan(k) => Some(ResponseSource::Kan(*k)),
            _ => None,
        }
    }
}

impl From<ResponseSource> for TurnEvent {
    fn from(s: ResponseSource) -> Self {
        match s {
            ResponseSource::Discard(d) => TurnEvent::Discard(d),
            ResponseSource::Kan(k) => TurnEvent::Kan(k),
        }
    }
}
