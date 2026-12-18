// SPDX-License-Identifier: GPL-3.0-or-later
//! Ports of `WinConditions.java`, `RiichiState.java`, `WinMethod.java` and `WinSource.java`: the round context a win is
//! scored under. Java hands out cached instances; here it is a `Copy` value.
//!
//! Not ported yet: `WinConditions.fromGameState` and `WinSource.from(TurnEvent, wallExhausted)`, which read `GameState` /
//! `TurnEvent` (slice 3 brings those; they only choose the field values below).
use crate::tile;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RiichiState {
    None,
    Riichi,
    DoubleRiichi,
}

impl RiichiState {
    pub fn ordinal(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WinMethod {
    Tsumo,
    Ron,
}

impl WinMethod {
    pub fn ordinal(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WinSource {
    Normal,
    Rinshan,
    Chankan,
    LastTile,
}

impl WinSource {
    pub fn ordinal(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WinConditions {
    jikaze: i32,
    bakaze: i32,
    riichi_status: RiichiState,
    ippatsu: bool,
    source: WinSource,
    uninterrupted_first_draw: bool,
}

impl WinConditions {
    pub fn new(
        jikaze: i32,
        bakaze: i32,
        riichi_status: RiichiState,
        ippatsu: bool,
        source: WinSource,
        uninterrupted_first_draw: bool,
    ) -> Result<WinConditions, String> {
        if !tile::is_wind(jikaze) || !tile::is_wind(bakaze) {
            return Err("invalid seat or round wind".into());
        }
        Ok(WinConditions { jikaze, bakaze, riichi_status, ippatsu, source, uninterrupted_first_draw })
    }

    /// Context for AI input built from public information only.
    pub fn public_decision(jikaze: i32, bakaze: i32, riichi_status: RiichiState) -> Result<WinConditions, String> {
        Self::new(jikaze, bakaze, riichi_status, false, WinSource::Normal, false)
    }

    pub fn jikaze(&self) -> i32 {
        self.jikaze
    }
    pub fn bakaze(&self) -> i32 {
        self.bakaze
    }
    pub fn riichi_status(&self) -> RiichiState {
        self.riichi_status
    }
    pub fn ippatsu(&self) -> bool {
        self.ippatsu
    }
    pub fn source(&self) -> WinSource {
        self.source
    }
    pub fn uninterrupted_first_draw(&self) -> bool {
        self.uninterrupted_first_draw
    }
    /// The winner is the dealer.
    pub fn oya(&self) -> bool {
        self.jikaze == tile::TON
    }
}
