// SPDX-License-Identifier: Apache-2.0
//! A full-information view of the round in progress, for oracle-guided training and
//! analysis: every hand, every meld and discard, and what is still to come out of the wall.

use crate::action::Phase;
use crate::types::Meld;

use super::GameState;

/// Everything about the round in progress, hidden information included.
///
/// Tiles are Tile136. The wall sections are in the order they will be used:
///
/// * `live_wall`: the tiles that can still be drawn, next draw first (`drawable_count` of them).
///   With `GameRule::stable_wall` there is no single draw order: `live_wall` then lists the
///   same tiles interleaved as a game without calls would draw them, and `seat_queues` is
///   the real thing.
/// * `seat_queues`: with the stable wall, what each seat (absolute) will draw next, next
///   first. `None` otherwise.
/// * `rinshan`: the rinshan tiles not yet drawn, next first.
/// * `dora_indicators`: the dora indicators revealed so far; `unrevealed_dora_indicators`
///   come after them, in the order a kan reveals them (a kan's own dora is revealed a
///   little after the kan, so one may already be waiting).
/// * `ura_indicators`: all five, `ura_indicators[i]` lies under the `i`-th dora indicator;
///   a riichi winner counts the first `len(dora_indicators)` of them.
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(module = "riichienv._riichienv", frozen, from_py_object)
)]
#[derive(Debug, Clone)]
pub struct OracleSnapshot {
    /// The seat the snapshot was asked for, if any. The contents do not depend on it:
    /// every seat's hand is included, indexed by absolute seat.
    pub seat: Option<u8>,
    pub round_wind: u8,
    pub kyoku: u8,
    pub oya: u8,
    pub honba: u8,
    pub riichi_sticks: u32,
    pub scores: [i32; 4],
    pub current_player: u8,
    pub phase: Phase,
    /// The tile just drawn by `current_player`, if it is still undiscarded.
    pub drawn_tile: Option<u8>,
    /// The last discard (or the tile of a kan that may be robbed): seat and tile.
    pub last_discard: Option<(u8, u8)>,
    pub hands: [Vec<u8>; 4],
    pub melds: [Vec<Meld>; 4],
    pub discards: [Vec<u8>; 4],
    pub riichi: [bool; 4],
    pub live_wall: Vec<u8>,
    pub rinshan: Vec<u8>,
    pub dora_indicators: Vec<u8>,
    pub unrevealed_dora_indicators: Vec<u8>,
    pub ura_indicators: Vec<u8>,
    pub seat_queues: Option<[Vec<u8>; 4]>,
}

impl GameState {
    /// A full-information snapshot of the round in progress. `seat`, if given, is only
    /// checked and recorded. Fails in event mode, where the wall is not known.
    pub fn oracle_snapshot(&self, seat: Option<u8>) -> Result<OracleSnapshot, String> {
        if let Some(s) = seat
            && s >= 4
        {
            return Err(format!("seat must be 0..4, got {s}"));
        }
        if self.wall.layout.is_none() {
            return Err(
                "oracle_snapshot needs a round dealt from a full wall, not event mode".to_string(),
            );
        }
        let wall = self.remaining_wall();
        let mut live = wall.live;
        // After k kans the last k tiles of the live wall have moved to the dead wall.
        live.truncate(self.wall.drawable_count as usize);
        let hands = std::array::from_fn(|i| self.players[i].hand.clone());
        Ok(OracleSnapshot {
            seat,
            round_wind: self.round_wind,
            kyoku: self.oya + 1,
            oya: self.oya,
            honba: self.honba,
            riichi_sticks: self.riichi_sticks,
            scores: std::array::from_fn(|i| self.players[i].score),
            current_player: self.current_player,
            phase: self.phase,
            drawn_tile: self.drawn_tile,
            last_discard: self.last_discard,
            hands,
            melds: std::array::from_fn(|i| self.players[i].melds.clone()),
            discards: std::array::from_fn(|i| self.players[i].discards.clone()),
            riichi: std::array::from_fn(|i| self.players[i].riichi_declared),
            live_wall: live,
            rinshan: wall.rinshan,
            dora_indicators: self.wall.dora_indicators.clone(),
            unrevealed_dora_indicators: wall.dora_ind,
            ura_indicators: wall.ura_ind.to_vec(),
            seat_queues: wall.seat_queues,
        })
    }
}

#[cfg(feature = "python")]
#[pyo3::pymethods]
impl OracleSnapshot {
    #[getter(seat)]
    fn py_seat(&self) -> Option<u8> {
        self.seat
    }
    #[getter(round_wind)]
    fn py_round_wind(&self) -> u8 {
        self.round_wind
    }
    #[getter(kyoku)]
    fn py_kyoku(&self) -> u8 {
        self.kyoku
    }
    #[getter(oya)]
    fn py_oya(&self) -> u8 {
        self.oya
    }
    #[getter(honba)]
    fn py_honba(&self) -> u8 {
        self.honba
    }
    #[getter(riichi_sticks)]
    fn py_riichi_sticks(&self) -> u32 {
        self.riichi_sticks
    }
    #[getter(scores)]
    fn py_scores(&self) -> [i32; 4] {
        self.scores
    }
    #[getter(current_player)]
    fn py_current_player(&self) -> u8 {
        self.current_player
    }
    #[getter(phase)]
    fn py_phase(&self) -> Phase {
        self.phase
    }
    #[getter(drawn_tile)]
    fn py_drawn_tile(&self) -> Option<u8> {
        self.drawn_tile
    }
    #[getter(last_discard)]
    fn py_last_discard(&self) -> Option<(u8, u8)> {
        self.last_discard
    }
    #[getter(hands)]
    fn py_hands(&self) -> Vec<Vec<u32>> {
        self.hands.iter().map(|h| tiles(h)).collect()
    }
    #[getter(melds)]
    fn py_melds(&self) -> Vec<Vec<Meld>> {
        self.melds.to_vec()
    }
    #[getter(discards)]
    fn py_discards(&self) -> Vec<Vec<u32>> {
        self.discards.iter().map(|h| tiles(h)).collect()
    }
    #[getter(riichi)]
    fn py_riichi(&self) -> [bool; 4] {
        self.riichi
    }
    #[getter(live_wall)]
    fn py_live_wall(&self) -> Vec<u32> {
        tiles(&self.live_wall)
    }
    #[getter(rinshan)]
    fn py_rinshan(&self) -> Vec<u32> {
        tiles(&self.rinshan)
    }
    #[getter(dora_indicators)]
    fn py_dora_indicators(&self) -> Vec<u32> {
        tiles(&self.dora_indicators)
    }
    #[getter(unrevealed_dora_indicators)]
    fn py_unrevealed_dora_indicators(&self) -> Vec<u32> {
        tiles(&self.unrevealed_dora_indicators)
    }
    #[getter(seat_queues)]
    fn py_seat_queues(&self) -> Option<Vec<Vec<u32>>> {
        self.seat_queues
            .as_ref()
            .map(|q| q.iter().map(|v| tiles(v)).collect())
    }
    #[getter(ura_indicators)]
    fn py_ura_indicators(&self) -> Vec<u32> {
        tiles(&self.ura_indicators)
    }
    fn __repr__(&self) -> String {
        format!(
            "OracleSnapshot(seat={:?}, kyoku={}, current_player={}, live_wall=<{} tiles>, rinshan={}, dora={}+{})",
            self.seat,
            self.kyoku,
            self.current_player,
            self.live_wall.len(),
            self.rinshan.len(),
            self.dora_indicators.len(),
            self.unrevealed_dora_indicators.len()
        )
    }
}

#[cfg(feature = "python")]
fn tiles(v: &[u8]) -> Vec<u32> {
    v.iter().map(|&t| t as u32).collect()
}
