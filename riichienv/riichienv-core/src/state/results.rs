// SPDX-License-Identifier: Apache-2.0
//! What happened in each round of a game, kept after the round is over.
//!
//! The engine starts the next round as soon as a round ends, and `win_results` is
//! cleared with it. [`GameState::round_results`] instead keeps one [`RoundResult`] per
//! round until the next game is started (`reset`), so a caller can read the outcome of
//! a round whenever it likes: who won from whom with which yaku, han, fu and points, or
//! how a draw came about, who was tenpai, and how the scores moved.
//!
//! Results are recorded when the engine itself plays a round (`step`). Event mode
//! (`apply_mjai_event`) takes the outcome from the log it is given and records nothing.

use crate::hand_evaluator::get_next_tile;
use crate::rule::GameRule;
use crate::types::{Meld, WinResult};
use crate::yaku::get_yaku_by_id;

use super::GameState;

/// Why a round ended without a winner.
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(module = "riichienv._riichienv", eq, eq_int, from_py_object)
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DrawReason {
    /// The live wall ran out (ryukyoku). Noten payments, or nagashi mangan, are paid.
    Exhaustive = 0,
    /// A player declared kyuushu kyuuhai (nine kinds of terminals and honors).
    KyuushuKyuuhai = 1,
    /// Suufon renda: the first four discards are the same wind.
    SuufonRenda = 2,
    /// Suucha riichi: all four players are in riichi.
    SuuchaRiichi = 3,
    /// Suukaikan: four kans by more than one player.
    Suukaikan = 4,
    /// Sanchahou: three players ron the same discard (when the rules make it a draw).
    Sanchahou = 5,
    /// A player took an action that was not legal; the round is cancelled with a penalty.
    IllegalAction = 6,
}

impl DrawReason {
    /// A short stable name.
    pub fn as_str(self) -> &'static str {
        match self {
            DrawReason::Exhaustive => "exhaustive",
            DrawReason::KyuushuKyuuhai => "kyuushu",
            DrawReason::SuufonRenda => "suufon_renda",
            DrawReason::SuuchaRiichi => "suucha_riichi",
            DrawReason::Suukaikan => "suukaikan",
            DrawReason::Sanchahou => "sanchahou",
            DrawReason::IllegalAction => "illegal_action",
        }
    }

    /// Whether this is an abortive draw (anything but an exhaustive draw).
    pub fn is_abortive(self) -> bool {
        self != DrawReason::Exhaustive
    }
}

/// One yaku of a win and the han it is worth. Dora, red fives and ura dora are
/// listed too (`Dora`, `Aka Dora`, `Ura Dora`), with the number of such tiles as han.
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(module = "riichienv._riichienv", frozen, get_all, from_py_object)
)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct YakuScore {
    /// Yaku id, see [`crate::yaku::get_yaku_by_id`].
    pub id: u32,
    /// English name.
    pub name: String,
    pub han: u32,
}

/// One winner of a round.
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(module = "riichienv._riichienv", frozen, from_py_object)
)]
#[derive(Debug, Clone)]
pub struct WinRecord {
    pub seat: u8,
    /// The seat that paid for the win: the discarder of a ron, the seat that made the kan
    /// that was robbed, or `seat` itself for a tsumo.
    pub from_seat: u8,
    pub is_tsumo: bool,
    /// The winning tile (Tile136).
    pub win_tile: u8,
    /// Yaku, in the engine's order. For a yakuman each yakuman is worth 13 han (26 for a
    /// double yakuman, 13 if the rules do not count it double).
    pub yaku: Vec<YakuScore>,
    /// Total han and fu as the engine scored the hand (han 13 and up are yakuman or kazoe).
    pub han: u32,
    pub fu: u32,
    pub is_yakuman: bool,
    /// What the losers paid for this win, from the engine's scoring table: honba included,
    /// riichi sticks not.
    pub points: u32,
    /// Honba counters this win was paid for (the first winner of a double ron gets them all).
    pub honba: u32,
    /// Riichi sticks (1000 points each) this winner took.
    pub riichi_sticks: u32,
    /// Change of every seat's score from this win alone (sticks included).
    pub deltas: [i32; 4],
    /// The closed tiles of the winning hand, the winning tile included.
    pub hand: Vec<u8>,
    pub melds: Vec<Meld>,
    /// Dora indicators of the round at the time of the win.
    pub dora_indicators: Vec<u8>,
    /// The ura dora indicators that count for this win: empty unless the winner is in riichi.
    pub ura_indicators: Vec<u8>,
    pub riichi: bool,
    pub double_riichi: bool,
    pub ippatsu: bool,
    pub chankan: bool,
    pub rinshan: bool,
    /// Tsumo on the last tile of the live wall.
    pub haitei: bool,
    /// Ron on the last discard.
    pub houtei: bool,
    /// The seat liable for a yakuman by pao.
    pub pao_payer: Option<u8>,
}

/// How a round ended without a winner.
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(module = "riichienv._riichienv", frozen, from_py_object)
)]
#[derive(Debug, Clone)]
pub struct DrawRecord {
    pub reason: DrawReason,
    /// The seats behind the draw: the declarer of kyuushu kyuuhai, the three seats that
    /// chose ron in a sanchahou, the player of an illegal action. Empty otherwise.
    pub actors: Vec<u8>,
    /// Exhaustive draws only: which seats were tenpai. All false for abortive draws.
    pub tenpai: [bool; 4],
    /// Exhaustive draws only: the closed tiles of each tenpai seat (empty for the others),
    /// as revealed at the end of the round.
    pub revealed_hands: [Vec<u8>; 4],
    /// Exhaustive draws only: the seats that scored nagashi mangan.
    pub nagashi_seats: Vec<u8>,
}

/// The outcome of one round.
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(module = "riichienv._riichienv", frozen, from_py_object)
)]
#[derive(Debug, Clone)]
pub struct RoundResult {
    /// Position of the round in the game, from 0.
    pub index: u32,
    /// 0 East, 1 South, 2 West, 3 North.
    pub round_wind: u8,
    /// 1 to 4, the dealer's seat plus one.
    pub kyoku: u8,
    pub oya: u8,
    /// Honba counters at the start of the round.
    pub honba: u8,
    pub scores_start: [i32; 4],
    /// Scores after the round was settled. If the game ended with riichi sticks on the
    /// table the top seat takes them afterwards; see `pot_award`.
    pub scores_end: [i32; 4],
    /// `scores_end - scores_start`: riichi sticks paid in this round included.
    pub deltas: [i32; 4],
    pub riichi_sticks_start: u32,
    /// Riichi sticks on the table after the round (they go to the next winner).
    pub riichi_sticks_end: u32,
    /// The seats whose riichi was accepted in this round (each paid one stick).
    pub riichi: [bool; 4],
    /// Winners, in the order they were paid. Empty for a draw.
    pub wins: Vec<WinRecord>,
    pub draw: Option<DrawRecord>,
    /// Whether the dealer stays (renchan).
    pub dealer_continues: bool,
    /// Dora indicators at the end of the round.
    pub dora_indicators: Vec<u8>,
    /// The ura dora indicators under them (as many as dora indicators), whether or not
    /// anyone could use them.
    pub ura_indicators: Vec<u8>,
    /// Set on the last round of a game that ended with riichi sticks on the table: the seat
    /// that took them (the top seat) and the points.
    pub pot_award: Option<(u8, i32)>,
}

impl RoundResult {
    pub fn is_win(&self) -> bool {
        !self.wins.is_empty()
    }
}

/// What `make_win_record` needs to know about a win.
pub(super) struct WinInput<'a> {
    pub seat: u8,
    pub from_seat: u8,
    pub is_tsumo: bool,
    pub win_tile: u8,
    pub res: &'a WinResult,
    pub honba: u32,
    pub riichi_sticks: u32,
    pub deltas: &'a [i32],
    pub ura_indicators: &'a [u8],
    pub riichi: bool,
    pub double_riichi: bool,
    pub ippatsu: bool,
    pub chankan: bool,
    pub rinshan: bool,
    pub haitei: bool,
    pub houtei: bool,
}

fn is_red_five(t: u8) -> bool {
    t == 16 || t == 52 || t == 88
}

/// The han of each yaku of `res`. `tiles` are all tiles of the finished hand, melds and
/// the winning tile included.
fn yaku_scores(
    res: &WinResult,
    tiles: &[u8],
    menzen: bool,
    dora: &[u8],
    ura: &[u8],
    rule: &GameRule,
) -> Vec<YakuScore> {
    let count_dora = |indicators: &[u8]| -> u32 {
        indicators
            .iter()
            .map(|&i| {
                let next = get_next_tile(i / 4);
                tiles.iter().filter(|&&t| t / 4 == next).count() as u32
            })
            .sum()
    };
    let by_menzen = |closed: u32, open: u32| if menzen { closed } else { open };
    let yakuman = |double: bool| if double { 26 } else { 13 };
    res.yaku
        .iter()
        .map(|&id| {
            let han = match id {
                // Dora are counted from the tiles, the rest are fixed.
                31 => count_dora(dora),
                32 => tiles.iter().filter(|&&t| is_red_five(t)).count() as u32,
                33 => count_dora(ura),
                1..=14 | 30 => 1,
                15..=17 => by_menzen(2, 1),
                18..=25 => 2,
                26 | 27 => by_menzen(3, 2),
                28 => 3,
                29 => by_menzen(6, 5),
                35..=45 => 13,
                47 => yakuman(rule.is_junsei_chuurenpoutou_double),
                48 => yakuman(rule.is_suuankou_tanki_double),
                49 => yakuman(rule.is_kokushi_musou_13machi_double),
                50 => yakuman(rule.is_daisuushii_double),
                _ => 0,
            };
            let name = get_yaku_by_id(id)
                .map(|y| y.name_en)
                .unwrap_or_else(|| format!("yaku {id}"));
            YakuScore { id, name, han }
        })
        .collect()
}

impl GameState {
    pub(super) fn make_win_record(&self, w: WinInput) -> WinRecord {
        let player = &self.players[w.seat as usize];
        let mut hand = player.hand.clone();
        if !w.is_tsumo {
            hand.push(w.win_tile);
            hand.sort();
        }
        let tiles: Vec<u8> = hand
            .iter()
            .copied()
            .chain(player.melds.iter().flat_map(|m| m.tiles.iter().copied()))
            .collect();
        let menzen = player.melds.iter().all(|m| !m.opened);
        let dora = self.wall.dora_indicators.clone();
        WinRecord {
            seat: w.seat,
            from_seat: w.from_seat,
            is_tsumo: w.is_tsumo,
            win_tile: w.win_tile,
            yaku: yaku_scores(w.res, &tiles, menzen, &dora, w.ura_indicators, &self.rule),
            han: w.res.han,
            fu: w.res.fu,
            is_yakuman: w.res.yakuman,
            points: (w.deltas[w.seat as usize] - 1000 * w.riichi_sticks as i32).max(0) as u32,
            honba: w.honba,
            riichi_sticks: w.riichi_sticks,
            deltas: std::array::from_fn(|i| w.deltas[i]),
            hand,
            melds: player.melds.clone(),
            dora_indicators: dora,
            ura_indicators: w.ura_indicators.to_vec(),
            riichi: w.riichi,
            double_riichi: w.double_riichi,
            ippatsu: w.ippatsu,
            chankan: w.chankan,
            rinshan: w.rinshan,
            haitei: w.haitei,
            houtei: w.houtei,
            pao_payer: w.res.pao_payer,
        }
    }

    /// Append the result of the round that has just been settled. Scores must already
    /// include the payments.
    pub(super) fn record_round_result(
        &mut self,
        wins: Vec<WinRecord>,
        draw: Option<DrawRecord>,
        dealer_continues: bool,
    ) {
        let scores_end: [i32; 4] = std::array::from_fn(|i| self.players[i].score);
        let dora = self.wall.dora_indicators.clone();
        let ura = self._get_ura_indicators();
        self.round_results.push(RoundResult {
            index: self.round_results.len() as u32,
            round_wind: self.round_wind,
            kyoku: self.oya + 1,
            oya: self.oya,
            honba: self.honba,
            scores_start: self.round_start_scores,
            scores_end,
            deltas: std::array::from_fn(|i| scores_end[i] - self.round_start_scores[i]),
            riichi_sticks_start: self.round_start_sticks,
            riichi_sticks_end: self.riichi_sticks,
            riichi: std::array::from_fn(|i| self.round_riichi_paid[i]),
            wins,
            draw,
            dealer_continues,
            dora_indicators: dora,
            ura_indicators: ura,
            pot_award: None,
        });
    }
}

#[cfg(feature = "python")]
#[pyo3::pymethods]
impl YakuScore {
    fn __repr__(&self) -> String {
        format!(
            "YakuScore(id={}, name={:?}, han={})",
            self.id, self.name, self.han
        )
    }
}

#[cfg(feature = "python")]
mod python {
    use super::*;
    use pyo3::prelude::*;

    fn tiles(v: &[u8]) -> Vec<u32> {
        v.iter().map(|&t| t as u32).collect()
    }

    #[pymethods]
    impl DrawReason {
        #[getter]
        fn name(&self) -> &'static str {
            self.as_str()
        }

        fn __str__(&self) -> &'static str {
            self.as_str()
        }

        #[getter(is_abortive)]
        fn py_is_abortive(&self) -> bool {
            DrawReason::is_abortive(*self)
        }
    }

    #[pymethods]
    impl WinRecord {
        #[getter]
        fn seat(&self) -> u8 {
            self.seat
        }
        #[getter(from_seat)]
        fn py_from_seat(&self) -> u8 {
            self.from_seat
        }
        #[getter]
        fn is_tsumo(&self) -> bool {
            self.is_tsumo
        }
        #[getter]
        fn win_tile(&self) -> u8 {
            self.win_tile
        }
        #[getter]
        fn yaku(&self) -> Vec<YakuScore> {
            self.yaku.clone()
        }
        #[getter]
        fn han(&self) -> u32 {
            self.han
        }
        #[getter]
        fn fu(&self) -> u32 {
            self.fu
        }
        #[getter]
        fn is_yakuman(&self) -> bool {
            self.is_yakuman
        }
        #[getter]
        fn points(&self) -> u32 {
            self.points
        }
        #[getter]
        fn honba(&self) -> u32 {
            self.honba
        }
        #[getter]
        fn riichi_sticks(&self) -> u32 {
            self.riichi_sticks
        }
        #[getter]
        fn deltas(&self) -> [i32; 4] {
            self.deltas
        }
        #[getter]
        fn hand(&self) -> Vec<u32> {
            tiles(&self.hand)
        }
        #[getter]
        fn melds(&self) -> Vec<Meld> {
            self.melds.clone()
        }
        #[getter]
        fn dora_indicators(&self) -> Vec<u32> {
            tiles(&self.dora_indicators)
        }
        #[getter]
        fn ura_indicators(&self) -> Vec<u32> {
            tiles(&self.ura_indicators)
        }
        #[getter]
        fn riichi(&self) -> bool {
            self.riichi
        }
        #[getter]
        fn double_riichi(&self) -> bool {
            self.double_riichi
        }
        #[getter]
        fn ippatsu(&self) -> bool {
            self.ippatsu
        }
        #[getter]
        fn chankan(&self) -> bool {
            self.chankan
        }
        #[getter]
        fn rinshan(&self) -> bool {
            self.rinshan
        }
        #[getter]
        fn haitei(&self) -> bool {
            self.haitei
        }
        #[getter]
        fn houtei(&self) -> bool {
            self.houtei
        }
        #[getter]
        fn pao_payer(&self) -> Option<u8> {
            self.pao_payer
        }
        fn __repr__(&self) -> String {
            format!(
                "WinRecord(seat={}, from_seat={}, han={}, fu={}, points={})",
                self.seat, self.from_seat, self.han, self.fu, self.points
            )
        }
    }

    #[pymethods]
    impl DrawRecord {
        #[getter]
        fn reason(&self) -> DrawReason {
            self.reason
        }
        #[getter]
        fn actors(&self) -> Vec<u32> {
            tiles(&self.actors)
        }
        #[getter]
        fn tenpai(&self) -> [bool; 4] {
            self.tenpai
        }
        #[getter]
        fn revealed_hands(&self) -> Vec<Vec<u32>> {
            self.revealed_hands.iter().map(|h| tiles(h)).collect()
        }
        #[getter]
        fn nagashi_seats(&self) -> Vec<u32> {
            tiles(&self.nagashi_seats)
        }
        fn __repr__(&self) -> String {
            format!(
                "DrawRecord(reason={}, actors={:?}, tenpai={:?}, nagashi_seats={:?})",
                self.reason.as_str(),
                self.actors,
                self.tenpai,
                self.nagashi_seats
            )
        }
    }

    #[pymethods]
    impl RoundResult {
        #[getter]
        fn index(&self) -> u32 {
            self.index
        }
        #[getter]
        fn round_wind(&self) -> u8 {
            self.round_wind
        }
        #[getter]
        fn kyoku(&self) -> u8 {
            self.kyoku
        }
        #[getter]
        fn oya(&self) -> u8 {
            self.oya
        }
        #[getter]
        fn honba(&self) -> u8 {
            self.honba
        }
        #[getter]
        fn scores_start(&self) -> [i32; 4] {
            self.scores_start
        }
        #[getter]
        fn scores_end(&self) -> [i32; 4] {
            self.scores_end
        }
        #[getter]
        fn deltas(&self) -> [i32; 4] {
            self.deltas
        }
        #[getter]
        fn riichi_sticks_start(&self) -> u32 {
            self.riichi_sticks_start
        }
        #[getter]
        fn riichi_sticks_end(&self) -> u32 {
            self.riichi_sticks_end
        }
        #[getter]
        fn riichi(&self) -> [bool; 4] {
            self.riichi
        }
        #[getter]
        fn wins(&self) -> Vec<WinRecord> {
            self.wins.clone()
        }
        #[getter]
        fn draw(&self) -> Option<DrawRecord> {
            self.draw.clone()
        }
        #[getter(is_win)]
        fn py_is_win(&self) -> bool {
            RoundResult::is_win(self)
        }
        #[getter]
        fn dealer_continues(&self) -> bool {
            self.dealer_continues
        }
        #[getter]
        fn dora_indicators(&self) -> Vec<u32> {
            tiles(&self.dora_indicators)
        }
        #[getter]
        fn ura_indicators(&self) -> Vec<u32> {
            tiles(&self.ura_indicators)
        }
        #[getter]
        fn pot_award(&self) -> Option<(u8, i32)> {
            self.pot_award
        }
        fn __repr__(&self) -> String {
            let what = match &self.draw {
                Some(d) => format!("draw={}", d.reason.as_str()),
                None => format!(
                    "winners={:?}",
                    self.wins.iter().map(|w| w.seat).collect::<Vec<_>>()
                ),
            };
            format!(
                "RoundResult(index={}, round_wind={}, kyoku={}, honba={}, {what}, deltas={:?})",
                self.index, self.round_wind, self.kyoku, self.honba, self.deltas
            )
        }
    }
}
