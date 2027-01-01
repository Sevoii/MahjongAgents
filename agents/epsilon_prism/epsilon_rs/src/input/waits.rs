// SPDX-License-Identifier: GPL-3.0-or-later
//! Ports of `prism/input/WaitScoring.java`, `WaitProjection.java` and `WinFacts.java`: the score of each wait of a
//! tenpai after-hand, what winning on it would do to the game, and the same facts for a legal win.
use super::facts::{finishes, settle_into, should_finish_after_single_win, TileCounts};
use super::hands::AfterHand;
use super::schema::{discard_exact as de, win_exact as we, Format, MAX_WAIT_KINDS};
use crate::aka_tile_mask;
use crate::engine::projection::rank_by_score_then_seat;
use crate::engine::SettlementAssumption;
use crate::hand::HandView;
use crate::observe::Observation;
use crate::scoring::{HandScoreBatchBuffer, HandScoreEvaluator, RiichiState, WinConditions, WinMethod};

type Res<T> = Result<T, String>;

const SEATS: usize = 4;
const RIICHI_COST: i32 = 1000;
const METHODS: [WinMethod; 2] = [WinMethod::Tsumo, WinMethod::Ron];

/// `WaitScoring.Stance`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stance {
    Dama,
    Riichi,
}
/// `WaitScoring.WinningTile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WinningTile {
    Plain,
    Aka,
}
const STANCES: usize = 2;
const WINNING_TILES: usize = 2;
const RESULTS: usize = STANCES * METHODS.len() * WINNING_TILES;

/// `WaitScoring`: for each wait, the score by stance (dama / riichi), method and whether the winning tile is aka.
pub struct WaitScoring {
    evaluator: HandScoreEvaluator,
    batch: HandScoreBatchBuffer,
    wait_tile: [i32; MAX_WAIT_KINDS],
    base_points: [i32; MAX_WAIT_KINDS * RESULTS],
    han: [i32; MAX_WAIT_KINDS * RESULTS],
    fu: [i32; MAX_WAIT_KINDS * RESULTS],
    waits: usize,
    riichi: bool,
}

impl Default for WaitScoring {
    fn default() -> Self {
        WaitScoring {
            evaluator: HandScoreEvaluator::new(),
            batch: HandScoreBatchBuffer::new(RESULTS).expect("batch capacity"),
            wait_tile: [0; MAX_WAIT_KINDS],
            base_points: [0; MAX_WAIT_KINDS * RESULTS],
            han: [0; MAX_WAIT_KINDS * RESULTS],
            fu: [0; MAX_WAIT_KINDS * RESULTS],
            waits: 0,
            riichi: false,
        }
    }
}

fn index(stance: usize, method: usize, tile: usize) -> usize {
    (stance * METHODS.len() + method) * WINNING_TILES + tile
}

impl WaitScoring {
    pub fn score(
        &mut self,
        hand: &AfterHand,
        wait_mask: u64,
        tiles: &TileCounts,
        seat_wind: i32,
        round_wind: i32,
        transition_riichi: RiichiState,
    ) -> Res<()> {
        self.riichi = transition_riichi != RiichiState::None;
        let stances = if self.riichi { STANCES } else { 1 };
        let plain_slots = stances * METHODS.len();
        let dama = WinConditions::public_decision(seat_wind, round_wind, RiichiState::None)?;
        let declared = if self.riichi { WinConditions::public_decision(seat_wind, round_wind, transition_riichi)? } else { dama };
        let owned = hand.owned_aka_mask();
        self.waits = 0;
        let mut rest = wait_mask;
        while rest != 0 {
            let t = rest.trailing_zeros() as i32;
            rest &= rest - 1;
            let aka = tiles.aka_unseen(t);
            for stance in 0..stances {
                let conditions = if stance == Stance::Dama as usize { dama } else { declared };
                for (m, &method) in METHODS.iter().enumerate() {
                    let slot = stance * METHODS.len() + m;
                    self.batch.configure(slot as i32, method, conditions, owned)?;
                    if aka {
                        self.batch.configure((plain_slots + slot) as i32, method, conditions, aka_tile_mask::include_tile(owned, t)?)?;
                    }
                }
            }
            self.batch.size(if aka { 2 * plain_slots } else { plain_slots } as i32)?;
            self.evaluator.score_after_adding_batch_packed(hand.shape(), hand, t, tiles.dora_packed(), tiles.indicators(), &mut self.batch)?;
            let wait = self.waits;
            self.waits += 1;
            self.wait_tile[wait] = t;
            self.base_points[wait * RESULTS..(wait + 1) * RESULTS].fill(0);
            for slot in 0..if aka { 2 * plain_slots } else { plain_slots } {
                let score = self.batch.result(slot as i32)?;
                if !score.available() {
                    continue;
                }
                let variant = slot / plain_slots;
                let stance = slot % plain_slots / METHODS.len();
                let method = slot % METHODS.len();
                let at = wait * RESULTS + index(stance, method, variant);
                self.base_points[at] = score.base_points();
                self.han[at] = score.han();
                self.fu[at] = score.fu();
            }
        }
        Ok(())
    }

    pub fn waits(&self) -> usize {
        self.waits
    }
    pub fn wait_tile(&self, wait: usize) -> i32 {
        self.wait_tile[wait]
    }
    pub fn riichi(&self) -> bool {
        self.riichi
    }
    pub fn available(&self, wait: usize, stance: Stance, method: WinMethod, tile: WinningTile) -> Res<bool> {
        Ok(self.base_points(wait, stance, method, tile)? > 0)
    }
    pub fn base_points(&self, wait: usize, stance: Stance, method: WinMethod, tile: WinningTile) -> Res<i32> {
        Ok(self.base_points[self.at(wait, stance, method, tile)?])
    }
    pub fn han(&self, wait: usize, stance: Stance, method: WinMethod, tile: WinningTile) -> Res<i32> {
        Ok(self.han[self.at(wait, stance, method, tile)?])
    }
    pub fn fu(&self, wait: usize, stance: Stance, method: WinMethod, tile: WinningTile) -> Res<i32> {
        Ok(self.fu[self.at(wait, stance, method, tile)?])
    }
    fn at(&self, wait: usize, stance: Stance, method: WinMethod, tile: WinningTile) -> Res<usize> {
        if stance == Stance::Riichi && !self.riichi {
            return Err("riichi stance was not scored".into());
        }
        Ok(wait * RESULTS + index(stance as usize, method_ordinal(method), tile as usize))
    }
}

fn method_ordinal(method: WinMethod) -> usize {
    METHODS.iter().position(|&m| m == method).expect("method")
}

/// `WaitProjection`: the `DiscardExact` values of a tenpai after-hand: the share of winning draws that end the game,
/// the expected rank utility of those ends and the expected point gain, per method.
#[derive(Default)]
pub struct WaitProjection {
    values: [f32; de::COUNT],
    scores: [i32; SEATS],
    ends_by_rank: [i64; SEATS],
    observer: usize,
    dealer: usize,
    dealer_absolute: usize,
    kyoku: i32,
    honba: i32,
    kyotaku: i32,
    weight: i64,
    points: i64,
}

impl WaitProjection {
    pub fn load(&mut self, o: &Observation) -> Res<()> {
        self.observer = o.observer()? as usize;
        self.dealer = o.dealer()? as usize;
        self.dealer_absolute = o.absolute_seat(self.dealer as i32)? as usize;
        self.kyoku = o.kyoku()?;
        self.honba = o.honba()?;
        self.kyotaku = o.kyotaku()?;
        for seat in 0..SEATS {
            self.scores[seat] = o.score(seat as i32)?;
        }
        Ok(())
    }

    pub fn project<F: Format>(
        &mut self,
        waits: &WaitScoring,
        stance: Stance,
        declares_riichi: bool,
        ron_blocked: bool,
        tiles: &TileCounts,
        wait_mask: u64,
    ) -> Res<()> {
        self.values = [0f32; de::COUNT];
        self.values[de::TENPAI] = 1f32;
        self.values[de::LIVE_WAITS] = tiles.live_copies(wait_mask) as f32;
        if !ron_blocked {
            self.accumulate::<F>(waits, stance, WinMethod::Ron, declares_riichi, tiles)?;
            self.store::<F>(de::RON_ENDS, de::RON_UTILITY, de::RON_POINTS);
        }
        self.accumulate::<F>(waits, stance, WinMethod::Tsumo, declares_riichi, tiles)?;
        self.store::<F>(de::TSUMO_ENDS, de::TSUMO_UTILITY, de::TSUMO_POINTS);
        Ok(())
    }

    pub fn value(&self, field: usize) -> f32 {
        self.values[field]
    }

    fn accumulate<F: Format>(&mut self, waits: &WaitScoring, stance: Stance, method: WinMethod, declares: bool, tiles: &TileCounts) -> Res<()> {
        self.weight = 0;
        self.points = 0;
        self.ends_by_rank = [0; SEATS];
        for wait in 0..waits.waits() {
            let t = waits.wait_tile(wait);
            let aka_copies = tiles.aka_unseen(t) as i32;
            for winning in [WinningTile::Plain, WinningTile::Aka] {
                let copies = if winning == WinningTile::Aka { aka_copies } else { tiles.unseen(t) - aka_copies };
                let base = waits.base_points(wait, stance, method, winning)?;
                if copies == 0 || base == 0 {
                    continue;
                }
                if method == WinMethod::Tsumo {
                    self.outcome::<F>(base, 0, copies, declares)?;
                } else {
                    for from in 1..SEATS {
                        self.outcome::<F>(base, from, copies, declares)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn outcome<F: Format>(&mut self, base: i32, from: usize, copies: i32, declares: bool) -> Res<()> {
        let deltas = settle_into(base, 0, from, self.dealer, self.honba, 0)?;
        let stick = if declares { RIICHI_COST } else { 0 };
        let mut absolute = [0; SEATS];
        for seat in 0..SEATS {
            absolute[(self.observer + seat) % SEATS] = self.scores[seat] + deltas[seat] - if seat == 0 { stick } else { 0 };
        }
        // v760 judges the end of the game before the winner takes the sticks, v4 after
        let before = !F::V4 && should_finish_after_single_win(self.kyoku, self.dealer_absolute, self.observer, &absolute);
        let sticks = self.kyotaku + declares as i32;
        absolute[self.observer] += sticks * RIICHI_COST;
        let finished = before || F::V4 && finishes(self.kyoku, self.dealer_absolute, self.observer, &absolute);
        self.weight += copies as i64;
        self.points += copies as i64 * (absolute[self.observer] - self.scores[0]) as i64;
        if finished {
            let ranks = rank_by_score_then_seat(&absolute);
            self.ends_by_rank[ranks[self.observer] as usize] += copies as i64;
        }
        Ok(())
    }

    fn store<F: Format>(&mut self, ends_field: usize, utility_field: usize, points_field: usize) {
        if self.weight == 0 {
            return;
        }
        let mut ends: i64 = 0;
        let mut utility = 0f64;
        for (&count, &rank_utility) in self.ends_by_rank.iter().zip(F::UTILITY.iter()) {
            ends += count;
            utility += count as f64 * rank_utility;
        }
        self.values[ends_field] = (ends as f64 / self.weight as f64) as f32;
        self.values[utility_field] = (utility / self.weight as f64) as f32;
        self.values[points_field] = (self.points as f64 / self.weight as f64) as f32;
    }
}

/// `WinFacts`: the `WinExact` values of a legal tsumo or ron.
#[derive(Default)]
pub struct WinFacts {
    values: [f32; we::COUNT],
    after: [i32; SEATS],
    /// points by absolute seat after the win (v4: with the sticks)
    absolute: [i32; SEATS],
}

impl WinFacts {
    pub fn absolute(&self) -> &[i32; SEATS] {
        &self.absolute
    }
    pub fn load<F: Format>(&mut self, o: &Observation, win: i32) -> Res<()> {
        self.values = [0f32; we::COUNT];
        for seat in 0..SEATS {
            self.after[seat] = o.score(seat as i32)? + o.win_payment(win, seat as i32)?;
        }
        if o.win_settlement(win)? == SettlementAssumption::SoleRon && o.honba()? > 0 {
            self.add_ron_honba(o, win)?;
        }
        let observer = o.observer()? as usize;
        let mut absolute = [0; SEATS];
        for seat in 0..SEATS {
            absolute[(observer + seat) % SEATS] = self.after[seat];
        }
        let (kyoku, dealer) = (o.kyoku()?, o.absolute_seat(o.dealer()?)? as usize);
        let ends = if F::V4 {
            absolute[observer] += o.kyotaku()? * RIICHI_COST;
            finishes(kyoku, dealer, observer, &absolute)
        } else {
            should_finish_after_single_win(kyoku, dealer, observer, &absolute)
        };
        self.absolute = absolute;
        let rank = o.win_rank(win, 0)? as usize;
        let gain = self.after[0] + o.kyotaku()? * RIICHI_COST - o.score(0)?;
        self.set(we::ENDS, ends);
        self.values[we::UTILITY] = if ends { F::UTILITY[rank] as f32 } else { 0f32 };
        self.set(we::RANK_1 + rank, true);
        self.values[we::POINTS] = gain as f32;
        self.set(we::RENCHAN, o.dealer()? == 0 && !ends);
        self.set(we::PAO, o.win_pao(win)?);
        self.set(we::URA_ELIGIBLE, o.win_ura_eligible(win)?);
        Ok(())
    }

    pub fn value(&self, field: usize) -> f32 {
        self.values[field]
    }

    fn add_ron_honba(&mut self, o: &Observation, win: i32) -> Res<()> {
        let gain = settle_into(1, 0, 1, 2, o.honba()?, 0)?[0];
        let honba = gain - settle_into(1, 0, 1, 2, 0, 0)?[0];
        let discarder = o.last_event_seat()?;
        let mut payer = discarder;
        for seat in 1..SEATS as i32 {
            if seat != discarder && o.win_payment(win, seat)? < 0 {
                payer = seat;
            }
        }
        self.after[0] += honba;
        self.after[payer as usize] -= honba;
        Ok(())
    }

    fn set(&mut self, field: usize, value: bool) {
        self.values[field] = if value { 1f32 } else { 0f32 };
    }
}
