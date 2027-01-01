// SPDX-License-Identifier: GPL-3.0-or-later
//! Ports of `core/GameState.java` and `core/Wall.java`, the parts an observed (reconstructed) round uses: the round
//! header, scores, riichi / ippatsu / furiten flags, hands, rivers, the public event log and index, dora, the turn
//! event, and a wall that only counts draws (`Wall.initForReconstruction`: unknown tiles, known dora indicators).
//!
//! Not ported: dealing, shuffling, seat streams, full-wall draws and ura indicators from a real wall (the simulator
//! paths); riichienv-core's `GameState` is the simulator here (slice 7).
use super::event_log::{PublicEventLog, River, RoundPublicStateIndex};
use super::turn_event::{Discard, Draw, DrawSource, KanAttempt, KanKind, TurnEvent};
use crate::dora::{DoraState, MAX_INDICATORS};
use crate::hand::Hand;
use crate::meld::{Meld, MeldKind};
use crate::tile::{self, TILES_PER_TYPE, TON};

type Res<T> = Result<T, String>;

pub const NUM_PLAYERS: i32 = 4;
pub const LIVE_WALL_SIZE: i32 = 122;
const TOTAL_TILES: i32 = 136;
pub const UNKNOWN_PHYSICAL_TILE_ID: i32 = -1;

/// `core/Wall.java` in reconstruction mode: only the draw counters and the revealed dora indicators are known (Java
/// keeps the indicators at their wall positions 130, 128, ...; only the slot order matters here).
#[derive(Clone, Debug)]
pub struct Wall {
    dora_indicator_ids: [i32; MAX_INDICATORS],
    draw_index: i32,
    dead_wall_index: i32,
    kan_draw_count: i32,
}

impl Default for Wall {
    fn default() -> Self {
        Wall {
            dora_indicator_ids: [UNKNOWN_PHYSICAL_TILE_ID; MAX_INDICATORS],
            draw_index: 0,
            dead_wall_index: TOTAL_TILES - 1,
            kan_draw_count: 0,
        }
    }
}

impl Wall {
    pub fn remaining(&self) -> i32 {
        LIVE_WALL_SIZE - self.kan_draw_count - self.draw_index
    }
    pub fn is_exhausted(&self) -> bool {
        self.draw_index >= LIVE_WALL_SIZE - self.kan_draw_count
    }
    fn init_for_reconstruction(&mut self, draw_index: i32) {
        *self = Wall { draw_index, ..Wall::default() };
    }
    fn consume_draw(&mut self) {
        if self.draw_index < LIVE_WALL_SIZE - self.kan_draw_count {
            self.draw_index += 1;
        }
    }
    fn consume_dead_wall_draw(&mut self) {
        if self.dead_wall_index >= LIVE_WALL_SIZE {
            self.kan_draw_count += 1;
            self.dead_wall_index -= 1;
        }
    }
    fn set_reconstructed_dora_indicator(&mut self, slot: i32, tile_type: i32, aka: bool) -> Res<()> {
        require_indicator_slot(slot)?;
        let id = &mut self.dora_indicator_ids[slot as usize];
        if *id == UNKNOWN_PHYSICAL_TILE_ID {
            *id = tile_type * TILES_PER_TYPE as i32 + if aka { 0 } else { 1 };
        }
        Ok(())
    }
    /// The physical id at the slot's wall position (`doraIndicatorPhysicalTileIdAt`): -1 until revealed.
    pub fn dora_indicator_physical_tile_id_at(&self, slot: i32) -> Res<i32> {
        require_indicator_slot(slot)?;
        Ok(self.dora_indicator_ids[slot as usize])
    }
}

fn require_indicator_slot(slot: i32) -> Res<()> {
    if slot < 0 || slot as usize >= MAX_INDICATORS {
        return Err(format!("Index {slot} out of bounds for length {MAX_INDICATORS}"));
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct GameState {
    kyoku_index: i32,
    oya: i32,
    honba: i32,
    kyotaku_count: i32,
    log: PublicEventLog,
    hands: [Hand; 4],
    rivers: [River; 4],
    scores: [i32; 4],
    riichi: [bool; 4],
    double_riichi: [bool; 4],
    ippatsu: [bool; 4],
    temporary_furiten: [bool; 4],
    /// `Hand.missedRon` of Epsilon v4.0: another seat's tile completed the observer's hand, whether or not it could win on it,
    /// and the observer has not discarded since. `wait_open`: the same of the tile still to be answered.
    missed_ron: bool,
    wait_open: bool,
    public_state_index: RoundPublicStateIndex,
    dora_state: DoraState,
    wall: Wall,
    current_player: i32,
    dahai_count: i32,
    turn_event: TurnEvent,
}

impl Default for GameState {
    fn default() -> Self {
        GameState::new()
    }
}

impl GameState {
    pub fn new() -> GameState {
        GameState {
            kyoku_index: 0,
            oya: 0,
            honba: 0,
            kyotaku_count: 0,
            log: PublicEventLog::default(),
            hands: Default::default(),
            rivers: Default::default(),
            scores: [25000; 4],
            riichi: [false; 4],
            double_riichi: [false; 4],
            ippatsu: [false; 4],
            temporary_furiten: [false; 4],
            missed_ron: false,
            wait_open: false,
            public_state_index: RoundPublicStateIndex::default(),
            dora_state: DoraState::new(),
            wall: Wall::default(),
            current_player: 0,
            dahai_count: 0,
            turn_event: TurnEvent::None,
        }
    }

    pub fn start_round_for_reconstruction(&mut self, kyoku_index: i32, oya: i32, honba: i32, kyotaku_count: i32) {
        self.kyoku_index = kyoku_index;
        self.oya = oya;
        self.honba = honba;
        self.kyotaku_count = kyotaku_count;
        self.log.clear();
        for p in 0..4 {
            self.hands[p].clear();
            self.rivers[p].clear();
            self.riichi[p] = false;
            self.double_riichi[p] = false;
            self.ippatsu[p] = false;
            self.temporary_furiten[p] = false;
        }
        (self.missed_ron, self.wait_open) = (false, false);
        self.current_player = oya;
        self.dahai_count = 0;
        self.turn_event = TurnEvent::None;
        self.public_state_index.reset();
        self.dora_state.reset();
    }

    // ---------------------------------------------------------------- header and seats
    pub fn round_index(&self) -> i32 {
        self.kyoku_index
    }
    pub fn dealer(&self) -> i32 {
        self.oya
    }
    pub fn honba(&self) -> i32 {
        self.honba
    }
    pub fn riichi_sticks(&self) -> i32 {
        self.kyotaku_count
    }
    pub fn set_kyotaku_count(&mut self, n: i32) {
        self.kyotaku_count = n;
    }
    pub fn jikaze(&self, player: i32) -> i32 {
        TON + (player - self.oya + NUM_PLAYERS) % NUM_PLAYERS
    }
    pub fn bakaze(&self) -> i32 {
        TON + self.kyoku_index / NUM_PLAYERS
    }
    pub fn relative_position(&self, observer: i32, target: i32) -> i32 {
        (target - observer + NUM_PLAYERS) % NUM_PLAYERS
    }

    pub fn hand(&self, player: i32) -> &Hand {
        &self.hands[player as usize]
    }
    pub fn hand_mut(&mut self, player: i32) -> &mut Hand {
        &mut self.hands[player as usize]
    }
    pub fn river(&self, player: i32) -> &River {
        &self.rivers[player as usize]
    }
    pub fn public_state(&self) -> &RoundPublicStateIndex {
        &self.public_state_index
    }
    pub fn events(&self) -> &PublicEventLog {
        &self.log
    }
    pub fn dora_state(&self) -> &DoraState {
        &self.dora_state
    }

    // ---------------------------------------------------------------- scores and flags
    pub fn score(&self, player: i32) -> i32 {
        self.scores[player as usize]
    }
    pub fn set_score(&mut self, player: i32, score: i32) {
        self.scores[player as usize] = score;
    }
    pub fn add_score(&mut self, player: i32, delta: i32) {
        self.scores[player as usize] += delta;
    }
    pub fn is_riichi(&self, player: i32) -> bool {
        self.riichi[player as usize]
    }
    pub fn set_riichi(&mut self, player: i32, value: bool) {
        self.riichi[player as usize] = value;
        self.public_state_index.set_riichi(player, value || self.double_riichi[player as usize]);
    }
    pub fn is_double_riichi(&self, player: i32) -> bool {
        self.double_riichi[player as usize]
    }
    pub fn set_double_riichi(&mut self, player: i32, value: bool) {
        self.double_riichi[player as usize] = value;
        self.public_state_index.set_riichi(player, value || self.riichi[player as usize]);
    }
    pub fn is_ippatsu(&self, player: i32) -> bool {
        self.ippatsu[player as usize]
    }
    pub fn set_ippatsu(&mut self, player: i32, value: bool) {
        self.ippatsu[player as usize] = value;
    }
    pub fn clear_all_ippatsu(&mut self) {
        self.ippatsu = [false; 4];
    }
    pub fn is_first_draw(&self, player: i32) -> bool {
        self.rivers[player as usize].size() == 0
    }
    pub fn is_first_turn(&self) -> bool {
        self.rivers.iter().any(|r| r.size() == 0)
    }
    pub fn is_first_turn_call_occurred(&self) -> bool {
        self.log.any_meld()
    }
    pub fn is_temporary_furiten(&self, player: i32) -> bool {
        self.temporary_furiten[player as usize]
    }
    /// The observer's seat is asked about another seat's tile, which completes its hand or not.
    pub fn open_window(&mut self, completes: bool) {
        self.missed_ron |= self.wait_open;
        self.wait_open = completes;
    }
    /// The observer's own discard. In riichi a missed win counts until the round ends.
    pub fn close_turn(&mut self, riichi: bool) {
        (self.missed_ron, self.wait_open) = (riichi && (self.missed_ron || self.wait_open), false);
    }
    /// A win was missed before the tile that is being answered, if one is.
    pub fn missed_ron(&self) -> bool {
        self.missed_ron || self.wait_open && self.turn_event.as_response_source().is_none()
    }
    /// The state while the riichi discard of `player` can still be won on, as Epsilon v4.0 plays it: the riichi stands, and is
    /// paid (`accepted`: this state has it paid), once nobody has.
    pub fn before_riichi(&self, player: i32, accepted: bool) -> GameState {
        let mut state = self.clone();
        state.set_double_riichi(player, false);
        state.set_riichi(player, false);
        state.set_ippatsu(player, false);
        if accepted {
            state.add_score(player, super::observed::RIICHI_COST);
            state.kyotaku_count -= 1;
        }
        state
    }
    pub fn enter_temporary_furiten(&mut self, player: i32) {
        self.temporary_furiten[player as usize] = true;
    }

    // ---------------------------------------------------------------- wall, turn
    pub fn remaining_wall_tiles(&self) -> i32 {
        self.wall.remaining()
    }
    pub fn is_wall_exhausted(&self) -> bool {
        self.wall.is_exhausted()
    }
    pub fn can_kan(&self) -> bool {
        self.public_state_index.total_kan_count() < 4 && self.wall.remaining() > 0
    }
    pub fn dora_indicator_physical_tile_id(&self, index: i32) -> Res<i32> {
        if index < 0 || index >= self.dora_state.indicator_count() {
            return Err(format!("Index {index} out of bounds"));
        }
        self.wall.dora_indicator_physical_tile_id_at(index)
    }
    pub fn consume_reconstruction_live_wall_draw(&mut self) {
        self.wall.consume_draw();
    }
    pub fn consume_reconstruction_rinshan_draw(&mut self) {
        self.wall.consume_dead_wall_draw();
    }
    pub fn current_player(&self) -> i32 {
        self.current_player
    }
    pub fn set_current_player(&mut self, player: i32) {
        self.current_player = player;
    }
    pub fn turn_number(&self) -> i32 {
        self.dahai_count / NUM_PLAYERS
    }
    /// Raw normal-discard counter (Java's private `dahaiCount`), for the oracle digest.
    pub fn dahai_count(&self) -> i32 {
        self.dahai_count
    }
    pub fn total_river_dahai_count(&self) -> i32 {
        self.public_state_index.total_discard_count()
    }
    pub fn record_normal_dahai(&mut self) {
        self.dahai_count += 1;
    }
    pub fn turn_event(&self) -> TurnEvent {
        self.turn_event
    }
    pub fn record_draw(&mut self, player: i32, physical_tile_id: i32, source: DrawSource, dora_reveal_pending: bool) -> Draw {
        let d = Draw { player, physical_tile_id, source, dora_reveal_pending };
        self.turn_event = TurnEvent::Draw(d);
        d
    }
    pub fn record_kan_attempt(&mut self, player: i32, tile_type: i32, aka: bool, kind: KanKind) -> KanAttempt {
        let dora_reveal_pending = matches!(self.turn_event, TurnEvent::Draw(d) if d.dora_reveal_pending);
        let k = KanAttempt { player, tile_type, aka, kind, dora_reveal_pending };
        self.turn_event = TurnEvent::Kan(k);
        k
    }
    pub fn clear_turn_event(&mut self) {
        self.turn_event = TurnEvent::None;
    }

    // ---------------------------------------------------------------- public events
    #[allow(clippy::too_many_arguments)]
    pub fn commit_discard(
        &mut self,
        player: i32,
        tile_type: i32,
        turn_number: i32,
        riichi_declaration: bool,
        aka: bool,
        tsumogiri: bool,
        sequence: i32,
    ) -> Res<Discard> {
        let event = self.log.append_discard(player, tile_type, aka, tsumogiri, riichi_declaration, turn_number, sequence)?;
        self.rivers[player as usize].append(&self.log, event)?;
        self.public_state_index.add_discard(player, &self.log, event)?;
        if !self.riichi[player as usize] {
            self.temporary_furiten[player as usize] = false;
        }
        let d = Discard { player, tile_type, aka };
        self.turn_event = TurnEvent::Discard(d);
        Ok(d)
    }

    pub fn add_meld(&mut self, player: i32, meld: Meld, after_river_index: i32) -> Res<()> {
        let event = self.log.append_meld(player, meld, after_river_index)?;
        self.hands[player as usize].add_meld(meld, event)?;
        self.public_state_index.add_meld(player, &meld)?;
        if meld.is_called_from_discard() {
            self.public_state_index.mark_discard_called(&self.log, event - 1)?;
        }
        Ok(())
    }

    pub fn replace_pon_with_kakan(&mut self, player: i32, pon: Meld, kakan: Meld, kan_after_river_index: i32) -> Res<()> {
        let hand = &mut self.hands[player as usize];
        let meld_index = hand.require_pon_index(&pon)?;
        let event = self.log.append_kakan(player, kakan, hand.meld_creation_event(meld_index)?, kan_after_river_index)?;
        hand.replace_pon_with_kakan(meld_index, kakan, event)?;
        self.public_state_index.replace_pon_with_kakan(player, &kakan)
    }

    /// `meldCallAfterRiverIndex` (Java `Hand` reads the log it shares with the state).
    pub fn meld_call_after_river_index(&self, player: i32, meld_index: i32) -> Res<i32> {
        let event = self.hand(player).meld_creation_event(meld_index)?;
        let created = self.log.meld(event)?.ok_or("not a meld event")?;
        Ok(if matches!(created.kind(), MeldKind::Chi | MeldKind::Pon) { self.log.after_river(event)? } else { -1 })
    }

    /// `meldKanAfterRiverIndex`.
    pub fn meld_kan_after_river_index(&self, player: i32, meld_index: i32) -> Res<i32> {
        let hand = self.hand(player);
        let event = hand.meld_creation_event(meld_index)?;
        let kakan = hand.meld_kakan_event(meld_index)?;
        if kakan != -1 {
            return self.log.after_river(kakan);
        }
        let created = self.log.meld(event)?.ok_or("not a meld event")?;
        Ok(if created.is_kan() { self.log.after_river(event)? } else { -1 })
    }

    // ---------------------------------------------------------------- dora
    pub fn initialize_wall_for_reconstruction(&mut self, dora_indicator_tile_types: &[i32], draw_index: i32) -> Res<()> {
        for i in 0..self.dora_state.indicator_count() {
            let t = self.dora_state.indicator_tile_type(i)?;
            self.public_state_index.remove_dora_indicator_visibility(t);
        }
        self.dora_state.reset();
        self.wall.init_for_reconstruction(draw_index);
        for &t in dora_indicator_tile_types {
            self.reveal_dora_indicator(t, false)?;
        }
        Ok(())
    }

    /// `revealDoraIndicator(type)` / `revealDoraIndicator(type, aka)` (reconstruction: ura unknown).
    pub fn reveal_dora_indicator(&mut self, indicator_tile_type: i32, indicator_is_aka: bool) -> Res<()> {
        tile::require_valid_type(indicator_tile_type, "indicatorTileType")?;
        let slot = self.dora_state.indicator_count();
        self.wall.set_reconstructed_dora_indicator(slot, indicator_tile_type, indicator_is_aka)?;
        self.dora_state.reveal(indicator_tile_type, indicator_is_aka, 0, false)?;
        self.public_state_index.add_dora_indicator_visibility(indicator_tile_type);
        Ok(())
    }
}
