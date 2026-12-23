// SPDX-License-Identifier: GPL-3.0-or-later
//! Ports of `core/PublicEventLog.java`, `core/River.java` and `core/RoundPublicStateIndex.java`: the round's public
//! events in order (discards and melds), each seat's river as indices into that log, and the running counts derived
//! from them. Java's fixed arrays become `Vec`s with the same capacity checks (`RoundLimits`).
use crate::aka_tile_mask as aka;
use crate::meld::{Meld, MeldKind};
use crate::tile::NUM_TILE_TYPES;

type Res<T> = Result<T, String>;

pub const NOT_CALLED: i32 = -1;
pub const NO_PON: i32 = -1;
pub const MAX_WALL: usize = 70;
const MAX_MELDS: usize = 4;
const MAX_KANS: usize = 4;
pub const MAX_SEAT_DISCARDS: usize = MAX_WALL + MAX_MELDS;
pub const MAX_DISCARDS: usize = MAX_WALL + 4 * MAX_MELDS;
pub const MAX_PUBLIC_EVENTS: usize = MAX_DISCARDS + 4 * MAX_MELDS + MAX_KANS;

#[derive(Clone, Copy, Debug)]
struct Entry {
    seat: i32,
    meld: Option<Meld>,
    tile: i32,
    aka: bool,
    tsumogiri: bool,
    riichi: bool,
    called_by: i32,
    turn: i32,
    sequence: i32,
    after_river: i32,
    pon_event: i32,
}

#[derive(Clone, Debug, Default)]
pub struct PublicEventLog {
    entries: Vec<Entry>,
    melds: i32,
    round: u64,
}

impl PublicEventLog {
    pub fn size(&self) -> i32 {
        self.entries.len() as i32
    }
    /// Changes when the log starts over. Until then events are only appended, and only the last one can still change (a
    /// call marks the discard it takes), so what was read from the earlier ones can be kept.
    pub fn round(&self) -> u64 {
        self.round
    }
    fn at(&self, event: i32) -> Res<&Entry> {
        if event < 0 || event as usize >= self.entries.len() {
            return Err(format!("Index {event} out of bounds for length {}", self.entries.len()));
        }
        Ok(&self.entries[event as usize])
    }
    pub fn is_discard(&self, event: i32) -> Res<bool> {
        Ok(self.at(event)?.meld.is_none())
    }
    pub fn seat(&self, event: i32) -> Res<i32> {
        Ok(self.at(event)?.seat)
    }
    pub fn tile(&self, event: i32) -> Res<i32> {
        Ok(self.at(event)?.tile)
    }
    pub fn aka(&self, event: i32) -> Res<bool> {
        Ok(self.at(event)?.aka)
    }
    pub fn tsumogiri(&self, event: i32) -> Res<bool> {
        Ok(self.at(event)?.tsumogiri)
    }
    pub fn riichi(&self, event: i32) -> Res<bool> {
        Ok(self.at(event)?.riichi)
    }
    pub fn called_by(&self, event: i32) -> Res<i32> {
        Ok(self.at(event)?.called_by)
    }
    pub fn turn(&self, event: i32) -> Res<i32> {
        Ok(self.at(event)?.turn)
    }
    pub fn sequence(&self, event: i32) -> Res<i32> {
        Ok(self.at(event)?.sequence)
    }
    pub fn meld(&self, event: i32) -> Res<Option<Meld>> {
        Ok(self.at(event)?.meld)
    }
    pub fn after_river(&self, event: i32) -> Res<i32> {
        Ok(self.at(event)?.after_river)
    }
    pub fn pon_event(&self, event: i32) -> Res<i32> {
        Ok(self.at(event)?.pon_event)
    }
    pub fn any_meld(&self) -> bool {
        self.melds != 0
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn append_discard(
        &mut self,
        seat: i32,
        tile: i32,
        aka: bool,
        tsumogiri: bool,
        riichi: bool,
        turn: i32,
        sequence: i32,
    ) -> Res<i32> {
        self.require_room()?;
        self.entries.push(Entry {
            seat,
            meld: None,
            tile,
            aka,
            tsumogiri,
            riichi,
            called_by: NOT_CALLED,
            turn,
            sequence,
            after_river: -1,
            pon_event: NO_PON,
        });
        Ok(self.size() - 1)
    }

    pub(crate) fn append_meld(&mut self, seat: i32, meld: Meld, after_river: i32) -> Res<i32> {
        if meld.kind() == MeldKind::Kakan {
            return Err("a kakan replaces its pon: append it with appendKakan".into());
        }
        self.require_room()?;
        require_after_river(after_river)?;
        if meld.is_called_from_discard() {
            self.mark_called(seat, &meld)?;
        }
        self.push_meld(seat, meld, after_river, NO_PON);
        Ok(self.size() - 1)
    }

    pub(crate) fn append_kakan(&mut self, seat: i32, kakan: Meld, pon_event: i32, after_river: i32) -> Res<i32> {
        let e = *self.at(pon_event)?;
        match e.meld {
            Some(pon) if e.seat == seat && kakan.is_kakan_upgrade_of(&pon) => {}
            _ => return Err(format!("kakan {kakan} by seat {seat} is not an upgrade of event {pon_event}")),
        }
        self.require_room()?;
        require_after_river(after_river)?;
        self.push_meld(seat, kakan, after_river, pon_event);
        Ok(self.size() - 1)
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.melds = 0;
        self.round += 1;
    }

    fn mark_called(&mut self, caller: i32, meld: &Meld) -> Res<()> {
        let source = (caller + meld.relative_source().player_offset()) % 4;
        let ok = match self.entries.last() {
            Some(l) => l.meld.is_none() && l.called_by == NOT_CALLED && l.seat == source && l.tile == meld.called_tile_type(),
            None => false,
        };
        if !ok {
            return Err(format!("meld {meld} by seat {caller} does not follow its called discard"));
        }
        self.entries.last_mut().unwrap().called_by = caller;
        Ok(())
    }

    fn require_room(&self) -> Res<()> {
        if self.entries.len() == MAX_PUBLIC_EVENTS {
            return Err(format!("a round has at most {MAX_PUBLIC_EVENTS} public events"));
        }
        Ok(())
    }

    fn push_meld(&mut self, seat: i32, meld: Meld, after_river: i32, pon_event: i32) {
        self.entries.push(Entry {
            seat,
            meld: Some(meld),
            tile: -1,
            aka: false,
            tsumogiri: false,
            riichi: false,
            called_by: NOT_CALLED,
            turn: -1,
            sequence: -1,
            after_river,
            pon_event,
        });
        self.melds += 1;
    }
}

fn require_after_river(after_river: i32) -> Res<()> {
    if after_river < 0 || after_river > MAX_SEAT_DISCARDS as i32 {
        return Err(format!("afterRiver out of range: {after_river}"));
    }
    Ok(())
}

/// `core/River.java`: one seat's discards as event numbers, plus counts. Reads go through the log.
#[derive(Clone, Debug)]
pub struct River {
    events: Vec<i32>,
    discard_counts_by_tile_type: [i32; NUM_TILE_TYPES],
    discarded_tile_type_mask: u64,
    riichi_declaration_index: i32,
    riichi_declaration_sequence: i32,
    post_riichi_discard_count: i32,
    post_riichi_tsumogiri_count: i32,
}

impl Default for River {
    fn default() -> Self {
        River {
            events: Vec::new(),
            discard_counts_by_tile_type: [0; NUM_TILE_TYPES],
            discarded_tile_type_mask: 0,
            riichi_declaration_index: -1,
            riichi_declaration_sequence: -1,
            post_riichi_discard_count: 0,
            post_riichi_tsumogiri_count: 0,
        }
    }
}

impl River {
    pub(crate) fn append(&mut self, log: &PublicEventLog, event: i32) -> Res<()> {
        if self.events.len() == MAX_SEAT_DISCARDS {
            return Err(format!("a seat discards at most {MAX_SEAT_DISCARDS} tiles"));
        }
        self.events.push(event);
        let tile_type = log.tile(event)?;
        self.discard_counts_by_tile_type[tile_type as usize] += 1;
        self.discarded_tile_type_mask |= 1u64 << tile_type;
        if self.riichi_declaration_index < 0 && log.riichi(event)? {
            self.riichi_declaration_index = self.size() - 1;
            self.riichi_declaration_sequence = log.sequence(event)?;
        } else if self.riichi_declaration_index >= 0 {
            self.post_riichi_discard_count += 1;
            if log.tsumogiri(event)? {
                self.post_riichi_tsumogiri_count += 1;
            }
        }
        Ok(())
    }
    pub fn event(&self, index: i32) -> Res<i32> {
        if index < 0 || index >= self.size() {
            return Err(format!("Index {index} out of bounds for length {}", self.size()));
        }
        Ok(self.events[index as usize])
    }
    pub fn size(&self) -> i32 {
        self.events.len() as i32
    }
    pub fn discard_count(&self, tile_type: i32) -> i32 {
        self.discard_counts_by_tile_type[tile_type as usize]
    }
    pub fn discarded_tile_type_mask(&self) -> u64 {
        self.discarded_tile_type_mask
    }
    pub fn contains(&self, tile_type: i32) -> bool {
        self.discarded_tile_type_mask & (1u64 << tile_type) != 0
    }
    pub fn riichi_declaration_index(&self) -> i32 {
        self.riichi_declaration_index
    }
    pub fn riichi_declaration_sequence(&self) -> i32 {
        self.riichi_declaration_sequence
    }
    pub fn post_riichi_discard_count(&self) -> i32 {
        self.post_riichi_discard_count
    }
    pub fn post_riichi_tsumogiri_count(&self) -> i32 {
        self.post_riichi_tsumogiri_count
    }
    pub(crate) fn clear(&mut self) {
        *self = River::default();
    }
}

/// `core/RoundPublicStateIndex.java`.
#[derive(Clone, Debug)]
pub struct RoundPublicStateIndex {
    visible_tile_counts: [i32; NUM_TILE_TYPES],
    river_discard_counts_by_seat: [[i32; NUM_TILE_TYPES]; 4],
    river_discard_totals_by_seat: [i32; 4],
    river_tile_type_masks_by_seat: [u64; 4],
    riichi_genbutsu_tile_type_masks_by_seat: [u64; 4],
    riichi_by_seat: [bool; 4],
    riichi_declaration_index_by_seat: [i32; 4],
    riichi_declaration_sequence_by_seat: [i32; 4],
    post_riichi_discard_counts_by_seat: [i32; 4],
    post_riichi_tsumogiri_counts_by_seat: [i32; 4],
    total_discard_count: i32,
    total_kan_count: i32,
    kan_counts_by_seat: [i32; 4],
    visible_discard_or_meld_aka_mask: i32,
}

impl Default for RoundPublicStateIndex {
    fn default() -> Self {
        RoundPublicStateIndex {
            visible_tile_counts: [0; NUM_TILE_TYPES],
            river_discard_counts_by_seat: [[0; NUM_TILE_TYPES]; 4],
            river_discard_totals_by_seat: [0; 4],
            river_tile_type_masks_by_seat: [0; 4],
            riichi_genbutsu_tile_type_masks_by_seat: [0; 4],
            riichi_by_seat: [false; 4],
            riichi_declaration_index_by_seat: [-1; 4],
            riichi_declaration_sequence_by_seat: [-1; 4],
            post_riichi_discard_counts_by_seat: [0; 4],
            post_riichi_tsumogiri_counts_by_seat: [0; 4],
            total_discard_count: 0,
            total_kan_count: 0,
            kan_counts_by_seat: [0; 4],
            visible_discard_or_meld_aka_mask: aka::EMPTY,
        }
    }
}

impl RoundPublicStateIndex {
    pub fn visible_tile_count(&self, tile_type: i32) -> i32 {
        self.visible_tile_counts[tile_type as usize]
    }
    pub fn visible_tile_counts(&self) -> &[i32; NUM_TILE_TYPES] {
        &self.visible_tile_counts
    }
    pub fn visible_discard_or_meld_aka_mask(&self) -> i32 {
        self.visible_discard_or_meld_aka_mask
    }
    pub fn river_discard_count(&self, seat: i32, tile_type: i32) -> i32 {
        self.river_discard_counts_by_seat[seat as usize][tile_type as usize]
    }
    pub fn river_tile_type_mask(&self, seat: i32) -> u64 {
        self.river_tile_type_masks_by_seat[seat as usize]
    }
    pub fn riichi_genbutsu_tile_type_mask(&self, seat: i32) -> u64 {
        self.riichi_genbutsu_tile_type_masks_by_seat[seat as usize]
    }
    pub fn total_discard_count(&self) -> i32 {
        self.total_discard_count
    }
    pub fn total_kan_count(&self) -> i32 {
        self.total_kan_count
    }
    pub fn kan_count(&self, seat: i32) -> i32 {
        self.kan_counts_by_seat[seat as usize]
    }
    pub fn riichi_declaration_index(&self, seat: i32) -> i32 {
        self.riichi_declaration_index_by_seat[seat as usize]
    }
    pub fn discards_after_riichi(&self, seat: i32) -> i32 {
        self.post_riichi_discard_counts_by_seat[seat as usize]
    }
    pub fn post_riichi_tsumogiri_count(&self, seat: i32) -> i32 {
        self.post_riichi_tsumogiri_counts_by_seat[seat as usize]
    }
    pub fn riichi_declaration_sequence(&self, seat: i32) -> i32 {
        self.riichi_declaration_sequence_by_seat[seat as usize]
    }

    pub(crate) fn reset(&mut self) {
        *self = RoundPublicStateIndex::default();
    }
    pub(crate) fn add_dora_indicator_visibility(&mut self, indicator_tile_type: i32) {
        self.visible_tile_counts[indicator_tile_type as usize] += 1;
    }
    pub(crate) fn remove_dora_indicator_visibility(&mut self, indicator_tile_type: i32) {
        self.visible_tile_counts[indicator_tile_type as usize] -= 1;
    }
    pub(crate) fn add_discard(&mut self, seat: i32, log: &PublicEventLog, event: i32) -> Res<()> {
        let s = seat as usize;
        let tile_type = log.tile(event)?;
        self.river_discard_counts_by_seat[s][tile_type as usize] += 1;
        self.river_discard_totals_by_seat[s] += 1;
        self.river_tile_type_masks_by_seat[s] |= 1u64 << tile_type;
        self.visible_tile_counts[tile_type as usize] += 1;
        self.total_discard_count += 1;
        if log.aka(event)? {
            self.visible_discard_or_meld_aka_mask = aka::include_tile(self.visible_discard_or_meld_aka_mask, tile_type)?;
        }
        if self.riichi_declaration_index_by_seat[s] < 0 && log.riichi(event)? {
            self.riichi_declaration_index_by_seat[s] = self.river_discard_totals_by_seat[s] - 1;
            self.riichi_declaration_sequence_by_seat[s] = log.sequence(event)?;
        } else if self.riichi_declaration_index_by_seat[s] >= 0 {
            self.post_riichi_discard_counts_by_seat[s] += 1;
            if log.tsumogiri(event)? {
                self.post_riichi_tsumogiri_counts_by_seat[s] += 1;
            }
        }
        let bit = 1u64 << tile_type;
        for riichi_seat in 0..4 {
            if self.riichi_by_seat[riichi_seat] {
                self.riichi_genbutsu_tile_type_masks_by_seat[riichi_seat] |= bit;
            }
        }
        Ok(())
    }
    pub(crate) fn mark_discard_called(&mut self, log: &PublicEventLog, event: i32) -> Res<()> {
        self.visible_tile_counts[log.tile(event)? as usize] -= 1;
        Ok(())
    }
    pub(crate) fn add_meld(&mut self, seat: i32, meld: &Meld) -> Res<()> {
        for i in 0..meld.size() {
            self.visible_tile_counts[meld.tile_at(i)? as usize] += 1;
        }
        if meld.contains_aka_tile() {
            self.visible_discard_or_meld_aka_mask = aka::include_tile(self.visible_discard_or_meld_aka_mask, meld.aka_tile_type())?;
        }
        if meld.is_kan() {
            self.kan_counts_by_seat[seat as usize] += 1;
            self.total_kan_count += 1;
        }
        Ok(())
    }
    pub(crate) fn replace_pon_with_kakan(&mut self, seat: i32, kakan: &Meld) -> Res<()> {
        self.visible_tile_counts[kakan.base_tile_type() as usize] += 1;
        if kakan.added_tile_is_aka() {
            self.visible_discard_or_meld_aka_mask = aka::include_tile(self.visible_discard_or_meld_aka_mask, kakan.base_tile_type())?;
        }
        self.kan_counts_by_seat[seat as usize] += 1;
        self.total_kan_count += 1;
        Ok(())
    }
    pub(crate) fn set_riichi(&mut self, seat: i32, riichi: bool) {
        let s = seat as usize;
        self.riichi_by_seat[s] = riichi;
        self.riichi_genbutsu_tile_type_masks_by_seat[s] = if riichi { self.river_tile_type_masks_by_seat[s] } else { 0 };
    }
}
