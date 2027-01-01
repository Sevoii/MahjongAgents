// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `prism/core/AgariOrder.java` (v4.0): a win that ends the game in first place is the best move there is, and a tsumo
//! that ends it in last place the worst. The policy puts the win's value at that end of the list whatever the network says.
use super::facts::{finishes, settle_into, TileCounts};
use super::schema::{SEATS, V4};
use super::waits::WinFacts;
use crate::engine::SettlementAssumption;
use crate::engine::projection::rank_by_score_then_seat;
use crate::observe::{EventRecord, Observation};
use crate::scoring::score_math::{base_points, decode_fu_code};
use crate::tile::{self, NUM_TILE_TYPES, TILES_PER_TYPE};

type Res<T> = Result<T, String>;

pub const BEST: f32 = 1.0;
pub const WORST: f32 = -1.0;

/// The legal action that is a win and its verdict, if its place in the order is certain. `wins`: scratch.
pub fn verdict(o: &Observation, tiles: &TileCounts, wins: &mut WinFacts) -> Res<Option<(usize, f32)>> {
    if o.wins() == 0 {
        return Ok(None);
    }
    let Some(verdict) = certain(o, tiles, wins)? else { return Ok(None) };
    for action in 0..o.legal_actions() {
        if o.win_of(action)? >= 0 {
            return Ok(Some((action as usize, verdict)));
        }
    }
    Err("a win without its action".into())
}

fn certain(o: &Observation, tiles: &TileCounts, wins: &mut WinFacts) -> Res<Option<f32>> {
    let (kyoku, dealer, observer) = (o.kyoku()?, o.absolute_seat(o.dealer()?)? as usize, o.observer()? as usize);
    let tsumo = o.win_settlement(0)? == SettlementAssumption::ExactTsumo;
    let judge = |points: &[i32; SEATS]| {
        if !finishes(kyoku, dealer, observer, points) {
            return None;
        }
        match rank_by_score_then_seat(points)[observer] {
            0 => Some(BEST),
            rank if tsumo && rank == SEATS as i32 - 1 => Some(WORST),
            _ => None,
        }
    };
    let indicators = o.win_ura_indicators(0)? as usize;
    if !o.win_ura_eligible(0)? || o.win_yakuman(0)? > 0 || indicators == 0 {
        wins.load::<V4>(o, 0)?;
        return Ok(judge(wins.absolute()));
    }
    let (han, fu) = (o.win_han(0)?, decode_fu_code(o.win_fu_code(0)?)?);
    let from = if tsumo { observer } else { o.absolute_seat(o.last_event_seat()?)? as usize };
    let mut verdict = None;
    let mut counts = ura_counts(o, tiles, tsumo, indicators)?;
    while counts != 0 {
        let ura = counts.trailing_zeros() as i32;
        counts &= counts - 1;
        let mut points = settle_into(base_points(han + ura, fu, 0)?, observer, from, dealer, o.honba()?, o.kyotaku()?)?;
        for seat in 0..SEATS as i32 {
            points[o.absolute_seat(seat)? as usize] += o.score(seat)?;
        }
        let next = judge(&points);
        if next.is_none() || verdict.is_some() && next != verdict {
            return Ok(None);
        }
        verdict = next;
    }
    Ok(verdict)
}

/// Every number of ura dora the win can turn out to have, as bits.
fn ura_counts(o: &Observation, tiles: &TileCounts, tsumo: bool, indicators: usize) -> Res<u32> {
    let mut owned = [0; NUM_TILE_TYPES];
    o.hand_counts(&mut owned)?;
    for e in 0..o.events() {
        // (a riichi hand has no melds but ankans)
        if let EventRecord::Meld { author: 0, meld } = o.read_event(e)? {
            owned[meld.base_tile_type() as usize] += TILES_PER_TYPE as i32;
        }
    }
    if !tsumo {
        owned[o.last_event_tile()? as usize] += 1;
    }
    // unseen tiles by how many dora one of them as indicator is worth
    let mut unseen = [0usize; TILES_PER_TYPE + 1];
    for t in 0..NUM_TILE_TYPES as i32 {
        unseen[owned[tile::dora_from(t) as usize] as usize] += tiles.unseen(t) as usize;
    }
    let mut counts = vec![0u32; indicators + 1];
    counts[0] = 1;
    for (ura, &left) in unseen.iter().enumerate() {
        for drawn in (1..=indicators).rev() {
            for n in 1..=drawn.min(left) {
                counts[drawn] |= counts[drawn - n] << (n * ura);
            }
        }
    }
    Ok(counts[indicators])
}
