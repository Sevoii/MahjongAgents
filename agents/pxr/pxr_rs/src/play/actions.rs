//! The 121 action indices (pxr_mahjong.game.actions) of riichienv's actions: 0..36 discard, 37..73 riichi, 74..107
//! kan of a kind, 108 tsumo, 109 kyushu, 110 pass, 111 ron, 112 daiminkan, 113..118 chi, 119..120 pon.

use riichienv_core::action::{Action, ActionType};
use riichienv_core::state::player::PlayerState;

use crate::rules::shanten::HandShanten;
use crate::rules::tiles::Counts;

pub const N_ACTIONS: usize = 121;
pub const RIICHI0: usize = 37;
const KAN0: usize = 74;
const TSUMO: usize = 108;
const KYUSHU: usize = 109;
pub const PASS: usize = 110;
const RON: usize = 111;
const DAIMINKAN: usize = 112;
const CHI0: usize = 113;
const PON0: usize = 119;

/// riichienv's ids of the red 5m / 5p / 5s.
pub const RED_IDS: [u8; 3] = [16, 52, 88];

/// Which red five a 136 id is.
#[inline]
pub fn red_of(id: u8) -> Option<usize> {
    RED_IDS.iter().position(|&r| r == id)
}

/// The 37-slot index of a 136 id.
#[inline]
pub fn slot_of(id: u8) -> usize {
    red_of(id).map_or(usize::from(id / 4), |i| 34 + i)
}

fn red_used(a: &Action) -> usize {
    usize::from(a.consume_tiles.iter().any(|&t| red_of(t).is_some()))
}

/// The index of an action other than a riichi.
fn index_of(a: &Action) -> Option<usize> {
    let tile = || a.tile.ok_or(()).ok();
    Some(match a.action_type {
        ActionType::Discard => slot_of(tile()?),
        ActionType::Ankan | ActionType::Kakan => KAN0 + usize::from(tile()? / 4),
        ActionType::Chi => {
            let k = tile()? / 4;
            CHI0 + 2 * a.consume_tiles.iter().filter(|&&x| x / 4 < k).count() + red_used(a)
        }
        ActionType::Pon => PON0 + red_used(a),
        ActionType::Tsumo => TSUMO,
        ActionType::KyushuKyuhai => KYUSHU,
        ActionType::Pass => PASS,
        ActionType::Ron => RON,
        ActionType::Daiminkan => DAIMINKAN,
        ActionType::Riichi | ActionType::Kita => return None,
    })
}

/// Copies per kind of 136 ids.
pub fn counts_of(ids: &[u8]) -> Counts {
    let mut c = [0u8; 34];
    ids.iter().for_each(|&t| c[usize::from(t / 4)] += 1);
    c
}

/// The legal discard slots (bit s) after which the seat is tenpai, as yamawake's `is_tenpai` has it: a wait on the fifth copy of a kind held four
/// times in the hand is none, one on a kind whose copies are partly in the seat's melds is.
fn riichi_slots(hand: &[u8], melds: usize, legal: &[Action]) -> u64 {
    let hand = counts_of(hand);
    let (mut out, mut seen) = (0u64, 0u64);
    let tiles = legal
        .iter()
        .filter(|a| a.action_type == ActionType::Discard)
        .filter_map(|a| a.tile);
    for t in tiles {
        let (s, k) = (slot_of(t), usize::from(t / 4));
        if seen >> s & 1 != 0 {
            continue;
        }
        seen |= 1 << s;
        let mut h = hand;
        h[k] -= 1;
        let hs = HandShanten::new(&h, 4 - melds);
        if hs.shanten() != 0 {
            continue;
        }
        let open = (0..34).filter(|&w| h[w] < 4).fold(0u64, |m, w| m | 1 << w);
        if hs.lowering_draws(open) != 0 {
            out |= 1 << s;
        }
    }
    out
}

/// The legal actions as a mask (bit i of index i).
///
/// # Errors
/// An action the index space has no place for.
pub fn mask_of(p: &PlayerState, legal: &[Action]) -> Result<u128, String> {
    mask_for(&p.hand, p.melds.len(), legal)
}

/// `mask_of` for a seat with the tiles `hand` (136 ids) and `melds` melds.
///
/// # Errors
/// As `mask_of`.
pub fn mask_for(hand: &[u8], melds: usize, legal: &[Action]) -> Result<u128, String> {
    let mut m = 0u128;
    for a in legal {
        if a.action_type == ActionType::Riichi {
            m |= u128::from(riichi_slots(hand, melds, legal)) << RIICHI0;
        } else {
            m |= 1 << index_of(a).ok_or_else(|| format!("no action index for {a:?}"))?;
        }
    }
    Ok(m)
}

/// The legal discard of a slot, the drawn copy first.
pub fn discard_of(legal: &[Action], slot: usize, drawn: Option<u8>) -> Option<&Action> {
    discard_at(legal, slot, drawn).map(|k| &legal[k])
}

/// `discard_of`'s place in `legal`.
pub fn discard_at(legal: &[Action], slot: usize, drawn: Option<u8>) -> Option<usize> {
    let picks = || {
        legal.iter().enumerate().filter(move |(_, a)| {
            a.action_type == ActionType::Discard && a.tile.is_some_and(|t| slot_of(t) == slot)
        })
    };
    let k = picks().find(|(_, a)| a.tile == drawn).or_else(|| picks().next());
    k.map(|(k, _)| k)
}

/// The engine's action of index i and, for a riichi, the slot of the discard to play next.
///
/// # Errors
/// Index i is not legal.
pub fn env_action(
    legal: &[Action],
    i: usize,
    drawn: Option<u8>,
) -> Result<(Action, Option<u8>), String> {
    pick(legal, i, drawn).map(|(k, then)| (legal[k].clone(), then))
}

/// `env_action`'s place in `legal`.
///
/// # Errors
/// As `env_action`.
pub fn pick(legal: &[Action], i: usize, drawn: Option<u8>) -> Result<(usize, Option<u8>), String> {
    let found = match i {
        0..RIICHI0 => discard_at(legal, i, drawn),
        RIICHI0..KAN0 => legal.iter().position(|a| a.action_type == ActionType::Riichi),
        _ => legal.iter().position(|a| index_of(a) == Some(i)),
    };
    let k = found.ok_or_else(|| format!("action {i} is not legal here: {legal:?}"))?;
    Ok((k, (RIICHI0..KAN0).contains(&i).then(|| (i - RIICHI0) as u8)))
}

/// What a seat plays without a choice, as its place in `legal`, else the mask of its legal actions (the order of
/// PxrPlayer.act_batch): the discard of slot `riichi` after its riichi declaration, its only legal action, or the one
/// index of the mask (none: the first action).  `hand`, `melds`: the seat's tiles (136 ids) and its melds; `drawn`:
/// the tile it has just drawn.
///
/// # Errors
/// An action the index space has no place for.
pub fn forced(
    legal: &[Action],
    riichi: Option<u8>,
    drawn: Option<u8>,
    hand: &[u8],
    melds: usize,
) -> Result<Result<usize, u128>, String> {
    if let Some(slot) = riichi
        && let Some(k) = discard_at(legal, usize::from(slot), drawn)
    {
        return Ok(Ok(k));
    }
    if let [a] = legal
        && a.action_type != ActionType::Riichi
    {
        return Ok(Ok(0));
    }
    let mask = mask_for(hand, melds, legal)?;
    Ok(match mask.count_ones() {
        0 => Ok(0),
        1 => Ok(pick(legal, mask.trailing_zeros() as usize, drawn)?.0),
        _ => Err(mask),
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use riichienv_core::action::Phase;
    use riichienv_core::rule::GameRule;
    use riichienv_core::state::GameState;
    use riichienv_core::state::legal_actions::GameStateLegalActions;
    use riichienv_core::types::{Meld, MeldType};

    use super::*;

    fn act(t: ActionType, tile: Option<u8>, used: &[u8]) -> Action {
        Action::new(t, tile, used.to_vec(), Some(0))
    }

    #[test]
    fn indices() {
        let i = |t, tile, used: &[u8]| index_of(&act(t, tile, used)).unwrap();
        assert_eq!(i(ActionType::Discard, Some(16), &[]), 34);
        assert_eq!(i(ActionType::Discard, Some(17), &[]), 4);
        assert_eq!(i(ActionType::Ankan, Some(88), &[88, 89, 90, 91]), KAN0 + 22);
        assert_eq!(i(ActionType::Chi, Some(12), &[16, 20]), CHI0 + 1); // 4m with the red 5m and 6m
        assert_eq!(i(ActionType::Chi, Some(12), &[4, 8]), CHI0 + 4); // 4m with 2m 3m
        assert_eq!(i(ActionType::Pon, Some(17), &[16, 18]), PON0 + 1);
        assert_eq!(index_of(&act(ActionType::Riichi, None, &[])), None);
    }

    #[test]
    fn the_drawn_copy_is_discarded_first() {
        let legal = [
            act(ActionType::Discard, Some(17), &[]),
            act(ActionType::Discard, Some(18), &[]),
        ];
        assert_eq!(discard_of(&legal, 4, Some(18)).unwrap().tile, Some(18));
        assert_eq!(discard_of(&legal, 4, Some(40)).unwrap().tile, Some(17));
        assert!(discard_of(&legal, 34, None).is_none());
        assert!(env_action(&legal, 5, None).is_err());
    }

    /// Seat 0 to act with `hand`, the tile drawn last, and an ankan of `kan` (136 ids).
    fn to_act(hand: &[u8], kan: Option<u8>) -> GameState {
        let mut st = GameState::new(2, false, Some(1), 0, GameRule::default_tenhou());
        st._initialize_round(0, 0, 0, 0, None, Some(vec![25000; 4]));
        st.players[0].hand = hand.to_vec();
        st.players[0].melds = kan
            .map(|k| {
                Meld::new(
                    MeldType::Ankan,
                    (4 * k..4 * k + 4).collect(),
                    false,
                    -1,
                    None,
                )
            })
            .into_iter()
            .collect();
        st.drawn_tile = hand.last().copied();
        st.current_player = 0;
        st.phase = Phase::WaitAct;
        st.active_players = vec![0];
        st.needs_tsumo = false;
        st
    }

    /// The slots are those of the discards that yamawake allows after the declaration, also where the only wait is on a
    /// kind that the seat has used up.
    #[test]
    fn riichi_slots_are_the_engines() {
        for (hand, kan, want) in [
            // 1111m 234p 567p 789s E: the East tanki; without the East only a fifth 1m, which is no wait
            (
                &[0, 1, 2, 3, 40, 44, 48, 52, 56, 60, 96, 100, 104, 108][..],
                None,
                vec![0],
            ),
            // 678m 345p 89p 33s E with an ankan of 7p: its penchan is a wait
            (
                &[20, 24, 28, 40, 44, 48, 64, 68, 96, 97, 108][..],
                Some(15),
                vec![27],
            ),
            // 123m 456m 789m 123p E S: either tanki
            (
                &[0, 4, 8, 12, 17, 20, 24, 28, 32, 36, 40, 44, 108, 112][..],
                None,
                vec![27, 28],
            ),
        ] {
            let mut st = to_act(hand, kan);
            let legal = st._get_legal_actions_internal(0);
            assert!(legal.iter().any(|a| a.action_type == ActionType::Riichi));
            let got: Vec<usize> = (0..37)
                .filter(|s| riichi_slots(&st.players[0].hand, st.players[0].melds.len(), &legal) >> s & 1 != 0)
                .collect();
            st.step(&HashMap::from([(0, act(ActionType::Riichi, None, &[]))]));
            let mut after: Vec<usize> = st
                ._get_legal_actions_internal(0)
                .iter()
                .filter_map(|a| a.tile.map(slot_of))
                .collect();
            after.sort_unstable();
            after.dedup();
            assert_eq!((&got, &after), (&want, &want));
        }
    }
}
