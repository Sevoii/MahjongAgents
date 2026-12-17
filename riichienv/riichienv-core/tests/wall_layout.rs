// SPDX-License-Identifier: Apache-2.0
//! The wall layout and its bijection to the 136-permutation.

use riichienv_core::rule::GameRule;
use riichienv_core::state::GameState;
use riichienv_core::state::wall::{WallLayout, round_wall};

#[test]
fn layout_round_trips_and_has_the_documented_positions() {
    for seed in 0..1000u64 {
        let w = round_wall(seed, 0, 1, 0);
        let layout = WallLayout::from_permutation(&w).unwrap();
        assert_eq!(layout.to_permutation().unwrap(), w);
        assert_eq!(layout.live, &w[52..122]);
        assert_eq!(layout.rinshan, [w[135], w[134], w[133], w[132]]);
        assert_eq!(layout.dora_ind, [w[131], w[129], w[127], w[125], w[123]]);
        assert_eq!(layout.ura_ind, [w[130], w[128], w[126], w[124], w[122]]);
        assert_eq!(layout.haipai[1][..4], w[4..8]);
        assert_eq!(layout.haipai[2][4..8], w[16 + 8..16 + 12]);
        assert_eq!(layout.haipai[3][12], w[51]);
    }
    let mut dup = round_wall(1, 0, 1, 0);
    dup[5] = dup[6];
    assert!(WallLayout::from_permutation(&dup).is_err());
    assert!(WallLayout::from_permutation(&dup[..135]).is_err());
}

#[test]
fn engine_deals_and_draws_as_the_layout_says() {
    let w = round_wall(9, 0, 3, 0);
    let layout = WallLayout::from_permutation(&w).unwrap();
    let mut s = GameState::new(0, false, None, 0, GameRule::default());
    s._initialize_round(2, 0, 0, 0, Some(w), None);
    for j in 0..4 {
        let seat = (2 + j) % 4;
        let mut expect = layout.haipai[j].to_vec();
        if seat == 2 {
            expect.push(layout.live[0]);
        }
        expect.sort();
        let mut hand = s.players[seat].hand.clone();
        hand.sort();
        assert_eq!(hand, expect);
    }
    assert_eq!(s.wall.dora_indicators, [layout.dora_ind[0]]);
    assert_eq!(s.wall.layout.as_ref(), Some(&layout));
    // The next draw is live[1].
    s._deal_next();
    assert_eq!(s.drawn_tile, Some(layout.live[1]));
}
