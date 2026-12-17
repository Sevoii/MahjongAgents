// SPDX-License-Identifier: Apache-2.0
//! Deterministic per-round seeding.

mod common;

use common::scripted_step;
use riichienv_core::rule::{GameRule, SeedMode};
use riichienv_core::state::GameState;
use riichienv_core::state::wall::round_wall;

fn digest(w: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(w))
}

#[test]
fn round_wall_golden_vectors() {
    let cases = [
        (
            (0, 0, 1, 0),
            [33, 123, 50, 46, 57, 79, 109, 5],
            "5c2a69bd9e500871a0496077c4a32c60219ec96d4036246fd448500a11e02814",
        ),
        (
            (42, 1, 3, 2),
            [108, 97, 82, 11, 0, 53, 84, 100],
            "cafad0f0d0cdb84d3818d6dc7dec8e5f83a924e66fb64c0ed1c0b74138a429e6",
        ),
        (
            (u64::MAX, 0, 4, 5),
            [53, 19, 97, 21, 72, 90, 25, 16],
            "dfa46023c39135ec259ec47397eff4c3cdea3c97d079b568c4319d0a660033d4",
        ),
    ];
    for ((seed, wind, kyoku, honba), head, hash) in cases {
        let w = round_wall(seed, wind, kyoku, honba);
        assert_eq!(&w[..8], &head);
        assert_eq!(digest(&w), hash);
    }
}

/// What a round was dealt: every hand, and the first dora indicator.
fn deal(s: &GameState) -> (Vec<Vec<u8>>, Vec<u8>) {
    let hands = s.players.iter().map(|p| p.hand.clone()).collect();
    (hands, s.wall.dora_indicators.clone())
}

#[test]
fn seeded_rounds_do_not_depend_on_history() {
    let rule = GameRule {
        seed_mode: SeedMode::PerRound,
        ..GameRule::default()
    };
    let mut a = GameState::new(2, false, Some(77), 0, rule);
    let mut b = GameState::new(2, false, Some(77), 0, rule);
    // `a` plays a round out and moves on; `b` jumps straight to the same round.
    let round = |s: &GameState| (s.oya, s.round_wind, s.honba);
    let first = round(&a);
    while round(&a) == first && !a.is_done {
        scripted_step(&mut a);
    }
    assert!(!a.is_done, "a new round started");
    b._initialize_round(a.oya, a.round_wind, a.honba, 0, None, None);
    assert_eq!(deal(&a).1, deal(&b).1);
    // That is the deal of round_wall's wall.
    let mut c = GameState::new(2, false, None, 0, rule);
    c._initialize_round(
        a.oya,
        a.round_wind,
        a.honba,
        0,
        Some(round_wall(77, a.round_wind, a.oya + 1, a.honba)),
        None,
    );
    assert_eq!(deal(&b), deal(&c));
    // reset re-seeds fully.
    b.set_seed(Some(78));
    b.reset();
    b._initialize_round(0, 0, 0, 0, None, None);
    c._initialize_round(0, 0, 0, 0, Some(round_wall(78, 0, 1, 0)), None);
    assert_eq!(deal(&b), deal(&c));
}

#[test]
fn legacy_seed_mode_keeps_the_old_walls_and_reseeds() {
    let rule = GameRule {
        seed_mode: SeedMode::Legacy,
        ..GameRule::default()
    };
    let mut s = GameState::new(2, false, Some(5), 0, rule);
    let first = deal(&s);
    s._initialize_round(1, 0, 0, 0, None, None);
    assert_ne!(first, deal(&s)); // the counter advances
    s.set_seed(Some(5));
    s._initialize_round(0, 0, 0, 0, None, None);
    assert_eq!(first, deal(&s));
    let mut per_round = GameState::new(
        2,
        false,
        Some(5),
        0,
        GameRule {
            seed_mode: SeedMode::PerRound,
            ..GameRule::default()
        },
    );
    per_round._initialize_round(0, 0, 0, 0, None, None);
    assert_ne!(first, deal(&per_round));
}

#[test]
fn legacy_is_the_default_seed_mode() {
    assert_eq!(GameRule::default().seed_mode, SeedMode::Legacy);
    assert_eq!(GameRule::default_mjsoul().seed_mode, SeedMode::Legacy);
}
