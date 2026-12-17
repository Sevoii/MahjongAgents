// SPDX-License-Identifier: Apache-2.0
//! Round results: one per round, kept after the game is over, consistent with the log.

mod common;

use common::{parse, play_out};
use riichienv_core::rule::{GameRule, SeedMode};
use riichienv_core::state::GameState;

fn rule() -> GameRule {
    GameRule {
        seed_mode: SeedMode::PerRound,
        ..GameRule::default()
    }
}

#[test]
fn every_round_of_a_game_has_a_result() {
    let mut wins = 0;
    let mut draws = 0;
    for seed in 0..40u64 {
        let mut s = GameState::new(2, false, Some(seed), 0, rule());
        play_out(&mut s);
        let log = parse(&s.mjai_log);
        let ends = log.iter().filter(|e| e["type"] == "end_kyoku").count();
        assert_eq!(s.round_results.len(), ends, "seed {seed}");

        let mut scores = s.round_results[0].scores_start;
        for (i, r) in s.round_results.iter().enumerate() {
            assert_eq!(r.index as usize, i);
            assert_eq!(r.scores_start, scores);
            scores = r.scores_end;
            for seat in 0..4 {
                assert_eq!(r.deltas[seat], r.scores_end[seat] - r.scores_start[seat]);
            }
            // What leaves the players goes onto the table, and the winner takes it off.
            assert_eq!(
                r.deltas.iter().sum::<i32>(),
                -1000 * (r.riichi_sticks_end as i32 - r.riichi_sticks_start as i32)
            );
            assert_eq!(r.is_win(), r.draw.is_none());
            wins += r.wins.len();
            draws += r.draw.is_some() as usize;
            for w in &r.wins {
                assert_eq!(w.yaku.iter().map(|y| y.han).sum::<u32>(), w.han);
                assert_eq!(w.deltas.iter().sum::<i32>(), 1000 * w.riichi_sticks as i32);
            }
        }
        let last = s.round_results.last().unwrap();
        let mut finals = last.scores_end;
        if let Some((seat, points)) = last.pot_award {
            finals[seat as usize] += points;
        }
        let actual: Vec<i32> = s.players.iter().map(|p| p.score).collect();
        assert_eq!(finals.to_vec(), actual, "seed {seed}");
    }
    assert!(wins > 20 && draws > 20, "{wins} wins, {draws} draws");
}

#[test]
fn results_are_cleared_by_reset_only() {
    let mut s = GameState::new(0, false, Some(5), 0, rule());
    play_out(&mut s);
    assert_eq!(s.round_results.len(), 1);
    // The round is over and its result is still there.
    assert!(s.is_done && s.round_results[0].index == 0);
    s.reset();
    assert!(s.round_results.is_empty());
}
