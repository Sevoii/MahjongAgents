// SPDX-License-Identifier: Apache-2.0
//! The oracle snapshot against the wall layout, and the draws that follow it.

mod common;

use common::{parse, scripted_step};
use riichienv_core::rule::{GameRule, SeedMode};
use riichienv_core::state::GameState;
use riichienv_core::state::wall::WallLayout;

fn rule() -> GameRule {
    GameRule {
        seed_mode: SeedMode::PerRound,
        ..GameRule::default()
    }
}

#[test]
fn snapshot_follows_the_layout_and_the_draws() {
    for seed in 0..20u64 {
        let mut s = GameState::new(0, false, Some(seed), 0, rule());
        let layout: WallLayout = s.wall.layout.clone().unwrap();
        let first = s.oracle_snapshot(Some(1)).unwrap();
        assert_eq!(first.seat, Some(1));
        assert_eq!(first.live_wall, &layout.live[1..]);
        assert_eq!(first.rinshan, layout.rinshan);
        assert_eq!(first.dora_indicators, &layout.dora_ind[..1]);
        assert_eq!(first.unrevealed_dora_indicators, &layout.dora_ind[1..]);
        assert_eq!(first.ura_indicators, layout.ura_ind);

        // Every draw of the round comes out of the first snapshot, in order.
        let mut guard = 0;
        while !s.is_done {
            scripted_step(&mut s);
            guard += 1;
            assert!(guard < 2000);
        }
        let log = parse(&s.mjai_log);
        let mut live = first.live_wall.iter();
        let mut rinshan = first.rinshan.iter();
        let mut after_kan = false;
        for e in log.iter().skip_while(|e| e["type"] != "tsumo").skip(1) {
            match e["type"].as_str().unwrap() {
                "tsumo" => {
                    let t = if after_kan {
                        rinshan.next()
                    } else {
                        live.next()
                    };
                    assert_eq!(
                        e["pai"].as_str().unwrap(),
                        riichienv_core::parser::tid_to_mjai(*t.unwrap())
                    );
                    after_kan = false;
                }
                "dahai" => after_kan = false,
                "ankan" | "kakan" | "daiminkan" => after_kan = true,
                _ => {}
            }
        }
    }
}

#[test]
fn event_mode_has_no_wall_to_show() {
    let mut s = GameState::new(0, false, None, 0, rule());
    s.wall.layout = None;
    assert!(s.oracle_snapshot(None).is_err());
    let mut s = GameState::new(0, false, Some(1), 0, rule());
    assert!(s.oracle_snapshot(Some(4)).is_err());
    s.is_done = true;
    assert!(s.oracle_snapshot(Some(3)).is_ok());
}
