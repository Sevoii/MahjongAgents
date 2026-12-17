// SPDX-License-Identifier: Apache-2.0
//! The stable draw wall: each seat draws from its own queue.

mod common;

use std::collections::HashMap;

use common::{parse, play_out, scripted_step};
use riichienv_core::action::{Action, ActionType, Phase};
use riichienv_core::parser::tid_to_mjai;
use riichienv_core::rule::{GameRule, SeedMode};
use riichienv_core::state::GameState;
use riichienv_core::state::legal_actions::GameStateLegalActions;
use riichienv_core::state::wall::{StableWall, WallLayout, round_wall};
use serde_json::Value;

fn rule(stable: bool) -> GameRule {
    GameRule {
        seed_mode: SeedMode::PerRound,
        stable_wall: stable,
        ..GameRule::default()
    }
}

/// How a scripted player behaves. Nobody ever wins, riichis or aborts, so a round ends by
/// exhaustive draw (or four kans).
#[derive(Clone, Copy)]
struct Style {
    /// Declare ankan / kakan when possible.
    kan: bool,
    /// This seat pons (and daiminkans) whatever it can.
    pon_seat: Option<u8>,
    /// Everybody chis whatever they can.
    chi_all: bool,
}

const NO_CALLS: Style = Style {
    kan: false,
    pon_seat: None,
    chi_all: false,
};

fn step_styled(s: &mut GameState, style: Style) {
    let mut actions: HashMap<u8, Action> = HashMap::new();
    match s.phase {
        Phase::WaitAct => {
            let pid = s.current_player;
            let legals = s._get_legal_actions_internal(pid);
            let kan = style
                .kan
                .then(|| {
                    legals
                        .iter()
                        .find(|a| matches!(a.action_type, ActionType::Ankan | ActionType::Kakan))
                })
                .flatten();
            let pick = kan.or_else(|| legals.iter().find(|a| a.action_type == ActionType::Discard));
            actions.insert(pid, pick.expect("a discard is always legal").clone());
        }
        Phase::WaitResponse => {
            for &pid in &s.active_players {
                let legals = s._get_legal_actions_internal(pid);
                let want = |t: ActionType| legals.iter().find(|a| a.action_type == t);
                let pick = if style.pon_seat == Some(pid) {
                    want(ActionType::Daiminkan).or_else(|| want(ActionType::Pon))
                } else if style.chi_all {
                    want(ActionType::Chi)
                } else {
                    None
                };
                if let Some(a) = pick {
                    actions.insert(pid, a.clone());
                }
            }
        }
    }
    s.step(&actions);
    assert!(s.last_error.is_none(), "{:?}", s.last_error);
}

fn play_styled(s: &mut GameState, style: Style) {
    let mut guard = 0;
    while !s.is_done {
        step_styled(s, style);
        guard += 1;
        assert!(guard < 3000);
    }
}

fn new_game(seed: u64, stable: bool) -> GameState {
    GameState::new(0, false, Some(seed), 0, rule(stable))
}

/// Live-wall draws of each seat (in the order drawn), rinshan draws left out.
fn live_draws(log: &[Value]) -> [Vec<String>; 4] {
    let mut out: [Vec<String>; 4] = Default::default();
    let mut after_kan = false;
    for e in log {
        match e["type"].as_str().unwrap() {
            "tsumo" => {
                if !after_kan {
                    out[e["actor"].as_u64().unwrap() as usize]
                        .push(e["pai"].as_str().unwrap().to_string());
                }
                after_kan = false;
            }
            "dahai" => after_kan = false,
            "ankan" | "kakan" | "daiminkan" => after_kan = true,
            _ => {}
        }
    }
    out
}

fn count(log: &[Value], ty: &str) -> usize {
    log.iter().filter(|e| e["type"] == ty).count()
}

fn kans(log: &[Value]) -> usize {
    count(log, "ankan") + count(log, "kakan") + count(log, "daiminkan")
}

fn names(v: &[u8]) -> Vec<String> {
    v.iter().map(|&t| tid_to_mjai(t)).collect()
}

#[test]
fn queue_split_follows_the_plain_draw_order() {
    let live: Vec<u8> = (0..70).collect();
    for oya in 0..4u8 {
        let st = StableWall::new(oya, &live);
        for d in 0..70usize {
            let seat = (oya as usize + d % 4) % 4;
            assert_eq!(st.queues[seat][d / 4], d as u8);
        }
        assert_eq!(st.queues[oya as usize].len(), 18);
        assert_eq!(st.queues[(oya as usize + 1) % 4].len(), 18);
        assert_eq!(st.queues[(oya as usize + 2) % 4].len(), 17);
        assert_eq!(st.queues[(oya as usize + 3) % 4].len(), 17);
        assert_eq!(st.remaining(), 70);
    }
}

#[test]
fn overflow_and_kan_rules() {
    let live: Vec<u8> = (0..70).collect();
    // oya 0: seat 0 owns d = 0,4,..,68; seat 1 owns 1,5,..,69.
    let mut st = StableWall::new(0, &live);
    for _ in 0..18 {
        st.draw(0).unwrap();
    }
    assert!(st.queues[0].is_empty());
    // Seat 0 is out: it takes the back of the longest other queue, seat 1 (18 tiles).
    assert_eq!(st.draw(0), Some(69));
    // Seats 1, 2, 3 now hold 17 each: a tie goes to the first after seat 0, seat 1.
    assert_eq!(st.draw(0), Some(65));
    // Seat 1 has 16, seats 2 and 3 have 17: seat 2 is first of those after seat 0.
    assert_eq!(st.draw(0), Some(66));
    // Seat 3 alone has 17.
    assert_eq!(st.draw(0), Some(67));
    assert_eq!(st.queues[1].len(), 16);
    assert_eq!(st.queues[2].len(), 16);
    assert_eq!(st.queues[3].len(), 16);
    // From seat 2 the first of equals is seat 3, then seat 0 (empty), then seat 1.
    st.queues[2].clear();
    assert_eq!(st.draw(2), Some(63));
    // Kans take the tails of the seats at offsets 1, 0, 3, 2 from oya (here: 1, 0, 3, 2).
    let mut st = StableWall::new(0, &live);
    assert_eq!(st.kan(), Some(69));
    assert_eq!(st.kan(), Some(68));
    assert_eq!(st.kan(), Some(67));
    assert_eq!(st.kan(), Some(66));
    assert_eq!(st.remaining(), 66);
    assert_eq!(st.unreachable, vec![69, 68, 67, 66]);
    // With oya 2 the order is seats 3, 2, 1, 0.
    let mut st = StableWall::new(2, &live);
    let got: Vec<u8> = (0..4).map(|_| st.kan().unwrap()).collect();
    assert_eq!(got, vec![69, 68, 67, 66]);
    // An empty queue is skipped.
    let mut st = StableWall::new(0, &live);
    while st.queues[1].pop_back().is_some() {}
    assert_eq!(st.kan(), Some(68));
}

/// Without calls the stable wall is the plain wall, kans included.
#[test]
fn no_calls_equals_the_plain_engine() {
    let mut with_kans = 0;
    for seed in 0..60u64 {
        for kan in [false, true] {
            let style = Style { kan, ..NO_CALLS };
            let mut plain = new_game(seed, false);
            let mut stable = new_game(seed, true);
            play_styled(&mut plain, style);
            play_styled(&mut stable, style);
            assert_eq!(plain.mjai_log, stable.mjai_log, "seed {seed} kan {kan}");
            with_kans += kans(&parse(&stable.mjai_log)).min(1);
        }
    }
    assert!(with_kans > 3, "the kan games should contain kans");
}

/// A seat's draws are the front of its queue, whatever the others do.
#[test]
fn calls_do_not_shift_other_seats_draws() {
    let mut pons_seen = 0;
    let mut overflow_games = 0;
    for seed in 0..80u64 {
        let layout = new_game(seed, true).wall.layout.clone().unwrap();
        let oya = new_game(seed, true).oya as usize;
        let queues: Vec<Vec<String>> = (0..4)
            .map(|s| {
                let off = (s + 4 - oya) % 4;
                names(
                    &layout
                        .live
                        .iter()
                        .skip(off)
                        .step_by(4)
                        .copied()
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let mut base = new_game(seed, true);
        play_styled(&mut base, NO_CALLS);
        let base_draws = live_draws(&parse(&base.mjai_log));
        for (s, q) in queues.iter().enumerate() {
            assert_eq!(&base_draws[s], q, "seed {seed} seat {s}");
        }
        for style in [
            Style {
                pon_seat: Some(1),
                ..NO_CALLS
            },
            Style {
                chi_all: true,
                pon_seat: Some(3),
                ..NO_CALLS
            },
            Style {
                kan: true,
                chi_all: true,
                pon_seat: Some(2),
            },
        ] {
            let mut g = new_game(seed, true);
            play_styled(&mut g, style);
            let log = parse(&g.mjai_log);
            let draws = live_draws(&log);
            pons_seen += count(&log, "pon") + count(&log, "chi");
            let total: usize = draws.iter().map(Vec::len).sum();
            assert_eq!(total, 70 - kans(&log), "seed {seed}");
            let mut any_overflow = false;
            let overflow: usize = (0..4)
                .map(|s| draws[s].len().saturating_sub(queues[s].len()))
                .sum();
            for s in 0..4 {
                // Others only ever take from the back, and at most `overflow + kans` tiles.
                let safe = queues[s]
                    .len()
                    .saturating_sub(overflow + kans(&log))
                    .min(draws[s].len());
                assert_eq!(draws[s][..safe], queues[s][..safe], "seed {seed} seat {s}");
                any_overflow |= draws[s].len() > queues[s].len();
            }
            overflow_games += any_overflow as usize;
        }
    }
    assert!(pons_seen > 100, "calls must actually happen: {pons_seen}");
    assert!(overflow_games > 0, "overflow should be exercised");
}

#[test]
fn tiles_are_conserved_and_the_round_ends_on_time() {
    let style = Style {
        kan: true,
        chi_all: true,
        pon_seat: Some(1),
    };
    for seed in 0..60u64 {
        let mut g = new_game(seed, true);
        let live0 = names(&g.wall.layout.clone().unwrap().live);
        let mut guard = 0;
        while !g.is_done {
            // Before the round is over: queues + unreachable + drawn = the live wall.
            let st = g.wall.stable.as_ref().unwrap();
            assert_eq!(st.remaining(), g.wall.drawable_count as usize);
            let log = parse(&g.mjai_log);
            let drawn: usize = live_draws(&log).iter().map(Vec::len).sum();
            assert_eq!(drawn + st.remaining() + st.unreachable.len(), 70);
            let r = g.remaining_wall();
            assert_eq!(r.live.len(), 70 - drawn);
            step_styled(&mut g, style);
            guard += 1;
            assert!(guard < 3000);
        }
        let log = parse(&g.mjai_log);
        let st = g.wall.stable.as_ref().unwrap();
        let mut all: Vec<String> = live_draws(&log).into_iter().flatten().collect();
        all.extend(names(
            &st.queues.iter().flatten().copied().collect::<Vec<_>>(),
        ));
        all.extend(names(&st.unreachable));
        all.sort();
        let mut want = live0.clone();
        want.sort();
        assert_eq!(all, want, "seed {seed}");

        let k = kans(&log);
        let drawn: usize = live_draws(&log).iter().map(Vec::len).sum();
        let ended = log
            .iter()
            .rev()
            .find(|e| e["type"] == "ryukyoku")
            .map(|e| e["reason"].as_str().unwrap_or("").to_string());
        match ended.as_deref() {
            Some("exhaustive_draw") | Some("fanpai") | Some("") | None => {
                // Exhaustive draw: the last live draw is the one that empties the wall.
                if k < 4 {
                    assert_eq!(drawn, 70 - k, "seed {seed}");
                    assert_eq!(g.wall.drawable_count, 0);
                }
            }
            Some(_) => {}
        }
    }
}

#[test]
fn flag_off_is_unchanged() {
    for seed in 0..20u64 {
        let mut a = new_game(seed, false);
        let mut b = GameState::new(
            0,
            false,
            Some(seed),
            0,
            GameRule {
                seed_mode: SeedMode::PerRound,
                ..GameRule::default()
            },
        );
        assert!(a.wall.stable.is_none());
        play_out(&mut a);
        play_out(&mut b);
        assert_eq!(a.mjai_log, b.mjai_log);
        let snap = new_game(seed, false).oracle_snapshot(None).unwrap();
        assert!(snap.seat_queues.is_none());
    }
}

#[test]
fn oracle_snapshot_shows_the_queues() {
    for seed in 0..20u64 {
        let mut g = new_game(seed, true);
        let mut guard = 0;
        while !g.is_done {
            let snap = g.oracle_snapshot(Some(0)).unwrap();
            let q = snap.seat_queues.clone().unwrap();
            let st = g.wall.stable.as_ref().unwrap();
            assert_eq!(q, st.seat_queues());
            assert_eq!(snap.live_wall.len(), g.wall.drawable_count as usize);
            let mut flat: Vec<u8> = q.iter().flatten().copied().collect();
            let mut live = snap.live_wall.clone();
            flat.sort_unstable();
            live.sort_unstable();
            assert_eq!(flat, live);
            // The seat on turn draws the head of its queue.
            step_styled(
                &mut g,
                Style {
                    kan: true,
                    chi_all: true,
                    pon_seat: Some(2),
                },
            );
            guard += 1;
            assert!(guard < 3000);
        }
    }
}

#[test]
fn resume_under_the_stable_wall_matches_the_original_round() {
    let mut cuts_after_calls = 0;
    for seed in 0..12u64 {
        let w = round_wall(seed, 0, 1, 0);
        let layout = WallLayout::from_permutation(&w).unwrap();
        let mut orig = new_game(1, true);
        orig.start_round(&layout, [25000; 4], 0, 0, 0, 0).unwrap();
        let mut snaps = Vec::new();
        while !orig.is_done {
            snaps.push((orig.mjai_log.len(), orig.remaining_wall()));
            scripted_step(&mut orig);
        }
        let full = parse(&orig.mjai_log);
        for (n, rem) in snaps {
            assert!(rem.seat_queues.is_some());
            cuts_after_calls +=
                (count(&full[..n], "pon") + count(&full[..n], "daiminkan") > 0) as usize;
            let mut s = new_game(1, true);
            s.start_from_events(&full[..n], &rem).unwrap();
            assert_eq!(s.wall.stable, orig_stable_at(&full[..n], seed), "queues");
            assert_eq!(
                &parse(&s.mjai_log)[1..n],
                &full[1..n],
                "seed {seed} cut {n}"
            );
            play_out(&mut s);
            assert_eq!(&parse(&s.mjai_log)[1..], &full[1..], "seed {seed} cut {n}");
        }
    }
    assert!(cuts_after_calls > 20);
}

/// The stable wall state after the first `n` events of the scripted game of `seed`.
fn orig_stable_at(prefix: &[Value], seed: u64) -> Option<StableWall> {
    let w = round_wall(seed, 0, 1, 0);
    let layout = WallLayout::from_permutation(&w).unwrap();
    let mut g = new_game(1, true);
    g.start_round(&layout, [25000; 4], 0, 0, 0, 0).unwrap();
    while g.mjai_log.len() < prefix.len() {
        scripted_step(&mut g);
    }
    g.wall.stable.clone()
}

#[test]
fn resume_rejects_a_mismatch_of_flag_and_queues() {
    let w = round_wall(3, 0, 1, 0);
    let layout = WallLayout::from_permutation(&w).unwrap();
    let mut stable = new_game(1, true);
    stable.start_round(&layout, [25000; 4], 0, 0, 0, 0).unwrap();
    let mut plain = new_game(1, false);
    plain.start_round(&layout, [25000; 4], 0, 0, 0, 0).unwrap();
    let events = parse(&stable.mjai_log);
    let rem_stable = stable.remaining_wall();
    let rem_plain = plain.remaining_wall();
    assert!(
        new_game(1, true)
            .start_from_events(&events, &rem_plain)
            .is_err()
    );
    assert!(
        new_game(1, false)
            .start_from_events(&events, &rem_stable)
            .is_err()
    );
    let mut bad = rem_stable.clone();
    let q = bad.seat_queues.as_mut().unwrap();
    q[0].pop();
    assert!(new_game(1, true).start_from_events(&events, &bad).is_err());
}

#[test]
fn resume_rejects_queues_that_do_not_interleave_to_live() {
    let w = round_wall(5, 0, 1, 0);
    let layout = WallLayout::from_permutation(&w).unwrap();
    let mut orig = new_game(1, true);
    orig.start_round(&layout, [25000; 4], 0, 0, 0, 0).unwrap();
    for _ in 0..12 {
        scripted_step(&mut orig);
    }
    let events = parse(&orig.mjai_log);
    let good = orig.remaining_wall();
    let mut ok = new_game(1, true);
    ok.start_from_events(&events, &good).unwrap();

    // Two entries swapped inside one queue: same multiset, wrong order.
    let mut bad = good.clone();
    let q = bad.seat_queues.as_mut().unwrap();
    q[2].swap(0, 1);
    assert_ne!(q[2][0], good.seat_queues.as_ref().unwrap()[2][0]);
    // `live` swapped but not the queues is rejected as well.
    let mut bad_live = good.clone();
    bad_live.live.swap(0, 4);

    let mut target = new_game(1, true);
    let before_log = target.mjai_log.clone();
    let before_wall = target.wall.stable.clone();
    let before_count = target.wall.drawable_count;
    for rem in [&bad, &bad_live] {
        assert!(target.start_from_events(&events, rem).is_err());
        assert_eq!(target.mjai_log, before_log);
        assert_eq!(target.wall.stable, before_wall);
        assert_eq!(target.wall.drawable_count, before_count);
    }
}

#[test]
fn stable_wall_is_four_player_only() {
    let r = rule(true);
    assert!(r.check_players(4).is_ok());
    assert!(r.check_players(3).is_err());
    assert!(rule(false).check_players(3).is_ok());
}
