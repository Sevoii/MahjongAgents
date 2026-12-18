// SPDX-License-Identifier: GPL-3.0-or-later
//! Pins the places where riichienv-core's shanten/agari output differs from Epsilon's Java (see the oracle diff and the
//! module comment of `shape/analyzer.rs`). If one of these assertions starts failing, riichienv changed and the
//! corresponding adapter in `epsilon_rs::shape` can shrink.
use riichienv_core::agari::find_divisions;
use riichienv_core::types::Hand;

fn counts(tiles: &[(usize, u8)]) -> [u8; 34] {
    let mut c = [0u8; 34];
    for &(t, n) in tiles {
        c[t] = n;
    }
    c
}

#[test]
fn riichienv_differs_from_epsilon_where_documented() {
    // 1. find_divisions lists a decomposition once per order of its mentsu: 3s x4, 4s x4, 5s x2, 6s x4.
    let h = Hand { counts: counts(&[(20, 4), (21, 4), (22, 2), (23, 4)]) };
    let d = find_divisions(&h);
    let mut keys: Vec<String> = d
        .iter()
        .map(|x| {
            let mut b: Vec<String> = x.body.iter().map(|m| format!("{m:?}")).collect();
            b.sort();
            format!("{}:{b:?}", x.head)
        })
        .collect();
    keys.sort();
    keys.dedup();
    let distinct = keys.len();
    assert!(d.len() > distinct, "expected duplicate decompositions, got {} lines for {distinct} distinct", d.len());
}

// ---------------------------------------------------------------------------------------------------------------
// Slice 2 (scoring): where riichienv-core's `HandEvaluator::calc` / `score::calculate_score` differ from Epsilon.
// Across ~100k random wins (tests/scoring_diff.rs `riichienv_crosscheck_report`) han, fu and the yaku set of every
// non-yakuman win agree. The differences are all in yakuman handling and are pinned here. The Epsilon side is the Rust
// port, which tests/scoring_diff.rs diffs against Java.
mod scoring {
    use epsilon_rs::hand::Hand;
    use epsilon_rs::scoring::*;
    use riichienv_core::hand_evaluator::HandEvaluator;
    use riichienv_core::types::Conditions;

    /// (Epsilon yakuman multiplier or han, riichienv yakuman flag, riichienv han) for a closed hand given as
    /// (tile type, copies); `win` is the winning tile type.
    fn both(counts: &[(i32, i32)], win: i32, tsumo: bool, first_turn: bool, first_draw_cond: bool) -> (HandScoreBuffer, riichienv_core::types::WinResult) {
        both_with(counts, win, tsumo, first_turn, first_draw_cond, false, &[])
    }

    #[allow(clippy::too_many_arguments)]
    fn both_with(
        counts: &[(i32, i32)],
        win: i32,
        tsumo: bool,
        first_turn: bool,
        first_draw_cond: bool,
        riichi: bool,
        dora_indicators: &[i32],
    ) -> (HandScoreBuffer, riichienv_core::types::WinResult) {
        let mut ids = Vec::new();
        for &(t, n) in counts {
            for k in 0..n {
                // avoid the red fives (id 4t of 5m/5p/5s)
                ids.push(t * 4 + 1 + k % 3 + if k == 3 { 0 } else { 0 });
            }
        }
        // 4 copies of one type would need ids 4t+1..4t+4: use 4t..4t+3 and accept a red five for those only
        for &(t, n) in counts {
            if n == 4 {
                ids.retain(|&i| i / 4 != t);
                for k in 0..4 {
                    ids.push(t * 4 + k);
                }
            }
        }
        let win_pos = ids.iter().position(|&i| i / 4 == win).unwrap();
        let mut hand = Hand::new();
        for &i in &ids {
            hand.add_physical_tile(i).unwrap();
        }
        let cond = WinConditions::new(27, 27, if riichi { RiichiState::Riichi } else { RiichiState::None }, false, WinSource::Normal, first_draw_cond).unwrap();
        let mut dora = epsilon_rs::dora::DoraState::new();
        for &d in dora_indicators {
            dora.reveal(d, false, 0, false).unwrap();
        }
        let method = if tsumo { WinMethod::Tsumo } else { WinMethod::Ron };
        let mut buf = HandScoreBuffer::new();
        HandScoreEvaluator::new().score_completed(&hand, win, method, &cond, Some(&dora), false, hand.owned_aka_mask(), &mut buf).unwrap();
        let win_id = ids.remove(win_pos);
        let ids: Vec<u8> = ids.iter().map(|&i| i as u8).collect();
        let r = HandEvaluator::new(ids, vec![]).calc(win_id as u8, dora_indicators.iter().map(|&d| (d * 4) as u8).collect(), vec![], Some(Conditions { tsumo, riichi, tsumo_first_turn: first_turn, ..Default::default() }));
        (buf, r)
    }

    #[test]
    fn riichienv_scoring_differs_from_epsilon_where_documented() {
        // 1. Suuankou on a pair wait (tanki): riichienv scores it as a double yakuman (han 26), Epsilon counts it once.
        let (e, r) = both(&[(0, 3), (1, 3), (2, 3), (3, 3), (4, 2)], 4, false, false, false);
        assert!(e.is_yakuman() && e.yakuman_multiplier() == 1, "epsilon {e:?}");
        assert!(r.yakuman && r.han == 26, "riichienv {r:?}");

        // 2. Kokushi musou on the 13-sided wait: riichienv double yakuman, Epsilon single.
        let k13 = [(0, 1), (8, 1), (9, 1), (17, 1), (18, 1), (26, 1), (27, 1), (28, 1), (29, 1), (30, 1), (31, 1), (32, 1), (33, 2)];
        let (e, r) = both(&k13, 33, true, false, false);
        assert!(e.yakuman_multiplier() == 1 && e.has_yaku(ScoringYaku::Kokushi), "epsilon {e:?}");
        assert!(r.yakuman && r.han == 26, "riichienv {r:?}");

        // 3. Pure nine gates (1112345678999 + any tile as the wait): riichienv junsei chuuren = double, Epsilon single.
        let (e, r) = both(&[(0, 3), (1, 1), (2, 1), (3, 1), (4, 2), (5, 1), (6, 1), (7, 1), (8, 3)], 4, false, false, false);
        assert!(e.yakuman_multiplier() == 1 && e.has_yaku(ScoringYaku::Chuuren), "epsilon {e:?}");
        assert!(r.yakuman && r.han == 26, "riichienv {r:?}");

        // 4. Big four winds: riichienv double yakuman, Epsilon single.
        // (ron on the east triplet of a shanpon wait, so the hand is not also four concealed triplets)
        let (e, r) = both(&[(27, 3), (28, 3), (29, 3), (30, 3), (0, 2)], 27, false, false, false);
        assert!(e.yakuman_multiplier() == 1 && e.has_yaku(ScoringYaku::Daisuushii), "epsilon {e:?}");
        assert!(r.yakuman && r.han == 26, "riichienv {r:?}");

        // 5. A hand that is both a yakuman and 13+ han: riichienv keeps whichever division it sees first (it compares han,
        //    and 13 han ties with a yakuman); Epsilon always prefers the yakuman. 333444555 66 777p tsumo with riichi and
        //    the 3p as dora is four concealed triplets, and also 13 han as chinitsu/tanyao/ipeikou/riichi/tsumo/dora.
        let (e, r) = both_with(&[(11, 3), (12, 3), (13, 3), (14, 2), (15, 3)], 11, true, false, false, true, &[10]);
        assert!(e.has_yaku(ScoringYaku::Suuankou) && e.is_yakuman(), "epsilon {e:?}");
        assert!(!r.yakuman && r.han >= 13, "riichienv {r:?}");
    }

    #[test]
    fn closed_first_draw_yakuman_agrees() {
        // Epsilon decides tenhou/chiihou from `WinConditions::uninterrupted_first_draw` alone (the caller guarantees no
        // calls happened); riichienv additionally requires a closed hand. For a closed hand both agree:
        let (e, r) = both(&[(0, 3), (1, 3), (2, 3), (3, 3), (4, 2)], 4, true, true, true);
        assert!(e.has_yaku(ScoringYaku::Tenhou) && e.has_yaku(ScoringYaku::Suuankou), "epsilon {e:?}");
        assert!(r.yakuman, "riichienv {r:?}");
    }

    #[test]
    fn score_math_agrees_with_riichienv_payments_until_kazoe_multiples() {
        use epsilon_rs::scoring::score_math::normal_base_points;
        use riichienv_core::score::calculate_score;
        let ceil100 = |x: i32| (x + 99) / 100 * 100;
        for han in 1..=13 {
            for fu in [20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 110] {
                if han == 1 && fu == 25 {
                    continue;
                }
                let base = normal_base_points(han, fu).unwrap();
                // non-dealer ron: 4 x base rounded up to 100
                let s = calculate_score(han as u8, fu as u8, false, false, 0, 4);
                assert_eq!(s.pay_ron as i32, ceil100(4 * base), "han {han} fu {fu}");
            }
        }
        // Epsilon caps a kazoe at one yakuman (8000 base for han >= 13); riichienv multiplies per 13 han.
        assert_eq!(normal_base_points(26, 30).unwrap(), 8000);
        assert_eq!(calculate_score(26, 30, false, false, 0, 4).pay_ron, 64000);
    }
}
