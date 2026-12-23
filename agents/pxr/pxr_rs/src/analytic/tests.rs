//! Unit tests: the fast paths against HandShanten, the lane operations against the tables.

use super::candidates::*;
use super::facts::*;
use super::improving::*;
use super::simd::*;
use super::*;
use crate::rules::shanten::{BIG, HandShanten, P5, code, conv, finish, suit_dist};
use crate::rules::tiles::{Counts, bits};

/// The improving kinds by HandShanten alone, as the reference.
fn improving_ref(
    hand: &Counts,
    sets: usize,
    kinds: &[usize],
    sh: &[i8],
    eff: &[u64],
    u0: &[u32],
    unseen: &[u8; 34],
) -> Vec<u64> {
    let nb = kinds.len();
    let mut imp = vec![0u64; nb];
    for ja in 0..nb {
        for jc in ja..nb {
            let (a, c) = (kinds[ja], kinds[jc]);
            if ja == jc && hand[a] < 2 {
                continue;
            }
            let mut z = *hand;
            z[a] -= 1;
            z[c] -= 1;
            let room = below4(&z);
            // base a with the discard c, base c with the discard a: the draws still open
            let ta = room & !eff[ja] & !(1u64 << c) & !imp[ja];
            let tc = if ja == jc {
                0
            } else {
                room & !eff[jc] & !(1u64 << a) & !imp[jc]
            };
            if ta | tc == 0 {
                continue;
            }
            let hz = HandShanten::new(&z, sets);
            for t in bits(ta | tc) {
                let s = hz.plus(t);
                let need_a = ta >> t & 1 != 0 && s == sh[ja];
                let need_c = tc >> t & 1 != 0 && s == sh[jc];
                if !(need_a || need_c) {
                    continue;
                }
                let mut hp = z;
                hp[t] += 1;
                let e = HandShanten::new(&hp, sets).lowering_draws(below4(&hp));
                let u = unseen_sum(e, unseen) - u32::from(e >> t & 1 != 0 && unseen[t] > 0);
                if need_a && u > u0[ja] {
                    imp[ja] |= 1 << t;
                }
                if need_c && u > u0[jc] {
                    imp[jc] |= 1 << t;
                }
            }
        }
    }
    imp
}

/// A random 3n+2 hand of `n` tiles (biased towards few kinds or one suit for dense shapes).
fn random_hand(next: &mut impl FnMut(usize) -> usize, n: usize) -> Counts {
    let mut c = [0u8; 34];
    let style = next(4);
    let mut placed = 0;
    while placed < n {
        let t = match style {
            0 => next(34),
            1 => next(9) + 9 * next(2),
            2 => next(9),
            _ => [next(34), 27 + next(7), [0, 8, 9, 17, 18, 26][next(6)]][next(3)],
        };
        if c[t] < 4 {
            c[t] += 1;
            placed += 1;
        }
    }
    c
}

fn xorshift(seed: u64) -> impl FnMut(usize) -> usize {
    let mut x = seed;
    move |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % n as u64) as usize
    }
}

/// The improving kinds of every discard of a random hand, fast vs reference; returns the hands compared.
fn compare_improving(seed: u64, rounds: usize) -> usize {
    let mut next = xorshift(seed);
    for round in 0..rounds {
        let melds = round % 5;
        let sets = 4 - melds;
        let hand = random_hand(&mut next, 14 - 3 * melds);
        let unseen: [u8; 34] = std::array::from_fn(|k| (4 - hand[k]).min(next(5) as u8));
        let kinds: Vec<usize> = (0..34).filter(|&k| hand[k] > 0).collect();
        let fs: Vec<Facts> = kinds
            .iter()
            .map(|&k| {
                let mut h = hand;
                h[k] -= 1;
                facts(&h, sets, &unseen, &[0.0; 34])
            })
            .collect();
        let sh: Vec<i8> = fs.iter().map(|f| f.shanten).collect();
        let eff: Vec<u64> = fs.iter().map(|f| f.eff).collect();
        let u0: Vec<u32> = fs.iter().map(|f| f.uv as u32).collect();
        let bases = Bases::new(&hand, sets);
        let all: Vec<Option<Base>> = (0..kinds.len())
            .map(|j| Some(bases.base(j, &unseen)))
            .collect();
        for (b, f) in all.iter().flatten().zip(&fs) {
            assert_eq!(
                (b.shanten, b.eff, f64::from(b.unseen)),
                (f.shanten, f.eff, f.uv),
                "{hand:?} sets {sets}"
            );
        }
        let a = bases.improving(&all, &unseen);
        let b = improving_ref(&hand, sets, &kinds, &sh, &eff, &u0, &unseen);
        assert_eq!(a, b, "{hand:?} sets {sets}");
        // some of the bases alone
        let some: Vec<Option<Base>> = all.iter().map(|&b| b.filter(|_| next(3) == 0)).collect();
        for (j, i) in bases.improving(&some, &unseen).into_iter().enumerate() {
            assert_eq!(
                i,
                if some[j].is_some() { a[j] } else { 0 },
                "{hand:?} sets {sets}"
            );
        }
    }
    rounds
}

/// eff_fast (and the shanten of the t-eval path) vs HandShanten on random 3n+1 hands; returns the hands.
fn compare_eff(seed: u64, rounds: usize) -> usize {
    let mut next = xorshift(seed);
    for round in 0..rounds {
        let melds = round % 5;
        let sets = 4 - melds;
        let hand = random_hand(&mut next, 13 - 3 * melds);
        let (s, e) = eff_fast(&hand, sets);
        let hs = HandShanten::new(&hand, sets);
        assert_eq!(
            (s, e),
            (hs.shanten(), hs.lowering_draws(below4(&hand))),
            "{hand:?} sets {sets}"
        );
        assert_eq!(s, crate::rules::shanten::shanten(&hand, sets));
    }
    rounds
}

#[test]
fn eff_fast_matches_hand_shanten() {
    compare_eff(0x5851_f42d_4c95_7f2d, 20000);
}

/// EFF_ROUNDS=4000000 RAYON_NUM_THREADS=4 cargo test --release --lib eff_sweep -- --ignored --nocapture
#[test]
#[ignore]
fn eff_sweep() {
    use rayon::prelude::*;
    let rounds: usize = std::env::var("EFF_ROUNDS").map_or(1_000_000, |v| v.parse().unwrap());
    let n: usize = (0..16u64)
        .into_par_iter()
        .map(|i| compare_eff(0x1234_5678 + 104_729 * i, rounds / 16))
        .sum();
    println!("eff_fast: {n} random hands (melds 0..4), shanten and effective kinds == HandShanten");
}

#[test]
fn improving_matches_reference() {
    compare_improving(0x2545_f491_4f6c_dd1d, 3000);
}

/// IMPROVING_ROUNDS=1000000 cargo test --release --lib improving_sweep -- --ignored --nocapture
#[test]
#[ignore]
fn improving_sweep() {
    let rounds: usize = std::env::var("IMPROVING_ROUNDS").map_or(100_000, |v| v.parse().unwrap());
    use rayon::prelude::*;
    let n: usize = (0..16u64)
        .into_par_iter()
        .map(|i| compare_improving(0x9e37_79b9 + 7919 * i, rounds / 16))
        .sum();
    println!("improving: {n} random hands, fast == reference");
}

#[test]
fn corr16_matches_conv() {
    let mut next = xorshift(99);
    for _ in 0..20000 {
        let h1 = random_hand(&mut next, 14);
        let h2 = random_hand(&mut next, 11);
        let (g1, g2) = (next(3), next(3));
        let (a, b) = (suit_dist(g1, code(&h1, g1)), suit_dist(g2, code(&h2, g2)));
        let mut c = [[0u8; 5]; 2];
        for h in 0..2 {
            for m in 0..5 {
                c[h][m] = (next(17) as u8).min(if next(5) == 0 { BIG } else { 16 });
            }
        }
        for (x, y) in [(a, b), (b, c), (c, a), (c, c)] {
            for sets in 0..5 {
                let ry = reversed(&v16(&y), sets);
                assert_eq!(finish(&x, &y, sets), finish_rev(&v16(&x), &ry));
                let want = reversed(&v16(&conv(&x, &y)), sets);
                let got = corr16(&v16(&x), &ry);
                for h in 0..2 {
                    for m in 0..5 {
                        assert_eq!(want[8 * h + m], got[8 * h + m], "{x:?} {y:?} sets {sets}");
                    }
                }
                let t1 = next(9) as u8;
                assert_eq!(
                    budget_rev(&got, t1).store().map(|v| v)[..5],
                    std::array::from_fn::<u8, 5, _>(|m| {
                        if m <= sets {
                            t1.saturating_sub(conv(&x, &y)[1][sets - m])
                        } else {
                            0
                        }
                    })
                );
            }
        }
    }
}

/// One more tile lowers each table distance by 0 or 1 (every code of at most 13 tiles, every kind held < 4).
#[test]
fn table_steps_are_unit() {
    for (g, n) in [(0usize, 9usize), (3, 7)] {
        for c in 0..P5[n] {
            let digits: Vec<usize> = (0..n).map(|j| c / P5[j] % 5).collect();
            if digits.iter().sum::<usize>() > 13 {
                continue;
            }
            let d = suit_dist(g, c);
            for j in (0..n).filter(|&j| digits[j] < 4) {
                let e = suit_dist(g, c + P5[j]);
                for h in 0..2 {
                    for m in 0..5 {
                        assert!(
                            e[h][m] <= d[h][m] && e[h][m] + 1 >= d[h][m],
                            "{g} {c} +{j}: {d:?} {e:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn suit_v16_matches_unpack() {
    for (g, n) in [(0usize, 9usize), (3, 7)] {
        for c in (0..P5[n]).step_by(7) {
            if (0..n).map(|j| c / P5[j] % 5).sum::<usize>() <= 14 {
                assert_eq!(suit_v16(g, c), v16(&suit_dist(g, c)), "{g} {c}");
            }
        }
    }
}

#[test]
fn np_sum_order() {
    let w: [f64; 34] = std::array::from_fn(|i| 0.1 * (i as f64 + 1.0) + 1e-3 / (i as f64 + 3.0));
    let all = (1u64 << 34) - 1;
    let mut r = [0.0f64; 8];
    for i in 0..32 {
        r[i % 8] += w[i];
    }
    let want = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7])) + w[32] + w[33];
    assert_eq!(np_sum34(all, &w), want);
}

#[test]
fn kuikae() {
    let mut h = [0u8; 34];
    for k in [1, 2, 3, 4, 6, 6, 9, 10, 11, 27, 27, 28, 29] {
        h[k] += 1;
    }
    // chi 0 (1m) with 2m 3m: no 1m, no 4m (5m kept)
    let c = Cand {
        code: C_CHI,
        tile: 0,
        used: [1, 2],
    };
    let (slots, _) = call_discards(&h, &[false; 3], &c);
    assert_eq!(slots & (1 << 3 | 1 << 0), 0);
    assert_ne!(slots & 1 << 4, 0);
    // chi 2 (3m) with 2m 4m (kanchan): only 3m forbidden
    let c = Cand {
        code: C_CHI,
        tile: 2,
        used: [1, 3],
    };
    let (slots, _) = call_discards(&h, &[false; 3], &c);
    assert_eq!(slots & 1 << 2, 0);
    assert_ne!(slots & 1 << 4, 0);
}
