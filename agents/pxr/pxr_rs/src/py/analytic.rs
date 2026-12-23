//! Analytic features of decision roots, the legal discards after a call and the hand-value rows.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use super::convert::{arr34, batch, check_shapes, f64_bytes, f64s, i64s, parse_melds, winds_ok};

/// Candidates from int16 rows (code, tile, used1, used2), checked against the hand.
fn parse_cands(b: &[u8], hand: &[u8; 34], red: [bool; 3]) -> PyResult<Vec<crate::analytic::Cand>> {
    use crate::analytic::{C_CHI, C_DAIMINKAN, C_DISCARD, C_KAN, C_PON, C_RIICHI, Cand};
    use crate::rules::tiles::slot_kind;
    check_shapes(b.len() % 8 == 0)?;
    let cands: Vec<Cand> = b
        .as_chunks::<8>()
        .0
        .iter()
        .map(|r| {
            let v: [i16; 4] = std::array::from_fn(|i| i16::from_le_bytes([r[2 * i], r[2 * i + 1]]));
            Cand {
                code: v[0] as u8,
                tile: v[1],
                used: [v[2], v[3]],
            }
        })
        .collect();
    for c in &cands {
        let ok = c.code <= C_DAIMINKAN
            && c.tile < 37
            && match c.code {
                C_DISCARD | C_RIICHI => c.tile >= 0,
                C_KAN => (0..34).contains(&c.tile) && hand[c.tile as usize] > 0,
                C_DAIMINKAN => c.tile >= 0 && hand[slot_kind(c.tile as usize)] >= 3,
                C_CHI | C_PON => {
                    let mut h = *hand;
                    let mut ok = c.tile >= 0;
                    for &u in &c.used {
                        ok &= (0..37).contains(&u) && {
                            let k = slot_kind(u as usize);
                            let held = h[k] > 0 && (u < 34 || red[u as usize - 34]);
                            h[k] = h[k].saturating_sub(1);
                            held
                        };
                    }
                    ok
                }
                _ => true,
            };
        if !ok {
            return Err(PyValueError::new_err(format!("bad candidate {c:?}")));
        }
    }
    Ok(cands)
}

/// Analytic features of a batch of roots, in parallel without the GIL.
///
/// Inputs are stacked per root: hand / unseen (B, 34) uint8, red (B, 3) uint8, sets / drawn (B,) int64, wall
/// (B, 34) float64, river (B,) uint64, winds (B, 2) uint8, discard (B,) uint8 (0 call root, 1 discard root, 2 discard
/// root with only the candidates' slots), melds a list of B meld lists, cands int16 (n, 4) rows of all roots with
/// n_cands (B,) int64. Returns each root's int8 bytes and float64 values, concatenated root by root.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn root_features_batch<'py>(
    py: Python<'py>,
    hand: &[u8],
    red: &[u8],
    sets: &[u8],
    unseen: &[u8],
    wall: &[u8],
    river: &[u8],
    drawn: &[u8],
    melds: Vec<Vec<(u8, Vec<(u8, bool)>)>>,
    winds: &[u8],
    discard: &[u8],
    cands: &[u8],
    n_cands: &[u8],
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    use crate::analytic::{Root, features};
    use rayon::prelude::*;
    let b = melds.len();
    let (sets, drawn, n_cands) = (i64s(sets), i64s(drawn), i64s(n_cands));
    let river: Vec<u64> = river
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| u64::from_le_bytes(*c))
        .collect();
    let w = f64s(wall);
    check_shapes(
        hand.len() == 34 * b
            && unseen.len() == 34 * b
            && red.len() == 3 * b
            && sets.len() == b
            && drawn.len() == b
            && w.len() == 34 * b
            && river.len() == b
            && winds.len() == 2 * b
            && discard.len() == b
            && n_cands.len() == b
            && n_cands.iter().all(|&n| n >= 0)
            && cands.len() == 8 * n_cands.iter().sum::<i64>() as usize,
    )?;
    let mut starts = Vec::with_capacity(b + 1);
    starts.push(0usize);
    for &n in &n_cands {
        starts.push(starts.last().unwrap() + 8 * n as usize);
    }
    let melds: Vec<_> = melds
        .into_iter()
        .map(parse_melds)
        .collect::<PyResult<_>>()?;
    let mut parts = Vec::with_capacity(b);
    for i in 0..b {
        let h = arr34(&hand[34 * i..34 * i + 34])?;
        let u = arr34(&unseen[34 * i..34 * i + 34])?;
        let rd = [red[3 * i] != 0, red[3 * i + 1] != 0, red[3 * i + 2] != 0];
        let (sw, rw, disc) = (winds[2 * i], winds[2 * i + 1], discard[i] != 0);
        let n_tiles: usize =
            h.iter().map(|&c| c as usize).sum::<usize>() + 3 * (4 - (sets[i] as usize).min(4));
        check_shapes(
            (0..=4).contains(&sets[i])
                && drawn[i] < 34
                && h.iter().all(|&c| c <= 4)
                && n_tiles == if disc { 14 } else { 13 }
                && winds_ok(sw, rw)
                && (drawn[i] < 0 || h[drawn[i] as usize] > 0),
        )?;
        let c = parse_cands(&cands[starts[i]..starts[i + 1]], &h, rd)?;
        parts.push((h, u, rd, sw, rw, disc, discard[i] == 2, c));
    }
    let out: Vec<Result<(Vec<u8>, Vec<f64>), String>> = py.detach(|| {
        parts
            .par_iter()
            .enumerate()
            .map(|(i, (h, u, rd, sw, rw, disc, only, c))| {
                let wall: [f64; 34] = w[34 * i..34 * i + 34].try_into().unwrap();
                let root = Root {
                    hand: *h,
                    red: *rd,
                    sets: sets[i] as usize,
                    unseen: *u,
                    wall,
                    river: river[i],
                    drawn: usize::try_from(drawn[i]).ok(),
                    melds: &melds[i],
                    seat_wind: *sw,
                    round_wind: *rw,
                    discard_root: *disc,
                    slots_only: *only,
                    cands: c,
                };
                features(&root)
                    .map(|f| f.to_bytes())
                    .map_err(|e| e.to_string())
            })
            .collect()
    });
    let (mut bs, mut xs) = (Vec::new(), Vec::new());
    for r in out {
        let (bb, x) = r.map_err(PyValueError::new_err)?;
        bs.extend(bb);
        xs.extend(x);
    }
    Ok((PyBytes::new(py, &bs), f64_bytes(py, xs.len(), xs.iter())))
}

/// The legal discard slots after a chi / pon candidate (one int16 row) by the kuikae rule.
#[pyfunction]
fn call_discards(hand: &[u8], red: [bool; 3], cand: &[u8]) -> PyResult<Vec<usize>> {
    let hand = arr34(hand)?;
    let c = parse_cands(cand, &hand, red)?;
    check_shapes(c.len() == 1 && c[0].code >= crate::analytic::C_CHI)?;
    Ok(crate::rules::tiles::bits(crate::analytic::call_discards(&hand, &red, &c[0]).0).collect())
}

/// Hand-value rows of a batch of roots, in parallel without the GIL.
///
/// Inputs: hand (B, 34) uint8 concealed copies, red (B, 3) uint8 red fives held, melds per root as (code,
/// [(kind, red)]), winds (B, 2) uint8 seat and round wind kinds, dora (B, 34) float64 per kind, discard (B,) uint8
/// (1: discard root), cands int16 rows (sum n, 4) (code, called slot, used slots or -1), n_cands (B,) int64, best
/// (sum n,) int64 each candidate's best discard slot or -1. Returns (hv_slot float32 (B, 37, 6), hv_cand float32
/// (sum n, 6)) as little-endian bytes.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn hand_value_rows_batch<'py>(
    py: Python<'py>,
    hand: &[u8],
    red: &[u8],
    melds: Vec<Vec<(u8, Vec<(u8, bool)>)>>,
    winds: &[u8],
    dora: &[u8],
    discard: &[u8],
    cands: &[u8],
    n_cands: &[u8],
    best: &[u8],
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    use crate::analytic::hand_value::{HV_N, hand_value_rows, meld_facts};
    let b = melds.len();
    let (n_cands, best, dora) = (i64s(n_cands), i64s(best), f64s(dora));
    let c16: Vec<i64> = cands
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i64::from(i16::from_le_bytes(*c)))
        .collect();
    let rows: Vec<[i64; 4]> = c16
        .chunks_exact(4)
        .map(|c| [c[0], c[1], c[2], c[3]])
        .collect();
    check_shapes(
        hand.len() == 34 * b
            && red.len() == 3 * b
            && winds.len() == 2 * b
            && dora.len() == 34 * b
            && discard.len() == b
            && n_cands.len() == b
            && n_cands.iter().all(|&n| n >= 0)
            && c16.len() % 4 == 0
            && rows.len() == n_cands.iter().sum::<i64>() as usize
            && best.len() == rows.len()
            && winds.chunks(2).all(|w| winds_ok(w[0], w[1]))
            && melds
                .iter()
                .flatten()
                .flat_map(|(_, t)| t)
                .all(|&(k, _)| k < 34)
            && rows.iter().all(|c| {
                (0..7).contains(&c[0])
                    && c[1] < 37
                    && c[2] < 37
                    && c[3] < 37
                    && (c[0] == i64::from(crate::analytic::C_PASS) || c[1] >= 0)
            })
            && best.iter().all(|&s| s < 37),
    )?;
    let mut starts = vec![0usize];
    for &n in &n_cands {
        starts.push(starts.last().unwrap() + n as usize);
    }
    let out = batch(py, b, |i| {
        let mut yak = [false; 34];
        for k in [31, 32, 33, winds[2 * i] as usize, winds[2 * i + 1] as usize] {
            yak[k] = true;
        }
        let h: [u8; 34] = hand[34 * i..34 * i + 34].try_into().unwrap();
        let rd: [u8; 3] = red[3 * i..3 * i + 3].try_into().unwrap();
        let d: [f64; 34] = dora[34 * i..34 * i + 34].try_into().unwrap();
        let m = meld_facts(melds[i].iter().map(|(_, t)| t.as_slice()), &yak);
        hand_value_rows(
            &h,
            &rd,
            &m,
            &d,
            &yak,
            discard[i] != 0,
            &rows[starts[i]..starts[i + 1]],
            &best[starts[i]..starts[i + 1]],
        )
    });
    let f32_bytes = |rows: &mut dyn Iterator<Item = &[f32; HV_N]>| -> Vec<u8> {
        rows.flat_map(|r| r.iter().flat_map(|v| v.to_le_bytes()))
            .collect()
    };
    let slots = f32_bytes(&mut out.iter().flat_map(|(s, _)| s.iter()));
    let cand = f32_bytes(&mut out.iter().flat_map(|(_, c)| c.iter()));
    Ok((PyBytes::new(py, &slots), PyBytes::new(py, &cand)))
}

/// Adds this file's functions to the module.
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(root_features_batch, m)?)?;
    m.add_function(wrap_pyfunction!(call_discards, m)?)?;
    m.add_function(wrap_pyfunction!(hand_value_rows_batch, m)?)
}
