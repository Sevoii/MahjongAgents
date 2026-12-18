// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `calculate/scoring/ScoreMath.java`: base points of a hand.
//!
//! riichienv-core's `score::calculate_score` computes payments, not base points (the base is not recoverable from the
//! rounded payments), and treats han 26/39 as multiple yakuman where Epsilon caps the kazoe at one; so this is ported.
//! `tests/riichienv_gaps.rs` checks that `ceil100(4 * base)` equals riichienv's non-dealer ron payment for han 1-13.

pub const FU_CODE_NONE: i32 = 0;

pub fn base_points(han: i32, fu: i32, yakuman_multiplier: i32) -> Result<i32, String> {
    if yakuman_multiplier < 0 {
        return Err("negative yakuman multiplier".into());
    }
    if yakuman_multiplier > 0 {
        return Ok(8000 * yakuman_multiplier);
    }
    normal_base_points(han, fu)
}

pub fn normal_base_points(han: i32, fu: i32) -> Result<i32, String> {
    if han < 0 || fu < 0 {
        return Err("negative han or fu".into());
    }
    Ok(match han {
        13.. => 8000,
        11..=12 => 6000,
        8..=10 => 4000,
        6..=7 => 3000,
        5 => 2000,
        _ => 2000.min(fu << (han + 2)),
    })
}

/// Sparse fu to a contiguous code 0-11.
pub fn encode_fu_code(fu: i32) -> Result<i32, String> {
    match fu {
        0 => Ok(FU_CODE_NONE),
        20 => Ok(1),
        25 => Ok(2),
        30..=110 if fu % 10 == 0 => Ok(fu / 10),
        _ => Err(format!("unsupported fu: {fu}")),
    }
}

pub fn decode_fu_code(code: i32) -> Result<i32, String> {
    match code {
        0 => Ok(0),
        1 => Ok(20),
        2 => Ok(25),
        3..=11 => Ok(code * 10),
        _ => Err(format!("unsupported fu code: {code}")),
    }
}
