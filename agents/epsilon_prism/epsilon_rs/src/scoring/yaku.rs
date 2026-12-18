// SPDX-License-Identifier: GPL-3.0-or-later
//! Ports of `calculate/scoring/ScoringYaku.java` and `YakuBits.java`. The yaku set is Tenhou four-player rules
//! (open tanyao, double riichi, no double yakuman: every yakuman counts once). Ordinals are the bit positions of the
//! `u64` yaku sets and are part of the encoder contract.
//!
//! riichienv-core numbers its yaku differently (ids 1-50, with dora/ura/aka as yaku and double yakuman variants);
//! [`from_riichienv_id`] maps its ids onto these bits (used by the riichienv cross-check test, not by scoring).

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ScoringYaku {
    Riichi,
    DoubleRiichi,
    Ippatsu,
    MenzenTsumo,
    Pinfu,
    Tanyao,
    YakuhaiHaku,
    YakuhaiHatsu,
    YakuhaiChun,
    YakuhaiSeat,
    YakuhaiRound,
    Rinshan,
    Chankan,
    Haitei,
    Houtei,
    Ipeikou,
    Sanshoku,
    SanshokuDoukou,
    Ittsu,
    Toitoi,
    Sanankou,
    Sankantsu,
    Shousangen,
    Honroutou,
    Chanta,
    Ryanpeikou,
    Junchan,
    Honitsu,
    Chinitsu,
    Chiitoitsu,
    Kokushi,
    Suuankou,
    Chuuren,
    Daisangen,
    Tsuuiisou,
    Ryuuiisou,
    Chinroutou,
    Daisuushii,
    Shousuushii,
    Suukantsu,
    Tenhou,
    Chiihou,
}

/// (label, menzen han, open han, yakuman multiplier) in ordinal order.
const TABLE: [(&str, i32, i32, i32); 42] = [
    ("立直", 1, 0, 0),
    ("ダブル立直", 2, 0, 0),
    ("一発", 1, 0, 0),
    ("門前清自摸和", 1, 0, 0),
    ("平和", 1, 0, 0),
    ("断么九", 1, 1, 0),
    ("役牌:白", 1, 1, 0),
    ("役牌:發", 1, 1, 0),
    ("役牌:中", 1, 1, 0),
    ("自風", 1, 1, 0),
    ("場風", 1, 1, 0),
    ("嶺上開花", 1, 1, 0),
    ("槍槓", 1, 1, 0),
    ("海底摸月", 1, 1, 0),
    ("河底撈魚", 1, 1, 0),
    ("一盃口", 1, 0, 0),
    ("三色同順", 2, 1, 0),
    ("三色同刻", 2, 2, 0),
    ("一気通貫", 2, 1, 0),
    ("対々和", 2, 2, 0),
    ("三暗刻", 2, 2, 0),
    ("三槓子", 2, 2, 0),
    ("小三元", 2, 2, 0),
    ("混老頭", 2, 2, 0),
    ("全帯幺", 2, 1, 0),
    ("二盃口", 3, 0, 0),
    ("純全帯幺", 3, 2, 0),
    ("混一色", 3, 2, 0),
    ("清一色", 6, 5, 0),
    ("七対子", 2, 0, 0),
    ("国士無双", 0, 0, 1),
    ("四暗刻", 0, 0, 1),
    ("九蓮宝燈", 0, 0, 1),
    ("大三元", 0, 0, 1),
    ("字一色", 0, 0, 1),
    ("緑一色", 0, 0, 1),
    ("清老頭", 0, 0, 1),
    ("大四喜", 0, 0, 1),
    ("小四喜", 0, 0, 1),
    ("四槓子", 0, 0, 1),
    ("天和", 0, 0, 1),
    ("地和", 0, 0, 1),
];

pub const YAKU_COUNT: usize = 42;

impl ScoringYaku {
    pub const ALL: [ScoringYaku; YAKU_COUNT] = {
        use ScoringYaku::*;
        [
            Riichi, DoubleRiichi, Ippatsu, MenzenTsumo, Pinfu, Tanyao, YakuhaiHaku, YakuhaiHatsu, YakuhaiChun,
            YakuhaiSeat, YakuhaiRound, Rinshan, Chankan, Haitei, Houtei, Ipeikou, Sanshoku, SanshokuDoukou, Ittsu,
            Toitoi, Sanankou, Sankantsu, Shousangen, Honroutou, Chanta, Ryanpeikou, Junchan, Honitsu, Chinitsu,
            Chiitoitsu, Kokushi, Suuankou, Chuuren, Daisangen, Tsuuiisou, Ryuuiisou, Chinroutou, Daisuushii,
            Shousuushii, Suukantsu, Tenhou, Chiihou,
        ]
    };

    pub fn ordinal(self) -> usize {
        self as usize
    }
    pub fn bit(self) -> u64 {
        1u64 << (self as u32)
    }
    pub fn label(self) -> &'static str {
        TABLE[self as usize].0
    }
    pub fn han(self, menzen: bool) -> i32 {
        let t = TABLE[self as usize];
        if menzen {
            t.1
        } else {
            t.2
        }
    }
    pub fn is_yakuman(self) -> bool {
        TABLE[self as usize].3 > 0
    }
    pub fn yakuman_multiplier(self) -> i32 {
        TABLE[self as usize].3
    }
    pub fn from_ordinal(ordinal: usize) -> Option<ScoringYaku> {
        Self::ALL.get(ordinal).copied()
    }
}

const fn yakuman_mask() -> u64 {
    let mut m = 0;
    let mut i = 0;
    while i < YAKU_COUNT {
        if TABLE[i].3 > 0 {
            m |= 1 << i;
        }
        i += 1;
    }
    m
}

const fn normal_mask(menzen: bool) -> u64 {
    let mut m = 0;
    let mut i = 0;
    while i < YAKU_COUNT {
        let han = if menzen { TABLE[i].1 } else { TABLE[i].2 };
        if TABLE[i].3 == 0 && han > 0 {
            m |= 1 << i;
        }
        i += 1;
    }
    m
}

const YAKUMAN_MASK: u64 = yakuman_mask();
const MENZEN_YAKU_MASK: u64 = normal_mask(true);
const OPEN_YAKU_MASK: u64 = normal_mask(false);

/// `YakuBits`: generation, normalisation and totals over yaku sets held in a `u64`.
pub mod yaku_bits {
    use super::*;

    pub fn when(yaku: ScoringYaku, established: bool) -> u64 {
        if established {
            yaku.bit()
        } else {
            0
        }
    }
    pub fn contains(bits: u64, yaku: ScoringYaku) -> bool {
        bits & yaku.bit() != 0
    }
    /// Yakuman win over everything; an open hand drops the closed-only yaku (those with no open han).
    pub fn effective(raw_bits: u64, menzen: bool) -> u64 {
        let y = raw_bits & YAKUMAN_MASK;
        if y != 0 {
            return y;
        }
        raw_bits & if menzen { MENZEN_YAKU_MASK } else { OPEN_YAKU_MASK }
    }
    pub fn has_scoring_yaku(raw_bits: u64, menzen: bool) -> bool {
        effective(raw_bits, menzen) != 0
    }
    /// Han of the normal yaku in `bits`; a bit that is no yaku is an error (Java indexes past its table).
    pub fn han(bits: u64, menzen: bool) -> Result<i32, String> {
        let mut han = 0;
        let mut remaining = bits & !YAKUMAN_MASK;
        while remaining != 0 {
            let ordinal = remaining.trailing_zeros() as usize;
            let yaku = ScoringYaku::from_ordinal(ordinal).ok_or_else(|| format!("Index {ordinal} out of bounds for length {YAKU_COUNT}"))?;
            han += yaku.han(menzen);
            remaining &= remaining - 1;
        }
        Ok(han)
    }
    pub fn yakuman_count(bits: u64) -> i32 {
        (bits & YAKUMAN_MASK).count_ones() as i32
    }
    pub fn has_yakuman(bits: u64) -> bool {
        bits & YAKUMAN_MASK != 0
    }
    pub fn yakumans(bits: u64) -> u64 {
        bits & YAKUMAN_MASK
    }
    pub fn of(yakus: &[ScoringYaku]) -> u64 {
        yakus.iter().fold(0, |b, y| b | y.bit())
    }
}

/// riichienv-core yaku id (see its `YAKU_TABLE`) to the Epsilon yaku bit it corresponds to; `None` for ids that are
/// not Epsilon yaku (dora rows, nukidora, the double-yakuman variants map to their single yakuman).
pub fn from_riichienv_id(id: u32) -> Option<ScoringYaku> {
    use ScoringYaku::*;
    Some(match id {
        1 => MenzenTsumo,
        2 => Riichi,
        3 => Chankan,
        4 => Rinshan,
        5 => Haitei,
        6 => Houtei,
        7 => YakuhaiHaku,
        8 => YakuhaiHatsu,
        9 => YakuhaiChun,
        10 => YakuhaiSeat,
        11 => YakuhaiRound,
        12 => Tanyao,
        13 => Ipeikou,
        14 => Pinfu,
        15 => Chanta,
        16 => Ittsu,
        17 => Sanshoku,
        18 => DoubleRiichi,
        19 => SanshokuDoukou,
        20 => Sankantsu,
        21 => Toitoi,
        22 => Sanankou,
        23 => Shousangen,
        24 => Honroutou,
        25 => Chiitoitsu,
        26 => Junchan,
        27 => Honitsu,
        28 => Ryanpeikou,
        29 => Chinitsu,
        30 => Ippatsu,
        35 => Tenhou,
        36 => Chiihou,
        37 => Daisangen,
        38 | 48 => Suuankou,
        39 => Tsuuiisou,
        40 => Ryuuiisou,
        41 => Chinroutou,
        42 | 49 => Kokushi,
        43 => Shousuushii,
        44 => Suukantsu,
        45 | 47 => Chuuren,
        50 => Daisuushii,
        _ => return None,
    })
}
