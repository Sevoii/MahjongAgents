// SPDX-License-Identifier: GPL-3.0-or-later
//! Ports of `HandScore.java`, `HandScoreBuffer.java` and `HandScoreBatchBuffer.java`.
use super::rules::{evaluate_context_yaku_mask, evaluate_context_yakuman_mask};
use super::score_math;
use super::win_conditions::{WinConditions, WinMethod};
use super::yaku::{yaku_bits, ScoringYaku};

/// Immutable result of scoring a hand (`HandScore` record).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct HandScore {
    pub is_menzen: bool,
    pub yaku_bits: u64,
    pub han: i32,
    pub fu: i32,
    pub omote_dora_count: i32,
    pub aka_dora_count: i32,
    pub ura_dora_count: i32,
    pub yakuman_multiplier: i32,
    pub base_points: i32,
}

impl HandScore {
    pub fn has_yaku(&self, yaku: ScoringYaku) -> bool {
        yaku_bits::contains(self.yaku_bits, yaku)
    }
    pub fn has_yakuman(&self, yaku: ScoringYaku) -> bool {
        yaku.is_yakuman() && self.has_yaku(yaku)
    }
    pub fn is_yakuman(&self) -> bool {
        self.yakuman_multiplier > 0
    }
}

/// Caller-owned reusable result. `available()` is false when the hand has no yaku.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct HandScoreBuffer {
    score: HandScore,
}

impl HandScoreBuffer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn of(menzen: bool, yaku_bits: u64, omote_dora: i32, aka_dora: i32, ura_dora: i32, fu: i32) -> Result<Self, String> {
        let mut b = Self::new();
        b.set(menzen, yaku_bits, omote_dora, aka_dora, ura_dora, fu)?;
        Ok(b)
    }

    pub fn set(&mut self, menzen: bool, bits: u64, omote_dora: i32, aka_dora: i32, ura_dora: i32, fu: i32) -> Result<&mut Self, String> {
        if omote_dora < 0 || aka_dora < 0 || ura_dora < 0 || fu < 0 {
            return Err("negative score component".into());
        }
        self.clear();
        let s = &mut self.score;
        s.is_menzen = menzen;
        s.yaku_bits = yaku_bits::effective(bits, menzen);
        s.yakuman_multiplier = yaku_bits::yakuman_count(s.yaku_bits);
        if s.yakuman_multiplier > 0 {
            s.base_points = score_math::base_points(0, 0, s.yakuman_multiplier)?;
        } else if s.yaku_bits != 0 {
            s.omote_dora_count = omote_dora;
            s.aka_dora_count = aka_dora;
            s.ura_dora_count = ura_dora;
            s.han = yaku_bits::han(s.yaku_bits, menzen)? + omote_dora + aka_dora + ura_dora;
            s.fu = fu;
            s.base_points = score_math::base_points(s.han, fu, 0)?;
        }
        Ok(self)
    }

    /// The evaluator stores a candidate it has already compared; han and base points are not recomputed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn accept(&mut self, menzen: bool, bits: u64, han: i32, fu: i32, omote: i32, aka: i32, ura: i32, multiplier: i32, points: i32) {
        self.score = HandScore {
            is_menzen: menzen,
            yaku_bits: bits,
            han,
            fu,
            omote_dora_count: omote,
            aka_dora_count: aka,
            ura_dora_count: ura,
            yakuman_multiplier: multiplier,
            base_points: points,
        };
    }

    pub fn clear(&mut self) {
        self.score = HandScore::default();
    }
    pub fn copy_from(&mut self, source: &HandScoreBuffer) -> &mut Self {
        self.score = source.score;
        self
    }
    pub fn copy_from_score(&mut self, source: &HandScore) -> &mut Self {
        self.score = *source;
        self
    }
    pub fn snapshot(&self) -> HandScore {
        self.score
    }
    pub fn available(&self) -> bool {
        self.score.yaku_bits != 0
    }
    pub fn is_menzen(&self) -> bool {
        self.score.is_menzen
    }
    pub fn yaku_bits(&self) -> u64 {
        self.score.yaku_bits
    }
    pub fn han(&self) -> i32 {
        self.score.han
    }
    pub fn fu(&self) -> i32 {
        self.score.fu
    }
    pub fn omote_dora_count(&self) -> i32 {
        self.score.omote_dora_count
    }
    pub fn aka_dora_count(&self) -> i32 {
        self.score.aka_dora_count
    }
    pub fn ura_dora_count(&self) -> i32 {
        self.score.ura_dora_count
    }
    pub fn yakuman_multiplier(&self) -> i32 {
        self.score.yakuman_multiplier
    }
    pub fn base_points(&self) -> i32 {
        self.score.base_points
    }
    pub fn is_yakuman(&self) -> bool {
        self.score.is_yakuman()
    }
    pub fn has_yaku(&self, yaku: ScoringYaku) -> bool {
        self.score.has_yaku(yaku)
    }
    pub fn has_yakuman(&self, yaku: ScoringYaku) -> bool {
        self.score.has_yakuman(yaku)
    }
}

/// Fixed-capacity set of win conditions scored against one decomposition; position `i` holds the best result for the
/// `i`-th configured condition.
#[derive(Clone, Debug)]
pub struct HandScoreBatchBuffer {
    pub(crate) methods: Vec<Option<WinMethod>>,
    pub(crate) conditions: Vec<Option<WinConditions>>,
    pub(crate) owned_aka_masks: Vec<i32>,
    pub(crate) closed_context_yaku_masks: Vec<u64>,
    pub(crate) open_context_yaku_masks: Vec<u64>,
    pub(crate) context_yakuman_masks: Vec<u64>,
    pub(crate) results: Vec<HandScoreBuffer>,
    pub(crate) size: usize,
}

impl HandScoreBatchBuffer {
    pub fn new(capacity: usize) -> Result<Self, String> {
        if capacity < 1 {
            return Err("capacity must be positive".into());
        }
        Ok(HandScoreBatchBuffer {
            methods: vec![None; capacity],
            conditions: vec![None; capacity],
            owned_aka_masks: vec![0; capacity],
            closed_context_yaku_masks: vec![0; capacity],
            open_context_yaku_masks: vec![0; capacity],
            context_yakuman_masks: vec![0; capacity],
            results: vec![HandScoreBuffer::new(); capacity],
            size: 0,
        })
    }

    pub fn configure(&mut self, index: i32, method: WinMethod, condition: WinConditions, owned_aka_mask: i32) -> Result<&mut Self, String> {
        if index < 0 || index as usize >= self.results.len() {
            return Err(format!("Index {index} out of bounds for length {}", self.results.len()));
        }
        let index = index as usize;
        // Only the immutable round context is prepared here; menzen is decided per hand when scoring.
        self.closed_context_yaku_masks[index] = evaluate_context_yaku_mask(true, method, &condition);
        self.open_context_yaku_masks[index] = evaluate_context_yaku_mask(false, method, &condition);
        self.context_yakuman_masks[index] = evaluate_context_yakuman_mask(method, &condition);
        self.methods[index] = Some(method);
        self.conditions[index] = Some(condition);
        self.owned_aka_masks[index] = owned_aka_mask;
        Ok(self)
    }

    pub fn size(&mut self, size: i32) -> Result<&mut Self, String> {
        if size < 1 || size as usize > self.results.len() {
            return Err("invalid batch size".into());
        }
        self.size = size as usize;
        Ok(self)
    }

    pub fn len(&self) -> usize {
        self.size
    }
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    pub fn result(&self, index: i32) -> Result<&HandScoreBuffer, String> {
        if index < 0 || index as usize >= self.size {
            return Err(format!("Index {index} out of bounds for length {}", self.size));
        }
        Ok(&self.results[index as usize])
    }
}
