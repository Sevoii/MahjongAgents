// SPDX-License-Identifier: MIT
//! Live adapter: drives one [`Tokenizer`] per (game, seat) plus (optional) one omniscient tokenizer per game from
//! `VecEnv.poll(omniscient=True)` output, so that the live token streams equal the shard tokenization of the
//! finished game.
//!
//! Ordering protocol (one cycle):
//! 1. `observe(poll)`: (a) slots with `new_game` are reset (held decisions dropped); (b) the *resolutions* of the
//!    previous `step` arrive: every held decision of an EXECUTED / ABORTED resolution is pushed to the tokenizers
//!    (`push_action`, ACT token right after the decision-position token), PREEMPTED ones are dropped (no ACT token,
//!    no decision); (c) the new omniscient event rows are pushed, in order. Then the decision rows of the poll are
//!    reported with their positions: the current end of the (game, seat) sequence. A kan-select row is positioned
//!    at a *tentative* ACT_KAN (a clone of the sequence with the held kan decision pushed), because the kan answer
//!    of a response window is only resolved after the select.
//! 2. `set_actions(actions)`: the answers to the poll's decision rows are *held* (not tokenized) until their
//!    resolution arrives.
//! 3. `VecEnv.step(actions)`.
//!
//! An ABORTED ron (three simultaneous rons, sanchahou) is pushed as the ron the seat really chose, which gives the
//! shard tokenization (ACT_AGARI, target 43, ROUND_END sanchahou).

use crate::events::{EventRow, KyokuRow, OutcomeRow};
use crate::tokenizer::{ActionIn, Aux, Config, Format, TokError, Tokenizer, View, CAT_N, HAND_N, NUM_F};

pub const OUT_EXECUTED: u8 = 0;
pub const OUT_PREEMPTED: u8 = 1;
pub const OUT_ABORTED: u8 = 2;

/// One `VecEnv.poll(omniscient=True)` result, as plain slices / vectors.
pub struct PollIn<'a> {
    pub new_game: &'a [bool],
    pub res_game: &'a [i32],
    pub res_seat: &'a [u8],
    pub res_outcome: &'a [u8],
    pub res_kan_tile: &'a [i16],
    pub events: Vec<EventRow>,
    pub ev_off: &'a [i64],
    pub ky: Vec<KyokuRow>,
    pub ky_off: &'a [i64],
    pub oc: Vec<OutcomeRow>,
    pub oc_off: &'a [i64],
    pub dec_game: &'a [i32],
    pub dec_seat: &'a [u8],
    pub dec_mask: &'a [u64],
    pub dec_kan_select: &'a [bool],
}

#[derive(Clone, Copy, Debug)]
struct Held {
    action: u8,
    /// None: no decision was asked (the kan of an exact answer), only the token is pushed
    mask: Option<u64>,
    ks: bool,
}

struct Game {
    /// 0..4 player views, then (if wanted) the omniscient one
    tk: Vec<Tokenizer>,
    held: [Vec<Held>; 4],
    tent: [Option<Tokenizer>; 4],
}

pub struct Live {
    games: Vec<Game>,
    last: Vec<(usize, u8, u64, bool)>,
}

fn fresh(aux: bool, rule_flags: u16, format: Format, omniscient: bool, tonpuusen: bool) -> Game {
    let mut tk: Vec<Tokenizer> = (0..4u8)
        .map(|s| Tokenizer::new(Config { view: View::Player(s), aux, rule_flags, format, tonpuusen }))
        .collect();
    // the omniscient view uses the same format as the player views
    if omniscient {
        tk.push(Tokenizer::new(Config { view: View::Omni, aux: false, rule_flags, format, tonpuusen }));
    }
    Game { tk, held: Default::default(), tent: Default::default() }
}

impl Live {
    pub fn new(n_games: usize, aux: bool, rule_flags: u16) -> Self {
        Self::with_format(n_games, aux, rule_flags, Format::Game, true, false)
    }

    /// `format` applies to all views, the omniscient one included (round format: absolute seats, `round_format_plan.md` §14).
    /// Without `omniscient` that view is not kept (a fifth of the work of `observe`).
    /// `tonpuusen`: the games are East-only (round format).
    pub fn with_format(
        n_games: usize,
        aux: bool,
        rule_flags: u16,
        format: Format,
        omniscient: bool,
        tonpuusen: bool,
    ) -> Self {
        let game = |_| fresh(aux, rule_flags, format, omniscient, tonpuusen);
        Live { games: (0..n_games).map(game).collect(), last: vec![] }
    }

    pub fn n_games(&self) -> usize {
        self.games.len()
    }

    /// The sequence of (game, seat) (`None` = omniscient). If the seat has a kan-select decision open, this is
    /// the tentative sequence that ends with the ACT_KAN token.
    pub fn tokenizer(&self, game: usize, seat: Option<u8>) -> Result<&Tokenizer, TokError> {
        let g = self.games.get(game).ok_or_else(|| TokError(format!("bad game {game}")))?;
        Ok(match seat {
            None => g.tk.get(4).ok_or_else(|| TokError("this LiveTokenizer keeps no omniscient view".into()))?,
            Some(s) if s < 4 => g.tent[s as usize].as_ref().unwrap_or(&g.tk[s as usize]),
            _ => return Err(TokError("bad seat".into())),
        })
    }

    fn push_all(g: &mut Game, h: &Held, seat: u8) -> Result<(), TokError> {
        let mut a = ActionIn::new(seat, h.action);
        a.kan_select = h.ks;
        a.mask = h.mask;
        for tk in g.tk.iter_mut() {
            tk.push_action(&a)?;
        }
        Ok(())
    }

    /// Consume one poll; returns the position of every decision row of the poll (index of the token the model
    /// reads its logits at, in the full untruncated sequence of that (game, seat)).
    pub fn observe(&mut self, p: &PollIn) -> Result<Vec<i32>, TokError> {
        let n = self.games.len();
        if p.new_game.len() != n || p.ev_off.len() != n + 1 {
            return Err(TokError("poll does not match the number of games".into()));
        }
        for (g, &ng) in p.new_game.iter().enumerate() {
            if ng {
                self.games[g].tk.iter_mut().for_each(Tokenizer::reset);
                self.games[g].held.iter_mut().for_each(Vec::clear);
            }
            self.games[g].tent = Default::default();
        }
        // resolutions of the previous step
        for i in 0..p.res_game.len() {
            let g = p.res_game[i] as usize;
            if g >= n || p.new_game[g] {
                continue;
            }
            let s = p.res_seat[i];
            let mut held = std::mem::take(&mut self.games[g].held[s as usize]);
            if p.res_outcome[i] == OUT_PREEMPTED {
                continue;
            }
            // a kan answered exactly has no kan-select row: its token comes from the resolution
            let tile = p.res_kan_tile[i];
            if tile >= 0 && held.last().is_some_and(|h| !h.ks && h.action == 42) {
                held.push(Held { action: tile as u8, mask: None, ks: true });
            }
            for h in &held {
                Self::push_all(&mut self.games[g], h, s).map_err(|e| TokError(format!("game {g} seat {s}: {e}")))?;
            }
        }
        // new event rows
        for g in 0..n {
            let (e0, e1) = (p.ev_off[g] as usize, p.ev_off[g + 1] as usize);
            if e0 == e1 {
                continue;
            }
            let (mut ki, ke) = (p.ky_off[g] as usize, p.ky_off[g + 1] as usize);
            let (mut oi, oe) = (p.oc_off[g] as usize, p.oc_off[g + 1] as usize);
            for ev in &p.events[e0..e1] {
                let aux = match ev.ty {
                    crate::events::EV_START_KYOKU if ki < ke => {
                        ki += 1;
                        Aux::Kyoku(&p.ky[ki - 1])
                    }
                    crate::events::EV_HORA | crate::events::EV_RYUKYOKU if oi < oe => {
                        oi += 1;
                        Aux::Outcome(&p.oc[oi - 1])
                    }
                    _ => Aux::None,
                };
                for tk in self.games[g].tk.iter_mut() {
                    tk.push_event(ev, aux).map_err(|e| TokError(format!("game {g}: {e}")))?;
                }
            }
        }
        // decision rows
        self.last.clear();
        let mut pos = Vec::with_capacity(p.dec_game.len());
        for i in 0..p.dec_game.len() {
            let g = p.dec_game[i] as usize;
            let s = p.dec_seat[i];
            if g >= n || s > 3 {
                return Err(TokError("bad decision row".into()));
            }
            self.last.push((g, s, p.dec_mask[i], p.dec_kan_select[i]));
            let game = &mut self.games[g];
            if p.dec_kan_select[i] {
                let kan = game.held[s as usize]
                    .iter()
                    .find(|h| !h.ks && h.action == 42)
                    .copied()
                    .ok_or_else(|| TokError(format!("kan-select row of game {g} seat {s} without a held kan")))?;
                let mut t = game.tk[s as usize].clone();
                let mut a = ActionIn::new(s, 42);
                a.mask = kan.mask;
                t.push_action(&a)?;
                pos.push(t.n_tokens() as i32 - 1);
                game.tent[s as usize] = Some(t);
            } else {
                pos.push(game.tk[s as usize].n_tokens() as i32 - 1);
            }
        }
        Ok(pos)
    }

    /// Hold the answers to the decision rows of the last `observe`.
    pub fn set_actions(&mut self, actions: &[i16]) -> Result<(), TokError> {
        if actions.len() != self.last.len() {
            return Err(TokError(format!("{} actions for {} decision rows", actions.len(), self.last.len())));
        }
        for (&(g, s, mask, ks), &a) in self.last.iter().zip(actions) {
            if !(0..=45).contains(&a) {
                return Err(TokError(format!("bad action {a}")));
            }
            self.games[g].held[s as usize].push(Held { action: a as u8, mask: Some(mask), ks });
        }
        Ok(())
    }

    /// Token index of the start of the current round of every (game, seat) stream (round format; the tentative
    /// sequence of a seat with an open kan-select is the one measured, like `tokenizer`).
    pub fn current_round_starts(&self, games: &[i32], seats: &[u8], out: &mut Vec<i64>) -> Result<(), TokError> {
        if games.len() != seats.len() {
            return Err(TokError("games / seats length mismatch".into()));
        }
        out.clear();
        for (&g, &s) in games.iter().zip(seats) {
            let tk = self.tokenizer(g as usize, Some(s))?;
            out.push(*tk.round_starts.last().ok_or_else(|| TokError("stream has no round yet".into()))? as i64);
        }
        Ok(())
    }

    /// Export token ranges of (game, seat) streams as ONE packed byte buffer (the layout of [`packed_offsets`]).
    /// Output row `i` is input row `order[i]`: the tokens `[start, stop)` (absolute positions in the stream, the
    /// tentative stream of an open kan-select included). Returns the number of tokens N; the section offsets are
    /// `packed_offsets(n_pad)` with `n_pad >= N` (`None`: N): the padding tokens `[N, n_pad)` of every section are
    /// zero-filled (static-shape batches).
    pub fn export_packed(
        &self,
        games: &[i32],
        seats: &[u8],
        order: &[i64],
        start: &[i64],
        stop: &[i64],
        out: &mut [u8],
        n_pad: Option<usize>,
    ) -> Result<usize, TokError> {
        let b = order.len();
        if games.len() != seats.len() || start.len() != games.len() || stop.len() != games.len() || b != games.len() {
            return Err(TokError("export_packed: argument lengths differ".into()));
        }
        let mut n = 0usize;
        let mut seen = vec![false; b];
        for &r in order {
            if r < 0 || r as usize >= b {
                return Err(TokError("export_packed: bad row".into()));
            }
            let r = r as usize;
            if std::mem::replace(&mut seen[r], true) {
                return Err(TokError("export_packed: duplicate row in order".into()));
            }
            if start[r] < 0 || stop[r] <= start[r] {
                return Err(TokError("export_packed: bad range".into()));
            }
            n += (stop[r] - start[r]) as usize;
        }
        let n_pad = n_pad.unwrap_or(n);
        if n_pad < n {
            return Err(TokError(format!("export_packed: n_pad {n_pad} < {n} tokens")));
        }
        let (off, total) = packed_offsets(n_pad);
        if out.len() < total {
            return Err(TokError(format!("export_packed: buffer of {} bytes, {} needed", out.len(), total)));
        }
        let mut j = 0usize;
        for &r in order {
            let r = r as usize;
            let tk = self.tokenizer(games[r] as usize, Some(seats[r]))?;
            if stop[r] as usize > tk.toks.len() {
                return Err(TokError(format!("export_packed: range ends at {} of {} tokens", stop[r], tk.toks.len())));
            }
            for t in &tk.toks[start[r] as usize..stop[r] as usize] {
                out[off[0] + j] = t.kind;
                out[off[1] + j] = t.actor;
                out[off[2] + j] = t.target;
                out[off[3] + j] = t.tile;
                out[off[4] + j] = t.tile2;
                out[off[5] + j] = t.sub;
                out[off[6] + j] = t.round_idx;
                out[off[7] + j] = t.turn;
                out[off[8] + 2 * j..off[8] + 2 * j + 2].copy_from_slice(&t.flags.to_le_bytes());
                out[off[9] + 4 * j..off[9] + 4 * j + 4].copy_from_slice(&t.meld);
                let nb = off[10] + 2 * NUM_F * j;
                for (k, v) in t.numeric.iter().enumerate() {
                    out[nb + 2 * k..nb + 2 * k + 2].copy_from_slice(&v.to_le_bytes());
                }
                out[off[11] + HAND_N * j..off[11] + HAND_N * (j + 1)].copy_from_slice(&t.hand);
                out[off[12] + HAND_N * j..off[12] + HAND_N * (j + 1)].copy_from_slice(&t.reveal);
                out[off[13] + CAT_N * j..off[13] + CAT_N * (j + 1)].copy_from_slice(&t.cat);
                j += 1;
            }
        }
        if n_pad > n {
            for (o, per) in off.iter().zip(PACKED_BYTES_PER_TOKEN) {
                out[o + per * n..o + per * n_pad].fill(0);
            }
        }
        Ok(n)
    }
}

/// Bytes per token of every section of the packed export.
pub const PACKED_BYTES_PER_TOKEN: [usize; 14] = [1, 1, 1, 1, 1, 1, 1, 1, 2, 4, 2 * NUM_F, HAND_N, HAND_N, CAT_N];

/// Names of the sections of the packed export, in order (`kind` .. `turn` u8 [N]; `flags` u16 [N]; `meld` u8 [N, 4];
/// `numeric` f16 bits [N, NUM_F]; `hand`, `reveal` u8 [N, 37]; `cat` u8 [N, 10]).
pub const PACKED_FIELDS: [&str; 14] =
    ["kind", "actor", "target", "tile", "tile2", "sub", "round_idx", "turn", "flags", "meld", "numeric", "hand", "reveal", "cat"];
/// Section alignment of the packed export (bytes).
pub const PACK_ALIGN: usize = 16;

/// Byte offset of every section of an export of `n` tokens, and the total size.
pub fn packed_offsets(n: usize) -> ([usize; 14], usize) {
    let sizes = [n, n, n, n, n, n, n, n, 2 * n, 4 * n, 2 * NUM_F * n, HAND_N * n, HAND_N * n, CAT_N * n];
    let mut off = [0usize; 14];
    let mut o = 0usize;
    for (i, s) in sizes.iter().enumerate() {
        off[i] = o;
        o += s.div_ceil(PACK_ALIGN) * PACK_ALIGN;
    }
    (off, o)
}
