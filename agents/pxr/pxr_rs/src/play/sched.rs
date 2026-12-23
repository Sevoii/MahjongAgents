//! The reader's event bookkeeping of one kyoku (pxr_mahjong.model.schedule), one public event at a time.

use super::batch::{self as b, Out};
use crate::rules::tiles::bits;

/// River capacity (cells per kyoku).
pub const NMAX: usize = 96;

/// The event types (features.events.TYPES; START: the kyoku's start).
pub const DAHAI: i8 = 1;
pub const CHI: i8 = 2;
pub const PON: i8 = 3;
pub const DAIMINKAN: i8 = 4;
pub const ANKAN: i8 = 5;
pub const KAKAN: i8 = 6;
pub const REACH: i8 = 7;
pub const DORA: i8 = 8;
pub const START: i8 = 9;

/// A public event: type, actor, kind, red, tsumogiri, target, three consumed kinds (-1: none).
pub type Row = [i8; 9];

/// The dora kind of an indicator's kind.
pub fn dora_kind(i: u8) -> u8 {
    match i {
        0..27 => i - i % 9 + (i % 9 + 1) % 9,
        27..31 => 27 + (i - 26) % 4,
        _ => 31 + (i - 30) % 3,
    }
}

/// The state right before an event, of its actor (`_a`) and the whole table (`_b`).  (Its fields, as `Sched`'s, are
/// open to extensions that lay the bookkeeping out otherwise.)
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub row: Row,
    pub n_b: u8,
    pub nd_a: u8,
    pub decl_a: u8,
    pub riichi_a: u8,
    pub called_a: u8,
    pub after_a: u8,
    pub dora_k: u8,
    pub riichi_b: [u8; 4],
    pub rat_b: [i8; 4],
    pub write: bool,
}

/// The running state of one kyoku.
#[derive(Clone)]
pub struct Sched {
    pub n: usize,
    pub nd: [u8; 4],
    pub riichi: [u8; 4],
    pub decl: [u8; 4],
    pub rat: [i8; 4],
    pub called_last: [u8; 4],
    pub meld_k: [[u8; 34]; 4],
    pub meld_t: [[u8; 6]; 4],
    pub meld_f: [[u8; 5]; 4],
    pub dora: u64,
    pub ci: [[u8; 10]; NMAX],
    pub kc: [i8; NMAX],
    pub taker: [i8; NMAX],
    pub take_step: [i16; NMAX],
    pub create: [i16; NMAX],
}

impl Sched {
    /// The state at a kyoku's start; `marker`: the dora indicator's kind.
    pub fn new(marker: u8) -> Self {
        Sched {
            n: 0,
            nd: [0; 4],
            riichi: [0; 4],
            decl: [0; 4],
            rat: [-1; 4],
            called_last: [0; 4],
            meld_k: [[0; 34]; 4],
            meld_t: [[0; 6]; 4],
            meld_f: [[0; 5]; 4],
            dora: 1 << dora_kind(marker),
            ci: [[0; 10]; NMAX],
            kc: [-1; NMAX],
            taker: [-1; NMAX],
            take_step: [-1; NMAX],
            create: [-1; NMAX],
        }
    }

    /// The state before event `row`.
    fn before(&self, row: &Row) -> Step {
        let (a, k) = (row[1].max(0) as usize, row[2]);
        Step {
            row: *row,
            n_b: self.n as u8,
            nd_a: self.nd[a],
            decl_a: self.decl[a],
            riichi_a: self.riichi[a],
            called_a: self.called_last[a],
            after_a: u8::from(self.meld_t[a].iter().any(|&x| x > 0)),
            dora_k: u8::from(k >= 0 && self.dora >> k & 1 != 0),
            riichi_b: self.riichi,
            rat_b: self.rat,
            write: row[0] == DAHAI && self.n < NMAX,
        }
    }

    /// Absorb event `row`, the kyoku's event number `t`; the state before it.
    pub fn step(&mut self, row: &Row, t: usize) -> Step {
        let s = self.before(row);
        let (typ, a, kk) = (row[0], row[1].max(0) as usize, row[2].max(0) as usize);
        let cons = &row[6..9];
        match typ {
            DAHAI => {
                if s.write {
                    let i = self.n;
                    self.ci[i] = [
                        a as u8,
                        row[3] as u8,
                        row[4] as u8,
                        s.decl_a,
                        s.riichi_a,
                        s.called_a,
                        s.after_a,
                        s.nd_a,
                        s.n_b,
                        0,
                    ];
                    self.kc[i] = row[2];
                    self.create[i] = t as i16;
                    self.n += 1;
                }
                self.nd[a] += 1;
                self.decl[a] = 0;
                self.called_last[a] = 0;
            }
            CHI | PON | DAIMINKAN => {
                if self.n >= 1 {
                    self.taker[self.n - 1] = a as i8;
                    self.take_step[self.n - 1] = t as i16;
                }
                self.called_last[a] = 1;
                for &c in cons.iter().filter(|&&c| c >= 0) {
                    self.meld_k[a][c as usize] += 1;
                }
                self.meld_k[a][kk] += 1;
                self.meld_t[a][typ as usize - 1] += 1;
                self.meld_f[a][(i32::from(row[5].max(0)) - a as i32).rem_euclid(4) as usize + 1] +=
                    1;
            }
            ANKAN => {
                if cons[0] >= 0 {
                    self.meld_k[a][cons[0] as usize] += 4;
                }
                self.meld_t[a][4] += 1;
                self.meld_f[a][1] += 1;
            }
            KAKAN => {
                self.meld_k[a][kk] += 1;
                self.meld_t[a][5] += 1;
                self.meld_t[a][2] -= 1;
            }
            REACH => {
                self.rat[a] = self.n as i8;
                self.riichi[a] = 1;
                self.decl[a] = 1;
            }
            DORA => self.dora |= 1 << dora_kind(kk as u8),
            _ => {}
        }
        s
    }

    /// The state as the `n_*` arrays of kyoku row u.
    ///
    /// # Safety
    /// As `Out::at`: row u is this caller's.
    pub unsafe fn write(&self, out: &Out, u: usize) {
        unsafe {
            out.at(b::N_CI, u).copy_from_slice(self.ci.as_flattened());
            out.at(b::N_KC, u).copy_from_slice(&self.kc);
            out.at(b::N_TAKER, u).copy_from_slice(&self.taker);
            out.at(b::N_TAKE_STEP, u).copy_from_slice(&self.take_step);
            out.at(b::N_CREATE, u).copy_from_slice(&self.create);
            out.at(b::N_N, u)[0] = self.n as u8;
            out.at(b::N_RIICHI, u).copy_from_slice(&self.riichi);
            out.at(b::N_MELD_K, u)
                .copy_from_slice(self.meld_k.as_flattened());
            out.at(b::N_MELD_T, u)
                .copy_from_slice(self.meld_t.as_flattened());
            out.at(b::N_MELD_F, u)
                .copy_from_slice(self.meld_f.as_flattened());
            let dora = out.at(b::N_DORA, u);
            dora.fill(0);
            bits(self.dora).for_each(|k| dora[k] = 1);
        }
    }
}

impl Step {
    /// The step as the `e_*` arrays' item e.
    ///
    /// # Safety
    /// As `Out::at`: item e is this caller's.
    pub unsafe fn write(&self, out: &Out, e: usize) {
        unsafe {
            out.at(b::E_WIN, e).copy_from_slice(&self.row);
            for (a, v) in [
                (b::E_N_B, self.n_b),
                (b::E_ND_A, self.nd_a),
                (b::E_DECL_A, self.decl_a),
                (b::E_RIICHI_A, self.riichi_a),
                (b::E_CALLED_A, self.called_a),
                (b::E_AFTER_A, self.after_a),
                (b::E_DORA_K, self.dora_k),
                (b::E_WRITE, u8::from(self.write)),
            ] {
                out.at(a, e)[0] = v;
            }
            out.at(b::E_RIICHI_B, e).copy_from_slice(&self.riichi_b);
            out.at(b::E_RAT_B, e).copy_from_slice(&self.rat_b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dora_kinds_wrap() {
        for (i, d) in [
            (0, 1),
            (8, 0),
            (17, 9),
            (26, 18),
            (27, 28),
            (30, 27),
            (31, 32),
            (33, 31),
        ] {
            assert_eq!(dora_kind(i), d);
        }
    }

    #[test]
    fn a_pon_turned_into_a_kan() {
        let mut s = Sched::new(0);
        s.step(&[START, 0, -1, 0, 0, -1, -1, -1, -1], 0);
        let st = s.step(&[DAHAI, 0, 5, 0, 1, -1, -1, -1, -1], 1);
        assert!(st.write && st.n_b == 0);
        s.step(&[PON, 2, 5, 0, 0, 0, 5, 5, -1], 2);
        assert_eq!(
            (s.taker[0], s.take_step[0], s.create[0], s.kc[0]),
            (2, 2, 1, 5)
        );
        assert_eq!(
            (s.meld_k[2][5], s.meld_t[2], s.meld_f[2]),
            (3, [0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0])
        );
        s.step(&[DAHAI, 2, 8, 0, 0, -1, -1, -1, -1], 3);
        assert_eq!(s.ci[1], [2, 0, 0, 0, 0, 1, 1, 0, 1, 0]);
        s.step(&[KAKAN, 2, 5, 0, 0, -1, 5, 5, 5], 4);
        assert_eq!((s.meld_k[2][5], s.meld_t[2]), (4, [0, 0, 0, 0, 0, 1]));
    }
}
