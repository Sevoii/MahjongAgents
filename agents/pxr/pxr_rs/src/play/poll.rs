//! A VecEnv poll straight into the seats: the raw event arrays as typed events and the legal lists as actions, without
//! JSON (this port's; `Seats::add` takes the same as mjai lines).

use riichienv_core::action::{Action, ActionType};

use super::seats::{Event, Line, Seats, Start};

/// riichienv's action types by their numbers.
pub const TYPES: [ActionType; 12] = [
    ActionType::Discard,
    ActionType::Chi,
    ActionType::Pon,
    ActionType::Daiminkan,
    ActionType::Ron,
    ActionType::Riichi,
    ActionType::Tsumo,
    ActionType::Pass,
    ActionType::Ankan,
    ActionType::Kakan,
    ActionType::KyushuKyuhai,
    ActionType::Kita,
];

/// The poll's arrays that `Seats::observe` reads, in `Poll::new`'s order, with their numpy types.
pub const FIELDS: [(&str, &str); 25] = [
    ("ev_offsets", "i8"),
    ("ev_type", "u1"),
    ("ev_actor", "u1"),
    ("ev_target", "u1"),
    ("ev_pai", "u1"),
    ("ev_flags", "u1"),
    ("ev_consumed", "u1"),
    ("ky_offsets", "i8"),
    ("ky_bakaze", "u1"),
    ("ky_honba", "u1"),
    ("ky_kyotaku", "u1"),
    ("ky_oya", "u1"),
    ("ky_dora_marker", "u1"),
    ("ky_scores", "i4"),
    ("ky_tehais", "u1"),
    ("new_game", "u1"),
    ("game_idx", "i4"),
    ("seat", "u1"),
    ("kan_select", "u1"),
    ("leg_offsets", "i4"),
    ("leg_type", "u1"),
    ("leg_tile", "u1"),
    ("leg_consumed", "u1"),
    ("leg_tsumogiri", "u1"),
    ("controlled", "u1"),
];

const NONE: u8 = 255;
const TILES: [&str; 37] = [
    "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p", "1s",
    "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "E", "S", "W", "N", "P", "F", "C", "5mr", "5pr", "5sr",
];
const EVENTS: [&str; 16] = [
    "start_game", "start_kyoku", "tsumo", "dahai", "chi", "pon", "daiminkan", "kakan", "ankan", "dora", "reach",
    "reach_accepted", "hora", "ryukyoku", "end_kyoku", "end_game",
];

fn name(tile: u8) -> &'static str {
    TILES.get(usize::from(tile)).copied().unwrap_or("?")
}

/// A poll's arrays (`FIELDS`), little-endian.
pub struct Poll<'a>(Vec<&'a [u8]>);

impl<'a> Poll<'a> {
    /// # Errors
    /// Another number of arrays, or lengths that do not fit together.
    pub fn new(arrays: Vec<&'a [u8]>) -> Result<Self, String> {
        if arrays.len() != FIELDS.len() {
            return Err(format!("{} arrays, not {}", arrays.len(), FIELDS.len()));
        }
        let p = Poll(arrays);
        let (g, n) = (p.0[15].len(), p.0[17].len());
        let last = |i: usize, w: usize| p.0[i].len().checked_sub(w).map_or(0, |at| p.int(i, at / w, w));
        let (e, k, l) = (last(0, 8), last(7, 8), last(19, 4));
        let want = [
            8 * (4 * g + 1), e, e, e, e, e, 4 * e, 8 * (4 * g + 1), k, k, k, k, k, 16 * k, 52 * k, g, 4 * n, n, n,
            4 * (n + 1), l, l, 4 * l, l, 4 * g,
        ];
        for (i, (a, w)) in p.0.iter().zip(want).enumerate() {
            if a.len() != w {
                return Err(format!("{} has {} bytes, not {w}", FIELDS[i].0, a.len()));
            }
        }
        Ok(p)
    }

    /// Element j of array i, a non-negative integer of w bytes.
    fn int(&self, i: usize, j: usize, w: usize) -> usize {
        let b = &self.0[i][j * w..(j + 1) * w];
        b.iter().rev().fold(0, |v, &x| v << 8 | usize::from(x))
    }

    /// The new events of stream k (4 game + seat).
    fn lines(&self, k: usize) -> Result<Vec<Line<'static>>, String> {
        let mut ky = self.int(7, k, 8);
        (self.int(0, k, 8)..self.int(0, k + 1, 8))
            .map(|r| {
                let at = |i: usize| self.0[i][r];
                let typ = *EVENTS.get(usize::from(at(1))).ok_or_else(|| format!("event type {}", at(1)))?;
                let mut ev = Event {
                    typ,
                    actor: Some(usize::from(at(2))).filter(|&a| a < 4),
                    ..Event::default()
                };
                let mut start = None;
                match typ {
                    "tsumo" => ev.pai = Some(name(at(4))),
                    "dahai" => (ev.pai, ev.tsumogiri) = (Some(name(at(4))), Some(at(5) & 1 != 0)),
                    "chi" | "pon" | "daiminkan" => {
                        (ev.pai, ev.target) = (Some(name(at(4))), Some(usize::from(at(3))));
                    }
                    "kakan" => ev.pai = Some(name(at(4))),
                    "dora" => ev.dora_marker = Some(name(at(4))),
                    "start_kyoku" => {
                        let one = |i: usize| self.0[i][ky];
                        let score = |j: usize| {
                            let b = &self.0[13][4 * (4 * ky + j)..][..4];
                            i32::from_le_bytes([b[0], b[1], b[2], b[3]])
                        };
                        let hands = &self.0[14][52 * ky..][..52];
                        start = Some(Start {
                            bakaze: ["E", "S", "W", "N"].get(usize::from(one(8))).ok_or("a round wind")?,
                            honba: one(9),
                            kyotaku: u32::from(one(10)),
                            oya: one(11),
                            scores: [score(0), score(1), score(2), score(3)],
                            dora_marker: name(one(12)),
                            tehais: hands.chunks(13).map(|h| h.iter().map(|&t| name(t)).collect()).collect(),
                        });
                        ky += 1;
                    }
                    _ => {}
                }
                if matches!(typ, "chi" | "pon" | "daiminkan" | "kakan" | "ankan") {
                    let used = &self.0[6][4 * r..][..4];
                    ev.consumed = used.iter().filter(|&&t| t != NONE).map(|&t| name(t)).collect();
                }
                Ok(Line { ev, start })
            })
            .collect()
    }

    /// The legal actions of decision row i and the tile drawn (its tsumogiri discard's).
    fn legal(&self, i: usize, seat: u8) -> Result<(Vec<Action>, Option<u8>), String> {
        let rows = self.int(19, i, 4)..self.int(19, i + 1, 4);
        let drawn = rows.clone().find(|&k| self.0[23][k] != 0).map(|k| self.0[21][k]);
        let legal = rows
            .map(|k| {
                let t = self.0[20][k];
                let typ = *TYPES.get(usize::from(t)).ok_or_else(|| format!("action type {t}"))?;
                let tile = Some(self.0[21][k]).filter(|&t| t != NONE);
                let used = self.0[22][4 * k..][..4].iter().copied().filter(|&t| t != NONE).collect();
                Ok(Action::new(typ, tile, used, Some(seat)))
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok((legal, drawn))
    }
}

impl Seats {
    /// A whole poll: the games that begin again are dropped, every controlled stream's new events fed, and every
    /// controlled decision row added.  Per such row, in the poll's order: its number in the poll and the place in its
    /// legal list of the action it plays without a choice (-1: a row of the next batch, numbered as in `add`).
    ///
    /// # Errors
    /// As `add`; a kan-select row.
    pub fn observe(&mut self, p: &Poll) -> Result<Vec<(i32, i32)>, String> {
        let ctrl = |g: usize, s: usize| p.0[24][4 * g + s] != 0;
        for g in 0..p.0[15].len() {
            if p.0[15][g] != 0 && (0..4).any(|s| ctrl(g, s)) {
                self.end(g as i32)?;
            }
        }
        self.guarded(|me| {
            for g in 0..p.0[15].len() {
                for s in (0..4).filter(|&s| ctrl(g, s)) {
                    let lines = p.lines(4 * g + s)?;
                    if !lines.is_empty() {
                        me.feed(g as i32, s, &lines)?;
                    }
                }
            }
            let mut out = Vec::new();
            for i in 0..p.0[17].len() {
                let (g, s) = (p.int(16, i, 4), p.0[17][i]);
                if !ctrl(g, usize::from(s)) {
                    continue;
                }
                if p.0[18][i] != 0 {
                    return Err(format!("a kan-select row at game {g} seat {s} (pxr answers kans exactly)"));
                }
                let (legal, drawn) = p.legal(i, s)?;
                let k = me.decide(g as i32, usize::from(s), legal, drawn)?;
                out.push((i as i32, k.map_or(-1, |k| k as i32)));
            }
            Ok(out)
        })
    }
}
