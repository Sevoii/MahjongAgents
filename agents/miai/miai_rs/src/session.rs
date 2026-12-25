// SPDX-License-Identifier: MIT
// Ported from Mikiri (https://github.com/nanomena/mikiri, v2612, MIT License, Copyright (c) 2026 nanomena):
// the session-level parts of `src/mikiri/riichi/mjai_session.cpp` that do not need the network: the projector
// (`MjaiProjector::apply`, `project_current`, `decision_json`), decision gating (`acted`), the pending atomic-riichi
// cache (`consume_pending_riichi`) and `action_to_mjai_json`. 4-player only.
//! One viewer's encoder: applies MJAI events, emits network frames and maps policy ids back to MJAI actions.

use crate::event::*;
use crate::projection::{compute_legal_mask, project_actor_observation};
use crate::state::*;

/// An MJAI action in the shape of the oracle's `action_to_mjai_json` (tiles as tile37; -1 prints as `"?"`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MjaiAction {
    pub ty: &'static str,
    pub actor: Option<i32>,
    pub target: Option<i32>,
    pub pai: Option<i32>,
    pub tsumogiri: Option<bool>,
    pub consumed: Option<Vec<i32>>,
    pub reason: Option<&'static str>,
}

impl MjaiAction {
    fn bare(ty: &'static str) -> MjaiAction {
        MjaiAction {
            ty,
            actor: None,
            target: None,
            pai: None,
            tsumogiri: None,
            consumed: None,
            reason: None,
        }
    }

    pub fn to_json(&self) -> serde_json::Value {
        use serde_json::{Map, Value, json};
        let mut m = Map::new();
        m.insert("type".into(), json!(self.ty));
        if let Some(a) = self.actor {
            m.insert("actor".into(), json!(a));
        }
        if let Some(t) = self.target {
            m.insert("target".into(), json!(t));
        }
        if let Some(p) = self.pai {
            m.insert("pai".into(), json!(tile_name(p)));
        }
        if let Some(t) = self.tsumogiri {
            m.insert("tsumogiri".into(), json!(t));
        }
        if let Some(c) = &self.consumed {
            m.insert(
                "consumed".into(),
                Value::Array(c.iter().map(|&t| json!(tile_name(t))).collect()),
            );
        }
        if let Some(r) = self.reason {
            m.insert("reason".into(), json!(r));
        }
        Value::Object(m)
    }
}

/// What one event did to the encoder.
#[derive(Clone, Copy, Debug, Default)]
pub struct Applied {
    /// a frame (cells + mask) was written
    pub frame: bool,
    /// the event is `start_game` / `start_kyoku`: the network's per-stream history must be reset here
    pub reset_event: bool,
    /// (frame only) the history was reset since the previous frame
    pub frame_reset: bool,
    /// (frame only) the viewer has a legal non-NOOP decision on this frame
    pub acted: bool,
}

pub struct MikiriEncoder {
    pub seat: usize,
    pub bot: String,
    weights: [i32; 4],
    pub st: RiichiTableState,
    dist: DistanceCache,
    /// policy id of an atomic riichi discard chosen on the last decision frame (-1 = none)
    pending_riichi: i32,
    reset_pending: bool,
    /// mask of the last decision-capable frame emitted by `apply_into`; emptied by any later apply / consume_reach
    last_mask: Vec<u8>,
    /// first error that left the state possibly half-mutated; every later call must be refused
    broken: Option<String>,
}

impl MikiriEncoder {
    pub fn new(seat: usize, bot: &str, east_only: bool) -> Result<MikiriEncoder, String> {
        if seat >= PLAYERS {
            return Err("mikiri::riichi: viewer seat out of range for table".into());
        }
        let weights = bot_weights(bot)?;
        Ok(MikiriEncoder {
            seat,
            bot: bot.to_string(),
            weights,
            st: RiichiTableState::initial(east_only, weights),
            dist: DistanceCache::default(),
            pending_riichi: -1,
            reset_pending: false,
            last_mask: Vec::with_capacity(ACTIONS),
            broken: None,
        })
    }

    pub fn pending_riichi(&self) -> i32 {
        self.pending_riichi
    }

    /// The first error after which the encoder state is unreliable (a failed apply may have half-mutated it).
    pub fn broken(&self) -> Option<&str> {
        self.broken.as_deref()
    }

    /// Port of `MjaiSession::apply_event_only` plus frame emission. `cells` (KEYS*SLOTS) and `mask` (ACTIONS) are
    /// written only when the returned `frame` is set.
    ///
    /// Errors from the event application poison the encoder (see [`broken`](Self::broken)); the misuse check for a
    /// viewer `reach` with a riichi discard pending happens before any mutation and does not.
    pub fn apply_into(
        &mut self,
        ev: &Event,
        cells: &mut [i16],
        mask: &mut [u8],
    ) -> Result<Applied, String> {
        if self.pending_riichi >= 0 && ev.ty == EvType::Reach && ev.actor == self.seat as i32 {
            return Err("mikiri::riichi: the viewer's own reach arrived while a riichi discard is pending; \
                        call consume_reach before apply"
                .into());
        }
        self.guarded(|s| s.apply_inner(ev, cells, mask))
    }

    fn guarded<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, String>) -> Result<T, String> {
        if let Some(b) = &self.broken {
            return Err(format!(
                "encoder is in an error state after: {b}; create a new encoder"
            ));
        }
        let r = f(self);
        if let Err(e) = &r {
            self.broken = Some(e.clone());
        }
        r
    }

    fn apply_inner(
        &mut self,
        ev: &Event,
        cells: &mut [i16],
        mask: &mut [u8],
    ) -> Result<Applied, String> {
        self.last_mask.clear();
        let flags = apply_event(&mut self.st, self.seat, self.weights, ev)?;
        let seat_i = self.seat as i32;
        let emitted = flags.emit_frame && !self.st.viewer_hand_incomplete;
        if flags.reset_ring {
            // reset_hand_context
            self.pending_riichi = -1;
            self.reset_pending = true;
        }
        if emitted || (ev.ty == EvType::Reach && ev.actor == seat_i) {
            self.pending_riichi = -1;
        }
        let mut out = Applied {
            reset_event: flags.reset_ring,
            ..Applied::default()
        };
        if emitted {
            let dist = self.dist.get(&self.st, self.seat)?;
            project_actor_observation(&self.st, self.seat, dist, cells);
            compute_legal_mask(&self.st, self.seat, dist, mask);
            out.frame = true;
            out.frame_reset = self.reset_pending;
            self.reset_pending = false;
            out.acted = mask[ID_NOOP] == 0 && mask.iter().any(|&b| b != 0);
            self.last_mask.extend_from_slice(mask);
        }
        Ok(out)
    }

    /// If a decision frame chose an atomic riichi discard (`pending_riichi`) and `ev` is the viewer's own `reach`,
    /// apply the event (no frame) and return `(chosen policy id, the cached discard as a plain dahai)`.
    pub fn consume_reach(&mut self, ev: &Event) -> Result<Option<(i32, MjaiAction)>, String> {
        if self.pending_riichi < 0 || ev.ty != EvType::Reach || ev.actor != self.seat as i32 {
            return Ok(None);
        }
        self.guarded(|s| {
            let chosen = s.pending_riichi;
            let mut cells = [0i16; 0];
            let mut mask = [0u8; 0];
            let a = s.apply_inner(ev, &mut cells, &mut mask)?;
            debug_assert!(!a.frame);
            let reply = s
                .action_to_mjai(chosen - 4, true)
                .ok_or("mikiri::riichi: bad pending riichi id")?;
            Ok(Some((chosen, reply)))
        })
    }

    /// The live reply for choosing policy id `id` on the latest frame (`reach` for an atomic riichi discard, which is
    /// remembered so that the viewer's own `reach` event is answered by [`consume_reach`](Self::consume_reach)).
    ///
    /// Only an id that is legal on the last decision frame (the one `apply` emitted, with no apply / consume_reach
    /// since) is accepted. Any choice replaces a stale pending riichi.
    pub fn choose(&mut self, id: i32) -> Result<MjaiAction, String> {
        if let Some(b) = &self.broken {
            return Err(format!(
                "encoder is in an error state after: {b}; create a new encoder"
            ));
        }
        let mask = &self.last_mask;
        if mask.is_empty() {
            return Err("mikiri::riichi: choose: there is no current decision frame".into());
        }
        if id < 0 || id as usize >= ACTIONS || mask[id as usize] == 0 {
            return Err(format!(
                "mikiri::riichi: choose: policy id {id} is not legal on the current frame"
            ));
        }
        let reply = self
            .action_to_mjai(id, true)
            .ok_or_else(|| format!("mikiri::riichi: policy id {id} has no MJAI action"))?;
        self.pending_riichi =
            if (id as usize) < ID_PASS && (4..=7).contains(&(id as usize % TILE_FAMILIES)) {
                id
            } else {
                -1
            };
        Ok(reply)
    }

    /// The viewer's distinct physical tile ids (hand37) in ascending order.
    pub fn held(&self) -> Vec<u8> {
        (0..37u8)
            .filter(|&t| self.st.seats[self.seat].hand37[t as usize] > 0)
            .collect()
    }

    /// `[(policy id, MJAI action)]` for every set mask entry that has an action (`decision_json`).
    pub fn action_table(&self, mask: &[u8]) -> Vec<(i32, MjaiAction)> {
        let mut out = Vec::new();
        for (id, &m) in mask.iter().enumerate().take(ACTIONS) {
            if m == 0 {
                continue;
            }
            if let Some(a) = self.action_to_mjai(id as i32, false) {
                out.push((id as i32, a));
            }
        }
        out
    }

    /// Port of `action_to_mjai_json` (`live` = the reply sent to the server: riichi is just `reach`).
    pub fn action_to_mjai(&self, id: i32, live: bool) -> Option<MjaiAction> {
        if id < 0 || id as usize >= ACTIONS {
            return None;
        }
        let id = id as usize;
        let seat = self.seat as i32;
        let st = &self.st;
        let vs = &st.seats[self.seat];
        if id == ID_PASS {
            return Some(MjaiAction::bare("none"));
        }
        if id == ID_KYUUSHU {
            let mut a = MjaiAction::bare("ryukyoku");
            a.actor = Some(seat);
            a.reason = Some("kyuushu");
            return Some(a);
        }
        if id >= ID_PASS {
            return None;
        }
        let row = id / TILE_FAMILIES;
        let fam = id % TILE_FAMILIES;
        let tt = row as i32;
        let rid = tile_type_red_id(tt);
        let mk = |ty: &'static str| {
            let mut a = MjaiAction::bare(ty);
            a.actor = Some(seat);
            a
        };
        match fam {
            4..=7 => {
                if live {
                    return Some(mk("reach"));
                }
                let red = fam == 5 || fam == 7;
                let mut a = mk("reach_dahai");
                a.pai = Some(if red && rid >= 0 { rid } else { tt });
                a.tsumogiri = Some(fam == 6 || fam == 7);
                Some(a)
            }
            0..=3 => {
                let red = fam == 1 || fam == 3;
                let mut a = mk("dahai");
                a.pai = Some(if red && rid >= 0 { rid } else { tt });
                a.tsumogiri = Some(fam == 2 || fam == 3);
                Some(a)
            }
            8 => {
                for m in 0..vs.meld_count as usize {
                    let mr = &vs.melds[m];
                    if mr.active && mr.is_pon && mr.target_type == tt {
                        let t37 = if rid >= 0 && vs.hand37[rid as usize] > 0 {
                            rid
                        } else {
                            tt
                        };
                        let c0 = if mr.contains_red && rid >= 0 { rid } else { tt };
                        let mut a = mk("kakan");
                        a.pai = Some(t37);
                        a.consumed = Some(vec![c0, tt, tt]);
                        return Some(a);
                    }
                }
                let mut c = Vec::with_capacity(4);
                if rid >= 0 && vs.hand37[rid as usize] > 0 {
                    c.push(rid);
                }
                while c.len() < 4 {
                    c.push(tt);
                }
                let mut a = mk("ankan");
                a.consumed = Some(c);
                Some(a)
            }
            9 => {
                let mut a = mk("hora");
                a.target = Some(seat);
                a.pai = Some(st.last_draw);
                Some(a)
            }
            10 => {
                let mut a = mk("hora");
                a.target = Some(st.claim_from);
                a.pai = Some(st.claim_tile);
                Some(a)
            }
            11 | 12 => {
                let c0 = if fam == 12 && rid >= 0 { rid } else { tt };
                let mut a = mk("pon");
                a.target = Some(st.claim_from);
                a.pai = Some(st.claim_tile);
                a.consumed = Some(vec![c0, tt]);
                Some(a)
            }
            13 => {
                let mut c = Vec::with_capacity(3);
                if rid >= 0 && vs.hand37[rid as usize] > 0 {
                    c.push(rid);
                }
                while c.len() < 3 {
                    c.push(tt);
                }
                let mut a = mk("daiminkan");
                a.target = Some(st.claim_from);
                a.pai = Some(st.claim_tile);
                a.consumed = Some(c);
                Some(a)
            }
            14..=19 => {
                let use_red = fam >= 17;
                let pos = ((fam - 14) % 3) as i32;
                let low_t = tt - pos;
                let mut c_types = [0i32; 2];
                let mut ci = 0;
                for off in 0..3 {
                    if low_t + off != tt {
                        c_types[ci] = low_t + off;
                        ci += 1;
                    }
                }
                let pick = |ct: i32| {
                    let cr = tile_type_red_id(ct);
                    if use_red && cr >= 0 && vs.hand37[cr as usize] > 0 {
                        cr
                    } else {
                        ct
                    }
                };
                let mut a = mk("chi");
                a.target = Some(st.claim_from);
                a.pai = Some(st.claim_tile);
                a.consumed = Some(vec![pick(c_types[0]), pick(c_types[1])]);
                Some(a)
            }
            _ => Some(MjaiAction::bare("none")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(s: &str) -> Event {
        Event::from_json_str(s).unwrap()
    }

    fn feed(enc: &mut MikiriEncoder, s: &str) -> (Applied, Vec<i16>, Vec<u8>) {
        let mut cells = vec![0i16; KEYS * SLOTS];
        let mut mask = vec![0u8; ACTIONS];
        let a = enc.apply_into(&ev(s), &mut cells, &mut mask).unwrap();
        (a, cells, mask)
    }

    const START: &str = r#"{"type":"start_kyoku","bakaze":"E","dora_marker":"9s","kyoku":1,"honba":0,"kyotaku":0,"oya":0,
        "scores":[25000,25000,25000,25000],"tehais":[["1m","2m","3m","4p","5p","6p","7s","8s","9s","E","E","S","S"],
        ["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],
        ["?","?","?","?","?","?","?","?","?","?","?","?","?"]]}"#;

    #[test]
    fn start_resets_and_draw_is_a_decision() {
        let mut enc = MikiriEncoder::new(0, "B", false).unwrap();
        let (a, ..) = feed(
            &mut enc,
            r#"{"type":"start_game","names":["a","b","c","d"]}"#,
        );
        assert!(a.reset_event && !a.frame);
        let (a, ..) = feed(&mut enc, START);
        assert!(a.reset_event && !a.frame);
        let (a, cells, mask) = feed(&mut enc, r#"{"type":"tsumo","actor":0,"pai":"C"}"#);
        assert!(a.frame && a.frame_reset && a.acted);
        assert_eq!(mask[ID_NOOP], 0);
        assert!(cells.iter().any(|&c| c >= 0));
        // tsumogiri of the drawn C (row 33, family 2) and a tedashi of 1m (row 0, family 0) are legal
        assert_eq!(mask[33 * TILE_FAMILIES + 2], 1);
        assert_eq!(mask[0], 1);
        assert_eq!(enc.held().len(), 12); // 1m 2m 3m 4p 5p 6p 7s 8s 9s E S C
        let r = enc.choose((33 * TILE_FAMILIES + 2) as i32).unwrap();
        assert_eq!(
            r.to_json(),
            serde_json::json!({"type":"dahai","actor":0,"pai":"C","tsumogiri":true})
        );
        let (a, ..) = feed(
            &mut enc,
            r#"{"type":"dahai","actor":0,"pai":"C","tsumogiri":true}"#,
        );
        assert!(a.frame && !a.frame_reset && !a.acted);
    }

    #[test]
    fn other_seat_events_without_hand_tile_do_not_change_held_and_unknown_draw_hides_frames() {
        let mut enc = MikiriEncoder::new(1, "A", false).unwrap();
        feed(&mut enc, START);
        // viewer 1 holds only unknown tiles: the hand is incomplete, so no frame is emitted
        let (a, ..) = feed(&mut enc, r#"{"type":"tsumo","actor":0,"pai":"?"}"#);
        assert!(!a.frame);
        assert!(MikiriEncoder::new(0, "H", true).is_ok());
        assert!(MikiriEncoder::new(0, "Q", false).is_err());
    }

    #[test]
    fn distances_are_computed_once_per_hand() {
        let mut enc = MikiriEncoder::new(0, "B", false).unwrap();
        feed(&mut enc, START);
        let mut runs = |s: &str| {
            let (a, cells, _) = feed(&mut enc, s);
            assert!(a.frame);
            // the same frame as from distances computed afresh
            let mut fresh = vec![0i16; KEYS * SLOTS];
            let dist = DistanceCache::default().get(&enc.st, 0).unwrap().clone();
            project_actor_observation(&enc.st, 0, &dist, &mut fresh);
            assert!(cells == fresh);
            enc.dist.runs
        };
        assert_eq!(runs(r#"{"type":"tsumo","actor":0,"pai":"C"}"#), 1);
        assert_eq!(runs(r#"{"type":"dahai","actor":0,"pai":"C","tsumogiri":true}"#), 2);
        assert_eq!(runs(r#"{"type":"tsumo","actor":1,"pai":"?"}"#), 2);
        assert_eq!(runs(r#"{"type":"dahai","actor":1,"pai":"9m","tsumogiri":true}"#), 2);
        assert_eq!(runs(r#"{"type":"tsumo","actor":0,"pai":"P"}"#), 3);
        assert_eq!(runs(r#"{"type":"dahai","actor":0,"pai":"P","tsumogiri":true}"#), 3); // the hand from before the draw
        assert_eq!(runs(r#"{"type":"tsumo","actor":0,"pai":"P"}"#), 3); // the same draw again
        assert_eq!(runs(r#"{"type":"dahai","actor":0,"pai":"1m","tsumogiri":false}"#), 4);
    }

    #[test]
    fn riichi_choice_is_cached_for_the_reach_event() {
        let mut enc = MikiriEncoder::new(0, "B", false).unwrap();
        feed(&mut enc, START);
        // tenpai (shanpon... 123m 456p 789s EE SS + C): 1m..: draw C and riichi-discard C
        let (a, _, mask) = feed(&mut enc, r#"{"type":"tsumo","actor":0,"pai":"C"}"#);
        let id = 33 * TILE_FAMILIES + 6; // riichi tsumogiri of the drawn C
        assert!(a.acted && mask[id] == 1);
        let reply = enc.choose(id as i32).unwrap();
        assert_eq!(
            reply.to_json(),
            serde_json::json!({"type":"reach","actor":0})
        );
        assert_eq!(enc.pending_riichi(), id as i32);
        let (cid, discard) = enc
            .consume_reach(&ev(r#"{"type":"reach","actor":0}"#))
            .unwrap()
            .unwrap();
        assert_eq!(cid, id as i32);
        assert_eq!(
            discard.to_json(),
            serde_json::json!({"type":"dahai","actor":0,"pai":"C","tsumogiri":true})
        );
        assert_eq!(enc.pending_riichi(), -1);
    }
}
