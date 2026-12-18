//! mjai events -> typed tenhou.net/6 log.
//!
//! mjai carries no han / fu / yaku, so every win in the result has an empty yaku list and a
//! point string rebuilt from the payers' deltas (see [`point_score`]).

use crate::mjai_format::{Event, Tile};
use crate::tu8;
use crate::tenhou_format::model::{
    Agari, Direction, ExtraRyuukyokuReason, IncomingTile, OutgoingTile, Round, RoundPlayer, RoundResult, RoundSettings, Rule, TenhouJson,
    Tile as TenhouTile,
};
use crate::tenhou_format::score::{RankedScore, Score};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ToTenhouError {
    #[error("cannot convert hidden tile `?` (hidden tiles have no Tenhou code)")]
    HiddenTile,

    #[error("event outside a kyoku: {0:?}")]
    EventOutsideKyoku(Event),

    #[error("invalid bakaze {0}: expected one of E, S, W, N")]
    InvalidBakaze(Tile),

    #[error("invalid kyoku number {0}: expected 1..=4")]
    InvalidKyoku(u8),

    #[error("invalid seat {0}: expected 0..=3")]
    InvalidSeat(u8),

    #[error("actor {actor} cannot call a tile from target {target}")]
    InvalidTarget { actor: u8, target: u8 },

    #[error("kakan by actor {actor} of {pai} has no matching earlier pon")]
    NoMatchingPon { actor: u8, pai: Tile },

    #[error("hora event without deltas (actor {actor}, target {target})")]
    MissingDeltas { actor: u8, target: u8 },

    #[error("kyoku {0} has no hora or ryukyoku event")]
    NoResult(u8),
}

pub type Result<T> = std::result::Result<T, ToTenhouError>;

fn tenhou_tile(tile: Tile) -> Result<TenhouTile> {
    tile.to_tenhou().ok_or(ToTenhouError::HiddenTile)
}

fn seat(actor: u8) -> Result<usize> {
    if actor < 4 {
        Ok(actor as usize)
    } else {
        Err(ToTenhouError::InvalidSeat(actor))
    }
}

/// Where the caller sits relative to `actor`: kamicha (the player before), toimen or shimocha.
fn call_direction(actor: u8, target: u8) -> Result<Direction> {
    seat(target)?;
    match (target + 4 - seat(actor)? as u8) % 4 {
        3 => Ok(Direction::Kamicha),
        2 => Ok(Direction::Toimen),
        1 => Ok(Direction::Shimocha),
        _ => Err(ToTenhouError::InvalidTarget { actor, target }),
    }
}

/// mjai ryukyoku reason -> (tenhou name, whether tenhou records point deltas for it).
///
/// The reason is matched ignoring case, `_` and `-`. Abortive draws carry no deltas in Tenhou logs.
fn ryukyoku_reason(reason: Option<&str>) -> (ExtraRyuukyokuReason, bool) {
    let key: String = reason.unwrap_or("exhaustive_draw").chars().filter(|c| *c != '_' && *c != '-').flat_map(char::to_lowercase).collect();
    match key.as_str() {
        "exhaustivedraw" => (ExtraRyuukyokuReason::Ryuukyoku, true),
        "nagashimangan" => (ExtraRyuukyokuReason::NagashiMangan, true),
        "kyushukyuhai" | "kyuushukyuuhai" => (ExtraRyuukyokuReason::KyuusyuKyuuhai, false),
        "suufonrenda" | "sufonrenda" => (ExtraRyuukyokuReason::SuufuuRenda, false),
        "suuchariichi" | "sucharichi" => (ExtraRyuukyokuReason::SuuchaRiichi, false),
        "suukansanra" | "sukansanra" => (ExtraRyuukyokuReason::SuukanSanra, false),
        "sanchaho" | "sanchahou" => (ExtraRyuukyokuReason::SanchaHoura, false),
        _ => (ExtraRyuukyokuReason::Ryuukyoku, true),
    }
}

/// The score string of one win, from the payers' deltas.
///
/// Ron is the discarder's loss, tsumo the payments of the other three. Honba is taken off the
/// payments; with several ron winners only the first (head-bump) winner is paid honba.
fn point_score(oya: u8, honba: u8, actor: u8, target: u8, deltas: &[i32; 4], first_winner: bool) -> Score {
    let honba = i32::from(honba);
    if actor != target {
        let bonus = if first_winner { honba * 300 } else { 0 };
        return Score::Ron(-deltas[target as usize] - bonus);
    }
    let pay = |s: u8| -deltas[s as usize] - honba * 100;
    let payers = (0..4).filter(|&s| s != actor);
    if actor == oya {
        Score::OyaTsumo(payers.map(pay).max().unwrap_or(0))
    } else {
        let ko = payers.filter(|&s| s != oya).map(pay).min().unwrap_or(0);
        Score::KoTsumo(ko, pay(oya))
    }
}

struct KyokuBuilder {
    round: u8,
    oya: u8,
    settings: RoundSettings,
    players: [RoundPlayer; 4],
    result: Option<RoundResult>,
    reach_pending: [bool; 4],
    /// Per actor: (deaka'd called tile, direction) of every pon, to find the direction of a later kakan.
    pon_calls: [Vec<(Tile, Direction)>; 4],
}

impl KyokuBuilder {
    fn new(event: &Event) -> Result<Self> {
        let Event::StartKyoku { bakaze, dora_marker, kyoku, honba, kyotaku, oya, scores, tehais } = event else {
            unreachable!("KyokuBuilder::new takes a start_kyoku event");
        };
        let wind = match bakaze.as_u8() {
            tu8!(E) => 0,
            tu8!(S) => 1,
            tu8!(W) => 2,
            tu8!(N) => 3,
            _ => return Err(ToTenhouError::InvalidBakaze(*bakaze)),
        };
        if !(1..=4).contains(kyoku) {
            return Err(ToTenhouError::InvalidKyoku(*kyoku));
        }
        if *oya >= 4 {
            return Err(ToTenhouError::InvalidSeat(*oya));
        }
        let round = wind * 4 + kyoku - 1;

        let mut players: [RoundPlayer; 4] = Default::default();
        for (player, hand) in players.iter_mut().zip(tehais) {
            player.hand = hand.iter().map(|&t| tenhou_tile(t)).collect::<Result<_>>()?;
        }

        Ok(Self {
            round,
            oya: *oya,
            settings: RoundSettings {
                kyoku: round,
                honba: *honba,
                kyoutaku: *kyotaku,
                points: scores.to_vec(),
                dora: vec![tenhou_tile(*dora_marker)?],
                ura_dora: vec![],
            },
            players,
            result: None,
            reach_pending: [false; 4],
            pon_calls: Default::default(),
        })
    }

    fn finish(self) -> Result<Round> {
        let result = self.result.ok_or(ToTenhouError::NoResult(self.round))?;
        Ok(Round { settings: self.settings, players: self.players.into(), result })
    }

    fn process_event(&mut self, event: &Event) -> Result<()> {
        match event {
            Event::None | Event::EndGame | Event::ReachAccepted { .. } => {}
            Event::Dora { dora_marker } => self.settings.dora.push(tenhou_tile(*dora_marker)?),
            Event::Tsumo { actor, pai } => self.players[seat(*actor)?].incoming.push(IncomingTile::Tsumo(tenhou_tile(*pai)?)),
            Event::Dahai { actor, pai, tsumogiri } => {
                let a = seat(*actor)?;
                // The riichi is marked on the declaring discard, not on reach_accepted: a
                // riichi tile that is ronned never gets reach_accepted.
                let riichi = std::mem::take(&mut self.reach_pending[a]);
                let out = match (*tsumogiri, riichi) {
                    (true, false) => OutgoingTile::Tsumogiri,
                    (true, true) => OutgoingTile::TsumogiriRiichi,
                    (false, false) => OutgoingTile::Discard(tenhou_tile(*pai)?),
                    (false, true) => OutgoingTile::Riichi(tenhou_tile(*pai)?),
                };
                self.players[a].outgoing.push(out);
            }
            Event::Chi { actor, pai, consumed, .. } => {
                // Chi only comes from kamicha.
                let combination = (tenhou_tile(*pai)?, tenhou_tile(consumed[0])?, tenhou_tile(consumed[1])?);
                self.players[seat(*actor)?].incoming.push(IncomingTile::Chii { combination });
            }
            Event::Pon { actor, target, pai, consumed } => {
                let a = seat(*actor)?;
                let dir = call_direction(*actor, *target)?;
                let (p, c0, c1) = (tenhou_tile(*pai)?, tenhou_tile(consumed[0])?, tenhou_tile(consumed[1])?);
                let combination = match dir {
                    Direction::Kamicha => (p, c0, c1),
                    Direction::Toimen => (c0, p, c1),
                    _ => (c0, c1, p),
                };
                self.players[a].incoming.push(IncomingTile::Pon { combination, dir });
                self.pon_calls[a].push((pai.deaka(), dir));
            }
            Event::Daiminkan { actor, target, pai, consumed } => {
                let a = seat(*actor)?;
                let dir = call_direction(*actor, *target)?;
                let (p, c0, c1, c2) = (tenhou_tile(*pai)?, tenhou_tile(consumed[0])?, tenhou_tile(consumed[1])?, tenhou_tile(consumed[2])?);
                let combination = match dir {
                    Direction::Kamicha => (p, c0, c1, c2),
                    Direction::Toimen => (c0, p, c1, c2),
                    _ => (c0, c1, c2, p),
                };
                self.players[a].incoming.push(IncomingTile::Daiminkan { combination, dir });
                // No discard follows a daiminkan (the rinshan draw comes next): Tenhou puts a 0.
                self.players[a].outgoing.push(OutgoingTile::Dummy);
            }
            Event::Ankan { actor, consumed } => {
                // The tenhou string is the three black tiles and then the (possibly red) fourth.
                let tile = consumed.iter().copied().find(|t| t.is_aka()).unwrap_or(consumed[3]);
                self.players[seat(*actor)?].outgoing.push(OutgoingTile::Ankan(tenhou_tile(tile)?));
            }
            Event::Kakan { actor, pai, consumed } => {
                let a = seat(*actor)?;
                let dir = self.pon_calls[a]
                    .iter()
                    .find(|(p, _)| *p == pai.deaka())
                    .map(|&(_, dir)| dir)
                    .ok_or(ToTenhouError::NoMatchingPon { actor: *actor, pai: *pai })?;
                let combination = (tenhou_tile(consumed[0])?, tenhou_tile(consumed[1])?, tenhou_tile(consumed[2])?);
                self.players[a].outgoing.push(OutgoingTile::Kakan { combination, dir, added: tenhou_tile(*pai)? });
            }
            Event::Reach { actor } => self.reach_pending[seat(*actor)?] = true,
            Event::Hora { actor, target, deltas, ura_markers } => {
                seat(*actor)?;
                seat(*target)?;
                let deltas = deltas.ok_or(ToTenhouError::MissingDeltas { actor: *actor, target: *target })?;
                if !matches!(self.result, Some(RoundResult::Agari { .. })) {
                    self.result = Some(RoundResult::Agari { agari_vec: vec![] });
                }
                let Some(RoundResult::Agari { agari_vec }) = &mut self.result else { unreachable!() };
                let score = point_score(self.oya, self.settings.honba, *actor, *target, &deltas, agari_vec.is_empty());
                agari_vec.push(Agari {
                    delta_points: deltas.to_vec(),
                    who: *actor,
                    from_who: *target,
                    pao_who: *actor, // pao == who means no pao
                    ranked_score: RankedScore { rank: None, score },
                    yaku: vec![],
                });
                if let Some(markers) = ura_markers.as_ref().filter(|m| !m.is_empty()) {
                    self.settings.ura_dora = markers.iter().map(|&t| tenhou_tile(t)).collect::<Result<_>>()?;
                }
            }
            Event::Ryukyoku { deltas, reason } => {
                let (reason, has_deltas) = ryukyoku_reason(reason.as_deref());
                let deltas = deltas.unwrap_or([0; 4]);
                let delta_points = if has_deltas || deltas.iter().any(|&d| d != 0) { deltas.to_vec() } else { vec![] };
                self.result = Some(RoundResult::Ryuukyoku { reason, delta_points });
            }
            Event::StartGame { .. } | Event::StartKyoku { .. } | Event::EndKyoku => {
                return Err(ToTenhouError::EventOutsideKyoku(event.clone()));
            }
        }
        Ok(())
    }
}

/// Convert an mjai event log to a tenhou.net/6 log.
///
/// The rule line is `般南喰赤` (`般東喰赤` when the `start_game` event has `kyoku_first == 4`),
/// unless `east_only` overrides it; the red-five flags follow `aka_flag`. Metadata that mjai
/// does not carry (version, rating, dan, final scores...) is left at its default.
pub fn mjai_to_tenhou(events: &[Event], east_only: Option<bool>) -> Result<TenhouJson> {
    let mut names = vec!["P0".to_string(), "P1".to_string(), "P2".to_string(), "P3".to_string()];
    let mut kyoku_first = 0;
    let mut aka_flag = true;
    let mut rounds = vec![];
    let mut current: Option<KyokuBuilder> = None;

    for event in events {
        match event {
            Event::StartGame { names: n, kyoku_first: k, aka_flag: a } => {
                names = n.to_vec();
                kyoku_first = *k;
                aka_flag = *a;
            }
            Event::EndGame | Event::None => {}
            Event::StartKyoku { .. } => current = Some(KyokuBuilder::new(event)?),
            Event::EndKyoku => {
                let kyoku = current.take().ok_or_else(|| ToTenhouError::EventOutsideKyoku(event.clone()))?;
                rounds.push(kyoku.finish()?);
            }
            _ => current.as_mut().ok_or_else(|| ToTenhouError::EventOutsideKyoku(event.clone()))?.process_event(event)?,
        }
    }

    let east = east_only.unwrap_or(kyoku_first == 4);
    Ok(TenhouJson {
        rounds,
        rule: Rule {
            disp: if east { "般東喰赤" } else { "般南喰赤" }.to_string(),
            aka51: aka_flag,
            aka52: aka_flag,
            aka53: aka_flag,
        },
        names,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(v: [i32; 4]) -> [i32; 4] {
        v
    }

    #[test]
    fn ron_with_honba() {
        // 2 honba: the discarder pays 3900 + 600
        let s = point_score(0, 2, 1, 2, &d([0, 4500, -4500, 0]), true);
        assert_eq!(s.to_string(), "3900点");
        assert_eq!(point_score(0, 0, 3, 0, &d([-8000, 0, 0, 8000]), true).to_string(), "8000点");
    }

    #[test]
    fn ko_tsumo() {
        // ko 1000-2000, 1 honba: payers lose 1100 / 1100 / 2100
        let s = point_score(0, 1, 2, 2, &d([-2100, -1100, 4300, -1100]), true);
        assert_eq!(s.to_string(), "1000-2000点");
    }

    #[test]
    fn oya_tsumo() {
        // oya 2000 all, 3 honba: payers lose 2300 each
        let s = point_score(1, 3, 1, 1, &d([-2300, 6900, -2300, -2300]), true);
        assert_eq!(s.to_string(), "2000点∀");
    }

    #[test]
    fn double_ron_only_first_winner_gets_honba() {
        // oya 0 discards... winners 1 and 2 ron seat 3, 1 honba
        let first = point_score(0, 1, 1, 3, &d([0, 5300, 0, -5300]), true);
        let second = point_score(0, 1, 2, 3, &d([0, 0, 2000, -2000]), false);
        assert_eq!(first.to_string(), "5000点");
        assert_eq!(second.to_string(), "2000点");
    }

    #[test]
    fn ryukyoku_names() {
        assert_eq!(ryukyoku_reason(None), (ExtraRyuukyokuReason::Ryuukyoku, true));
        assert_eq!(ryukyoku_reason(Some("kyushukyuhai")), (ExtraRyuukyokuReason::KyuusyuKyuuhai, false));
        assert_eq!(ryukyoku_reason(Some("Kyushu-Kyuhai")), (ExtraRyuukyokuReason::KyuusyuKyuuhai, false));
        assert_eq!(ryukyoku_reason(Some("fanpai")), (ExtraRyuukyokuReason::Ryuukyoku, true));
        assert_eq!(ryukyoku_reason(Some("SUUCHA_RIICHI")), (ExtraRyuukyokuReason::SuuchaRiichi, false));
        assert_eq!(ryukyoku_reason(Some("nagashi_mangan")), (ExtraRyuukyokuReason::NagashiMangan, true));
        assert_eq!(ryukyoku_reason(Some("sanchaho")).0, ExtraRyuukyokuReason::SanchaHoura);
    }
}
