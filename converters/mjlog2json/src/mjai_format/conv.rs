// SPDX-License-Identifier: Apache-2.0
// Derived from convlog/src/conv.rs of https://github.com/Equim-chan/mjai-reviewer (Equim, Apache-2.0: LICENSE-APACHE).
// Changed: reads this crate's typed tenhou model, other tile type, checks and errors, more draw and riichi cases.
use crate::mjai_format::mjai::Event;
use crate::mjai_format::Tile;
use crate::tenhou_format::model::{self as th, Direction, IncomingTile, OutgoingTile, Round, RoundResult, TenhouJson};
use std::collections::hash_map::Entry;

use ahash::AHashMap;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConvertError {
    #[error("not a four-player game")]
    NotFourPlayer,

    #[error("expected 4 player names, found {0}")]
    InvalidNames(usize),

    #[error("expected 4 players in kyoku {kyoku} honba {honba}, found {found}")]
    InvalidPlayerCount { kyoku: u8, honba: u8, found: usize },

    #[error("expected 13 haipai tiles for actor {actor} at kyoku {kyoku} honba {honba}, found {found}")]
    InvalidHand { kyoku: u8, honba: u8, actor: u8, found: usize },

    #[error("expected 4 scores at kyoku {kyoku} honba {honba}, found {found}")]
    InvalidScores { kyoku: u8, honba: u8, found: usize },

    #[error("invalid meld direction for actor {actor} at kyoku {kyoku} honba {honba}")]
    InvalidDirection { kyoku: u8, honba: u8, actor: u8 },

    #[error("insufficient dora indicators: at kyoku {kyoku} honba {honba}")]
    InsufficientDoraIndicators { kyoku: u8, honba: u8 },

    #[error(
        "insufficient take sequence size: \
        at kyoku {kyoku} honba {honba} for actor {actor}"
    )]
    InsufficientTakes { kyoku: u8, honba: u8, actor: u8 },

    #[error(
        "insufficient discard sequence size: \
        at kyoku {kyoku} honba {honba} for actor {actor}"
    )]
    InsufficientDiscards { kyoku: u8, honba: u8, actor: u8 },

    #[error(
        "unexpected naki: \
        at kyoku {kyoku} honba {honba} for actor {actor}: \
        action {action:?}, expected tile {last_discard} \
        from {last_actor:?}"
    )]
    UnexpectedNaki {
        action: Event,
        last_discard: Tile,
        last_actor: Option<u8>,
        kyoku: u8,
        honba: u8,
        actor: u8,
    },
}

pub type Result<T> = std::result::Result<T, ConvertError>;

#[derive(Debug)]
struct BackTrack {
    use_the_first_branch: bool,
}

/// Transform a tenhou.net/6 log into mjai format.
pub fn tenhou_to_mjai(log: &TenhouJson) -> Result<Vec<Event>> {
    let disp = &log.rule.disp;
    if disp.contains('三') || disp.contains("3-Player") {
        return Err(ConvertError::NotFourPlayer);
    }
    let kyoku_first = if disp.contains('東') || disp.contains("East") { 4 } else { 0 };
    let names: [String; 4] = log
        .names
        .clone()
        .try_into()
        .map_err(|v: Vec<String>| ConvertError::InvalidNames(v.len()))?;

    let mut events = vec![Event::StartGame {
        kyoku_first,
        aka_flag: log.rule.aka51 || log.rule.aka52 || log.rule.aka53,
        names,
    }];

    for round in &log.rounds {
        events.extend(tenhou_kyoku_to_mjai_events(round)?);
    }

    events.push(Event::EndGame);
    Ok(events)
}

fn to_four<T: Copy>(v: &[T]) -> Option<[T; 4]> {
    <[T; 4]>::try_from(v).ok()
}

fn tenhou_kyoku_to_mjai_events(round: &Round) -> Result<Vec<Event>> {
    let kyoku_num = round.settings.kyoku;
    let honba = round.settings.honba;
    let kyotaku = round.settings.kyoutaku;

    if round.players.len() != 4 {
        return Err(ConvertError::InvalidPlayerCount { kyoku: kyoku_num, honba, found: round.players.len() });
    }
    let scoreboard = to_four(&round.settings.points).ok_or(ConvertError::InvalidScores {
        kyoku: kyoku_num,
        honba,
        found: round.settings.points.len(),
    })?;
    let dora_indicators: Vec<Tile> = round.settings.dora.iter().map(|&t| Tile::from(t)).collect();
    let ura_indicators: Vec<Tile> = round.settings.ura_dora.iter().map(|&t| Tile::from(t)).collect();

    let mut haipai = [[Tile::HIDDEN; 13]; 4];
    for (a, player) in round.players.iter().enumerate() {
        let hand: Vec<Tile> = player.hand.iter().map(|&t| Tile::from(t)).collect();
        haipai[a] = <[Tile; 13]>::try_from(hand.as_slice()).map_err(|_| ConvertError::InvalidHand {
            kyoku: kyoku_num,
            honba,
            actor: a as u8,
            found: hand.len(),
        })?;
    }

    // First of all, transform all takes and discards to events.
    let (take_events, discard_events): (Vec<_>, Vec<_>) = round
        .players
        .iter()
        .enumerate()
        .map(|(a, p)| parse_takes_and_discards_to_mjai(a as u8, kyoku_num, honba, &p.incoming, &p.outgoing))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .unzip();

    let end_events = end_kyoku_events(round, &ura_indicators)?;

    // Prepare for backtracks.
    let mut backtracks = AHashMap::new();

    // Then emit the events in order.
    let oya = kyoku_num % 4;
    let bakaze = match kyoku_num / 4 {
        0 => Tile::EAST,
        1 => Tile::SOUTH,
        2 => Tile::WEST,
        _ => Tile::NORTH,
    };

    let attempt = |backtracks: &mut AHashMap<Tile, BackTrack>| -> Result<Vec<Event>> {
        let mut events = vec![];

        let mut dora_feed = dora_indicators.clone().into_iter();
        events.push(Event::StartKyoku {
            bakaze,
            kyoku: kyoku_num % 4 + 1,
            honba: honba,
            kyotaku,
            dora_marker: dora_feed
                .next()
                .ok_or(ConvertError::InsufficientDoraIndicators {
                    kyoku: kyoku_num,
                    honba: honba,
                })?,
            oya,
            scores: scoreboard,
            tehais: haipai,
        });

        let mut discard_sets: Vec<_> = (0..4)
            .map(|a| {
                let mut m = AHashMap::new();
                for discard in &discard_events[a] {
                    if let Event::Dahai { pai, .. } = *discard {
                        m.entry(pai).and_modify(|v| *v += 1).or_insert(1);
                    }
                }
                m
            })
            .collect();
        let mut take_idxs = [0; 4];
        let mut discard_idxs = [0; 4];

        let mut reach_flag: Option<usize> = None;
        let mut last_discard = Tile::HIDDEN;
        let mut last_actor: Option<u8> = None;
        let mut need_new_dora_at_discard = false;
        // This is for Kakan only because chankan is possible until an actual
        // tsumo.
        let mut need_new_dora_at_tsumo = false;

        let mut actor = oya as usize;

        loop {
            // Start to process a take event.
            let take = take_events[actor].get(take_idxs[actor]).ok_or(
                ConvertError::InsufficientTakes {
                    kyoku: kyoku_num,
                    honba: honba,
                    actor: actor as u8,
                },
            )?;
            take_idxs[actor] += 1;

            if let Some((target, pai)) = take.naki_info() {
                if pai != last_discard
                    || last_actor.is_some_and(|a| a != target || a == actor as u8)
                {
                    return Err(ConvertError::UnexpectedNaki {
                        action: take.clone(),
                        last_discard,
                        last_actor,
                        kyoku: kyoku_num,
                        honba: honba,
                        actor: actor as u8,
                    });
                }
            }

            // If a reach event was emitted before, set it as accepted now.
            if let Some(actor) = reach_flag.take() {
                events.push(Event::ReachAccepted { actor: actor as u8 });
            }

            // If the take is daiminkan, immediately consume the next take event
            // from the same actor.
            match *take {
                Event::Daiminkan { .. } => {
                    // Not sure if this is really needed.
                    if need_new_dora_at_discard {
                        events.push(Event::Dora {
                            dora_marker: dora_feed.next().ok_or(
                                ConvertError::InsufficientDoraIndicators {
                                    kyoku: kyoku_num,
                                    honba: honba,
                                },
                            )?,
                        });
                    }

                    events.push(take.clone());
                    need_new_dora_at_discard = true;
                    continue;
                }

                // This is for Kakan only because chankan is possible until an
                // actual tsumo.
                Event::Tsumo { .. } if need_new_dora_at_tsumo => {
                    events.push(Event::Dora {
                        dora_marker: dora_feed.next().ok_or(
                            ConvertError::InsufficientDoraIndicators {
                                kyoku: kyoku_num,
                                honba: honba,
                            },
                        )?,
                    });
                    need_new_dora_at_tsumo = false;
                }

                _ => (),
            };

            // Emit the take event.
            events.push(take.clone());

            // Check if the kyoku ends here, can be ryukyoku (九種九牌) or tsumo.
            // Here it simply checks if there is no more discard for current actor.
            if discard_idxs[actor] >= discard_events[actor].len() {
                events.extend(end_events.iter().cloned());
                break;
            }

            // Start to process a discard event.
            let discard = discard_events[actor]
                .get(discard_idxs[actor])
                .ok_or(ConvertError::InsufficientDiscards {
                    kyoku: kyoku_num,
                    honba: honba,
                    actor: actor as u8,
                })?
                .clone();
            discard_idxs[actor] += 1;

            // Record the pai to check if someone naki it.
            if let Event::Dahai { pai, .. } = discard {
                last_discard = pai;
                discard_sets[actor].entry(pai).and_modify(|v| *v -= 1);
            }

            // Process previous minkan.
            if need_new_dora_at_discard {
                match discard {
                    Event::Dahai { .. } | Event::Ankan { .. } => {
                        events.push(Event::Dora {
                            dora_marker: dora_feed.next().ok_or(
                                ConvertError::InsufficientDoraIndicators {
                                    kyoku: kyoku_num,
                                    honba: honba,
                                },
                            )?,
                        });
                        need_new_dora_at_discard = false;
                    }

                    Event::Kakan { .. } => {
                        need_new_dora_at_tsumo = true;
                    }
                    _ => (),
                };
            }

            // Emit the discard event.
            events.push(discard.clone());

            // Process reach declare.
            //
            // A reach declare consists of two events (reach
            // + dahai).
            if let Event::Reach { .. } = discard {
                reach_flag = Some(actor);

                let dahai = discard_events[actor]
                    .get(discard_idxs[actor])
                    .ok_or(ConvertError::InsufficientDiscards {
                        kyoku: kyoku_num,
                        honba: honba,
                        actor: actor as u8,
                    })?
                    .clone();
                discard_idxs[actor] += 1;
                if let Event::Dahai { pai, .. } = dahai {
                    last_discard = pai;
                    discard_sets[actor].entry(pai).and_modify(|v| *v -= 1);
                }
                events.push(dahai);
            }

            // Check if the kyoku ends here, can be ryukyoku or ron.
            //
            // Here it simply checks if there is no more take for every single
            // actor.
            if (0..4).all(|a| take_idxs[a] >= take_events[a].len()) {
                // The riichi that makes four of them ends the round, but its stick is paid.
                if let (Some(a), RoundResult::Ryuukyoku { reason, .. }) = (reach_flag, &round.result) {
                    if *reason != th::ExtraRyuukyokuReason::SanchaHoura {
                        events.push(Event::ReachAccepted { actor: a as u8 });
                    }
                }
                events.extend(end_events.iter().cloned());
                break;
            }

            // Check if the last discard was ankan or kakan.
            //
            // For kan, it will immediately consume the next take event from the
            // same actor.
            match discard {
                Event::Ankan { .. } => {
                    // ankan triggers a dora event immediately.
                    events.push(Event::Dora {
                        dora_marker: dora_feed.next().ok_or(
                            ConvertError::InsufficientDoraIndicators {
                                kyoku: kyoku_num,
                                honba: honba,
                            },
                        )?,
                    });
                    continue;
                }
                Event::Kakan { .. } => {
                    need_new_dora_at_discard = true;
                    continue;
                }
                _ => (),
            }

            // Decide who is the next actor.
            //
            // For most of the time, if someone takes naki of the previous discard,
            // then it will be him, otherwise it will be the shimocha.
            //
            // There are some edge cases when there are multiple candidates for the
            // next actor, which will be handled by the second pass of the filter.
            last_actor = Some(actor as u8);
            actor = (0..4)
                .filter(|&a| a != actor)
                // First pass, filter the naki that takes the specific tile from the
                // specific target.
                .filter_map(|a| {
                    if let Some(take) = take_events[a].get(take_idxs[a]) {
                        if let Some((target, pai)) = take.naki_info() {
                            if target == (actor as u8) && pai == last_discard {
                                return Some((a, take.naki_to_ord()));
                            }
                        }
                    }

                    None
                })
                // Second pass, compare the nakis and filter out the final
                // candidate.
                //
                // If a Chi and a Pon that calls the same tile from the same actor
                // can take place at the same time, then Pon must be the first to
                // take place, because if the Chi is the first instead, then the Pon
                // will be impossible to take as he will have no chance to Pon from
                // the same actor without Tsumo first.
                //
                // There is one exception to make the Chi legal though - the actor
                // takes another naki (Pon) before him, which is rare to be seen and
                // it seems not possible to properly describe it on tenhou.net/6.
                .max_by_key(|&(_, naki_ord)| naki_ord)
                .map(|(a, _)| a)
                // Backtracking, mitigate the real-naki-of-two-identical-discard
                // problem. If you are wondering, check `confusing_nakis` in
                // testdata and load them into tenhou.net/6 to see what the problem
                // is.
                //
                // Basically, the condition of such problem to occur is when actor A
                // discard the exact same pai at the next step, without giving actor
                // B any chance to tsumo, while actor B actually pon'd this pai. In
                // the end, we are not sure which one of the two identical dahais
                // actor A make is corresponding to actor B's pon.
                //
                // I really can't think of a better way to solve this.
                .and_then(|a| {
                    if discard_idxs[actor] >= discard_events[actor].len() {
                        // There is no more discard for this actor, so no chance for
                        // the problem to exist.
                        return Some(a);
                    }

                    let has_same_dahai_in_future = discard_sets[actor]
                        .get(&last_discard)
                        .is_some_and(|&v| v > 0);
                    if !has_same_dahai_in_future {
                        // no candidate
                        return Some(a);
                    }

                    match backtracks.entry(last_discard) {
                        Entry::Vacant(v) => {
                            // Try taking the first dahai as the real naki.
                            v.insert(BackTrack {
                                use_the_first_branch: true,
                            });
                            Some(a)
                        }
                        Entry::Occupied(mut o) => {
                            // This is where the backtrack happens.
                            let bc = o.get_mut();
                            if bc.use_the_first_branch {
                                // When this branch is reached, it is likely the
                                // first branch has failed, that is, the real naki
                                // doesn't seem to be the first discard, so we will
                                // try the second discard.
                                bc.use_the_first_branch = false;
                            } else {
                                // Both branches are wrong, backtrack further to the
                                // previous point of divergence.
                                //
                                // None is still returned here to trigger an error
                                // at the end of the outer function so that the
                                // backtrack can continue.
                                o.remove_entry();
                            }
                            None
                        }
                    }
                })
                .unwrap_or((actor + 1) % 4);
        }

        Ok(events)
    };

    let mut first_error = None;
    loop {
        match attempt(&mut backtracks) {
            Ok(events) => return Ok(events),
            Err(err) => {
                first_error = first_error.or(Some(err));
                if backtracks.is_empty() {
                    return Err(first_error.unwrap());
                }
            }
        };
    }
}

fn parse_takes_and_discards_to_mjai(
    actor: u8,
    kyoku: u8,
    honba: u8,
    incoming: &[IncomingTile],
    outgoing: &[OutgoingTile],
) -> Result<(Vec<Event>, Vec<Event>)> {
    let mjai_takes = take_action_to_events(actor, kyoku, honba, incoming)?;
    let mut mjai_discards = discard_action_to_events(actor, outgoing);
    finalize_discards(&mjai_takes, &mut mjai_discards);

    Ok((mjai_takes, mjai_discards))
}

/// 1. fill in possible tsumogiri pais
/// 2. skip discards of daiminkans
fn finalize_discards(takes: &[Event], discards: &mut Vec<Event>) {
    let mut di = 0;
    for take in takes {
        if di >= discards.len() {
            break;
        }

        if matches!(discards[di], Event::Reach { .. }) {
            di += 1;
        }

        if let Event::Dahai {
            pai,
            tsumogiri,
            actor,
        } = discards[di]
        {
            if tsumogiri {
                if let Event::Tsumo { pai: tsumo, .. } = *take {
                    discards[di] = Event::Dahai {
                        pai: tsumo,
                        tsumogiri,
                        actor,
                    }
                }
            } else if pai == Tile::HIDDEN {
                // `take` is daiminkan, skip one discard and immediately consume
                // the next take.
                discards.remove(di);
                continue;
            }
        };

        di += 1;
    }
}

fn take_action_to_events(actor: u8, kyoku: u8, honba: u8, takes: &[IncomingTile]) -> Result<Vec<Event>> {
    let bad_dir = || ConvertError::InvalidDirection { kyoku, honba, actor };
    // Seat of the player `rel` seats to the left of `actor` (1 = shimocha, 2 = toimen, 3 = kamicha).
    let seat = |rel: u8| (actor + rel) % 4;
    let m = |t: th::Tile| Tile::from(t);

    takes
        .iter()
        .map(|take| match *take {
            IncomingTile::Tsumo(t) => Ok(Event::Tsumo { actor, pai: m(t) }),

            // you can only chi from kamicha right...?
            IncomingTile::Chii { combination: (t1, t2, t3) } => Ok(Event::Chi {
                actor,
                target: seat(3),
                pai: m(t1),
                consumed: [m(t2), m(t3)],
            }),

            // the called tile sits where the direction marker was in the tenhou string:
            // "p252525" kamicha, "12p1212" toimen, "3737p37" shimocha.
            IncomingTile::Pon { combination: (t1, t2, t3), dir } => {
                let (target, pai, consumed) = match dir {
                    Direction::Kamicha => (seat(3), t1, [t2, t3]),
                    Direction::Toimen => (seat(2), t2, [t1, t3]),
                    Direction::Shimocha => (seat(1), t3, [t1, t2]),
                    Direction::SelfSeat => return Err(bad_dir()),
                };
                Ok(Event::Pon { actor, target, pai: m(pai), consumed: [m(consumed[0]), m(consumed[1])] })
            }

            // "m39393939" kamicha, "26m262626" toimen, "131313m13" shimocha.
            IncomingTile::Daiminkan { combination: (t1, t2, t3, t4), dir } => {
                let (target, pai, consumed) = match dir {
                    Direction::Kamicha => (seat(3), t1, [t2, t3, t4]),
                    Direction::Toimen => (seat(2), t2, [t1, t3, t4]),
                    Direction::Shimocha => (seat(1), t4, [t1, t2, t3]),
                    Direction::SelfSeat => return Err(bad_dir()),
                };
                Ok(Event::Daiminkan {
                    actor,
                    target,
                    pai: m(pai),
                    consumed: [m(consumed[0]), m(consumed[1]), m(consumed[2])],
                })
            }
        })
        .collect()
}

fn discard_action_to_events(actor: u8, discards: &[OutgoingTile]) -> Vec<Event> {
    let mut ret = vec![];

    for discard in discards {
        match *discard {
            OutgoingTile::Discard(t) => ret.push(Event::Dahai { actor, pai: Tile::from(t), tsumogiri: false }),

            // must be filled later
            OutgoingTile::Tsumogiri => ret.push(Event::Dahai { actor, pai: Tile::HIDDEN, tsumogiri: true }),

            // A reach declare consists of two events (reach + dahai).
            OutgoingTile::Riichi(t) => {
                ret.push(Event::Reach { actor });
                ret.push(Event::Dahai { actor, pai: Tile::from(t), tsumogiri: false });
            }
            OutgoingTile::TsumogiriRiichi => {
                ret.push(Event::Reach { actor });
                ret.push(Event::Dahai { actor, pai: Tile::HIDDEN, tsumogiri: true });
            }

            // The exporter writes the three black tiles and then the (possibly red) fourth.
            OutgoingTile::Ankan(t) => {
                let b = Tile::from(t.to_black());
                ret.push(Event::Ankan { actor, consumed: [b, b, b, Tile::from(t)] });
            }

            OutgoingTile::Kakan { combination: (t1, t2, t3), added, .. } => ret.push(Event::Kakan {
                actor,
                pai: Tile::from(added),
                consumed: [Tile::from(t1), Tile::from(t2), Tile::from(t3)],
            }),

            // daiminkan placeholder, removed by `finalize_discards`
            OutgoingTile::Dummy => ret.push(Event::Dahai { actor, pai: Tile::HIDDEN, tsumogiri: false }),
        }
    }

    ret
}

/// RiichiEnv's name of a special draw (None: the wall ran out).
fn draw_reason(reason: &th::ExtraRyuukyokuReason) -> Option<&'static str> {
    use th::ExtraRyuukyokuReason::*;
    match reason {
        KyuusyuKyuuhai => Some("kyushu_kyuhai"),
        SuufuuRenda => Some("sufuurenta"),
        SuuchaRiichi => Some("suucha_riichi"),
        SuukanSanra => Some("suukansanra"),
        SanchaHoura => Some("sanchaho"),
        NagashiMangan => Some("nagashimangan"),
        _ => None,
    }
}

fn end_kyoku_events(round: &Round, ura_indicators: &[Tile]) -> Result<Vec<Event>> {
    let bad_deltas = |found: usize| ConvertError::InvalidScores {
        kyoku: round.settings.kyoku,
        honba: round.settings.honba,
        found,
    };

    let mut events = vec![];
    match &round.result {
        RoundResult::Agari { agari_vec } => {
            for agari in agari_vec {
                events.push(Event::Hora {
                    actor: agari.who,
                    target: agari.from_who,
                    deltas: Some(to_four(&agari.delta_points).ok_or_else(|| bad_deltas(agari.delta_points.len()))?),
                    ura_markers: Some(ura_indicators.to_vec()),
                });
            }
        }
        RoundResult::Ryuukyoku { reason, delta_points } => {
            let deltas = if delta_points.is_empty() {
                [0; 4]
            } else {
                to_four(delta_points).ok_or_else(|| bad_deltas(delta_points.len()))?
            };
            events.push(Event::Ryukyoku { deltas: Some(deltas), reason: draw_reason(reason).map(str::to_string) });
        }
    }
    events.push(Event::EndKyoku);
    Ok(events)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ankan_with_red_five_keeps_the_red() {
        let red = th::Tile::from_u8(51).ok().unwrap();
        let events = discard_action_to_events(0, &[OutgoingTile::Ankan(red)]);
        let Event::Ankan { consumed, .. } = &events[0] else { panic!() };
        assert!(consumed.contains(&"5mr".parse().unwrap()));
        assert_eq!(consumed.iter().filter(|t| t.to_string() == "5m").count(), 3);
    }
}
