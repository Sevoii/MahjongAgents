// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `prism/observe/EventRecords.java` (`writeObservation`): the round's public event log into O's EVENT
//! section, one 16-bit record per event in log order. Seats are relative to the observer; a discard nobody called has
//! CALLED_BY -1; a pon later upgraded to kakan stays a pon at its own event, and the kakan event carries the kakan meld.
//! `writeLuck` (the O° record of the luck head) is not ported: nothing in the input path reads it.
use super::schema::{discard, event, meld, schema, EventKind};
use crate::round::event_log::NOT_CALLED;
use crate::round::{PublicEventLog, NUM_PLAYERS};

type Res<T> = Result<T, String>;

const NO_CALLER: i32 = -1;

/// Writes every event of `log` at `at` (the EVENT section's start; the words start at 0).
pub fn write_observation(log: &PublicEventLog, observer: i32, words: &mut [u64], at: usize) -> Res<()> {
    let s = schema();
    for e in 0..log.size() {
        let author = relative(log.seat(e)?, observer);
        let record = if log.is_discard(e)? {
            let called_by = log.called_by(e)?;
            let mut r = event_head(EventKind::Discard, author)?;
            r = s.discard.with(r, discard::TILE, log.tile(e)?)?;
            r = s.discard.with(r, discard::AKA, log.aka(e)? as i32)?;
            r = s.discard.with(r, discard::TSUMOGIRI, log.tsumogiri(e)? as i32)?;
            r = s.discard.with(r, discard::RIICHI, log.riichi(e)? as i32)?;
            s.discard.with(
                r,
                discard::CALLED_BY,
                if called_by == NOT_CALLED { NO_CALLER } else { relative(called_by, observer) },
            )?
        } else {
            let m = log.meld(e)?.ok_or_else(|| format!("public event {e} has no meld"))?;
            let r = event_head(EventKind::Meld, author)?;
            s.meld.with(r, meld::MELD, m.canonical_id())?
        };
        s.event.put_record(words, at, e as usize, record)?;
    }
    Ok(())
}

fn event_head(kind: EventKind, author: i32) -> Res<u64> {
    let s = schema();
    let r = s.event.with(0, event::KIND, kind as i32)?;
    s.event.with(r, event::AUTHOR, author)
}

/// The relative seat of absolute `seat` seen from `origin` (0 self, 1 shimocha, 2 toimen, 3 kamicha).
pub fn relative(seat: i32, origin: i32) -> i32 {
    (seat - origin).rem_euclid(NUM_PLAYERS)
}
