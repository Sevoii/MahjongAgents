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

/// One seat's event records of the round so far. Kept with the stream: each decision encodes only the new events.
#[derive(Clone, Debug, Default)]
pub struct EventRecords {
    words: Vec<u64>,
    events: i32,
    round: u64,
}

impl EventRecords {
    /// Writes every event of `log` to `section` (the EVENT section, zeroed).
    pub fn write(&mut self, log: &PublicEventLog, observer: i32, section: &mut [u64]) -> Res<()> {
        if self.round != log.round() || self.events > log.size() {
            *self = EventRecords { round: log.round(), ..Self::default() };
        }
        let s = schema();
        self.words.resize(s.event.longs(log.size()), 0);
        // (the last event read may have been called since)
        for e in (self.events - 1).max(0)..log.size() {
            s.event.put_record(&mut self.words, 0, e as usize, record(log, observer, e)?)?;
        }
        self.events = log.size();
        section.get_mut(..self.words.len()).ok_or("the EVENT section is too short")?.copy_from_slice(&self.words);
        Ok(())
    }
}

fn record(log: &PublicEventLog, observer: i32, e: i32) -> Res<u64> {
    let s = schema();
    let author = relative(log.seat(e)?, observer);
    if !log.is_discard(e)? {
        let m = log.meld(e)?.ok_or_else(|| format!("public event {e} has no meld"))?;
        return s.meld.with(event_head(EventKind::Meld, author)?, meld::MELD, m.canonical_id());
    }
    let called_by = log.called_by(e)?;
    let mut r = event_head(EventKind::Discard, author)?;
    r = s.discard.with(r, discard::TILE, log.tile(e)?)?;
    r = s.discard.with(r, discard::AKA, log.aka(e)? as i32)?;
    r = s.discard.with(r, discard::TSUMOGIRI, log.tsumogiri(e)? as i32)?;
    r = s.discard.with(r, discard::RIICHI, log.riichi(e)? as i32)?;
    s.discard.with(r, discard::CALLED_BY, if called_by == NOT_CALLED { NO_CALLER } else { relative(called_by, observer) })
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
