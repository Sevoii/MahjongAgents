// SPDX-License-Identifier: Apache-2.0
//! Options for the mjai log the engine writes.
//!
//! By default the log is what it has always been: `start_game` carries no fields and a
//! few events carry fields that the mjai protocol does not have. [`MjaiOptions`] lets a
//! caller fill the `start_game` fields that mjai loggers write (`names`, `kyoku_first`,
//! `aka_flag`) and ask for a strict log, where every event has the standard shape.

use serde_json::{Map, Value};

/// Event type and field pairs that the engine writes but the mjai protocol does not have.
/// A strict log drops them; each one can be recovered from the rest of the log.
///
/// | event      | field    | recovered from                                         |
/// |------------|----------|--------------------------------------------------------|
/// | `ryukyoku` | `reason` | the preceding events (or `round_results()`)            |
/// | `hora`     | `tsumo`  | `actor == target`                                      |
/// | `ankan`    | `pai`    | `consumed[0]`                                          |
pub const NON_STANDARD_FIELDS: &[(&str, &str)] =
    &[("ryukyoku", "reason"), ("hora", "tsumo"), ("ankan", "pai")];

/// Name given to each seat in a strict log when no names were set.
pub const DEFAULT_NAME_PREFIX: &str = "Player ";

/// How the mjai log of a game is written. The default changes nothing.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MjaiOptions {
    /// Drop the fields in [`NON_STANDARD_FIELDS`], and always write the `start_game`
    /// fields (with `Player 0`..`Player 3`, `0` and `true` for those left unset).
    pub strict: bool,
    /// `start_game.names`. Written when set (or when `strict`).
    pub names: Option<[String; 4]>,
    /// `start_game.kyoku_first`: the number of the first kyoku, `0` for East 1.
    /// Written when set (or when `strict`).
    pub kyoku_first: Option<u8>,
    /// `start_game.aka_flag`: whether the game has red fives. Written when set (or when
    /// `strict`).
    pub aka_flag: Option<bool>,
}

impl MjaiOptions {
    /// The `start_game` event for these options.
    pub fn start_game_event(&self) -> Value {
        let mut ev = Map::new();
        ev.insert("type".to_string(), Value::String("start_game".to_string()));
        let names = match (&self.names, self.strict) {
            (Some(names), _) => Some(names.clone()),
            (None, true) => Some(std::array::from_fn(|i| format!("{DEFAULT_NAME_PREFIX}{i}"))),
            (None, false) => None,
        };
        if let Some(names) = names {
            ev.insert(
                "names".to_string(),
                Value::Array(names.into_iter().map(Value::String).collect()),
            );
        }
        if let Some(k) = self.kyoku_first.or(self.strict.then_some(0)) {
            ev.insert("kyoku_first".to_string(), Value::from(k));
        }
        if let Some(a) = self.aka_flag.or(self.strict.then_some(true)) {
            ev.insert("aka_flag".to_string(), Value::Bool(a));
        }
        Value::Object(ev)
    }

    /// Remove the non-standard fields from `event` when the log is strict.
    pub fn restrict(&self, event: &mut Value) {
        if !self.strict {
            return;
        }
        let Some(obj) = event.as_object_mut() else {
            return;
        };
        let ty = obj
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        for &(event_type, field) in NON_STANDARD_FIELDS {
            if ty == event_type {
                obj.remove(field);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn default_start_game_is_bare() {
        assert_eq!(
            MjaiOptions::default().start_game_event(),
            json!({"type": "start_game"})
        );
    }

    #[test]
    fn strict_fills_start_game_and_drops_extras() {
        let strict = MjaiOptions {
            strict: true,
            ..Default::default()
        };
        let start = strict.start_game_event();
        assert_eq!(start["kyoku_first"], 0);
        assert_eq!(start["aka_flag"], true);
        assert_eq!(start["names"][3], "Player 3");

        for (event_type, field) in NON_STANDARD_FIELDS {
            let mut ev = json!({"type": event_type, "actor": 0});
            ev[field] = json!("x");
            strict.restrict(&mut ev);
            assert!(ev.get(field).is_none(), "{event_type}.{field} kept");
            assert_eq!(ev["actor"], 0);
        }
        // The same field on another event type is not touched.
        let mut dahai = json!({"type": "dahai", "reason": "x"});
        strict.restrict(&mut dahai);
        assert_eq!(dahai["reason"], "x");
    }

    #[test]
    fn default_options_keep_every_field() {
        let mut ev = json!({"type": "hora", "tsumo": true});
        MjaiOptions::default().restrict(&mut ev);
        assert_eq!(ev["tsumo"], true);
    }
}
