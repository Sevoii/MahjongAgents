// SPDX-License-Identifier: Apache-2.0
//! Helpers for the wall tests: a scripted policy and log parsing.
#![allow(dead_code)]

use std::collections::HashMap;

use riichienv_core::action::{ActionType, Phase};
use riichienv_core::state::GameState;
use riichienv_core::state::legal_actions::GameStateLegalActions;
use serde_json::Value;

/// Plays the first legal action of the lowest seat that has one, preferring calls.
pub fn scripted_step(s: &mut GameState) {
    let mut actions = HashMap::new();
    for pid in 0..4u8 {
        let legals = s._get_legal_actions_internal(pid);
        if let Some(a) = legals
            .iter()
            .find(|a| !matches!(a.action_type, ActionType::Discard | ActionType::Pass))
            .or(legals.first())
        {
            let ok = s.phase == Phase::WaitAct && s.current_player == pid
                || s.phase == Phase::WaitResponse && s.active_players.contains(&pid);
            if ok {
                actions.insert(pid, a.clone());
                if s.phase == Phase::WaitAct {
                    break;
                }
            }
        }
    }
    s.step(&actions);
}

pub fn play_out(s: &mut GameState) {
    let mut guard = 0;
    while !s.is_done {
        scripted_step(s);
        assert!(s.last_error.is_none(), "{:?}", s.last_error);
        guard += 1;
        assert!(guard < 2000);
    }
}

pub fn parse(log: &[String]) -> Vec<Value> {
    log.iter()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect()
}
