// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of the protocol half of `java/oracle/EpsilonService.java` (`header`, `handle` and the frame loop of `main`), so that
//! `epsilon_torch.service.EpsilonService(backend="rust")` can talk to the Rust service in-process with the same
//! requests and replies it sends to the Java process (docs/agent-service.md).
//!
//! A request is the JSON of one frame (`{"op": "hello" | "open" | "close" | "step", ...}`); the reply is the reply JSON
//! and the binary payload (the view blocks of the decisions, referenced by `block_offset` / `block_length`). Any
//! failure of a request becomes `{"ok": false, "error": ...}` with an empty payload, as in Java. Error texts differ
//! from Java's (`Throwable.toString()`); only their presence is part of the contract.
use crate::action::Action;
use crate::input::schema::{tensor_width, Axis, FIXED_TOKENS, TENSORS};
use crate::service::{Service, StepOptions, StepResult};
use serde_json::{json, Map, Value};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

type Res<T> = Result<T, String>;

pub const PROTOCOL: &str = "epsilon-service-v1";
/// `InputSchema.fingerprint()` of Epsilon-Prism v760, the schema this port encodes (checked against Java's header by
/// `tests/service_diff.rs`; the token fields themselves are checked field by field there).
pub const INPUT_SCHEMA: &str = "eeeb4f583cd2b92a";
/// `ReplayRecordReader.CONTRACT_REVISION`.
pub const REPLAY_CONTRACT: &str = "four-player-replay-v1";
/// `EpsilonService.META`.
pub const META: [&str; 15] = [
    "seat", "kind", "choice", "chosen", "cause_event", "resolve_event", "round_index", "honba", "n_event", "n_trans", "n_act",
    "event_start", "crc32", "played_code", "mjai_index",
];
const DECISION_KINDS: [&str; 4] = ["TURN", "RESPONSE", "CHANKAN", "POST_CALL_DAHAI"];
const CHOICES: [&str; 3] = ["RECORDED_ACTION", "CONFIRMED_PASS", "UNOBSERVED"];
/// `Tensor.element()` names, in `Tensor` order.
const DTYPES: [&str; 15] = ["U8", "BF16", "U8", "BF16", "U8", "U8", "BF16", "U8", "U8", "BF16", "U8", "FP32", "I32", "FP32", "I32"];
const ACTION_SPACE_SIZE: i32 = 372;

fn axis_name(axis: Axis) -> &'static str {
    match axis {
        Axis::Row => "ROW",
        Axis::Seat => "SEAT",
        Axis::Tile => "TILE",
        Axis::Event => "EVENT",
        Axis::Token => "TOKEN",
        Axis::Transition => "TRANSITION",
        Axis::Action => "ACTION",
    }
}

/// `EpsilonService.header()`: the hello header (format, schema, tensor list, meta columns, action names).
pub fn header() -> Value {
    let tensors: Vec<Value> = TENSORS
        .iter()
        .enumerate()
        .map(|(i, &(name, axis, _))| json!({"name": name, "axis": axis_name(axis), "dtype": DTYPES[i], "width": tensor_width(i)}))
        .collect();
    let mut names = Map::new();
    for i in 0..ACTION_SPACE_SIZE {
        if let Ok(a) = Action::from_index(i) {
            names.insert(i.to_string(), json!(a.to_string()));
        }
    }
    json!({
        "format": "epsilon-encoded-v1",
        "service": PROTOCOL,
        "input_schema": INPUT_SCHEMA,
        "replay_contract": REPLAY_CONTRACT,
        "fixed_tokens": FIXED_TOKENS,
        "tensors": tensors,
        "meta_columns": META,
        "decision_kinds": DECISION_KINDS,
        "choices": CHOICES,
        "action_names": names,
    })
}

fn flag(o: &Value, k: &str) -> bool {
    o.get(k).and_then(Value::as_bool).unwrap_or(false)
}

/// One step result as the reply's `results` entry; a decision's block is appended to `payload`.
fn result_json(r: StepResult, payload: &mut Vec<u8>) -> Value {
    let mut o = Map::new();
    o.insert("stream".into(), json!(r.stream));
    o.insert("kind".into(), json!(r.kind));
    o.insert("events".into(), json!(r.events));
    if r.consumed >= 0 {
        o.insert("consumed".into(), json!(r.consumed));
    }
    o.insert("repairs".into(), json!(r.repairs));
    if let Some(d) = r.possible_diff {
        o.insert("possible_mismatch".into(), d);
    }
    if let Some(e) = r.error {
        o.insert("error".into(), json!(e));
    }
    if let Some(k) = r.dkind {
        o.insert("dkind".into(), json!(k.name()));
    }
    if let Some(legal) = r.legal {
        let l: Vec<Value> = legal
            .into_iter()
            .map(|e| {
                let mut x = Map::new();
                x.insert("code".into(), json!(e.action.to_index()));
                x.insert("mjai".into(), e.mjai);
                if let Some(f) = e.followup {
                    x.insert("followup".into(), f);
                }
                Value::Object(x)
            })
            .collect();
        o.insert("legal".into(), Value::Array(l));
    }
    if r.reach_followup {
        o.insert("reach_followup".into(), json!(true));
    }
    if let Some(block) = r.block {
        o.insert("block_offset".into(), json!(payload.len()));
        o.insert("block_length".into(), json!(block.len()));
        payload.extend_from_slice(&block);
    }
    Value::Object(o)
}

fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_else(|| "panic".into())
}

impl Service {
    /// `stepStream` of one request item. A panic breaks only its stream, like a `Throwable` in Java.
    fn step_item(&mut self, item: &Value) -> Res<StepResult> {
        let id = item.get("stream").and_then(Value::as_str).ok_or("step item without a stream")?.to_string();
        let events = item.get("events").and_then(Value::as_array).ok_or("step item without events")?;
        let opts = StepOptions {
            reach_allowed: flag(item, "reach_allowed"),
            assume_reach_accepted: flag(item, "assume_reach_accepted"),
            possible_actions: item.get("possible_actions").and_then(Value::as_array).cloned(),
        };
        let kept = self.streams.get(&id).map(|s| (s.seat, s.replay_state, s.repair_tsumogiri, s.event_count, s.repairs));
        match catch_unwind(AssertUnwindSafe(|| self.step_stream(&id, events, &opts))) {
            Ok(r) => Ok(r),
            Err(p) => {
                let error = format!("panic: {}", panic_text(p.as_ref()));
                let (seat, replay, repair, events, repairs) = kept.unwrap_or((0, true, true, 0, 0));
                // the stream was taken out of the map for the step; put a broken one back in its place
                let s = self.streams.entry(id.clone()).or_insert_with(|| crate::service::Stream::new(&id, seat, replay, repair));
                s.broken = true;
                s.error = Some(error.clone());
                let mut r = StepResult::error(&id, error);
                r.events = s.event_count.max(events);
                r.repairs = s.repairs.max(repairs);
                Ok(r)
            }
        }
    }

    /// `handle`: one request; the decisions' view blocks go to `payload`.
    pub fn handle(&mut self, req: &Value, payload: &mut Vec<u8>) -> Res<Value> {
        let op = req.get("op").and_then(Value::as_str).ok_or("request without op")?;
        let mut reply = Map::new();
        reply.insert("ok".into(), json!(true));
        match op {
            "hello" => {
                reply.insert("header".into(), header());
            }
            "open" => {
                let id = req.get("stream").and_then(Value::as_str).ok_or("open without a stream")?;
                let seat = req.get("seat").and_then(Value::as_i64).ok_or("open without a seat")?;
                let replay = req.get("replay_state").and_then(Value::as_bool).unwrap_or(true);
                let repair = req.get("repair_tsumogiri").and_then(Value::as_bool).unwrap_or(true);
                self.open(id, seat as i32, replay, repair)?;
            }
            "close" => {
                self.close(req.get("stream").and_then(Value::as_str).ok_or("close without a stream")?);
            }
            "step" => {
                let t0 = Instant::now();
                let items = req.get("items").and_then(Value::as_array).ok_or("step without items")?;
                let mut results = Vec::with_capacity(items.len());
                for item in items {
                    let r = self.step_item(item)?;
                    results.push(result_json(r, payload));
                }
                reply.insert("results".into(), Value::Array(results));
                reply.insert("service_ns".into(), json!(t0.elapsed().as_nanos() as u64));
            }
            _ => return Err(format!("unknown op {op}")),
        }
        Ok(Value::Object(reply))
    }

    /// One frame's JSON in, (reply JSON, payload) out: the body of `main`'s loop. `quit` is the caller's business.
    pub fn call(&mut self, request: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let mut payload = Vec::with_capacity(1 << 16);
        let reply = serde_json::from_slice::<Value>(request)
            .map_err(|e| format!("invalid request json: {e}"))
            .and_then(|req| self.handle(&req, &mut payload));
        let reply = match reply {
            Ok(r) => r,
            Err(e) => {
                payload.clear();
                json!({"ok": false, "error": e})
            }
        };
        (serde_json::to_vec(&reply).expect("reply serializes"), payload)
    }
}
