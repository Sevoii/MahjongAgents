// SPDX-License-Identifier: GPL-3.0-or-later
//! The protocol layer (`src/protocol.rs`, the request / reply JSON that `epsilon_torch.service` sends) against the
//! service it wraps: every stream of the slice 3-5 diff corpus (diffed against Java there) and the edge streams is run
//! twice, once through `Service::step_stream` and once through `Service::call` with the request items Python builds,
//! and every reply field and view block must agree. This pins what the Python checks cannot reach: the corpus's
//! low-score streams are the only steps where `reach_allowed` changes the legal list (riichi below 1000 points).
use epsilon_rs::service::{Service, StepOptions, StepResult};
use serde_json::{json, Map, Value};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

fn opt_bool(v: &Value, k: &str) -> bool {
    v.get(k).and_then(Value::as_bool).unwrap_or(false)
}

/// The reply entry `protocol` must produce for a direct step result (block bytes compared separately).
fn expected(r: &StepResult) -> Value {
    let mut o = Map::new();
    o.insert("stream".into(), json!(r.stream));
    o.insert("kind".into(), json!(r.kind));
    o.insert("events".into(), json!(r.events));
    if r.consumed >= 0 {
        o.insert("consumed".into(), json!(r.consumed));
    }
    o.insert("repairs".into(), json!(r.repairs));
    if let Some(d) = &r.possible_diff {
        o.insert("possible_mismatch".into(), d.clone());
    }
    if let Some(e) = &r.error {
        o.insert("error".into(), json!(e));
    }
    if let Some(k) = r.dkind {
        o.insert("dkind".into(), json!(k.name()));
    }
    if let Some(l) = &r.legal {
        let l: Vec<Value> = l
            .iter()
            .map(|e| {
                let mut x = Map::new();
                x.insert("code".into(), json!(e.action.to_index()));
                x.insert("mjai".into(), e.mjai.to_json());
                if let Some(f) = &e.followup {
                    x.insert("followup".into(), f.to_json());
                }
                Value::Object(x)
            })
            .collect();
        o.insert("legal".into(), Value::Array(l));
    }
    if r.reach_followup {
        o.insert("reach_followup".into(), json!(true));
    }
    Value::Object(o)
}

#[derive(Default)]
struct Count {
    streams: u64,
    calls: u64,
    decisions: u64,
    low_score_riichi: u64,
    followups: u64,
}

fn check(cases: &Path, count: &mut Count) {
    let reader = BufReader::new(std::fs::File::open(cases).unwrap());
    for line in reader.lines() {
        let case: Value = serde_json::from_str(&line.unwrap()).unwrap();
        let id = case["id"].as_str().unwrap();
        let seat = case["seat"].as_i64().unwrap() as i32;
        let (replay, repair) = (opt_bool(&case, "replay_state"), opt_bool(&case, "repair_tsumogiri"));
        let mut direct = Service::new();
        direct.open(id, seat, replay, repair).unwrap();
        let mut proto = Service::new();
        let open = json!({"op": "open", "stream": id, "seat": seat, "replay_state": replay, "repair_tsumogiri": repair});
        let (reply, _) = proto.call(open.to_string().as_bytes());
        assert_eq!(serde_json::from_slice::<Value>(&reply).unwrap()["ok"], json!(true));
        count.streams += 1;
        'steps: for step in case["steps"].as_array().unwrap() {
            let mut evs: Vec<Value> = step["events"].as_array().unwrap().clone();
            let opts = StepOptions {
                reach_allowed: opt_bool(step, "reach_allowed"),
                assume_reach_accepted: opt_bool(step, "assume"),
                possible_actions: step.get("possible_actions").and_then(Value::as_array).cloned(),
            };
            loop {
                // the item as epsilon_torch.service.EpsilonService.step builds it
                let mut item = json!({"stream": id, "events": evs});
                if opts.reach_allowed {
                    item["reach_allowed"] = json!(true);
                }
                if let Some(p) = &opts.possible_actions {
                    item["possible_actions"] = json!(p);
                }
                if opts.assume_reach_accepted {
                    item["assume_reach_accepted"] = json!(true);
                }
                let score = direct.streams[id].state().score(seat);
                let riichi = direct.streams[id].state().is_riichi(seat);
                let r = direct.step_stream(id, &evs, &opts);
                let (reply, payload) = proto.call(json!({"op": "step", "items": [item]}).to_string().as_bytes());
                let reply: Value = serde_json::from_slice(&reply).unwrap();
                assert_eq!(reply["ok"], json!(true), "{id}: {reply}");
                let mut got = reply["results"][0].clone();
                let block = match (got.as_object_mut().unwrap().remove("block_offset"), got.as_object_mut().unwrap().remove("block_length")) {
                    (Some(o), Some(l)) => {
                        let (o, l) = (o.as_u64().unwrap() as usize, l.as_u64().unwrap() as usize);
                        Some(payload[o..o + l].to_vec())
                    }
                    (None, None) => None,
                    _ => panic!("{id}: block offset without length"),
                };
                assert_eq!(got, expected(&r), "{id} call {}", count.calls);
                assert_eq!(block, r.block, "{id} call {}: view block", count.calls);
                count.calls += 1;
                if r.kind == "decision" {
                    count.decisions += 1;
                    let low = score < 1000 && !riichi;
                    if low && got["legal"].as_array().unwrap().iter().any(|x| x.get("followup").is_some()) {
                        count.low_score_riichi += 1;
                    }
                }
                count.followups += u64::from(r.reach_followup);
                if r.kind == "error" {
                    break 'steps;
                }
                if r.consumed < 0 || r.consumed as usize >= evs.len() {
                    break;
                }
                evs.drain(..r.consumed as usize);
            }
        }
    }
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf()
}

#[test]
fn protocol_replies_equal_direct_steps() {
    let corpus = std::env::var("EPSILON_SERVICE_CASES")
        .map(PathBuf::from)
        .unwrap_or_else(|_| root().join("epsilon_rs/data/service-cases.jsonl"));
    if !corpus.exists() {
        // The 190 MB corpus is generated in EpsilonPrismPort (python scripts/export_service_cases.py, needs Java).
        eprintln!("skipped: {} not found (set EPSILON_SERVICE_CASES)", corpus.display());
        return;
    }
    let mut count = Count::default();
    check(&corpus, &mut count);
    check(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/service-edge-cases.jsonl"), &mut count);
    println!(
        "{} streams, {} calls, {} decisions, {} riichi decisions below 1000 points, {} riichi follow-ups",
        count.streams, count.calls, count.decisions, count.low_score_riichi, count.followups
    );
    assert!(count.low_score_riichi > 0, "no riichi below 1000 points: reach_allowed is not exercised");
    assert!(count.followups > 0);
}

#[test]
fn protocol_errors() {
    let mut svc = Service::new();
    let call = |svc: &mut Service, req: &[u8]| -> (Value, usize) {
        let (r, p) = svc.call(req);
        (serde_json::from_slice(&r).unwrap(), p.len())
    };
    for req in [&b"{not json"[..], b"{\"nop\":1}", b"{\"op\":\"frobnicate\"}", b"{\"op\":\"open\",\"stream\":\"a\",\"seat\":4}"] {
        let (r, n) = call(&mut svc, req);
        assert_eq!((r["ok"].clone(), n), (json!(false), 0), "{}", String::from_utf8_lossy(req));
        assert!(r["error"].is_string());
    }
    assert_eq!(call(&mut svc, b"{\"op\":\"open\",\"stream\":\"a\",\"seat\":0}").0["ok"], json!(true));
    assert_eq!(call(&mut svc, b"{\"op\":\"open\",\"stream\":\"a\",\"seat\":0}").0["ok"], json!(false), "open twice");
    let (r, _) = call(&mut svc, br#"{"op":"step","items":[{"stream":"zz","events":[]},{"stream":"a","events":[{"type":"tsumo"}]},{"stream":"a","events":[]}]}"#);
    let res = r["results"].as_array().unwrap();
    assert_eq!(res[0]["kind"], json!("error"), "unknown stream");
    assert_eq!(res[1]["kind"], json!("error"), "malformed event");
    assert!(res[2]["error"].as_str().unwrap().contains("broken"), "a broken stream stays broken");
    assert_eq!(call(&mut svc, b"{\"op\":\"close\",\"stream\":\"a\"}").0["ok"], json!(true));
    assert_eq!(call(&mut svc, b"{\"op\":\"open\",\"stream\":\"a\",\"seat\":0}").0["ok"], json!(true), "reopen after close");
}
