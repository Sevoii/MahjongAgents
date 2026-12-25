//! End-to-end checks of the XML / tenhou / mjai conversions on a real game.
//!
//! `sample.tenhou.json` and `sample.mjai.json` are the outputs of the previous
//! (JSON-string hop) implementation for `sample.mjlog.xml`.

use mjlog2json::api::*;
use mjlog2json::Event;
use serde_json::Value;

const XML: &str = include_str!("fixtures/sample.mjlog.xml");
const OLD_TENHOU: &str = include_str!("fixtures/sample.tenhou.json");
const OLD_MJAI: &str = include_str!("fixtures/sample.mjai.json");
const PYTHON_STYLE: &str = include_str!("fixtures/python_style.tenhou.json");

fn json(s: &str) -> Value {
    serde_json::from_str(s).unwrap()
}

#[test]
fn xml_to_tenhou_is_unchanged() {
    assert_eq!(convert_xml_to_tenhou(XML.to_string()).unwrap(), OLD_TENHOU);
}

#[test]
fn xml_to_mjai_matches_old_output_and_json_hop() {
    let direct = convert_xml_to_mjai(XML.to_string()).unwrap();
    assert_eq!(direct, OLD_MJAI);

    let tenhou_text = convert_xml_to_tenhou(XML.to_string()).unwrap();
    let via_json = tenhou_to_mjai(&tenhou_from_json(&tenhou_text).unwrap()).unwrap();
    assert_eq!(mjai_to_json(&via_json).unwrap(), direct);
    assert_eq!(convert_tenhou_to_mjai(tenhou_text).unwrap(), direct);
}

#[test]
fn tenhou_json_round_trips_byte_identical() {
    let model = tenhou_from_json(OLD_TENHOU).unwrap();
    assert_eq!(tenhou_to_json(&model).unwrap(), OLD_TENHOU);
}

const PLAY: [&str; 8] = ["tsumo", "dahai", "chi", "pon", "daiminkan", "kakan", "ankan", "reach"];

fn play(events: &[Event]) -> Vec<(String, Option<u64>, Option<String>)> {
    let v = json(&mjai_to_json(events).unwrap());
    v.as_array()
        .unwrap()
        .iter()
        .filter(|e| PLAY.contains(&e["type"].as_str().unwrap()))
        .map(|e| (e["type"].as_str().unwrap().to_string(), e["actor"].as_u64(), e["pai"].as_str().map(String::from)))
        .collect()
}

fn wins(events: &[Event]) -> Vec<(u8, u8, Option<[i32; 4]>)> {
    events
        .iter()
        .filter_map(|e| match e {
            Event::Hora { actor, target, deltas, .. } => Some((*actor, *target, *deltas)),
            _ => None,
        })
        .collect()
}

#[test]
fn mjai_to_tenhou_to_mjai_keeps_the_play() {
    let mjai = mjai_from_json(OLD_MJAI).unwrap();
    let tenhou = mjai_to_tenhou(&mjai).unwrap();
    assert_eq!(tenhou.rounds.len(), 13);
    let back = tenhou_to_mjai(&tenhou).unwrap();
    assert_eq!(play(&back), play(&mjai));
    assert_eq!(wins(&back), wins(&mjai));
    assert!(!wins(&mjai).is_empty());

    // and through JSON text
    let text = tenhou_to_json(&tenhou).unwrap();
    let back2 = tenhou_to_mjai(&tenhou_from_json(&text).unwrap()).unwrap();
    assert_eq!(play(&back2), play(&mjai));
}

#[test]
fn mjai_to_tenhou_matches_the_python_converter() {
    // python_style.tenhou.json was made by the old mjai_to_tenhou.py from the same mjai log.
    let py = json(PYTHON_STYLE);
    let ours = json(&convert_mjai_to_tenhou(OLD_MJAI.to_string()).unwrap());
    assert_eq!(ours["name"], py["name"]);
    assert_eq!(ours["rule"]["disp"], py["rule"]["disp"]);
    let (ours_log, py_log) = (ours["log"].as_array().unwrap(), py["log"].as_array().unwrap());
    assert_eq!(ours_log.len(), py_log.len());
    for (o, p) in ours_log.iter().zip(py_log) {
        // Ankan strings may order the tiles differently (the typed model writes black x3 + red): compare as multisets.
        let (mut o, mut p) = (o.clone(), p.clone());
        for log in [&mut o, &mut p] {
            for item in log.as_array_mut().unwrap().iter_mut().flat_map(|x| x.as_array_mut().into_iter().flatten()) {
                if let Some(s) = item.as_str().filter(|s| s.contains('a')) {
                    let mut tiles: Vec<&str> = s.split('a').flat_map(|h| h.as_bytes().chunks(2)).map(|c| std::str::from_utf8(c).unwrap()).collect();
                    tiles.sort();
                    *item = Value::String(tiles.join(","));
                }
            }
        }
        assert_eq!(o, p);
    }
}

#[test]
fn parses_a_minimal_python_style_log() {
    let model = tenhou_from_json(PYTHON_STYLE).unwrap();
    assert_eq!(model.rounds.len(), 13);
    assert!(model.rule.aka51 && model.rule.aka52 && model.rule.aka53);
    assert_eq!(model.ver, 0.0);
    assert!(model.final_points.is_empty());
    let events = tenhou_to_mjai(&model).unwrap();
    assert!(matches!(events.first(), Some(Event::StartGame { kyoku_first: 0, aka_flag: true, .. })));
    // the point strings have no rank and survive a text round trip
    let text = tenhou_to_json(&model).unwrap();
    assert!(text.contains("点"));
    assert_eq!(tenhou_to_mjai(&tenhou_from_json(&text).unwrap()).unwrap(), events);
}

#[test]
fn east_only_override_and_kyoku_first() {
    let mjai = mjai_from_json(OLD_MJAI).unwrap();
    let disp = |east: Option<bool>| mjai_to_tenhou_with(&mjai, east).unwrap().rule.disp;
    assert_eq!(disp(None), "般南喰赤");
    assert_eq!(disp(Some(true)), "般東喰赤");
    assert_eq!(disp(Some(false)), "般南喰赤");

    let mut east = mjai.clone();
    if let Event::StartGame { kyoku_first, .. } = &mut east[0] {
        *kyoku_first = 4;
    }
    assert_eq!(mjai_to_tenhou(&east).unwrap().rule.disp, "般東喰赤");
    assert_eq!(mjai_to_tenhou_with(&east, Some(false)).unwrap().rule.disp, "般南喰赤");
    // and back
    let back = tenhou_to_mjai(&mjai_to_tenhou(&east).unwrap()).unwrap();
    assert!(matches!(back[0], Event::StartGame { kyoku_first: 4, .. }));
}

#[test]
fn mjai_input_accepts_array_and_jsonl() {
    let events = mjai_from_json(OLD_MJAI).unwrap();
    let jsonl: String = json(OLD_MJAI).as_array().unwrap().iter().map(|e| format!("{e}\n\n")).collect();
    assert_eq!(mjai_from_json(&jsonl).unwrap(), events);
    // a bare start_game (no names / kyoku_first / aka_flag) and extra fields are fine
    let e = mjai_from_json(r#"{"type":"start_game","game_uuid":"abc"}"#).unwrap();
    assert!(matches!(&e[0], Event::StartGame { aka_flag: true, .. }));
}

#[test]
fn hidden_tiles_are_an_error() {
    let mut mjai = mjai_from_json(OLD_MJAI).unwrap();
    let Some(Event::StartKyoku { tehais, .. }) = mjai.iter_mut().find(|e| matches!(e, Event::StartKyoku { .. })) else {
        panic!()
    };
    tehais[1] = ["?".parse().unwrap(); 13];
    let err = mjai_to_tenhou(&mjai).unwrap_err().to_string();
    assert!(err.contains("hidden"), "{err}");
}

#[test]
fn parsed_ankan_keeps_red_five() {
    // seat 0, first round: replace its outgoing list with an ankan of the red five
    let mut v: Value = serde_json::from_str(OLD_TENHOU).unwrap();
    v["log"][0][6] = serde_json::json!(["511515a15"]);
    v["log"][0][5] = serde_json::json!([]);
    let model = tenhou_from_json(&v.to_string()).unwrap();
    assert_eq!(tenhou_to_json(&model).unwrap().matches("151515a51").count(), 1);
}

/// The `type` attribute of the sample's GO tag with `bits` added.
fn sample_with(bits: u32) -> String {
    let at = XML.find("<GO type=\"").unwrap() + "<GO type=\"".len();
    let len = XML[at..].find('"').unwrap();
    let t: u32 = XML[at..at + len].parse().unwrap();
    format!("{}{}{}", &XML[..at], t | bits, &XML[at + len..])
}

#[test]
fn games_without_red_fives_have_none() {
    let out = convert_xml_to_tenhou(sample_with(0x02)).unwrap();
    let v = json(&out);
    assert_eq!(v["rule"]["aka51"], 0);
    let log = v["log"].to_string();
    let red = |s: &str| ["51", "52", "53"].iter().any(|r| s.split(|c: char| !c.is_ascii_digit()).any(|n| n == *r));
    assert!(red(&json(OLD_TENHOU)["log"].to_string()) && !red(&log));
    assert!(!convert_xml_to_mjai(sample_with(0x02)).unwrap().contains("5mr"));
}

#[test]
fn three_player_games_are_refused_by_name() {
    let e = convert_xml_to_tenhou(sample_with(0x10)).unwrap_err().to_string();
    assert!(e.contains("three-player"), "{e}");
}

#[test]
fn old_logs_without_riichi_scores_parse() {
    let mut old = String::new();
    for tag in XML.split_inclusive("/>") {
        let cut = tag.contains("<REACH") && tag.contains("step=\"2\"");
        match tag.find(" ten=\"") {
            Some(i) if cut => {
                let end = i + 6 + tag[i + 6..].find('"').unwrap() + 1;
                old += &tag[..i];
                old += &tag[end..];
            }
            _ => old += tag,
        }
    }
    assert_ne!(old, XML);
    assert_eq!(convert_xml_to_tenhou(old).unwrap(), OLD_TENHOU);
}
