// SPDX-License-Identifier: MIT
// Ported from Mikiri (https://github.com/nanomena/mikiri, v2612, MIT License, Copyright (c) 2026 nanomena):
// the MJAI event reading of `src/mikiri/riichi/mjai_session.cpp` (`apply_event_to_state` field access,
// `parse_ryukyoku_reason`) and `projection.cpp` (`parse_mjai_tile`, `format_mjai_tile`). 4-player only.
//! MJAI events as plain Rust structs. Events come from JSON (`serde_json::Value`, which the Python layer builds from
//! dicts) or can be built directly by other producers (e.g. VecEnv event rows later) without any text round trip.

use serde_json::Value;

pub const END_NONE: i32 = 0;
pub const END_RON: i32 = 1;
pub const END_TSUMO: i32 = 2;
pub const END_EXHAUSTIVE: i32 = 3;
pub const END_NAGASHI: i32 = 4;
pub const END_FOUR_RIICHIS: i32 = 5;
pub const END_THREE_RONS: i32 = 6;
pub const END_FOUR_KANS: i32 = 7;
pub const END_FOUR_WINDS: i32 = 8;
pub const END_KYUUSHU: i32 = 9;

/// Tile37: 0..33 ordinary types (1m..9m, 1p..9p, 1s..9s, E S W N P F C), 34 = 5mr, 35 = 5pr, 36 = 5sr, -1 = unknown.
#[inline]
pub fn tile37_to_type(t37: i32) -> i32 {
    match t37 {
        t if t < 0 => -1,
        t if t < 34 => t,
        34 => 4,
        35 => 13,
        36 => 22,
        _ => -1,
    }
}

#[inline]
pub fn tile37_is_red(t37: i32) -> bool {
    (34..=36).contains(&t37)
}

#[inline]
pub fn tile_type_red_id(t: i32) -> i32 {
    match t {
        4 => 34,
        13 => 35,
        22 => 36,
        _ => -1,
    }
}

pub fn parse_tile(s: &str) -> Result<i32, String> {
    if s == "?" || s.is_empty() {
        return Ok(-1);
    }
    match s {
        "5mr" => return Ok(34),
        "5pr" => return Ok(35),
        "5sr" => return Ok(36),
        "E" => return Ok(27),
        "S" => return Ok(28),
        "W" => return Ok(29),
        "N" => return Ok(30),
        "P" => return Ok(31),
        "F" => return Ok(32),
        "C" => return Ok(33),
        _ => {}
    }
    let b = s.as_bytes();
    if b.len() == 2 && (b'1'..=b'9').contains(&b[0]) {
        let rank = (b[0] - b'1') as i32;
        match b[1] {
            b'm' => return Ok(rank),
            b'p' => return Ok(9 + rank),
            b's' => return Ok(18 + rank),
            _ => {}
        }
    }
    Err(format!("mikiri::riichi: unknown MJAI tile '{s}'"))
}

const TILE_NAMES: [&str; 37] = [
    "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p", "5p", "6p", "7p",
    "8p", "9p", "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "E", "S", "W", "N", "P", "F",
    "C", "5mr", "5pr", "5sr",
];

pub fn tile_name(t37: i32) -> &'static str {
    if (0..37).contains(&t37) {
        TILE_NAMES[t37 as usize]
    } else {
        "?"
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EvType {
    StartGame,
    StartKyoku,
    EndGame,
    EndKyoku,
    Dora,
    ReachAccepted,
    Tsumo,
    Reach,
    Dahai,
    Chi,
    Pon,
    Daiminkan,
    Ankan,
    Kakan,
    Hora,
    Ryukyoku,
    /// any other type (`none`, `ura`, ...): no state change, no frame
    Other,
}

#[derive(Clone, Debug)]
pub struct Event {
    pub ty: EvType,
    /// -1 when the field is absent or null
    pub actor: i32,
    pub target: i32,
    /// `Some(-1)` = present but unknown (`"?"`)
    pub pai: Option<i32>,
    pub tsumogiri: bool,
    pub consumed: [i32; 4],
    pub n_consumed: usize,
    // start_kyoku
    pub bakaze: i32,
    pub oya: i32,
    pub kyoku: i32,
    pub honba: i32,
    pub kyotaku: i32,
    pub dora_marker: i32,
    // start_kyoku / hora / ryukyoku
    pub scores: Option<Vec<i32>>,
    pub deltas: Option<Vec<i32>>,
    /// start_kyoku (required), hora/ryukyoku (optional): one tile list per seat; `None` entries are non-arrays
    pub tehais: Option<Vec<Option<Vec<i32>>>>,
    /// hora: the winner's hand
    pub tehai: Option<Vec<i32>>,
    /// ryukyoku `reason` (END_*), `None` when absent
    pub reason: Option<i32>,
}

impl Event {
    pub fn new(ty: EvType) -> Event {
        Event {
            ty,
            actor: -1,
            target: -1,
            pai: None,
            tsumogiri: false,
            consumed: [-1; 4],
            n_consumed: 0,
            bakaze: 0,
            oya: 0,
            kyoku: 0,
            honba: 0,
            kyotaku: 0,
            dora_marker: -1,
            scores: None,
            deltas: None,
            tehais: None,
            tehai: None,
            reason: None,
        }
    }

    pub fn from_json_str(s: &str) -> Result<Event, String> {
        let v: Value =
            serde_json::from_str(s).map_err(|e| format!("mikiri::riichi: bad event JSON: {e}"))?;
        Event::from_json(&v)
    }

    pub fn from_json(v: &Value) -> Result<Event, String> {
        let obj = v
            .as_object()
            .ok_or("mikiri::riichi: expected an MJAI event object")?;
        let ty_s = obj
            .get("type")
            .and_then(Value::as_str)
            .ok_or("mikiri::riichi: event has no string 'type'")?;
        let ty = match ty_s {
            "start_game" => EvType::StartGame,
            "start_kyoku" => EvType::StartKyoku,
            "end_game" => EvType::EndGame,
            "end_kyoku" => EvType::EndKyoku,
            "dora" => EvType::Dora,
            "reach_accepted" => EvType::ReachAccepted,
            "tsumo" => EvType::Tsumo,
            "reach" => EvType::Reach,
            "dahai" => EvType::Dahai,
            "chi" => EvType::Chi,
            "pon" => EvType::Pon,
            "daiminkan" => EvType::Daiminkan,
            "ankan" => EvType::Ankan,
            "kakan" => EvType::Kakan,
            "hora" => EvType::Hora,
            "ryukyoku" => EvType::Ryukyoku,
            "kita" => {
                return Err("mikiri::riichi: kita is a 3-player event (4-player only port)".into());
            }
            _ => EvType::Other,
        };
        let mut e = Event::new(ty);
        let get_i = |k: &str| -> Result<i32, String> {
            let x = obj
                .get(k)
                .and_then(Value::as_i64)
                .ok_or_else(|| format!("mikiri::riichi: event '{ty_s}' needs integer '{k}'"))?;
            i32::try_from(x).map_err(|_| {
                format!("mikiri::riichi: event '{ty_s}' field '{k}' out of range ({x})")
            })
        };
        let get_tile = |k: &str| -> Result<i32, String> {
            let s = obj
                .get(k)
                .and_then(Value::as_str)
                .ok_or_else(|| format!("mikiri::riichi: event '{ty_s}' needs string '{k}'"))?;
            parse_tile(s)
        };
        let tile_list = |val: &Value, what: &str| -> Result<Vec<i32>, String> {
            let a = val
                .as_array()
                .ok_or_else(|| format!("mikiri::riichi: '{what}' must be an array"))?;
            a.iter()
                .map(|t| {
                    t.as_str()
                        .ok_or_else(|| format!("mikiri::riichi: '{what}' entries must be strings"))
                        .and_then(parse_tile)
                })
                .collect()
        };
        let int_list = |val: &Value, what: &str| -> Result<Vec<i32>, String> {
            let a = val
                .as_array()
                .ok_or_else(|| format!("mikiri::riichi: '{what}' must be an array"))?;
            a.iter()
                .map(|x| {
                    let y = x.as_i64().ok_or_else(|| {
                        format!("mikiri::riichi: '{what}' entries must be integers")
                    })?;
                    i32::try_from(y)
                        .map_err(|_| format!("mikiri::riichi: '{what}' entry out of range ({y})"))
                })
                .collect()
        };
        // optional list: absent / null -> None; present -> must be a valid integer array
        let opt_int_list = |k: &str| -> Result<Option<Vec<i32>>, String> {
            match obj.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => int_list(v, k).map(Some),
            }
        };
        if let Some(a) = obj.get("actor").filter(|a| !a.is_null()) {
            let x = a
                .as_i64()
                .ok_or("mikiri::riichi: actor must be an integer")?;
            e.actor = i32::try_from(x)
                .map_err(|_| format!("mikiri::riichi: actor out of range ({x})"))?;
        }
        if matches!(
            ty,
            EvType::Chi | EvType::Pon | EvType::Daiminkan | EvType::Hora
        ) {
            e.target = get_i("target")?;
        }
        match ty {
            EvType::StartKyoku => {
                let bk = obj
                    .get("bakaze")
                    .and_then(Value::as_str)
                    .ok_or("mikiri::riichi: start_kyoku needs 'bakaze'")?;
                e.bakaze = match bk {
                    "E" => 0,
                    "S" => 1,
                    "W" => 2,
                    "N" => 3,
                    _ => return Err(format!("mikiri::riichi: invalid bakaze wind '{bk}'")),
                };
                e.oya = get_i("oya")?;
                e.kyoku = get_i("kyoku")?;
                e.honba = get_i("honba")?;
                e.kyotaku = get_i("kyotaku")?;
                e.dora_marker = get_tile("dora_marker")?;
                e.scores = Some(int_list(
                    obj.get("scores")
                        .ok_or("mikiri::riichi: start_kyoku needs integer 'scores'")?,
                    "scores",
                )?);
                let th = obj
                    .get("tehais")
                    .and_then(Value::as_array)
                    .ok_or("mikiri::riichi: start_kyoku needs 'tehais'")?;
                let mut out = Vec::with_capacity(th.len());
                for t in th {
                    out.push(Some(tile_list(t, "tehais[]")?));
                }
                e.tehais = Some(out);
            }
            EvType::Dora => e.dora_marker = get_tile("dora_marker")?,
            EvType::ReachAccepted | EvType::Reach => {
                get_i("actor")?;
            }
            EvType::Tsumo => {
                get_i("actor")?;
                e.pai = Some(get_tile("pai")?);
            }
            EvType::Dahai => {
                get_i("actor")?;
                e.pai = Some(get_tile("pai")?);
                e.tsumogiri = obj
                    .get("tsumogiri")
                    .and_then(Value::as_bool)
                    .ok_or("mikiri::riichi: dahai needs boolean 'tsumogiri'")?;
            }
            EvType::Chi | EvType::Pon | EvType::Daiminkan | EvType::Ankan | EvType::Kakan => {
                get_i("actor")?;
                if ty != EvType::Ankan {
                    e.pai = Some(get_tile("pai")?);
                }
                if ty != EvType::Kakan {
                    let c = obj
                        .get("consumed")
                        .map(|v| tile_list(v, "consumed"))
                        .ok_or("mikiri::riichi: call event needs 'consumed'")??;
                    if c.len() > 4 {
                        return Err("mikiri::riichi: too many consumed tiles".into());
                    }
                    e.n_consumed = c.len();
                    e.consumed[..c.len()].copy_from_slice(&c);
                }
            }
            EvType::Hora => {
                get_i("actor")?;
                if obj.contains_key("pai") {
                    e.pai = Some(get_tile("pai")?);
                }
            }
            _ => {}
        }
        if matches!(ty, EvType::Hora | EvType::Ryukyoku) {
            e.scores = opt_int_list("scores")?;
            e.deltas = opt_int_list("deltas")?;
            if let Some(Value::Array(th)) = obj.get("tehais") {
                let mut out = Vec::with_capacity(th.len());
                for t in th {
                    out.push(if t.is_array() {
                        Some(tile_list(t, "tehais[]")?)
                    } else {
                        None
                    });
                }
                e.tehais = Some(out);
            }
            if ty == EvType::Hora {
                if let Some(t) = obj.get("tehai").filter(|t| t.is_array()) {
                    e.tehai = Some(tile_list(t, "tehai")?);
                }
            } else {
                match obj.get("reason") {
                    None | Some(Value::Null) => {}
                    Some(Value::String(r)) => e.reason = Some(parse_ryukyoku_reason(r)),
                    Some(_) => {
                        return Err("mikiri::riichi: ryukyoku 'reason' must be a string".into());
                    }
                }
            }
        }
        Ok(e)
    }
}

pub fn parse_ryukyoku_reason(reason: &str) -> i32 {
    match reason {
        "nagashi_mangan" | "nagashimangan" | "nagashi" => END_NAGASHI,
        "suucha_riichi" | "four_riichis" => END_FOUR_RIICHIS,
        "sanchahou" | "sanchaho" | "three_rons" => END_THREE_RONS,
        "suukaikan" | "suukansanra" | "four_kans" => END_FOUR_KANS,
        "suufon_renda" | "sufuurenta" | "four_winds" => END_FOUR_WINDS,
        "kyuushu_kyuuhai" | "kyushu_kyuhai" | "kyuushu" => END_KYUUSHU,
        _ => END_EXHAUSTIVE,
    }
}
