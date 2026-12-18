//! Conversions between Tenhou mjlog XML, the tenhou.net/6 log and mjai.
//!
//! Everything goes through one typed model, [`TenhouJson`]:
//!
//! ```text
//! XML --parse_xml--> TenhouJson <--tenhou_from_json / tenhou_to_json--> JSON text
//!                       |  ^
//!       tenhou_to_mjai  |  |  mjai_to_tenhou
//!                       v  |
//!                  Vec<Event> <--mjai_from_json / mjai_to_json--> JSON text
//! ```
//!
//! The `convert_*` functions are string-in / string-out wrappers over these.

use crate::mjai_format;
pub use crate::mjai_format::Event;
use crate::tenhou_format::exporter::export_tenhou_json;
use crate::tenhou_format::parser::parse_tenhou_json;
pub use crate::tenhou_format::model::TenhouJson;
use crate::xml_format::parser::parse_mjlogs;
use crate::xml_json_conv::conv_to_tenhou_json;
use anyhow::{Context, Result};

/// Parse mjlog XML (the first game in the text) into the tenhou model.
pub fn parse_xml(content_xml: &str) -> Result<TenhouJson> {
    let mjlogs = parse_mjlogs(content_xml)?;
    let mjlog = mjlogs.first().context("no mjlog in the XML")?;
    Ok(conv_to_tenhou_json(mjlog)?)
}

/// Parse tenhou.net/6 JSON text.
pub fn tenhou_from_json(text: &str) -> Result<TenhouJson> {
    Ok(parse_tenhou_json(text)?)
}

/// Serialise to tenhou.net/6 JSON text.
pub fn tenhou_to_json(tenhou: &TenhouJson) -> Result<String> {
    Ok(export_tenhou_json(tenhou)?)
}

/// tenhou -> mjai.
pub fn tenhou_to_mjai(tenhou: &TenhouJson) -> Result<Vec<Event>> {
    Ok(mjai_format::tenhou_to_mjai(tenhou)?)
}

/// mjai -> tenhou. The game length follows `start_game.kyoku_first`.
pub fn mjai_to_tenhou(events: &[Event]) -> Result<TenhouJson> {
    Ok(mjai_format::mjai_to_tenhou(events, None)?)
}

/// Like [`mjai_to_tenhou`], with `east_only` (when `Some`) overriding the game length.
pub fn mjai_to_tenhou_with(events: &[Event], east_only: Option<bool>) -> Result<TenhouJson> {
    Ok(mjai_format::mjai_to_tenhou(events, east_only)?)
}

/// Parse mjai events from a JSON array or from one event per line (JSONL).
pub fn mjai_from_json(text: &str) -> Result<Vec<Event>> {
    let text = text.trim();
    if text.starts_with('[') {
        return serde_json::from_str(text).context("invalid mjai JSON array");
    }
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(i, line)| serde_json::from_str(line).with_context(|| format!("invalid mjai event on line {}", i + 1)))
        .collect()
}

/// Serialise mjai events as a JSON array.
pub fn mjai_to_json(events: &[Event]) -> Result<String> {
    Ok(serde_json::to_string(events)?)
}

pub fn convert_xml_to_tenhou(content_xml: String) -> Result<String> {
    tenhou_to_json(&parse_xml(&content_xml)?)
}

pub fn convert_tenhou_to_mjai(tenhou: String) -> Result<String> {
    mjai_to_json(&tenhou_to_mjai(&tenhou_from_json(&tenhou)?)?)
}

pub fn convert_xml_to_mjai(content_xml: String) -> Result<String> {
    mjai_to_json(&tenhou_to_mjai(&parse_xml(&content_xml)?)?)
}

/// mjai (JSON array or JSONL) -> tenhou.net/6 JSON text.
pub fn convert_mjai_to_tenhou(text: String) -> Result<String> {
    convert_mjai_to_tenhou_with(text, None)
}

/// Like [`convert_mjai_to_tenhou`], with `east_only` (when `Some`) overriding the game length.
pub fn convert_mjai_to_tenhou_with(text: String, east_only: Option<bool>) -> Result<String> {
    tenhou_to_json(&mjai_to_tenhou_with(&mjai_from_json(&text)?, east_only)?)
}
