// SPDX-License-Identifier: GPL-3.0-or-later
//! Port of `calculate/table/DecompositionTable.java` and the decomposition half of `ShapeTableLoader.java`.
//!
//! Only sections 7-16 of `hand-shape-v4.bin` (per-suit/honor pattern states, ranges, patterns, wait matrices and
//! feature packets) are loaded, from `data/decomposition-v4.bin` (made by `scripts/extract_decomposition_table.py`,
//! embedded with `include_bytes!` so wheels need no data path). Sections 1-6 (shanten keys/distances) are not loaded:
//! shanten comes from riichienv-core. The per-suit pattern *order* and the feature packets are properties of this table
//! and cannot be reproduced from riichienv-core's `find_divisions`, hence this load.
use std::sync::OnceLock;

static DATA: &[u8] = include_bytes!("../../data/decomposition-v4.bin");

const MAGIC: u32 = 0x4d4a4c44;
const POWERS: [i32; 9] = [1, 5, 25, 125, 625, 3125, 15625, 78125, 390625];
const SUIT_CODES: usize = 1_953_125;
const HONOR_CODES: usize = 78_125;
const MAX_ELEMENTS: usize = 32_000_000;
const PATTERN_COUNT_BITS: u32 = 5;
const PATTERN_COUNT_MASK: i32 = (1 << PATTERN_COUNT_BITS) - 1;
const PATTERN_HAS_JANTOU: i32 = i32::MIN;

struct Table {
    suit_states: Vec<u16>,
    honor_states: Vec<u16>,
    suit_ranges: Vec<i32>,
    honor_ranges: Vec<i32>,
    suit_patterns: Vec<i32>,
    honor_patterns: Vec<i32>,
    suit_waits: Vec<i64>,
    honor_waits: Vec<i64>,
    suit_features: Vec<i64>,
    honor_features: Vec<i64>,
}

fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, e) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB88320 ^ (c >> 1) } else { c >> 1 };
        }
        *e = c;
    }
    let mut crc = !0u32;
    for &b in data {
        crc = table[((crc ^ b as u32) & 0xff) as usize] ^ (crc >> 8);
    }
    !crc
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.data.len()).ok_or("truncated table")?;
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_be_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn section(&mut self, id: u32, width: u32, expected: Option<usize>) -> Result<&'a [u8], String> {
        if self.u32()? != id || self.u32()? != width {
            return Err(format!("Unexpected shape table section {id}"));
        }
        let n = self.u32()? as usize;
        if n > MAX_ELEMENTS || expected.is_some_and(|e| e != n) {
            return Err(format!("Invalid section length {id}"));
        }
        self.take(n * width as usize)
    }
    fn u16s(&mut self, id: u32, n: usize) -> Result<Vec<u16>, String> {
        Ok(self.section(id, 2, Some(n))?.chunks_exact(2).map(|c| u16::from_be_bytes(c.try_into().unwrap())).collect())
    }
    fn i32s(&mut self, id: u32) -> Result<Vec<i32>, String> {
        Ok(self.section(id, 4, None)?.chunks_exact(4).map(|c| i32::from_be_bytes(c.try_into().unwrap())).collect())
    }
    fn i64s(&mut self, id: u32, n: usize) -> Result<Vec<i64>, String> {
        Ok(self.section(id, 8, Some(n))?.chunks_exact(8).map(|c| i64::from_be_bytes(c.try_into().unwrap())).collect())
    }
}

fn validate_ranges(ranges: &[i32], pattern_count: usize) -> Result<(), String> {
    if ranges.is_empty() || ranges[0] != 0 {
        return Err("Invalid empty pattern range".into());
    }
    for &r in &ranges[1..] {
        let count = (r & 31) as usize;
        let start = ((r & 0x7fffffff) as u32 >> 5) as usize;
        if count == 0 || start + count > pattern_count {
            return Err("Invalid decomposition range".into());
        }
    }
    Ok(())
}

fn load() -> Result<Table, String> {
    if DATA.len() < 8 {
        return Err("truncated table".into());
    }
    let (body, tail) = DATA.split_at(DATA.len() - 8);
    if u64::from_be_bytes(tail.try_into().unwrap()) != crc32(body) as u64 {
        return Err("Shape table checksum mismatch".into());
    }
    let mut r = Reader { data: body, pos: 0 };
    if r.u32()? != MAGIC || r.u32()? != 1 || r.u32()? != 10 {
        return Err("Unsupported shape table header".into());
    }
    let suit_states = r.u16s(7, SUIT_CODES)?;
    let honor_states = r.u16s(8, HONOR_CODES)?;
    let suit_ranges = r.i32s(9)?;
    let honor_ranges = r.i32s(10)?;
    let suit_patterns = r.i32s(11)?;
    let honor_patterns = r.i32s(12)?;
    let suit_waits = r.i64s(13, suit_patterns.len())?;
    let honor_waits = r.i64s(14, honor_patterns.len())?;
    let suit_features = r.i64s(15, suit_patterns.len())?;
    let honor_features = r.i64s(16, honor_patterns.len())?;
    if r.pos != body.len() {
        return Err("Trailing shape table data".into());
    }
    if suit_states.iter().any(|&s| s as usize >= suit_ranges.len()) || honor_states.iter().any(|&s| s as usize >= honor_ranges.len()) {
        return Err("Shape table index outside target array".into());
    }
    validate_ranges(&suit_ranges, suit_patterns.len())?;
    validate_ranges(&honor_ranges, honor_patterns.len())?;
    Ok(Table { suit_states, honor_states, suit_ranges, honor_ranges, suit_patterns, honor_patterns, suit_waits, honor_waits, suit_features, honor_features })
}

fn table() -> &'static Table {
    static TABLE: OnceLock<Table> = OnceLock::new();
    TABLE.get_or_init(|| load().expect("embedded decomposition table is valid"))
}

fn count_code(counts: &[i32], offset: usize, size: usize) -> Result<i32, String> {
    if offset + size > counts.len() {
        return Err("Invalid count array".into());
    }
    let mut code = 0;
    for rank in 0..size {
        let c = counts[offset + rank];
        if !(0..=4).contains(&c) {
            return Err(format!("Invalid tile count: {c}"));
        }
        code += c * POWERS[rank];
    }
    Ok(code)
}

pub fn suit_count_code(tile_counts: &[i32], offset: usize) -> Result<i32, String> {
    count_code(tile_counts, offset, 9)
}

pub fn honor_count_code(tile_counts: &[i32]) -> Result<i32, String> {
    count_code(tile_counts, 27, 7)
}

pub fn suit_pattern_range(count_code: i32) -> Result<i32, String> {
    let t = table();
    if count_code < 0 || count_code as usize >= t.suit_states.len() {
        return Err(format!("invalid suit count code: {count_code}"));
    }
    Ok(t.suit_ranges[t.suit_states[count_code as usize] as usize])
}

pub fn honor_pattern_range(count_code: i32) -> Result<i32, String> {
    let t = table();
    if count_code < 0 || count_code as usize >= t.honor_states.len() {
        return Err(format!("invalid honor count code: {count_code}"));
    }
    Ok(t.honor_ranges[t.honor_states[count_code as usize] as usize])
}

pub fn pattern_count(range: i32) -> i32 {
    range & PATTERN_COUNT_MASK
}

pub fn pattern_start(range: i32) -> i32 {
    ((range & !PATTERN_HAS_JANTOU) as u32 >> PATTERN_COUNT_BITS) as i32
}

pub fn suit_pattern(index: i32) -> i32 {
    table().suit_patterns[index as usize]
}
pub fn honor_pattern(index: i32) -> i32 {
    table().honor_patterns[index as usize]
}
pub fn suit_machi_type_matrix(index: i32) -> i64 {
    table().suit_waits[index as usize]
}
pub fn honor_machi_type_matrix(index: i32) -> i64 {
    table().honor_waits[index as usize]
}
pub fn suit_feature_packet(index: i32) -> i64 {
    table().suit_features[index as usize]
}
pub fn honor_feature_packet(index: i32) -> i64 {
    table().honor_features[index as usize]
}
