# mjlog2json

Rust crate + Python module converting mahjong logs through one typed model, `TenhouJson`
(`src/tenhou_format/model.rs`). No step serialises to JSON and parses it back:

```text
mjlog XML --parse_xml--> TenhouJson <--tenhou_from_json / tenhou_to_json--> tenhou.net/6 JSON
                           |    ^
           tenhou_to_mjai  |    |  mjai_to_tenhou
                           v    |
                       Vec<Event> <--mjai_from_json / mjai_to_json--> mjai JSON (array or JSONL)
```

Adapted from [tsubakisakura/mjlog2json](https://github.com/tsubakisakura/mjlog2json) (dual MIT / Apache-2.0; used
here under MIT, see `LICENSE`). Our additions: the tenhou -> mjai converter (`src/mjai_format/conv.rs`, derived from
`convlog` in [Equim-chan/mjai-reviewer](https://github.com/Equim-chan/mjai-reviewer), Apache-2.0, see
`LICENSE-APACHE`), the mjai -> tenhou converter (`src/mjai_format/to_tenhou.rs`) and the pyo3 bindings.

```python
import mjlog2json
tenhou = mjlog2json.convert_xml_to_tenhou(xml)           # mjlog XML -> tenhou.net/6 JSON
mjai = mjlog2json.convert_xml_to_mjai(xml)               # mjlog XML -> JSON array of mjai events
mjai = mjlog2json.convert_tenhou_to_mjai(tenhou)
tenhou = mjlog2json.convert_mjai_to_tenhou(mjai)         # array or JSONL; east_only=None reads start_game.kyoku_first
```

Rust: `mjlog2json::api::{parse_xml, tenhou_from_json, tenhou_to_json, tenhou_to_mjai, mjai_to_tenhou, mjai_from_json,
mjai_to_json}` plus the same `convert_*` string wrappers.

Build: `maturin develop --release` (or install `../` with pip / uv, which builds it). Tests: `cargo test`.

## Behaviour

* **XML -> tenhou / mjai** output is byte-identical to the pre-rework converter, which went XML -> tenhou JSON text
  -> a second, string-based tenhou model -> mjai. Checked on 40,000 hanchan games from the Tenhou database (oldest 20k
  and newest 20k): 0 differences in tenhou JSON, mjai, and tenhou -> mjai output. The 12,648 oldest games that fail
  (mjlog ver 2.3 writes `<REACH step="2">` without `ten`) fail in both, with the same error.
* **mjai -> tenhou** replaces the old Python `mjai_to_tenhou.py`. On 3,000 games its `log` equals the Python output,
  and mjai -> tenhou -> mjai returns every draw, discard, call, riichi, dora, win and draw with the same deltas.
  mjai has no han / fu / yaku, so wins carry only the point string (`1000点`, `500-1000点`, `2000点∀`) and no yaku.
  Differences from the Python: a red five in an ankan is always written last; `aka51/52/53` follow
  `start_game.aka_flag` (default on); `sc` is empty (mjai has no uma); east-only is read from
  `start_game.kyoku_first == 4` (the convention the xml -> mjai side writes) unless `east_only` is given.
* **tenhou JSON parsing** is lenient like the convlog parser it replaces: `ver`, `ref`, `ratingc`, `lobby`, `dan`,
  `rate`, `sx`, `sc` may be missing; `rule.aka` stands for all three red fives; a win may have no rank and no yaku;
  unknown yaku names are skipped and an unknown draw reason reads as `流局`. Malformed melds and win lists are errors,
  never panics.
