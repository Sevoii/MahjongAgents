# mjlog2json

Rust crate + Python module converting Tenhou logs: mjlog XML -> tenhou.net/6 JSON -> mjai events.

Adapted from [tsubakisakura/mjlog2json](https://github.com/tsubakisakura/mjlog2json) (dual MIT / Apache-2.0; used
here under MIT, see `LICENSE`). Our additions: the tenhou JSON -> mjai converter (`src/mjai_format`) and the pyo3
bindings.

```python
import mjlog2json
tenhou = mjlog2json.convert_xml_to_tenhou(xml)      # str -> tenhou.net/6 JSON str
mjai = mjlog2json.convert_tenhou_to_mjai(tenhou)    # -> JSON array of mjai events
mjai = mjlog2json.convert_xml_to_mjai(xml)
```

Build: `maturin develop --release` (or install `../` with pip / uv, which builds it).
