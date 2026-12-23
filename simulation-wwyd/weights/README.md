# weights/

Not distributed from this repo (see the top-level `.gitignore`): `setup.sh` downloads them from the official release and
converts them (`fetch_weights.py`). A fresh conversion holds the same tensors, but its files can have other sha256s than
our copies:

| File | sha256 |
|---|---|
| `epsilon-prism-v760.json` | `ba75ecf13edb232577835fb7401bdcd9f12e3c299603cbf917c3ba0f4f6215d1` |
| `epsilon-prism-v760.safetensors` | `6e18fb26d43c431c76dec6f27f5ed99505b23c8f2ccb42d814ff9aa44bbdd7c4` |

Source: epsilon-prism policy v760, converted from the upstream release `m0/weights.bin`
(sha256 `0b8a5af40a0b0bc3e546f6303293023d82f8258df0b4cf11670e2edfd54f2310`); the `.json` sidecar records the conversion.
