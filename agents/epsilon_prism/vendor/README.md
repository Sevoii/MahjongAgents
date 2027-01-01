# Epsilon release files (not in git)

From [KoutaChan/Epsilon](https://github.com/KoutaChan/Epsilon). Everything here except this file is ignored.

## v4.0

Release `release-epsilon-prism-4p-v4.0`, in `epsilon-v4.0/`:

| Path | What | Needed for |
|---|---|---|
| `epsilon-prism-v4.0-balance/` | contents of `epsilon-prism-v4.0-balance.zip` (sha256 `daaa68b32baf8c421fbaa2eb75a05a1087972d9b6c6f934e4979fd0bca789fab`): `m0/weights.bin`, `m0/model.json`, `policy.json`, MIT `LICENSE` | `scripts/convert_weights.py` |
| `src/` | source of the release tag | reference for the port |
| `epsilon-prism-1.0-SNAPSHOT-all.jar` | release jar (sha256 `64083a11383d651e9e024012b3bd0b872f817780dd06a05123612bedf5fcb5a4`) | `scripts/oracle` only |

The Attack and Defence weights of the release have not been tried.

## v760

Release `epsilon-prism-v760`. Its source is needed for v4.0 too: the encoder's hand table is read from it (v4.0 stores the
table in another layout).

| Path | What | Needed for |
|---|---|---|
| `epsilon-prism-v760/` | model snapshot (`m0/weights.bin`, `policy.json`, MIT `LICENSE`) | `scripts/convert_weights.py` |
| `epsilon-v760-src/` | source of the release (`git archive` of tag `epsilon-prism-v760`) | `scripts/extract_decomposition_table.py` |
| `epsilon-prism-1.0-SNAPSHOT-all.jar` | release jar (its sha256 is recorded in the weights sidecar) | `scripts/convert_weights.py` |
