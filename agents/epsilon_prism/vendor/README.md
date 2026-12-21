# Epsilon release files (not in git)

From [KoutaChan/Epsilon](https://github.com/KoutaChan/Epsilon), release `epsilon-prism-v760`. Everything here except
this file is ignored.

| Path | What | Needed for |
|---|---|---|
| `epsilon-prism-v760/` | model snapshot (`m0/weights.bin`, `policy.json`, MIT `LICENSE`) | `scripts/convert_weights.py` |
| `epsilon-v760-src/` | source of the release (`git archive` of tag `epsilon-prism-v760`) | `scripts/extract_decomposition_table.py` |
| `epsilon-prism-1.0-SNAPSHOT-all.jar` | release jar (its sha256 is recorded in the weights sidecar) | `scripts/convert_weights.py` |
| `epsilon-cuda-src/` | pinned checkout of `KoutaChan/Epsilon` @ `107d297de749` (fetched automatically) | `scripts/build_native_cuda.py` |
