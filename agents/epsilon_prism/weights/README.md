# Epsilon-Prism weights (not in git)

Converted from the release snapshots by `scripts/convert_weights.py` (safetensors + JSON sidecar; the bits of the parameters
Java loads). Everything here except this file is ignored. The sidecar records the converter's git state, so its hash changes;
v760's safetensors file also gets another hash when it is converted again (same tensors, metadata in another order).

```
weights/epsilon-prism-v4.0-balance.safetensors   sha256 f071f64a6a02d640a648fe8921612ed97645a3fdc41cb9663de6b58e92f04d70
weights/epsilon-prism-v760.safetensors   sha256 6e18fb26d43c431c76dec6f27f5ed99505b23c8f2ccb42d814ff9aa44bbdd7c4
weights/epsilon-prism-v760.json          sha256 ba75ecf13edb232577835fb7401bdcd9f12e3c299603cbf917c3ba0f4f6215d1
```

The upstream weights are MIT (KoutaChan). Another location: set `EPSILON_WEIGHTS` to the prefix (path without
`.safetensors`).
