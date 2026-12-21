# Epsilon-Prism weights (not in git)

Converted from the v760 release snapshot by `scripts/convert_weights.py` (safetensors + JSON sidecar; bit-exact to the
parameters Java loads). Everything here except this file is ignored.

```
weights/epsilon-prism-v760.safetensors   sha256 6e18fb26d43c431c76dec6f27f5ed99505b23c8f2ccb42d814ff9aa44bbdd7c4
weights/epsilon-prism-v760.json          sha256 ba75ecf13edb232577835fb7401bdcd9f12e3c299603cbf917c3ba0f4f6215d1
```

The upstream weights are MIT (KoutaChan). Another location: set `EPSILON_WEIGHTS` to the prefix (path without
`.safetensors`).

For `backend="cuda-native"`, `scripts/build_prism_pack.py` also generates `epsilon-prism-v760.{prismpack,decl,pack.json}`
here from `vendor/epsilon-prism-v760/m0/{model.json,weights.bin}` and `tables.json`.
