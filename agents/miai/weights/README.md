# Mikiri weights (not in git)

From the releases of https://github.com/nanomena/mikiri ("Miai Mahjong by nanomena", https://riichi.miai.moe/).
The files are read directly (safetensors with a JSON manifest in the header), no conversion. Everything here except this
file is ignored. Put them here:

```
weights/riichi-4p-2613.safetensors     sha256 18fcb4e40aab77cb4d652614c27719f87ad446c97b5a6a218fa3cb1c30ef6a69   v2613, the default (bot B)
weights/riichi-4p-2612.safetensors     sha256 00c647edef44bccef45b5df36ee5f2181fc6070bd26253968461dcb3892bae04   v2612, for the tests against the recorded fixtures
weights/riichi-4p-H-2612.safetensors   sha256 e3dc3a42cfdb15eca6837c9053090e36d111e9603b9b308d05cf6581f870c46d   v2612 (bot H)
weights/MODEL-LICENSE.txt              sha256 b11e4bdff0567412fb02aa0825bf3b4ffed9e3bde3f2703544c394a20b8e2f3b
weights/SHA256SUMS                     the v2612 checksum list (also covers the engine archives and the 3-player weights)
```

(`riichi-3p-2612.safetensors`, sha256 `a5e36dd77e476705a3f0f54f508a3d48d8472cf13945b261e148e90afb12ac24`, is not used: the
port is 4-player only.) Check with `sha256sum -c --ignore-missing SHA256SUMS`.

**License: Miai Model License 1.0** (`MODEL-LICENSE.txt`, summary in `../THIRD_PARTY_NOTICES.md`). Anyone who
distributes these weights or a model derived from them (fine-tuned, quantized, distilled from their moves or
probabilities, ...) must license the weights under the same license, include it, credit "Miai Mahjong by nanomena" with
https://riichi.miai.moe/, and describe the changes of a derived model. Evaluating against the weights is not covered by
those duties. This repository does not distribute them.

`MIAI_WEIGHTS` (a `.safetensors` path) overrides the default of `MikiriNet.from_safetensors()`
(`weights/riichi-4p-2613.safetensors`); `MIAI_WEIGHTS` points at another weights file.
