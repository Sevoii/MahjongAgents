# Local reference (not part of the package, not in git)

The upstream Mikiri engine (C++, MIT, Copyright (c) 2026 nanomena), release `v2612`:
https://github.com/nanomena/mikiri (releases / tag `v2612`). It is used only as a local oracle to verify the port and to
regenerate the fixtures in `data/miai_oracle/`. **Nothing here is needed to install or run the package**, and nothing
committed loads it. Everything in this directory except this file is ignored by git.

To regenerate the fixtures, unpack the release archives and the tag's source here so that
`vendor/Mikiri-2612-win-x64/libmikiri_c.dll` (or `Mikiri-2612-linux-x64/libmikiri_c.so`) and
`vendor/mikiri-src/bindings/python/mikiri/` exist and put the weights in `../weights/` (its README). The local tools
are in `vendor/oracle/` (ignored; its README is a local note). Without them, the tests that need fixtures skip.

| Path | What | Archive (sha256) |
|---|---|---|
| `Mikiri-2612-win-x64/` | engine DLL, CLI, `mikiri.json` | `Mikiri-2612-win-x64.zip` 07421c270583463349ce7e20b0ec4358b713fd714bf07536cb8a0a32977876fa |
| `Mikiri-2612-linux-x64/` | engine `.so`, CLI, `mikiri.json` | `Mikiri-2612-linux-x64.tar.gz` 4c1bc6bfec7a819a5b98750cc260a26790f7de08fe54bf69dce1c2749eb19652 |
| `mikiri-src/` | source at tag `v2612`, unpacked | `mikiri-v2612-src.tar.gz` 09914ba79a8f4c146789694abd4420c8148def323600de6f04d22617532f53db (`git archive` of the tag) |
