# Mikiri (Miai Riichi 2612): port plan, status and oracle facts

Source: https://github.com/nanomena/mikiri, release `v2612` (2026-12-17): the upstream is a C++ inference engine (MIT code, weights under
the Miai Model License 1.0) that speaks MJAI from one seat's perspective. This package ports it to Rust + PyTorch; the
upstream engine is only a local reference used to verify the port (see "Reference fixtures" in README.md) and is not
part of, or needed by, the committed package.

This file was carried over from RoboIchi's `docs/plans/mikiri_port_plan.md` when the port moved here (slice M1,
2026-12-18); paths and names are updated, behaviour did not change. Where the plan says `riichienv_ext.mikiri_*` read
`miai_rs.*`, `roboichi/mikiri/` read `src/mjagents_miai/`, `third_party/mikiri/` read `vendor/` + `weights/`,
`data/mikiri_oracle/` read `data/miai_oracle/`.

**Two phases.** Phase 1 (done, local only) ran the upstream engine through its binding to establish reference
behaviour. Phase 2 plays with riichienv -> Rust encoder (`miai_rs`) -> PyTorch network (`mjagents_miai.model.MikiriNet`),
orchestrated from Python. The upstream engine remains a local oracle for regenerating fixtures.

## Phase 1: the engine adapter (done; local only, not committed)

`MikiriAgent(StreamAgent)` (local `vendor/oracle/engine.py`, ignored; kept for regenerating fixtures):

- One loaded library and model; each controlled (game, seat) gets a `MikiriMjaiSession(seat, bot, east_only=False)`.
  `new_stream` closes the old session. Options: `model` (`4p` | `4p-H` | path), `bot` (`A` | `B` | `C` | `H`),
  `threads`, `top_k`, `strict`, `mikiri_dir` / `$MIKIRI_DIR`.
- `on_events` queues the perspective events of `poll_events` (score tracker on: `start_kyoku` needs `scores`, `hora` /
  `ryukyoku` settle from `deltas`); `feed` runs on a thread pool, one stream per thread. The engine answers
  (`acted`) only on events that give it a decision, so the reply of the last acted event of a poll's batch is that
  poll's answer. Stale replies are dropped; a forced row marks the stream so the next flush drops its trigger's reply.
- `decide` maps the reply to Mortal-46 with `mjai_to_action`; kans are `42` with the tile remembered (`kan_kind`) for
  the kan-select row. Riichi: the reply is `reach` (37); our `reach` event then returns the discard without a forward
  pass. No reply or an answer outside the mask counts as a fallback (`strict=True` raises).

Results (2026-12-17): two hanchan of strict 4-seat self-play, 0 fallbacks (960 decisions: 742 discards, 161 passes, 16
pon, 12 chi, 11 riichi, 16 hora, 1 kan). About 42 ms per event per core (every event with a frame runs a forward pass,
including others' draws); threads scale linearly (3.7x on 4); four seats cost about 160 CPU-s per hanchan.

**Rule audit.** The arena runs riichienv `GameRule::default()` = `default_tenhou()`. Mikiri names no ruleset; its table
state uses a 30000 target with hanchan plus West extension, which matches. Differences that can matter: triple ron
(Tenhou: abortive draw; Mahjong Soul: a win for all three; Mikiri accepts both endings); chankan comes before the kan
dora flip under Tenhou (a chankan decision answers from the last acted event, so a `dora` after `kakan` cannot clear
it); double yakuman / pao / kokushi on ankan only change scores, which Mikiri reads from `deltas`; `poll_events` sends no
`ryukyoku` `reason`, so every abortive draw reads as exhaustive (harmless: reset at every `start_kyoku`); kuikae is
forbidden in both. None produced a fallback.

The old Phase 1 plan items for batching the C++ engine (M3) and an arena benchmark (M4) are superseded by Phase 2.

Model license note: training on Mikiri's moves or probabilities (distillation) makes a "Derivative Model" under the
Miai Model License. That matters only if such weights are distributed. Evaluating against Mikiri is not covered.

## Phase 2: native port (riichienv -> Rust -> PyTorch)

### Decisions (2026-12-17)
- **4-player only.** Only the `riichi_4p` profile, with `riichi-4p-2612` and `riichi-4p-H-2612`. The 3-player paths
  (`is_3p`, kita, 3p encoding and actions) are not ported.
- **No external engine at play time.** One Python process: `miai_rs` tracks each seat's view and encodes Mikiri
  frames; PyTorch runs the network for many streams per forward (GPU or CPU); Python orchestrates.
- Ported files keep Mikiri's MIT notice (`Copyright (c) 2026 nanomena`) next to our SPDX header (MIT).
- **The upstream engine is the oracle** (`vendor/`, gitignored, local only; release `v2612`), for fixture generation
  only; the committed tests read the fixtures and never load it. Its binding exposes
  every layer separately: the projector gives frames (cells, legal mask, action <-> mjai pairs) without weights;
  `model.advance` gives logits from cells; `riichi_private_distances` gives the hand-distance DPs.
- **Nothing counts as ported until it is diffed against the oracle**: byte-identical frames and masks, logits within
  float tolerance, identical greedy actions in lock-step games.
- Weights are read straight from the release `.safetensors` (safetensors with a JSON manifest; no conversion).

### C++ source map (`vendor/mikiri-src/src/mikiri/`)
| C++ | Lines | Port target |
|---|---|---|
| `riichi/table_state.hpp` | 214 | Rust table/seat state |
| `riichi/mjai_session.cpp/.hpp` (event application, decision gating, claim priority, pending riichi, action -> mjai) | ~1500 | Rust state + Python agent logic |
| `riichi/dp_distance.cpp/.hpp` (yaku-aware hand-distance DPs, waits) | ~1300 | Rust |
| `riichi/projection.cpp` (frame cells, legal mask, policy ids) | 1106 | Rust |
| `riichi/bots.cpp` + `mikiri.json` (placement-reward conditioning) | 82 | Rust table (constants) |
| `core/` forward pass (`spec/format_v1.md` §4) | spec | PyTorch |

### Slices (each: Sonnet codes -> Haiku reviews -> oracle diff passes -> commit)

**P0. Oracle fixtures** (local-only `vendor/oracle/oracle_dump.py`, `oracle_handmade.py`; stage `dp` writes `dp_cases.npz`). Plays seeded riichienv games with the
Phase 1 adapter and writes, per seat stream: the mjai events, the oracle projector's frames (cells, mask, physical
tiles, policy <-> mjai pairs), the logits from `model.advance` per frame and the chosen actions, into `data/miai_oracle/`
(gitignored); hand-made sequences for kinds the games miss go in `data/miai_oracle/handmade/`.

**P1. PyTorch network** (`src/mjagents_miai/model.py`). Actor per `spec/format_v1.md` §4: summed cell embeddings + key
embedding, alpha rotation, 6 blocks of spatial MHA / ReLU² FFN / temporal GQA with RoPE and a 128-frame sliding window /
FFN / spatial MHA / FFN, bf16-rounded temporal KV, readout. Batched incremental decoding with a per-stream KV cache,
reset at `start_kyoku`.

**P2. Rust hand-distance DPs** (`miai_rs/src/dp_distance.rs`; Python `miai_rs.private_distances` and
`private_distances_batch`).

**P3. Rust state, projection and exact actions** (`miai_rs/src/{event,state,projection,session}.rs`, bindings in
`py.rs`: `miai_rs.MikiriEncoder(seat, bot, east_only=False)` / `MikiriFrame`). Event application from MJAI dicts,
decision gating, claim priority, pending riichi, cells, legal mask, and every policy id mapped to one exact action
(physical tile, tsumogiri or tedashi, red or plain copy in a chi/pon, riichi together with its discard).

**VecEnv exact selection** (`riichienv_ext`, done; it stayed there): `step(actions, exact=...)` takes the exact choice
per decision (index into the row's legal engine-action list), alongside the Mortal-46 id.

**P4. Native agent** (done, 2026-12-18, slice M2; entry point `miai`, `src/mjagents_miai/vecenv.py`). Each poll: the Rust encoder updates every controlled stream, one
batched torch forward runs, a greedy pick over the legal policy ids (as the oracle), the exact riichienv action goes to
the step. No MJAI JSON and no Mortal-46 mapping at play time. *Done when:* lock-step self-play over >= 50 hanchan gives
the same MJAI actions as the oracle sessions (physical copy and tsumogiri included), 0 illegal answers, throughput
measured on CPU and GPU.

**P5. Switch over.** Runners use the native agent.

### Status
- 2026-12-17: plan written; the target is exact action selection (the MJAI action Mikiri picks, including physical copy
  and tsumogiri), not Mortal-46, which added the VecEnv exact-step change.
- **P2 done.** On 1M random 4p hands (seed 777), 200k in the test, and about 59 hand shapes times 20 meld setups times 16
  wind pairs: 0 mismatches in `tile_struct`, `seat_yaku` and the 35 wait masks. About 380 µs per hand on one core
  (upstream library, called per hand: 420-465 µs); unoptimized. `private_distances_batch` uses rayon and releases the GIL. The meld
  packing (`action | target<<7 | source<<13`, kan = `37+t`) was confirmed against `mjai_session.cpp` in P3.
- **P0 done.** `data/miai_oracle/` (gitignored, 26 MB): 20 hanchan, 80 seat streams, 74,900 frames, plus 14 hand-made
  scenarios; every listed kind is covered. Abortive draws and nagashi are covered only by hand-made data because the
  arena sends no `ryukyoku` `reason`.
- **P3 done (state + projection).** All 94 oracle streams (80 + 14 hand-made, 75,077 frames, 151 cached riichi answers,
  11,722 decision frames) match the C++ projector and session exactly (cells, mask, held, frame/event alignment, ring
  resets, action tables, `acted`, chosen replies): `tests/test_projection.py`. Meld packing: pon 75/76 (red), daiminkan
  77, chi `78 + 2*offset + red`, ankan and kakan `37 + t` (ankan source 0, kakan the pon's source). About 5k events/s
  per core with dict input. Not done: the "legal mask from riichienv's own action list" and direct VecEnv event rows
  (P4); the mask is still built from the state as the oracle does.
- **P1 done.** `MikiriNet`: batched incremental `step` with a per-stream bf16 KV ring (127 stored steps, RoPE position
  counted from the reset), loads the release safetensors directly.
  - **Alpha:** the constant `kAlpha = 0.003`. The bot (A/B/C/H) reaches the network only through the projector's reward
    cells, so the network takes no bot argument.
  - **Parity:** argmax over legal actions matches the oracle on 11,722/11,722 decision frames on CPU; on CUDA 11,721 (the
    miss is an oracle near-tie, gap 5e-6).
  - **Logits:** max abs diff 0.035 against logits of about 30, so the 1e-3 target is not met (a float64 emulation misses
    it too; the error grows smoothly with position, which fits bf16 K/V rounding ties plus fp32 sum order). The ring wrap
    is covered: 80 streams have >= 128 frames. The test gate is `TOL = 0.05`.
  - **Test:** `tests/test_model_parity.py`. The CPU leg runs a subset by default; `MIKIRI_PARITY_FULL=1` runs every
    stream. The CUDA leg (all streams) is skipped without CUDA.
  - **Speed (unoptimized):** about 56 frames/s on CPU (4 threads), about 900 frames/s on CUDA at batch 64-256. Bound by
    the KV gather, the cat and the einsums; P4 should try SDPA, no cat, compile or CUDA graphs.
  - The 4p-H weights load but are not parity-tested.
  - **Outcome decoder** (value and temperature heads only, `outcome=True`): against the v2613 engine on 66
    hands of real games (6,387 frames, hands of up to 151), largest difference in the mean value (range -3.4 to 3.6) / relative
    difference in the temperature: reference on CUDA 0.0005 / 0.05%, `tf32` 0.0021 / 0.24%, `fp16` 0.0033 / 0.24%, with
    `cublas` 0.0066 / 0.64%. `tests/test_outcome.py` keeps seven recorded frames of a made-up hand.
- **Oracle facts for P4:**
  - The session is **greedy** over softmax probabilities: of 11,690 decision frames `chosen_action` equals the argmax
    every time, no ties.
  - The projector emits a frame for every event that changes the view (others' draws and discards, `hora`, `ryukyoku`).
    84% of frames are NOOP-only, and the KV cache must still advance on them.
  - `reach` emits no frame; the riichi discard is cached from the joint reach+dahai id.
  - The ring resets exactly at `start_game` and `start_kyoku`, and those emit no frame.
  - A hidden tile in the viewer's own hand suppresses frames.
- **Move to MahjongAgents (2026-12-18, slice M1).** The Rust part is its own crate `miai_rs` (pyo3 module `miai_rs`;
  the Python function names lost the `mikiri_` prefix), the Python part the package `mjagents_miai`, the engine adapter
  (`engine.py`) and oracle scripts/tests are kept only locally under the ignored `vendor/oracle/`, so nothing committed
  loads or depends on the C++ engine.
- **P4 done (slice M2, 2026-12-18).** `MiaiVecEnvAgent` (`make_agent`, entry point `miai`): per poll the poll's event
  rows become MJAI events (`mjagents.stream.poll_events` + `ScoreTracker`), the Rust encoder turns them into frames, every
  frame (NOOP-only ones too) goes through `MikiriNet.step` batched across streams (one KV slot per (game, seat)), the
  greedy argmax over the legal mask is looked up in the acted frame's own move table (`fr.actions`), and the move is
  mapped to the exact entry of the row's legal list (`exact`). A riichi pick stores its discard in Python; our own `reach`
  event releases it for the next row, answered without a forward. No C++ at play time.
  **Lock-step parity vs the C++ engine** (`vendor/oracle/lockstep_parity.py`, local only): Mikiri in all 4 seats of 20
  hanchan (seeds 0-19, default rules, CPU), a C++ session per stream fed the same events (top_k=2): 12,034 decisions,
  12,033 identical moves (type, actor, target, pai, tsumogiri, consumed), 1 near-tie (C++ logit gap 1.6e-4: the native
  agent discarded 2m, the engine 1p), 0 disagreements, 0 decisions seen by only one side; native stats: 0 fallback,
  0 inexact, 0 no_window, 0 kan_select, 0 forced_disagree (608 forced rows), 9,087 moves checked / 0 mismatches. 2
  hanchan earlier: 959/959. After the review rewrite (licence-clean, no `enc.choose`): 1 hanchan 434/434, 2 hanchan
  959/959.
  **50 hanchan on CUDA (acceptance, 2026-12-18):** seeds 100-149, 25 games at a time, RTX 3060, torch 2.14.1+cu130,
  C++ sessions on 6 threads: 33,150 decisions, 33,148 identical moves, 2 near-ties (C++ logit gap < 1e-3), 0
  disagreements, 0 decisions seen by only one side; 0 fallback / inexact / no_window / kan_select / forced_disagree
  (1,682 forced rows), 26,804 moves checked / 0 mismatches; 208,584 frames in 43 min (the C++ side took 2,240 s of
  2,574 s).
  **Throughput (CPU, 4 torch threads):** the network is compute bound at about 45-49 frames/s whatever the batch (4: 43,
  16: 48, 64: 43); a hanchan with four Mikiri seats is about 3,800 frames, so native-only play is about 46-52 games/hour;
  the Rust event side costs 12 s of 2,765 s. **CUDA (RTX 3060, 25 games x 4 seats):** about 700 frames/s for the
  native side (events + network), about 540 games/hour with Mikiri in every seat; unoptimized (the KV gather, cat and
  einsums; SDPA / CUDA graphs are the candidates).
