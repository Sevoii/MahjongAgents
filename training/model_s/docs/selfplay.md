# Self-play data collection (RL Stage 0 / Stage 3 environment)

`mjtrain_model_s/selfplay/` runs hundreds of tables on one `riichienv_ext.VecEnv`: a learner policy (a round-format checkpoint,
sampled) sits in some seats and opponents from a pool in the others. Every finished game comes out as a `GameRecord`:
the omniscient event rows in the shard schema, so the learner can re-tokenize any view (player round format for the
policy, omniscient round format for the critic, `ev_count` aligned), plus the learner's behaviour log-probs per decision.
Nothing here trains; GRP rewards and the PPO learner are separate work (see "Not done").

Plan context: `research_notes/Mahjong RL training regimen/ataraxos_2511.07312.md`, Stage 0 (infrastructure, mismatch
check) and Stage 3 (opponent mixture, start states).

## Usage

```
python -m mjtrain_model_s.selfplay.starts data/shards data/round_contexts_train.npz        # once: round contexts of the train split
python -m mjtrain_model_s.selfplay --learner runs/x/best --opponents agent:epsilon_prism,snapshot=ours:runs/y/best \
    --mix learner=0.6,snapshot=0.2,epsilon_prism=0.2 --slots 256 --games 2000 --out data/selfplay/it0 \
    --device cuda --kv-cache --p-full 0.5 --round-contexts data/round_contexts_train.npz
```

* `--opponents`: `random`, `ours:<ckpt>` (a sampled round-format `ModelAgent`, `--opponent-temperature`),
  `agent:<name>` (any agent installed in the `mjagents` registry, e.g. `agent:epsilon_prism`, which is v4.0; with `$EPSILON_WEIGHTS` set to the path of v760's weights
  without extension it is v760, about four times as fast), or `alias=<spec>`; `--mix` gives per-seat weights over `learner` and the
  opponent names. All four seats of a table draw from the mix; tables without a learner seat are redrawn. The learner's
  share of the seats is therefore `p / (1 - (1 - p)^4)` for a mix probability `p` (61.6% for `learner=0.6`); the
  realised share is `learner_seat_share` in `summary.json`.
* `--games N` and/or `--max-seconds S`: games in flight at the limit are played to the end (every record is a whole game).
* Output: `<out>/records_NNNNNN.npz|json` (`--chunk-games` games per file) and `summary.json` (games/s, decisions/s,
  learner rows/s, seconds per agent, start-kind and seat-name counts, learner rank counts).
* Day-safe defaults: 4 VecEnv threads, 4 torch threads, below-normal priority (`--no-low-priority` turns it off).
* `--kv-cache` is for dense checkpoints in eager mode (as `ModelAgent`); it reproduces the uncached games exactly.

Python:

```python
from mjagents import default_env_factory, load_agent
from mjtrain_model_s.selfplay import SelfPlayRunner, StartSampler, LearnerAgent, tokenize_record, save_records
learner = LearnerAgent("runs/x/best", device="cuda", kv_cache=True, amp="fp16", version=0)  # samples, T = 1
runner = SelfPlayRunner(default_env_factory(threads=4), learner, {"epsilon_prism": load_agent("epsilon_prism")}, slots=256, seed=0,
                        mixture={"learner": 0.6, "epsilon_prism": 0.4}, start_sampler=StartSampler(0.5, "round_contexts.npz"))
for it in range(n_iterations):
    records = runner.run(n_games=512)            # or runner.iter_games(...) to consume games as they finish
    ...                                          # train on the records
    learner.set_weights(new_state_dict, version=it + 1)   # every recorded row carries its version
```

## Runner (`runner.py`)

`SelfPlayRunner(env_factory, learner, opponents, seat_sampler, start_sampler, slots, seed, mixture)`;
`run(n_games, max_seconds) -> list`, `iter_games(...)` (generator, games as they finish), `pop_finished()`, `summary()`.

* The loop is `play_match`'s (`match.answer_poll` was extracted from it; `play_match` behaviour and tests are unchanged):
  `poll(omniscient=True)`, every agent answers its own rows (`controlled`), exactly one agent per row, answers validated
  (shape, integer dtype, ids, inside the engine mask: otherwise `RuntimeError`), `commit`, `step`.
* **Refill.** The env is built with one seed per slot, so its schedule is empty (`seeds_remaining == 0`) and a slot
  goes idle after the poll that reports `done`. `auto_reset` can stay on: with an empty schedule it never fires. Right
  after the step the runner starts the slot's next queued game: `reset_game(i, seed)` for a full game or
  `start_game_from_round(i, layout, scores, wind, oya, honba, kyotaku, seed)` for a mid-game start; both set `new_game`
  on the next poll (the runner checks that exactly the slots it started report it), which restarts the live tokenizer of
  every agent for that slot; the KV cache is per (game, seat), keyed by the round start, and drops at every round.
  The final rows (`end_kyoku`, `end_game`) and the last resolutions arrive in the same poll as `done`, so a game is
  complete when it is reported. Rounds end at different polls in different tables, so the slots are desynchronised.
* Per game `j` the seats, the game seed and the start state are drawn from `default_rng([seed, j])`: reproducible per game
  id regardless of timing. Successive `run()` calls continue the job counter. Each `run()` builds a fresh env and calls
  `agent.reset()` (live tokenizer and KV cache) on agents that have it.
* Opponents: any poll-protocol agent (`ModelAgent` snapshots, `mjagents.RandomAgent`, registry agents such as Epsilon
  Prism, whose exact engine moves the runner plays). Mid-game starts were checked
  with a sampled third-party opponent (no engine mask mismatches in a 16-game run).

## Learner with behaviour log-probs (`learner.py`, `heads.py`)

`LearnerAgent(ModelAgent)`: round format only, sampling (temperature 1 by default), `kv_cache` as in `ModelAgent`.
The inference path is untouched: `ModelAgent._round_pick` samples exactly as before; the executed action is then scored
with `heads.head_logprobs` on the same logits (`ModelAgent` got two small hooks: `reset()` and an optional `dec_row`
tag on samples). The factorisation is `_round_pick`'s:

| row | heads used |
|---|---|
| kan-select | `kan_select` |
| response (pass legal) | `response` |
| turn, mask offers more than discards | `turn_action`, then `discard` if the choice is discard |
| other turn | `discard` |
| a 5 with the red and normal copy both legal | additionally `discard_copy` (Bernoulli, red bit of that suit) |

`agent.behaviour` after each `act(poll)` (rows = poll rows): `logp_heads [n,5]` (order `heads.HEADS` = turn_action,
discard, discard_copy, response, kan_select; 0 where unused), `used`, `logp` (sum over used heads = joint log-prob of
the executed action), `entropy` (joint entropy of the factored choice: `H(turn) + P(discard) H(discard)` at a turn row
with `turn_action`; the copy bit is not included), `forced` (one legal action: log-prob 0, entropy 0, answered without
the model), `version`. Log-probs are of `softmax(logits / T)` (the copy bit of `sigmoid(logit / T)`), i.e. of the
distribution actually sampled. The plan keeps the copy heads out of RL; they are separate entries, and `logp` includes
them, so subtract column 2 if the learner wants the RL-relevant part only.
`set_weights(state_dict, version)` loads the weights, stamps later rows with `version` and invalidates the KV cache (every
stream recomputes its round prefix under the new weights at its next decision); the live tokenizers are kept, so it is
safe between any two polls, also from inside an `iter_games` loop with games in flight (rows of such a game carry
different versions; a test checks that both halves match a teacher-forced forward with their own weights).
Sampling and scoring use the same fp32 logits (the masked heads are fp32 under bf16 autocast; the learner casts once more
explicitly).

## Records (`records.py`)

A `GameRecord` is one game in the layout `tokenize_game` takes (what `Shard.game` returns, game-local event rows):

| table | arrays |
|---|---|
| `ev` | `type actor target pai flags` u8 `[E]`, `consumed` u8 `[E,4]` (omniscient, from `om_*` poll streams) |
| `ky` | `event_row bakaze kyoku honba kyotaku oya dora_marker`, `scores [K,4]`, `tehais [K,4,13]` |
| `oc` | `event_row kind actor target`, `deltas [O,4]`, `ura_markers [O,5]` |
| `dec` | `event_row` (the last event row before the decision), `player action mask kan_select`, **all four seats**, sorted by (event_row, player, kan_select) |
| `beh` | sidecar parallel to `dec`: `action` (answered), `logp_heads [D,5]`, `used`, `logp`, `entropy`, `forced`, `version`; NaN / -1 for rows the learner did not play |

* The `dec` table is built the way the live tokenizer treats decisions (the `Harness` of `riichienv_ext/tests/py/test_live.py`):
  a row enters when its window resolves as executed or aborted; a *preempted* row (a chi/pon/kan/ron that lost to a
  higher-priority call) is not a decision. A kan decision and its kan-select row resolve together. An aborted ron
  (`sanchaho_is_draw`) is labelled pass (45) in the `dec` *input* table, like the shards; the tokenizer rewrites our own
  pass in such a window to ACT_AGARI / `dec_target` 43 (`tokenizer.rs on_ryukyoku`), so the tokenized `dec_target` is the
  executed action and equals `beh.action` (43) for every row; `tokenize_record` asserts `dec_target == beh_action` for
  all rows of the seat, and a test forces a sanchahou deal. Opponents' rows are in the table because the tokenizer
  needs every seat's ron choice (sanchahou).
* `meta` (JSON): `game_id`, `seed` (later rounds' walls follow it), `start` (`{"kind": "full"}` or
  `{"kind": "round", "ctx": {scores, bakaze, kyoku, oya, honba, kyotaku}}`), `seat_names`, `learner_seats`,
  `final_scores`, `final_ranks` (1-4, ties by seat), `n_preempted`, `n_aborted` (resolutions, per seat: a sanchahou counts 3).
* Rounds: the `ky` table is the per-round start context; `rec.round_table()` adds `scores_end` (the scores the next round
  starts with; the last round: the final scores, which include unclaimed riichi sticks) for GRP-style round rewards.
* `save_records(path, records)` / `load_records(path)`: `<path>.npz` (flat arrays + `g_*_off` offsets, no object arrays,
  loaded with `allow_pickle=False`) and `<path>.json` (metadata). One file pair per batch of games.
* `tokenize_record(rec, seat, view="player")` -> `tokenize_game(rec.game(), seat=seat, format="round")` and asserts that
  the tokenizer's decisions are the recorded ones (count, order, `dec_target`, `dec_mask`, kan-select flags); the sidecar rows
  come back as `beh_*` arrays aligned with `dec_*`. `view="omniscient"` gives the critic view. `align_omniscient(player_out,
  omni_out)` implements the §14.3 rule (`searchsorted(ev_count_omni, ev_count_player[dec_pos], side="right") - 1`, asserted
  to lie in the decision's round).
* What the poll stream provided: everything above comes from the `om_*` streams, `res_*` resolutions and `done` flags.
  Nothing was missing for `tokenize_game`. The event / kyoku / outcome tables equal `encode_events` of the engine's own
  mjai log game for game (tested with `record_logs=True`).

## Start states (`starts.py`)

`StartSampler(p_full=0.5, round_states, oversample_all_last=3, oversample_close=2, close_gap=4000)`: with probability
`p_full` a full game from the seed, otherwise a mid-game start from a human round context
`(scores[4], bakaze, kyoku = oya + 1, oya, honba, kyotaku)`. `round_states` is a `RoundContexts`, a path to its `.npz`, or a
plain list of dicts (tests need no shards).

* Extraction: `extract_round_contexts(shards_dir, out.npz, split="train")` reads only the `g_*` / `ky_*` tables, keeps the
  games of the train split (the `build_index` rule: md5(log_id) % 100 not in {0, 1}) whose `g_go_type` has the Tenhou
  hanchan bit 0x08 (East-only games are skipped and counted; the sample shard has none: every game is type 169), and
  takes every round of those games. Some hanchan end during the East round (bust), they simply contribute East rounds.
  On the 9.8k hanchan games of the shard sample: 104,845 contexts; scores plus 1000 x kyotaku always sum to 100000.
* **The wall is not the human wall** (the shards have none). It is the engine's own deal for that round:
  `WallLayout.from_permutation(round_wall(seed, bakaze, oya + 1, honba))`, passed to `start_game_from_round(..., seed=seed)`;
  later rounds use the per-round walls of the same seed as usual. The engine's kyoku is `oya + 1` (seat 0 is the first
  dealer), true for every human round.
* **All-last**: South 4 or any later round (West / North wind). **Close**: from South 1 on, and the gap between 1st and
  2nd or between 3rd and 4th is below `close_gap` (default 4000). A context's weight is `1 x oversample_all_last (if
  all-last) x oversample_close (if close)`. The spec's example "< 8000 among some pair" would mark 96% of the rounds
  (East rounds sit near 25000 for everyone) and 36% even restricted as above, so the default is 4000 (23% of the
  contexts; 9.8% are all-last; with the default factors the sampling mass is 28% all-last, 43% close).
* `python -m mjtrain_model_s.selfplay.starts SHARDS OUT.npz` writes the small context file (3,000 games -> 32,068 rounds).
* Not corrected: a mid-game start is a *fresh table* in that round: the policy sees the round header only (scores, ranks,
  dealer, honba, sticks), which is all the round format uses, so nothing about earlier rounds is missing.

## Mismatch check (`check.py`)

`logprob_mismatch(model, records, device, amp, temperature)`: re-tokenize every learner seat (player round format),
slice the rounds like training (`PretrainDataset._round_samples`), run the normal full forward, score the recorded actions
with the same `head_logprobs`, compare with the recorded `beh_*` (joint, per head, entropy); forced rows are excluded
(0 on both sides). Returns max / mean abs differences, per-head stats, the worst row. The head usage of both sides
must agree (else `AssertionError`: that would be a tokenization mismatch, not a numerical one).
CPU fp32, tiny random-init dense model, learner 60% mix + random opponents, 24 games (half mid-game starts), 11,044
non-forced rows (57 forced): max abs joint difference 2.4e-7 without and 4.8e-7 with the KV cache (mean 2e-9 / 9e-9),
max entropy difference 7e-7. Also covered by tests: a mid-run `set_weights` (rows of both versions each match their own
weights), a bf16-autocast learner checked against a bf16 forward (< 0.1; not measured on GPU), and a learner + sampled
snapshot + random table over 16 games. bf16 on GPU: run the check there before training and report the number.

## Tests

`pytest tests/selfplay` (CPU, ~2.7 min, 24 tests) and `pytest tests/arena`:
runner finishes more games than slots (refill), slots desynchronise, seats follow the sampler, ownership / legality
enforcement, mid-game starts begin at the requested scores / round / honba / sticks with the engine's wall, event
tables equal the engine logs, records round-trip, `tokenize_record` equals the recorded decisions for every seat
(random tables with kan-select and preempted windows included), omniscient view alignment, log-prob validity and a
manual check of the factorisation, set_weights stamping, mismatch ~0 with and without KV cache (and non-zero for a
perturbed model), start sampler weights, hanchan-only extraction, a forced sanchahou deal (table 45, `dec_target` = `beh_action` = 43),
`set_weights` from inside an `iter_games` loop with games in flight, a bf16-autocast learner, and a learner + snapshot
+ random table.

## Measured throughput (CPU smoke, not a benchmark)

Windows box, GPU busy with a training run, CPU only, torch 4 threads, VecEnv 4 threads, tiny random-init round model,
32 slots, 64 games (half mid-game starts), mix `learner=0.6,random=0.4` (realised learner seat share 0.63; re-measured
after the sampler change):

| | games/s | decisions/s | learner rows/s |
|---|---|---|---|
| no KV cache | 0.89 | 624 | 377 |
| `--kv-cache` | 2.13 | 1497 | 906 |

With a CPU opponent network (an earlier 24-game, 32-slot run with the previous anchor-seat sampler, ~70% learner
seats): 0.40 games/s. These numbers say nothing about the GPU; the learner's forward pass dominates the loop (random
opponents cost ~0.05 s of 14 s in an earlier 12-game run). Record size: 12 KB per game as compressed npz (64 games:
0.8 MB) for random-init play.

## GPU profile (2026-12-15)

`scripts/profile_selfplay.py` times one self-play loop by stage. The forward and pick timers synchronise the GPU. A
`--trace` window runs `torch.profiler`.

Setup:
- RTX 3060, Windows, `round_base_1ep/best_00091000` (base preset, dense, bf16).
- 256 slots, the learner in all four seats, full games.
- 150 warm-up polls, then 400 timed polls and a 20-poll trace.

Raw output: `runs/analysis/profile_selfplay_*.json|txt`.

| | model rows/s | ms / forward | rows / forward | GPU busy (trace) |
|---|---|---|---|---|
| no cache, batch 64 | 805 | 59 | 61 | 70% |
| no cache, batch 256 | 657 | 328 | 244 | 86% |
| cache, batch 64 | 1518 | 25 | 61 | 27% |
| **cache, batch 256** | **1787** | 87 | 240 | 55% |

Self-play makes about 700 decisions per hanchan, so the best configuration plays about 2.7 games/s, or 9.7k games/h.

Time per model row in µs, cache with batch 256 (564 µs in all):

| stage | µs |
|---|---|
| forward | 364 (65%) |
| tokens (export + samples) | 106 (19%) |
| agent bookkeeping | 29 |
| pick | 20 |
| collate + H2D | 14 |
| runner + env | 21 + 5 obs |

**Findings**
- **Padding dominates the GPU.** That is the case in this configuration: the forward is GPU-bound, not launch-bound, at
  75 ms of GPU time per forward. Measured per row, with the cache:
  - real new tokens: 4.8; tokens computed: 27.1 (5.7x). Chunks may mix lengths up to 4 × the shortest + 64, and a
    round's first decision (a prefill of 20–40 tokens) shares a batch with 1-token steps.
  - cached positions really needed: 38; attended to: 103 (2.7x). Every row attends to the longest past in its batch.

  Without the cache it is 42.7 real tokens per row against 83.5 computed (`pad_to_multiple=64`).
- **The GPU work besides matrix multiplies is large.**
  - Matrix multiplies take 37% of the GPU time and attention only 6%.
  - The rest is element-wise work run on every padded token: copies, adds, muls, cats, index ops, RMSNorm and RoPE.
    This includes the KV gather and cat (copy + cat 21%).
- **Launches per forward:** about 970 kernels, which costs ~13 ms of CPU launch time. That is hidden behind the 75 ms
  of GPU time now, and becomes the limit once the padding is gone.
- **Tokens, 19%:** each decision exports the seat's whole round prefix from the live tokenizer, then slices off the
  suffix. It also builds per-row numpy samples and the head masks.

**Speed-ups, in order of value**
1. **Pack tokens instead of padding them.** Run every per-token op (projections, FFN, norms, RoPE) on the flattened real
   tokens; attention takes per-row offsets, or scatters q/k/v into a padded layout only inside attention. This removes
   the 5.7x token waste. Read the cache in place up to each row's own length instead of gathering it to the batch max.
2. **Incremental token export:** the live tokenizer returns only the tokens added since the stream's last decision,
   built straight into one batch buffer.
3. **Then fixed buckets plus CUDA graphs**, once launch time is the limit. Keep a fixed-size cache (128 positions) and
   fixed shapes per bucket of packed tokens.
4. **Overlap CPU and GPU:** run two groups of slots, and step one group's env and tokenizer while the other group's
   forward runs.

### Packed forward (2026-12-15, branch `wp/kv-pack`)

The cached forward now packs the real suffix tokens of all streams into one sequence (`Backbone.forward_packed`,
`PackedPlan` in `mjagents_model_s/model/kv_cache.py`); the baseline above is the padded cached forward it replaced. Same setup
(256 slots, 150 warm-up polls, 400 timed, 20-poll trace). Raw: `runs/analysis/profile_selfplay_packed_bs{256,512}.json`.

| | model rows/s | ms / forward | rows / forward | kernels / forward | tokens computed / row | key positions read / row | GPU peak alloc |
|---|---|---|---|---|---|---|---|
| baseline: padded cache, batch 256 | 1787 | 87 | 240 | ~970 | 27.1 | 103 (+27 new) | n/a |
| **packed, batch 256** | **3346** | 28.0 | 245 | 935 | 4.77 | 109 incl. new tokens | 1.8 GB |
| packed, 512 slots, batch 512 | 3940 | 41.6 | 490 | 942 | 4.76 | 112 incl. new tokens | 3.3 GB (7.4 GB reserved) |

- Rows/s is 1.9x (2.2x at 512), the forward 3.1x faster. The loop is no longer forward-bound: the forward is ~40% of a
  poll, the token export (CPU, 26 ms/poll) ~35%. Tokenizer export (item 2 above) is now the next target.
- Design: per-token ops (embedding, qkv / o, FFN, norms, RoPE with per-token positions) run on the N real tokens. New k, v
  are written into the cache first. Attention runs per group of rows (all 1-token rows are one group; longer suffixes are
  merged by a padding-vs-group-cost rule): one `index` of `buf[rows, :width]` per group (no `cat`), GQA folded into the
  query axis so K / V are not expanded, additive mask built once per forward. The 1-token group needs no q padding.
  Cache layout is `[rows, length, 2, kv_heads, hd]`. Queries are padded to 13.4 slots / row inside attention only.
- Key positions are still padded to the group's widest row (109 read vs 43 needed); splitting by width would cost more
  in extra kernels than the ~15k saved position-reads per forward (estimate, not measured).
- Remaining GPU time: matrix multiplies ~40%, then elementwise work and the window gather.

### Self-play speed-up (2026-12-15, branch `wp/sp-speed`)

Same checkpoint (`round_base_1ep/best_00091000`), bf16, `--kv-cache --slots 256 --batch-size 256 --warmup 150 --polls 400`,
RTX 3060. Per model row, microseconds (`scripts/profile_selfplay.py`; `forward` includes the device-side pick from
phase 1 on, `agent_other` is the rest of `act`).

| step | rows/s | forward | tokens | collate | pick | observe | agent_other | runner | env_step |
|---|---|---|---|---|---|---|---|---|---|
| baseline (after packed forward) | 3,304 | 118 | 108 | 12 | 17 | 5 | 18 | 12 | 12 |
| 1. Rust packed export + vectorized agent/pick/records + pinned staging + device pick | 6,816 | 101 | 1.9 | 0.3 | 15.5 | 4.2 | 3.0 | 2.6 | 12-14 |
| 2. static shapes + CUDA graphs (heads and pick in the graph) | 9,326 | 84 (fwd+pick) | 0.3 | 0.4 | - | 4.1 | 3.4 | 2.4 | 11.9 |
| 3. bf16 Linear shadow weights | 9,655 | 80.8 | 0.3 | 0.3 | - | - | - | - | - |
| 4. four width groups in the static attention | **10,028** | 76.7 | 0.3 | 0.3 | - | 3.9 | 3.4 | 2.3 | 12.1 |

Slots / batch (256 batch unless noted): 128/128 8,871 rows/s (1.6 GB peak); 256/256 10,028 (2.5 GB); 512/256 10,206;
512/512 10,916 (4.4 GB peak, 5.1 reserved); 1024/1024 11,504 (8.4 GB peak, 9.1 reserved, fits the 12 GB card with
nothing else on it). 512/512 is the sensible default while other jobs share the GPU.

What changed:

- **Token export** (`LiveTokenizer.export_packed`, Rust): writes the new tokens of all streams into one pinned byte
  buffer (14 sections, 16-byte aligned, zero padded), 108 -> 0.3 us/row. `round_starts` gives the round start of each
  stream. Equal to `tokens()` slices field by field (test).
- **Agent per-poll work vectorized** (`ModelAgent(fast=True)`): per-stream cache state in arrays (`_KVState`), forced
  detection by `frexp`, legal-head tables once per poll. `fast=False` is the old row-by-row reference path; a test
  checks both feed the same batches to the model.
- **Sampling on the device** (`mjagents_model_s/pick.py`): one uniform per (row, head) from the CPU generator, inverse-CDF over
  `softmax(logits / T)`, behaviour log-probs, flags and entropy in one float32 tensor and one D2H copy. Draws belong to rows,
  so the sample is independent of how rows are batched (test). The old multinomial stream is not reproduced.
- **Records** (`SlotLog`): per-slot dense buffers filled per poll instead of per-row Python; `GameBuilder` is the reference
  (`vector_records=False`), equality tested incl. sanchahou / kan-select.
- **Static forward + CUDA graphs** (`mjagents_model_s/graph_runner.py`): a suffix of L tokens becomes ceil(L/8) pseudo-rows of
  at most 8 tokens (exact, since all K/V are written before attention); rows are padded to a multiple of 32 with one-token
  dummy rows on scratch cache row 0, tokens to a multiple of 128, and the key window to a multiple of 32 per width group.
  Everything is one H2D copy into a pinned stage with fixed device addresses, so a captured graph (forward, heads, pick)
  replays. 34-50 graphs are captured over a run (about 1 s each, in warm-up), `max_graphs=64`. `cuda_graphs`
  fallback: `graphs="static"` runs the same shapes eagerly, `graphs=None` the variable-shape forward; rounds longer than
  `cache_len=192` tokens use the variable path with a growable cache.
- **bf16 shadow weights**: autocast re-casts each fp32 Linear weight every forward (about 1 ms per poll). A copy with bf16
  Linear weights (embeddings and norms stay fp32) is run instead; same rounding, so identical outputs. `set_weights`
  refreshes it in place. Since 2026-12-15 the copy is built in the autocast dtype, so fp16 gets it too.
- **Width groups**: pseudo-rows are sorted by the key positions they need and split into 4 equal groups with their own
  window, mean need 43 vs the single window of up to 128; key positions read fall to about 50 %.

GPU time per poll with 245 rows: 20.4 ms (graphs) -> 18.3 ms (shadow + groups). Matrix multiplies are now about 40 % of it,
the KV window gather 11 %, attention 7 %, the rest elementwise (RoPE, casts, SwiGLU, norms).

Not done: CPU/GPU overlap by two slot groups (CPU work is about 6 ms of a 24 ms poll; the ceiling is about +25 %),
a fused RoPE / SwiGLU kernel (Triton is not available on Windows), fp8.

## First 200-game self-play run (2026-12-15)

`python -m mjtrain_model_s.selfplay --learner runs/round_base_1ep/best_00091000 --games 200 --slots 200 --batch-size 256
--kv-cache --device cuda --out runs/selfplay/try200 --seed 1`, learner in all four seats, T=1, full games, bf16.
Stats: `PYTHONPATH=. python scripts/selfplay_stats.py runs/selfplay/try200 --mismatch <ckpt>` (writes `stats.json`).

* 200 hanchan in 32 s (6.3 games/s, 4,277 rows/s). Below the 11k benchmark: only 200 tables, batch 256, and the
  last seconds run with few tables left.
* Per seat-round: win 21.0%, deal-in 12.2%, riichi 16.8%, call 34.8%; draws 16.7% of rounds; 41% of won rounds are
  tsumo; average win +6,579 (deltas incl. sticks); 40% of wins with riichi. 10.8 rounds and 676 decisions per game.
* Bust in 21.5% of games: high, to compare against human hanchan before RL.
* Average rank by starting seat 2.47 / 2.58 / 2.54 / 2.42 (SE about 0.08 per seat: noise).
* Behaviour entropy on rows with a choice: mean 0.48 nats, p90 1.11; 24% of them near greedy (<0.05); 5.2% forced.
* Mismatch (20 games, 7,579 rows): mean |Δ joint log-prob| 0.0023, max 0.058 with a bf16 teacher; 0.0033 / 0.057 with
  an fp32 teacher, so the gap comes from the bf16 KV-cached behaviour side, not the check. On full games it is about
  100x the 5e-4 seen in the short test games (errors grow with round length). Ratio exp(0.058) = 1.06 at worst: well
  inside the PPO clip, but the learner should recompute the old log-probs with its own forward rather than trust
  `beh_logp` as exact.
* fp32 play (`--amp none`) removes it: mismatch max 6e-6 / mean 2e-7 against an fp32 teacher (20 games). Cost at
  512 tables, batch 512, 60 s runs (rate over the whole run incl. the tail): bf16 8,234 rows/s, fp32 4,301 rows/s, so
  fp32 play is about half the speed. Untested middle ground: keep the KV cache and attention in fp32 with bf16 matmuls
  (the error grows with round length, which points at the bf16 cache).
* fp16 play (`--amp fp16`, as in "Defeating the Training-Inference Mismatch via FP16", arXiv 2510.26788): 8,378
  rows/s (same as bf16), mismatch against an fp32 teacher max 0.0072 / mean 0.00039 (bf16: 0.057 / 0.0033), so about
  8x smaller at no speed cost. 1,194 games with no overflow (all log-probs finite). The model was trained in bf16, so
  fp16 overflow stays a risk to watch after RL updates.
* Plan for PPO (from the 2025-26 LLM-RL literature: recompute old log-probs on the trainer, truncated / masked IS):
  play in fp16, recompute pi_old with the training forward, weight each decision by min(pi_old/beh, C) (TIS) or drop
  decisions outside a ratio band (IcePop-style), and log the masked share as a health metric.
* **Adopted 2026-12-15:** the CLI defaults to `--amp fp16` (`--amp bf16` to go back; the Python API keeps
  `ModelAgent`'s `amp="bf16"` default, pass `amp="fp16"`). `LearnerAgent.act` raises `FloatingPointError` if any
  behaviour log-prob or entropy is not finite, so an fp16 overflow stops the run instead of writing bad rows.
  Default run (fp16 with the fp16 shadow copy, 512 tables, 60 s): 8,477 rows/s, 1,219 games, no overflow.

## Not done

* GRP reward / Phi targets, V head, critic training, the PPO learner, advantage filtering, EMA snapshots: Stage 2/3 code.
* Record files are written per chunk in the CLI only; there is no replay buffer / sharded reader for the learner yet.
* `call_red` and `discard_copy` sampling are not separated from the RL part (see above).
* No GPU throughput measurement (the GPU is in use); bf16 mismatch not measured.
* Mid-game starts use the engine's wall of the game seed, not the human deal; the human hands are not replayed.
