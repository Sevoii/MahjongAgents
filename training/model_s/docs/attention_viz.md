# Attention viewer

Code: `mjtrain_model_s/viz/attention.py` (capture + page builder), `mjtrain_model_s/viz/attention_viewer.html` (page template).
Test: `tests/model/test_attn_viz.py`. Works for both model formats: round (`format="round"`) and the original
whole-game format (`format="game"`).

## Usage

```
python -m mjtrain_model_s.viz.attention --ckpt runs/round_base_1ep --game 0 --seat 0 --round 3 --out runs/analysis/attn/round_g0_r3.html
python -m mjtrain_model_s.viz.attention --ckpt runs/base_dense_1ep --game 0 --seat 0 --round 3 --out runs/analysis/attn/game_g0_r3.html
```

`--ckpt` takes anything `load_model` accepts (run dir, export dir, `ckpt_*`, `model.safetensors`). `--game` is the n-th
kept game of `--split` (default `val`) in `data/index/games.npz`; `--round` can be negative (from the end). Tokenization
matches inference: player view, no suit permutation, no history dropout, the checkpoint's `data.max_len`.

The same `--game/--seat/--round` picks the same round for both formats, so the two pages compare directly:

* **round**: the sample is that round alone (about 60-110 tokens); every token is a query and the page holds the full
  matrix for every layer application and head (about 2 MB).
* **game**: the sample is the whole game prefix; the queries are the tokens of the chosen round and the keys run from the
  start of the game (about 5 MB for a mid-game round). Note that `max_len` truncation can drop early rounds, which
  shifts the round index; the page header shows `round k of n`.

Pages over ~1 MB are too large to open as a `file://` in the desktop app's browser pane. Serve the folder instead
(`.claude/launch.json` has an `attn-viewer` entry: `python -m http.server 8765 --bind 127.0.0.1 --directory runs/analysis/attn`).
A normal browser opens the file directly.

## What the page shows

* **Layer / head pickers**: the 10 layer applications in call order (prelude, core blocks × loops, coda; a looped
  core block appears once per loop) and the 12 query heads (`kv` = the shared key/value head of GQA). `mean` averages.
* **Attention map**: queries × keys, future keys blank. Click a row to select that query.
* **Head thumbnails** of the current layer.
* **Layer × head entropy** of the selected query: dark = focused on a few tokens, light = spread out. Click a cell to jump
  to it.
* **Query panel**: the token, its hand, and at a decision the played action and the model's top choices per head
  (`policy` for the game format; `turn` / `discard` / `response` / `kan_select` for the round format). Decision chips
  with an orange border are the ones where the model's top choice differs from the played action.
* **Token chips**: every key token shaded by its weight from the selected query; rounds start on a new line.
* **Top keys** and **weight by token kind**.
* **Options**: "drop sink" removes token 0 (ROUND_START / GAME_START, which often acts as an attention sink) and
  renormalises; "scale each row to its max" (default on) vs an absolute sqrt scale.
* Keys: ←/→ query, ↑/↓ previous/next decision, `[` `]` layer, `,` `.` head.

## How the capture works

`record_attention(model, queries=None)` temporarily replaces `_attend` on every `Attention` module. The replacement
computes softmax(q kᵀ / √hd) in fp32, with the causal mask, for the selected query rows, then calls the original SDPA path,
so the model output is unchanged (tested: bit-identical output, and p @ v reproduces the layer output). Calls are
recorded in execution order, so `layer_names(cfg)` labels them. Only the eager `forward` path is hooked; the packed
KV-cache path (`forward_packed`) is not. Weights are stored in the page as uint8 of √p (p = (v/255)²), which keeps small
weights visible.

## First observations (val game 0, seat 0, round 3; 2026-12-16)

* `round_base_1ep`, last layer (coda 1), head mean, first discard decision: 70% of the weight is on the four SEAT tokens
  (wind, dealer, rank), 18% on the draw.
* `base_dense_1ep`, coda 1: queries in round 3 put almost all their weight inside round 3; the earlier rounds of the game
  prefix get little.
* `round_base_1ep`, layer prelude 1: at the first decision (query #7) the head mean puts 100% on token 0
  (ROUND_START), so that layer acts as a pure sink there. In the core loops and the coda the top key moves to the SEAT
  tokens (21-30%).

These come from a single round, so they are examples, not measurements. The head statistics below are measurements.

## Report (`scripts/attn_report.py`)

One self-contained HTML page for sharing, round model only: a head map for each pattern (click a cell to open that
layer and head below), short findings with "show me" buttons, and the full viewer (layer / head buttons) on three
example rounds (val games 2 / 0 / 3, seat 0: an opponent riichi, a round with calls, a long round). Template:
`mjtrain_model_s/viz/attention_report.html`. It embeds no shard or game ids.

```
python scripts/attn_report.py --stats runs/analysis/attn/stats_round.json --ckpt runs/round_base_1ep --out runs/analysis/attn/report.html
```

Published 2026-12-16 as a private claude.ai artifact ("Round model attention").

## Head statistics (`scripts/attn_stats.py`)

```
python scripts/attn_stats.py --ckpt runs/round_base_1ep --games 300 --out runs/analysis/attn/stats_round.json
python scripts/attn_stats.py --ckpt runs/base_dense_1ep --games 300 --out runs/analysis/attn/stats_game.json
```

For every layer application and head, at decision queries: the sink weight (token 0), then, with the sink removed and the rest
renormalised, the weight on a token class divided by that class's share of the visible keys (**enrichment**, 1 = no
preference). Classes: token kinds; for discard decisions, tokens of the tile type that was played; for response
decisions, earlier tokens of the offered tile type; when an opponent is in riichi, that player's discards vs the other
opponents' discards; for the game format, tokens of earlier rounds. Seat = game % 4. Game-format baselines include
all earlier rounds, so its enrichments are larger for the same weight; compare weights across formats.

Run 2026-12-16, val games 0-299, 49,243 decisions each (round: 3,176 rounds; game: 300 games):

| Pattern | round_base_1ep | base_dense_1ep |
|---|---|---|
| Sink (token 0), first → last layer | 48% → 100% (prelude 1) → 2% | 21% → 5%; sinks on earlier rounds' REVEAL tokens instead (see below) |
| Riichi detector: weight on RIICHI_ACCEPTED (1-2% of keys) | core 0 · loop 2 h4: 60% (x34); core 0 h0 at loops 0 and 1: 52-57% | core 1 h9 at loops 0 and 1: 64-66% (x121-126) |
| Tile matching at responses: earlier tokens of the offered tile | core 1 · loop 0 h3: 62% (x19); same head at loop 1: x11 | prelude 1 h1: 62% (x79) |
| Tile matching at discards: tokens of the tile then discarded | rises with depth to x5-6 (core 1 · loop 2 h3/h8, 31-32%) | x20-25 in coda 1 h4 and core 0 · loop 2 h7 |
| Own calls (ACT_PON / ACT_CHI, 2-3% of keys) | core 1 · loop 0 h6: 91% on ACT_PON; core 0 · loop 0 h8: 75% on ACT_CHI | weaker (x14-23, 9-14%) |
| Riichi defence: per-token weight on the riichi player's discards vs other opponents' discards, late layers | 1.4-1.8x vs 0.5-0.8x | similar (coda 0: 28% on 5% of keys) |
| Earlier rounds (game format only) | n/a | 98% in prelude 0 (94% on ROUND_END / REVEAL / URA), 33% in coda 1 (8% on those) |

Readings:

* Both models, trained separately (`round_base_1ep` has no `init_from`), learned the same few interpretable circuits: a
  riichi detector, a "where has this tile appeared" head, and heads that track our own calls (the round format's hand
  field carries no melds, so the call tokens are the only record of them).
* The looped core reuses its circuits: the same head of the same core block does the same job across loops (round:
  core 1 h3 tile matching at loops 0 and 1, core 0 h0 riichi at loops 0 and 1; game: core 1 h9 riichi at loops 0 and 1).
* Depth moves from situation to board: early layers favour SEAT tokens (x3.6-4.8 in the round model), late layers our
  draws and discards and the opponents' discards; the mean distance to the attended token drops from 28 to 13 tokens.
* The game model has almost no token-0 sink: in its early layers the past rounds' ROUND_END / REVEAL / URA tokens take
  the sink role (prelude 0 puts ~100% on them). Late layers still put a third of their weight on earlier rounds, mostly
  on ordinary tokens. A third of the weight on earlier rounds doesn't show those rounds matter for the decision;
  measuring that would take an ablation.
* Attention is not attribution: a high weight on a token whose value vector is small (the sink) does nothing. These
  numbers say where heads look, not what decides the action.

## Opponents with calls (`scripts/attn_calls.py`)

How the round model (`round_base_1ep`) treats an opponent depending on how many calls they have made this round.
300 val games, 39,381 of our discard decisions, each opponent grouped as in riichi or by their calls so far
(OPP_CALL tokens, so a closed kan counts too).

```
python scripts/attn_calls.py --ckpt runs/round_base_1ep --games 300 --out runs/analysis/attn/calls_round.json
```

Token `actor` values are relative to us (0 = our seat, 1-3 = the next players), the same order as the
`aux_opp_tenpai` labels. A first version used absolute seats and paired the tenpai labels with the wrong opponent for
three seats out of four (caught by riichi players coming out 41% tenpai).

**Tenpai head** (mean predicted probability vs true rate over opponent-decisions):

| group | n | predicted | true |
|---|---|---|---|
| 0 calls | 88,388 | 2.6% | 2.7% |
| 1 call | 15,356 | 23.7% | 23.5% |
| 2 calls | 5,723 | 51.0% | 54.0% |
| 3+ calls | 1,213 | 79.2% | 78.1% |
| riichi | 7,463 | 99.9% | 100% |

**Attention** (sink removed; enrichment = weight / share of visible keys, mean over heads per layer):

| keys | prelude 0 / 1 | core loops 0-2 (6 applications) | coda 0 / 1 |
|---|---|---|---|
| discards of a 0-call opponent | 0.42 / 0.20 | 0.36-0.43 | 0.60 / 0.50 |
| discards, 1 call | 0.42 / 0.20 | 0.43-0.83 | 0.99 / 0.86 |
| discards, 2 calls | 0.41 / 0.21 | 0.46-1.24 | 1.31 / 1.14 |
| discards, 3+ calls | 0.41 / 0.22 | 0.50-1.39 | 1.39 / 1.29 |
| discards, riichi | 0.42 / 0.22 | 0.45-1.80 | 1.76 / 1.45 |
| call tokens, 1 / 2 / 3+ calls | ~0.8-1.0 | up to 2.6 / 3.0 / 3.1 | 1.6-2.5 |

- The prelude does not tell opponents apart; from the core on, the weight on an opponent's discards grows with their
  calls, and a 3-call opponent is read almost like a riichi player.
- **core 0 · loop 2 head 4, the riichi head, is a general threat head:** it puts 22% / 44% / 57% of its weight on the
  call tokens of an opponent with 1 / 2 / 3+ calls (x10-12 enrichment), as it puts ~60% on riichi declarations.
  Runners-up: coda 1 head 11 (18-27%), core 0 · loop 1 head 4 (27% at 3+ calls).
- Caveat: opponents with more calls are seen later in the round; enrichment corrects for their token share, not for
  the timing.
- `scripts/attn_stats.py` counts our own riichi in `riichi_tokens` / `other_opp_discards_when_riichi` (it does not
  exclude actor 0). Small effect on those two rows; not yet rerun.
