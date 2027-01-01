# simulation (`mjsim`)

Simulation on the riichienv fork and `riichienv_ext.VecEnv`, with any `mjagents` agent. MIT.

## Discard what-if

Given our 13-tile hand, the tile we just drew, our seat, the round and the dora indicator, roll the round out `n_sims`
times after each candidate discard and return our mean point change per discard:

```python
from mjsim import simulate_discards, run_discard_simulation

ev = simulate_discards(
    hand="234567m345p678s5z", draw="5z",        # compact (0 = red five, 1-7z = E S W N P F C) or MJAI names
    discards=["5z", "2m", "5p"],
    seat=0, round="E1", dora_indicators="4p",   # seat is absolute; the dealer is seat kyoku - 1
    n_sims=200,                                 # per discard
    model="miai",                               # default; any mjagents agent name or agent object
)                                               # -> float64[3]: mean point change of seat 0 over the round

r = run_discard_simulation(...same arguments..., honba=0, kyotaku=0, scores=None, seed=0)
print(r.table())        # mean, stderr, win%, deal-in%, draw% per discard; r.rerolls = walls replaced
r.deltas                # int32 [n_discards, n_sims]; r.paired_stderr(ref) for differences between discards
```

How it works (details in `src/mjsim/discard.py`):

* **Walls.** Each simulation gets its own random wall built around the fixed tiles: our haipai is `hand`, the live-wall
  tile our seat draws is `draw`, the first dora indicator is the given one, everything else is shuffled. With
  `common_walls=True` (default) simulation `n` uses the same wall for every discard, so the discards are compared on
  identical deals. Slots are started with `VecEnv.start_game_from_round`.
* **The wall fixes the draw.** Simulations run with the fork's `GameRule.stable_wall`: every seat draws from its own
  queue of the live wall, so calls by the other seats never change which tile a seat draws. The seats before ours play
  their first turns normally (the model, calls included) and our first draw is always `draw`. Our own seat declines
  every call or ron offered before its decision, so the hand stays exactly `hand`. If the round ends before our
  decision (someone wins or an abortive draw), the wall is replaced and the simulation run again (`rerolls`).
  The decision is always our first turn of the round, so a riichi there is a double riichi.
* **Play.** Our chosen discard is played exactly (tsumogiri when it is the drawn tile); then the model plays all four
  seats until `end_kyoku`. The result is our point change over the round (hora / ryukyoku deltas, honba and riichi
  sticks included, minus 1000 per riichi of ours).
* **Batching.** `slots` simulations run at once (default `min(n_discards * n_sims, 256)`). A finished slot starts the
  next simulation; slots without work play on with random moves (no network cost).

Limits: one dora indicator (more would need kans, i.e. a mid-round resume from events, which the VecEnv does not expose),
our first turn of the round only (no melds or rivers of our own), discards only (no riichi + discard option), 4-player.
`riichienv_ext` change this needs: `VecEnv(rule=...)` now reads the `stable_wall` field.

Speed: Mikiri on CPU is about 8 s per simulated round (compute bound), so 3 discards x 16 sims took about 6 minutes;
a GPU is used automatically when torch sees one (`device` defaults to `"cuda"` if available, else `"cpu"`;
`model_kwargs={"device": ...}` overrides).

## Round simulation from starting conditions

Play one round `n` times (default 20,000) with one bot in all four seats, and report every seat's mean point change, win,
deal-in and riichi rates:

```
python -m mjsim.rounds epsilon_prism --round S3 --scores 32000 18000 27000 23000 --honba 1 --hand 2=234567m345p678s5z --draw 2=1z --dora 4p --out runs/s3.csv
```

Fixable: round, honba, riichi sticks (`--kyotaku`), scores, any seat's hand (up to 13 tiles) and first draws, the dora
indicator. The rest is shuffled for each simulation; the same `--seed` gives every bot the same walls. `--help` lists all
options; from Python use `mjsim.rounds.simulate_rounds(StartConditions(...), bot)`. Rounds start from the deal: no
mid-round states.

`--discard 3=9p` forces seat 3's first discard (`3=9p1z`: its first two) and the bot plays on from there; `3=9p,5m` plays
each choice on the same walls and prints only the comparison (EV, SE, 95% CI, win rate, paired t-test). The tiles must be in that seat's given hand and draws.
Until then the seat declines calls and wins and does not riichi. Unlike the discard what-if above, rounds that end before
the forced discard are kept, not replaced.

`--lanes` (default 2) splits the slots into pools that take turns on the GPU: one is stepped and encoded while the GPU
works on the other's (every network bot has them). The results do not depend on it, apart
from rare near-ties between two moves that rounding decides (any change of `--slots` does that too).

`--slots` is how many rounds run at once. The default 256 fits every bot on a 12 GB GPU; Epsilon Prism v760 is much faster with
1024 (20,000 rounds in about 36 s on an RTX 3060), while `miai` runs out of memory there. `pxr` plays 20,000 rounds in
39 s on an RTX 4090 with `--slots 2048` (62 s with `--lanes 1`).

## "What would you discard" problems

`python -m mjsim.wwyd path/to/wwyd.json --bot pxr` simulates the proposed discards (`wwyd/problems.json`) of every problem
that has no result from that bot yet and writes a copy of the file with the results added. It can be stopped and resumed;
see the module docstring. Epsilon Prism's results go to the block `epsilon_prism_v4.0`, or with `--bot-arg version=v760` to
`epsilon_prism`, which has always been v760's (`--key` names another).

## Tests

```
uv run pytest simulation/tests -q     # the miai test is skipped without the Mikiri weights
```
