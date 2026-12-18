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

## Tests

```
uv run pytest simulation/tests -q     # the miai test is skipped without the Mikiri weights
```
