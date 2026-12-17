# riichilab

Plays any seat bot on [RiichiLab](https://game.riichi.dev) (riichi.dev) over its websocket API. MIT.

RiichiLab sends one seat's `riichienv.Observation` per request, so it drives **seat bots** (`act(seat, obs) ->
Action`, entry point group `mjagents.seat_bots`), not the batched VecEnv agents. Each agent package that can play
online registers one (`model_s`); `tsumogiri` is a built-in reference bot.

```
python -m riichilab --list
python -m riichilab model_s --local                  # one local self-play game, no network
python -m riichilab model_s --mode validate          # validation games until Ctrl+C (first: finish the game, second: quit)
python -m riichilab model_s --mode ranked --games 10
python -m riichilab model_s --bot-arg device=cpu
```

Token: `$<BOT>_TOKEN` (e.g. `MODEL_S_TOKEN`), else `$RIICHILAB_TOKEN`, from the environment or a `.env` file in the
working directory (`.env` is gitignored).

Adding a bot: give it `act(seat: int, obs: riichienv.Observation) -> riichienv.Action` and register its factory in its
own package:

```toml
[project.entry-points."mjagents.seat_bots"]
my_bot = "my_package:make_seat_bot"
```
