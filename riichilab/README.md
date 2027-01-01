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
python -m riichilab model_s --token-env MY_TOKEN     # the token in $MY_TOKEN: a second account for the same bot
```

[`validate_bot.py`](validate_bot.py) is the same as a script to edit and run.

**When something fails.** After a lost connection the client reconnects up to 3 times in a row (after 5, 30 and 120 s; a
finished game resets the count), then exits with the error. RiichiLab does not let a bot back into a game it dropped out
of: the server plays default moves for the rest of it, and the client queues for the next one, waiting if the server says
the bot is still in a game. A refused token is not retried. If a bot raises, the traceback is printed and a default move
(win, else pass, else tsumogiri) is played; on a GPU error `model_s` and `epsilon_prism` go on with the same game on the
CPU, until the process is restarted.

Token: `$<BOT>_TOKEN` (e.g. `MODEL_S_TOKEN`), else `$RIICHILAB_TOKEN`, from the environment or a `.env` file in the
working directory (`.env` is gitignored). `--token-env NAME` reads `$NAME` and nothing else.

Adding a bot: give it `act(seat: int, obs: riichienv.Observation) -> riichienv.Action` and register its factory in its
own package:

```toml
[project.entry-points."mjagents.seat_bots"]
my_bot = "my_package:make_seat_bot"
```
