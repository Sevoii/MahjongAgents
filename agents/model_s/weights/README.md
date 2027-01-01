# Model S weights (not in git)

Everything in this directory except this file is ignored. Put each exported checkpoint in its own folder:

```
weights/round-tenhoui-top5-finetune/
  config.json          sha256 81bc277364d3313bfce292d221ce1e0b2c0744bbf7f2f6c9a28e920475c5aa3b
  model.safetensors    sha256 6c169e58a70e776195fd174266f53465bfa77612dfffeb4621ddcc7e75afca4e   (~191 MB)
```

Source: the export of the `round-tenhoui-top5-finetune` training run (`config.json` + `model.safetensors`). The weights
are not published; ask the maintainer. To use another checkpoint, pass `checkpoint=` or set `MODEL_S_CHECKPOINT`.

## round-m1-jade: plays like a Mahjong Soul Master 1

```
weights/round-m1-jade/
  config.json          sha256 6105c31f0656e7d3bb7a6cf76802bc45002eb5d09c176f68fdef5370273337ad
  model.safetensors    sha256 e503967bdbccc083185f4b2b1c14b92f74af9cc53f0d29a93f48262b7c9a1a9f   (~191 MB)
```

Source: step 58,000 of the `round-m1-jade` training run: the human Tenhou Houou base model, then one pass over the
Master 1 players' decisions in 1,000,000 Jade room South games (1 June to 12 July 2026), without an anchor.

Sample its moves. In self-play, rated by our dan prediction model, it scores 1899 +- 3 that way; real Master 1 players in
the Jade room average 1905. With the top move, the default, it plays at about Saint 2 level.

```python
make_agent(checkpoint="agents/model_s/weights/round-m1-jade", greedy=False, temperature=1.0)
make_seat_bot(checkpoint="agents/model_s/weights/round-m1-jade", temperature=1.0)
```

On RiichiLab: `python -m riichilab model_s --bot-arg checkpoint=agents/model_s/weights/round-m1-jade --bot-arg temperature=1`

## round-e1-gold: plays like a Mahjong Soul Expert 1

```
weights/round-e1-gold/
  config.json          sha256 cc06e86fb93097d4e9e7d56f6f458ee20f6c5b2dfd448b83e10b703f9bd757d1
  model.safetensors    sha256 aa644dcf1fb3c8fc02d3bdc1ed0dd7f236fc12a6969845e7abfb0756218072db   (~191 MB)
```

Source: step 7,900, the end of the `round-e1-gold` training run: the human Tenhou Houou base model, then one pass over the
Expert 1 players' decisions in 195,238 Gold room South games (1 to 10 June 2026), without an anchor.

Sample its moves. In self-play, rated by our dan prediction model, it scores 1767 +- 5 that way; real Expert 1 players in
the Gold room average 1779. With the top move, the default, it scores 1923, between Master 1 and Master 2.

```python
make_agent(checkpoint="agents/model_s/weights/round-e1-gold", greedy=False, temperature=1.0)
make_seat_bot(checkpoint="agents/model_s/weights/round-e1-gold", temperature=1.0)
```

On RiichiLab: `python -m riichilab model_s --bot-arg checkpoint=agents/model_s/weights/round-e1-gold --bot-arg temperature=1`

## Check the files

PowerShell:

```powershell
Get-FileHash weights\round-tenhoui-top5-finetune\* -Algorithm SHA256
```
