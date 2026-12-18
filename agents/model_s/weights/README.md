# Model S weights (not in git)

Everything in this directory except this file is ignored. Put each exported checkpoint in its own folder:

```
weights/round-tenhoui-top5-finetune/
  config.json          sha256 81bc277364d3313bfce292d221ce1e0b2c0744bbf7f2f6c9a28e920475c5aa3b
  model.safetensors    sha256 6c169e58a70e776195fd174266f53465bfa77612dfffeb4621ddcc7e75afca4e   (~191 MB)
```

Source: the export of the `round-tenhoui-top5-finetune` training run (`config.json` + `model.safetensors`). The weights
are not published; ask the maintainer. To use another checkpoint, pass `checkpoint=` or set `MODEL_S_CHECKPOINT`.

Check the files (PowerShell):

```powershell
Get-FileHash weights\round-tenhoui-top5-finetune\* -Algorithm SHA256
```
