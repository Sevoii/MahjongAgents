<!-- SPDX-License-Identifier: MIT -->
# Third-party notices

## Mikiri (nanomena)

`miai_rs/src/` contains Rust ports of code from Mikiri (https://github.com/nanomena/mikiri, release v2612), and
`src/mjagents_miai/model.py` a PyTorch port of its forward pass. The ported files carry an
`SPDX-License-Identifier: MIT` header for this package and a note naming the Mikiri source file. The Mikiri code is
licensed under the MIT License:

```
MIT License

Copyright (c) 2026 nanomena

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the
following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial
portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO
EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
USE OR OTHER DEALINGS IN THE SOFTWARE.
```

## Model weights: Miai Model License 1.0

The Mikiri model weights (`riichi-4p-2613`, `riichi-4p-2612`, `riichi-4p-H-2612`; "Miai Mahjong by nanomena", https://riichi.miai.moe/)
are not part of this repository. They are under the separate Miai Model License 1.0 (Copyright (c) 2026 nanomena),
whose text ships with the weights (`MODEL-LICENSE.txt`, see `weights/README.md`). In short:

* Use, study, modify, fine-tune, distill and distribute are allowed for any purpose, including commercial.
* When you distribute the weights or a Derivative Model (modified, fine-tuned, merged, quantized, pruned, or trained to
  reproduce their behaviour, e.g. by distillation): license them under the same Miai Model License 1.0, include a copy
  of the license, credit "Miai Mahjong by nanomena" with https://riichi.miai.moe/, and for a Derivative Model say that it is modified and
  describe the changes (including whether distillation was used).
* Game records, analysis, reports, independently trained models and models merely evaluated against the weights are not
  Derivative Models.

This repository does not distribute the weights, so none of the above applies to it; it applies to anyone who copies the
weights on.
