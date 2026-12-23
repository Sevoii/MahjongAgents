# pxr weights (not in git)

From the release `models` of https://github.com/ShintaroMinami/pxr-mahjong (registered in
`src/mjagents_pxr/models.json`, upstream's catalogue). Everything here except this file is ignored. A registered file
that is missing is downloaded here the first time an agent asks for it by name (`load_agent("pxr")` takes the default),
and every file is checked against the catalogue's size and md5:

```
weights/pxr_7M_v1.2.pt   default   29290865 bytes  md5 54af9639c8c1e7d12f43295038acd795
                                                   sha256 4a1245db306cc0b650e9608cbb4c304ef03dde72ecaa6dfb708b65a0fb747924
weights/pxr_7M_v1.1.pt             29290865 bytes  md5 47de9a1302459846ec2ad952af8919fd
weights/pxr_7M_v1.0.pt             29290865 bytes  md5 faae5f1436fce3ed5f2884fb3bbe8d71
```

URL: `https://github.com/ShintaroMinami/pxr-mahjong/releases/download/models/<file>`. `PXR_MODELS` points at another
folder; `load_agent("pxr", weights="<path>.pt")` takes any checkpoint.

**License: CC BY-NC 4.0** (Copyright (c) 2026 Shintaro Minami, https://creativecommons.org/licenses/by-nc/4.0/legalcode):
sharing and adapting the weights is allowed for non-commercial purposes only, with attribution. This repository does
not distribute them.
