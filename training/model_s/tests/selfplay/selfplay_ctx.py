# SPDX-License-Identifier: MIT
"""Human-like round contexts shared by the self-play tests (a module, not conftest, so it is
not shadowed by another test folder's conftest when several folders run together)."""

CTX = [dict(scores=[29000, 20000, 25000, 25000], bakaze=1, oya=2, honba=2, kyotaku=1),
       dict(scores=[10000, 40000, 25000, 25000], bakaze=1, oya=3, honba=0, kyotaku=0),
       dict(scores=[26000, 24000, 25000, 23000], bakaze=2, oya=0, honba=1, kyotaku=2)]
