# SPDX-License-Identifier: MIT
from mjagents import load_agent
from mjagents.testing import check_agent


def test_registry_has_baselines():
    assert load_agent("random").name == "random"


def test_baselines_conform():
    for name in ("random", "first", "passive"):
        check_agent(lambda: load_agent(name), n_walls=2)
