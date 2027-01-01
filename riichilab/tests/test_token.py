# SPDX-License-Identifier: MIT
"""Which variable the command line takes the API token from."""
import pytest

import riichilab.__main__ as M


@pytest.fixture
def token_used(monkeypatch, tmp_path):
    """Run the command line against a client that only records its token; `.env` holds A_TOKEN and TSUMOGIRI_TOKEN."""
    used = []

    class Client:
        def __init__(self, bot, token, *, mode):
            used.append(token)

        def run_forever(self, games):
            pass

    monkeypatch.setattr(M, "RiichiLabClient", Client)
    monkeypatch.setattr(M.os, "environ", {})
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("A_TOKEN='a'\nTSUMOGIRI_TOKEN=own\n")

    def run(*args):
        M.main(["tsumogiri", *args])
        return used[-1]
    return run


def test_default_is_the_bots_own(token_used):
    assert token_used() == "own"


def test_token_env(token_used):
    assert token_used("--token-env", "A_TOKEN") == "a"


def test_missing_token_env_does_not_fall_back(token_used, capsys):
    with pytest.raises(SystemExit):
        token_used("--token-env", "B_TOKEN")
    assert "set B_TOKEN (" in capsys.readouterr().err
