# SPDX-License-Identifier: MIT
import json
from pathlib import Path

import pytest

from mjconv import convert, read_text

XML = str(Path(__file__).parent / "fixtures" / "sample.mjlog.bz2")


def test_xml_to_tenhou_to_mjai_matches_direct():
    xml = read_text(XML)
    via = json.loads(convert("tenhou2mjai", convert("xml2tenhou", xml)))
    direct = json.loads(convert("xml2mjai", xml))
    assert via == direct and direct[0]["type"] == "start_game" and direct[-1]["type"] == "end_game"


def test_mjai_to_tenhou_round_trip_keeps_play():
    """mjai -> tenhou -> mjai keeps every draw, discard and call (win details are not in mjai, so they may differ)."""
    mjai = json.loads(convert("xml2mjai", read_text(XML)))
    back = json.loads(convert("tenhou2mjai", convert("mjai2tenhou", json.dumps(mjai))))
    play = lambda evs: [(e["type"], e.get("actor"), e.get("pai")) for e in evs  # noqa: E731
                        if e["type"] in ("tsumo", "dahai", "chi", "pon", "daiminkan", "kakan", "ankan", "reach")]
    assert play(back) == play(mjai)


def test_cli_writes_file(tmp_path):
    from mjconv.cli import main

    assert main(["xml2mjai", XML, "-o", str(tmp_path)]) == 0
    assert (tmp_path / "sample.mjai.json").is_file()


def test_cli_refuses_to_overwrite(tmp_path):
    from mjconv.cli import main

    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        d.mkdir()
        (d / "x.mjlog").write_text(read_text(XML), encoding="utf-8")
    log = a / "x.mjlog"
    before = log.read_bytes()
    for args in ([str(log), str(b / "x.mjlog"), "-o", str(tmp_path / "out")], [str(log), "-o", str(log)]):
        with pytest.raises(SystemExit):
            main(["xml2mjai", *args])
    assert log.read_bytes() == before
    assert main(["xml2mjai", str(log), "-o", str(tmp_path / "new") + "/"]) == 0
    assert (tmp_path / "new" / "x.mjai.json").is_file()


def test_truncated_mjai_keeps_a_finished_last_round():
    mjai = json.loads(convert("xml2mjai", read_text(XML)))
    full = json.loads(convert("mjai2tenhou", json.dumps(mjai)))
    end = max(i for i, e in enumerate(mjai) if e["type"] == "end_kyoku")
    assert json.loads(convert("mjai2tenhou", json.dumps(mjai[:end])))["log"] == full["log"]
