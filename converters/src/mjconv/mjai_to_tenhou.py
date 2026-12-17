# SPDX-License-Identifier: MIT
"""Convert an mjai event log to the tenhou.net/6 JSON format.

Output is accepted by the tenhou.net/6 viewer and by mjlog2json's Tenhou -> mjai
parser. mjai logs carry no han/fu/yaku, so the win detail in each result has only
the point string (from the payers' deltas) and an empty yaku list.
"""
import json
import sys

CONVERSIONS = {
    # manzu
    "1m": 11, "2m": 12, "3m": 13, "4m": 14, "5m": 15, "6m": 16, "7m": 17, "8m": 18, "9m": 19,
    # pinzu
    "1p": 21, "2p": 22, "3p": 23, "4p": 24, "5p": 25, "6p": 26, "7p": 27, "8p": 28, "9p": 29,
    # souzu
    "1s": 31, "2s": 32, "3s": 33, "4s": 34, "5s": 35, "6s": 36, "7s": 37, "8s": 38, "9s": 39,
    # honors
    "E": 41, "S": 42, "W": 43, "N": 44, "P": 45, "F": 46, "C": 47,
    # red fives
    "5mr": 51, "5pr": 52, "5sr": 53,
}

TSUMOGIRI = 60

# mjai ryukyoku reason (lowercase, no underscores) -> Tenhou result name.
# Abortive draws carry no score deltas in Tenhou logs.
RYUKYOKU_NAMES = {
    "exhaustivedraw": ("流局", True),
    "nagashimangan": ("流し満貫", True),
    "kyushukyuhai": ("九種九牌", False),
    "kyuushukyuuhai": ("九種九牌", False),
    "suufonrenda": ("四風連打", False),
    "sufonrenda": ("四風連打", False),
    "suuchariichi": ("四家立直", False),
    "sucharichi": ("四家立直", False),
    "suukansanra": ("四槓散了", False),
    "sukansanra": ("四槓散了", False),
    "sanchaho": ("三家和了", False),
    "sanchahou": ("三家和了", False),
}


def tile_to_tenhou(tile):
    try:
        return CONVERSIONS[tile]
    except KeyError:
        raise ValueError(f"cannot convert tile {tile!r} (hidden tiles have no Tenhou code)") from None


def meld_string(tiles, marker, pos):
    """Tenhou meld string: tile codes with `marker` inserted at token index `pos`."""
    parts = [str(tile_to_tenhou(t)) for t in tiles]
    parts.insert(pos, marker)
    return "".join(parts)


class RoundData:
    def __init__(self, start_event):
        self.round = ["E", "S", "W", "N"].index(start_event["bakaze"]) * 4 + start_event["kyoku"] - 1
        self.oya = start_event.get("oya", self.round % 4)
        self.honba = start_event["honba"]
        self.sticks = start_event["kyotaku"]

        self.dora = [tile_to_tenhou(start_event["dora_marker"])]
        self.ura_dora = []

        self.scores = list(start_event["scores"])
        self.result = None

        self.haipais = [[tile_to_tenhou(tile) for tile in hand] for hand in start_event["tehais"]]
        self.draws = [[], [], [], []]
        self.discards = [[], [], [], []]

        self.reach_pending = [False] * 4
        self.pon_calls = [[], [], [], []]

    def dump(self):
        if self.result is None:
            raise ValueError(f"kyoku {self.round} has no hora or ryukyoku event")
        log = [[self.round, self.honba, self.sticks], self.scores, self.dora, self.ura_dora]
        for seat in range(4):
            log += [self.haipais[seat], self.draws[seat], self.discards[seat]]
        log.append(self.result)
        return log

    def point_string(self, actor, target, deltas, first_winner):
        """'NNNN点' for ron, 'A-B点' / 'A点∀' for tsumo, from the payers' deltas.

        Honba is taken off the payments; with several ron winners only the first
        (head-bump) winner is paid honba.
        """
        if actor != target:
            honba = self.honba * 300 if first_winner else 0
            return f"{-deltas[target] - honba}点"
        pay = {seat: -deltas[seat] - self.honba * 100 for seat in range(4) if seat != actor}
        if actor == self.oya:
            return f"{max(pay.values())}点∀"
        ko = min(v for seat, v in pay.items() if seat != self.oya)
        return f"{ko}-{pay[self.oya]}点"

    def process_event(self, event):
        t = event["type"]
        if t == "dora":
            self.dora.append(tile_to_tenhou(event["dora_marker"]))
        elif t == "tsumo":
            self.draws[event["actor"]].append(tile_to_tenhou(event["pai"]))
        elif t == "dahai":
            actor = event["actor"]
            tile = TSUMOGIRI if event["tsumogiri"] else tile_to_tenhou(event["pai"])
            if self.reach_pending[actor]:
                # Mark the declaring discard here, not on reach_accepted: a riichi
                # tile that is ronned never gets reach_accepted.
                self.reach_pending[actor] = False
                tile = f"r{tile}"
            self.discards[actor].append(tile)
        elif t == "chi":
            # Chi only comes from kamicha: "c" + called tile, then the two consumed.
            self.draws[event["actor"]].append(meld_string([event["pai"]] + event["consumed"], "c", 0))
        elif t == "pon":
            relative_pos = (event["target"] - event["actor"]) % 4
            self.draws[event["actor"]].append(
                meld_string(event["consumed"], f"p{tile_to_tenhou(event['pai'])}", 3 - relative_pos))
            self.pon_calls[event["actor"]].append(event)
        elif t == "daiminkan":
            # "m39393939" kamicha, "26m262626" toimen, "131313m13" shimocha.
            relative_pos = (event["target"] - event["actor"]) % 4
            pos = 3 if relative_pos == 1 else 3 - relative_pos
            self.draws[event["actor"]].append(
                meld_string(event["consumed"], f"m{tile_to_tenhou(event['pai'])}", pos))
            # No discard follows a daiminkan (the rinshan draw comes next): Tenhou puts a 0.
            self.discards[event["actor"]].append(0)
        elif t == "ankan":
            # "424242a42": "a" before the last tile.
            self.discards[event["actor"]].append(meld_string(event["consumed"], "a", 3))
        elif t == "kakan":
            # The "k" + added tile goes where the pon's called tile was:
            # "k16161616" kamicha, "41k414141" toimen, "4646k4646" shimocha.
            pon = next(p for p in self.pon_calls[event["actor"]] if p["pai"][:2] == event["pai"][:2])
            relative_pos = (pon["target"] - pon["actor"]) % 4
            self.discards[event["actor"]].append(
                meld_string(event["consumed"], f"k{tile_to_tenhou(event['pai'])}", 3 - relative_pos))
        elif t == "reach":
            self.reach_pending[event["actor"]] = True
        elif t == "reach_accepted":
            pass
        elif t == "hora":
            actor, target = event["actor"], event["target"]
            deltas = event["deltas"]
            if self.result is None:
                self.result = ["和了"]
            first_winner = len(self.result) == 1
            # [who, from, pao, point string, yaku...]; pao == who means no pao.
            self.result += [deltas, [actor, target, actor, self.point_string(actor, target, deltas, first_winner)]]
            if event.get("ura_markers"):
                self.ura_dora = [tile_to_tenhou(tile) for tile in event["ura_markers"]]
        elif t == "ryukyoku":
            reason = event.get("reason", "exhaustive_draw").lower().replace("_", "").replace("-", "")
            name, has_deltas = RYUKYOKU_NAMES.get(reason, ("流局", True))
            deltas = event.get("deltas", [0, 0, 0, 0])
            self.result = [name, deltas] if has_deltas or any(deltas) else [name]
        else:
            raise ValueError(f"unknown mjai event type: {t}")


def convert_mjai_log(events, east_only=False):
    names = ["P0", "P1", "P2", "P3"]
    log = []

    round_data = None
    for ev in events:
        t = ev["type"]
        if t == "start_game":
            names = list(ev.get("names") or names)
        elif t == "end_game":
            pass
        elif t == "start_kyoku":
            round_data = RoundData(ev)
        elif t == "end_kyoku":
            log.append(round_data.dump())
            round_data = None
        elif round_data is not None:
            round_data.process_event(ev)
        else:
            raise ValueError(f"event outside a kyoku: {ev}")

    return {
        "title": ["", ""],
        "name": names,
        "rule": {"disp": "般東喰赤" if east_only else "般南喰赤", "aka": 1},
        "log": log,
    }
