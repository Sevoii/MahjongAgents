# SPDX-License-Identifier: MIT
from riichienv import Action, ActionType, Observation


class TsumogiriBot:
    """Reference seat bot: wins when it can, declares riichi when it can, otherwise discards the first legal tile."""

    name = "tsumogiri"

    def act(self, seat: int, obs: Observation) -> Action:
        actions = obs.legal_actions()

        for a in actions:
            if a.action_type == ActionType.Tsumo or a.action_type == ActionType.Ron:
                return a

        for a in actions:
            if a.action_type == ActionType.Riichi:
                return a

        for a in actions:
            if a.action_type == ActionType.Discard:
                return a

        return Action(ActionType.Pass)


def make_tsumogiri():
    return TsumogiriBot()
