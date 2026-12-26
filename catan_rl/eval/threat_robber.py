"""ThreatRobber: wrap any seat agent; when it must move the robber, hit the leader instead of asking the policy.

Off by default everywhere (an agent name ``ppo_rob:<checkpoint>`` in eval, env ``CATAN_ROBBER=threat`` in the web game). It reads
PUBLIC information only: each opponent's visible points (the same VICTORY_POINTS a player sees on the table, never hidden VP cards)
and their buildings. For every legal robber move the harm is  sum over opponents' buildings on that hex of
(visible points)^2 x the hex's dots x (1 settlement | 2 city); the move with the largest harm wins, ties broken toward the victim with
more visible points. If no hex hurts anybody, the wrapped agent decides. Every other decision is the wrapped agent's, unchanged.
"""
from __future__ import annotations

from catan_rl.env.actions import to_index
from catan_rl.policy.dataset import legal_actions
from catan_rl.trade.rules import visible_vp

DOTS = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}


def harm(state, mover, coord, own_weight: float = 0.0, power: float = 2.0) -> float:
    """Harm to the opponents on this hex, minus ``own_weight`` x the same score for the mover's own buildings (the robber blocks
    them too). ``own_weight`` 0 is the first version (ignores its own hex); 1 counts its own loss like anybody else's."""
    tile = state.board.map.land_tiles[coord]
    if tile.resource is None:
        return 0.0
    total = 0.0
    for color in state.colors:
        sign = 1.0
        if color == mover:
            if not own_weight:
                continue
            sign = -own_weight
        b = state.buildings_by_color.get(color)
        if not b:
            continue
        vp = visible_vp(state, color)
        for n in tile.nodes.values():
            k = 1 if n in b.get("SETTLEMENT", ()) else 2 if n in b.get("CITY", ()) else 0
            total += sign * (vp ** power) * DOTS.get(tile.number, 0) * k
    return total


class ThreatRobber:
    def __init__(self, base, own_weight: float = 0.0, power: float = 2.0, ratio: float = 0.0):
        """``power``: harm grows with visible points to this power (2 = leaders weigh most, 1 = linear). ``ratio`` > 0: a hybrid,
        override the policy only when the best hex's harm is at least ``ratio`` times the next best hex's (an obvious target)."""
        self.base, self.own_weight, self.power, self.ratio = base, own_weight, power, ratio

    def __call__(self, env, color):
        game = env.game
        acts = legal_actions(game)
        robber = [a for a in acts if a.action_type.value == "MOVE_ROBBER"]
        if not robber or len(robber) != len(acts):
            return self.base(env, color)
        state = game.state
        me = state.current_color()
        scored = []
        for a in robber:
            coord, victim = a.value
            vv = visible_vp(state, victim) if victim is not None else -1
            scored.append((harm(state, me, coord, self.own_weight, self.power), vv, a))
        best = max(s[0] for s in scored)
        if best <= 0:
            return self.base(env, color)
        if self.ratio:
            by_hex = sorted({a.value[0]: sc for sc, _, a in scored}.values(), reverse=True)
            if len(by_hex) > 1 and by_hex[1] > 0 and best / by_hex[1] < self.ratio:
                return self.base(env, color)  # no obvious target: the policy decides
        pick = max((s for s in scored if s[0] == best), key=lambda s: (s[1], -to_index(s[2])))
        return to_index(pick[2])


def factory(base_factory, own_weight: float = 0.0, power: float = 2.0, ratio: float = 0.0):
    return lambda color: ThreatRobber(base_factory(color), own_weight, power, ratio)


def options(tokens):
    """Agent-name options: ``net`` (count its own loss), ``lin`` (harm linear in visible points), ``hyb`` (override only for an obvious target)."""
    o = {"own_weight": 0.0, "power": 2.0, "ratio": 0.0}
    for t in tokens:
        if t == "net":
            o["own_weight"] = 1.0
        elif t == "lin":
            o["power"] = 1.0
        elif t == "hyb":
            o["ratio"] = 2.0
        else:
            raise KeyError(f"unknown ThreatRobber option {t!r}")
    return o
