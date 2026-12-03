"""Compact text prompt for one decision, built from the PER-VIEWER observation only.

Inputs: ``observed_state(state, viewer)`` (env/observation.py), the public static map
(tiles, numbers, ports, node adjacency) and the viewer's own legal actions. Nothing else
from the live State is read, so opponents' hands, dev identities, actual VP and deck order
cannot appear. Actions are numbered in ``legal_actions(game)`` order (sorted by canonical
action index), the same list the PPO agent scores, so number i <-> PPO choice i.
All iteration is over sorted keys or fixed tuples (no hash-order dependence).
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

from catanatron.models.enums import DEVELOPMENT_CARDS, RESOURCES, ActionType

from catan_rl.env.observation import observed_state
from catan_rl.policy.dataset import legal_actions

DEV_NAMES = {"KNIGHT": "knight", "YEAR_OF_PLENTY": "yearofplenty", "MONOPOLY": "monopoly",
             "ROAD_BUILDING": "roadbuilding", "VICTORY_POINT": "vp"}
INSTRUCTION = "Choose the best action. Answer with the action number only."


def _r(res) -> str:
    return "desert" if res is None else str(res).lower()


def _tile_str(t) -> str:
    return "desert" if t.resource is None else f"{_r(t.resource)}{t.number}"


class MapText:
    """Static public map lookups (per map instance)."""

    def __init__(self, m):
        self.m = m
        self.tile_id = {c: t.id for c, t in m.land_tiles.items()}
        self.port_of = {}
        for res in sorted(m.port_nodes, key=lambda r: "" if r is None else r):
            for n in sorted(m.port_nodes[res]):
                self.port_of[n] = "3:1" if res is None else f"2:1{_r(res)}"

    def node(self, n: int) -> str:
        tiles = sorted(self.m.adjacent_tiles.get(n, []), key=lambda t: t.id)
        s = " ".join(_tile_str(t) for t in tiles)
        return f"{n}({s}{' ' + self.port_of[n] if n in self.port_of else ''})"

    def board_lines(self) -> List[str]:
        tiles = sorted(self.m.land_tiles.values(), key=lambda t: t.id)
        ports = []
        for res in sorted(self.m.port_nodes, key=lambda r: "" if r is None else r):
            kind = "3:1" if res is None else f"2:1{_r(res)}"
            ports.append(f"{kind}@{','.join(map(str, sorted(self.m.port_nodes[res])))}")
        return ["Tiles: " + " ".join(f"T{t.id}={_tile_str(t)}" for t in tiles),
                "Ports: " + " ".join(ports)]


def action_text(a, mt: MapText) -> str:
    t, v = a.action_type, a.value
    if t == ActionType.ROLL:
        return "roll"
    if t == ActionType.END_TURN:
        return "end turn"
    if t == ActionType.DISCARD_RESOURCE:
        return f"discard {_r(v)}"
    if t == ActionType.BUILD_ROAD:
        return f"road {v[0]}-{v[1]}"
    if t == ActionType.BUILD_SETTLEMENT:
        return f"settlement {mt.node(v)}"
    if t == ActionType.BUILD_CITY:
        return f"city {mt.node(v)}"
    if t == ActionType.BUY_DEVELOPMENT_CARD:
        return "buy dev card"
    if t == ActionType.PLAY_KNIGHT_CARD:
        return "play knight"
    if t == ActionType.PLAY_ROAD_BUILDING:
        return "play roadbuilding"
    if t == ActionType.PLAY_YEAR_OF_PLENTY:
        return "play yearofplenty " + "+".join(_r(x) for x in v)
    if t == ActionType.PLAY_MONOPOLY:
        return f"play monopoly {_r(v)}"
    if t == ActionType.MOVE_ROBBER:
        coord, victim = v
        tl = mt.m.land_tiles[coord]
        who = f" steal {victim.value}" if victim is not None else ""
        return f"robber T{tl.id}({_tile_str(tl)}){who}"
    if t == ActionType.MARITIME_TRADE:
        give = [x for x in v[:4] if x is not None]
        return f"trade {len(give)} {_r(give[0])} for 1 {_r(v[4])}"
    raise ValueError(f"unknown action {a}")


def _counts(d: dict, keys: Sequence[str], names=None) -> str:
    parts = [f"{(names or {}).get(k, k.lower())}{d[k]}" for k in keys if d[k]]
    return " ".join(parts) if parts else "none"


def build_prompt(game, viewer, acts=None) -> Tuple[str, list]:
    """(user prompt text, legal action list). ``viewer`` is a Color (the player to move)."""
    acts = legal_actions(game) if acts is None else acts
    obs = observed_state(game.state, viewer)
    mt = MapText(game.state.board.map)
    me = obs["viewer"]
    L = [f"Catan, 4 players. You are {me}. Turn {obs['turn']}. Phase: {obs['prompt'].lower()}."]
    L += mt.board_lines()
    L.append(f"Robber: T{mt.tile_id[obs['robber']]}. Bank: "
             + " ".join(f"{_r(r)}{n}" for r, n in zip(RESOURCES, obs["bank"]))
             + f". Dev deck: {obs['dev_deck_size']}.")
    blds = {}
    for n, c, kind in obs["buildings"]:
        blds.setdefault(c, {}).setdefault(kind, []).append(n)
    roads = {}
    for e, c in obs["roads"]:
        roads.setdefault(c, []).append(f"{e[0]}-{e[1]}")
    for c in obs["seat_order"]:
        p = obs["players"][c]
        tag = " (you)" if c == me else ""
        flags = ("" if not p["has_road"] else " LONGEST_ROAD") + ("" if not p["has_army"] else " LARGEST_ARMY")
        L.append(f"{c}{tag}: VP {p['victory_points']}, cards {p['num_resources']}, dev {p['num_dev_cards']}, "
                 f"knights {p['played_dev']['KNIGHT']}, road len {p['longest_road_length']}{flags}")
        b = blds.get(c, {})
        L.append("  settlements " + (" ".join(mt.node(n) if c == me else str(n)
                                               for n in sorted(b.get("SETTLEMENT", []))) or "-")
                 + "; cities " + (" ".join(mt.node(n) if c == me else str(n)
                                           for n in sorted(b.get("CITY", []))) or "-")
                 + "; roads " + (" ".join(roads.get(c, [])) or "-"))
    p = obs["players"][me]
    L.append(f"Your hand: {_counts(p['hand'], RESOURCES)}. Your dev cards: "
             f"{_counts(p['dev_cards'], DEVELOPMENT_CARDS, DEV_NAMES)}. Your VP incl. hidden: "
             f"{p['actual_victory_points']}.")
    L.append("Actions:")
    L += [f"{i}: {action_text(a, mt)}" for i, a in enumerate(acts)]
    L.append(INSTRUCTION)
    return "\n".join(L), acts


def messages(prompt: str) -> list:
    return [{"role": "user", "content": prompt}]
