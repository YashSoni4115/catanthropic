"""The SHARED VIEW of a speaking bot and the listener (the human seat), Spec VA0 information rule.

Everything the voice layer reads goes through this module:
  * ``public_state``: the listener's per-viewer observation (env/observation.py) with every
    viewer-private field removed, so it is identical for all viewers (no hands, dev identities,
    actual VP or deck order; the observation never had those for opponents);
  * ``public_action``: the applied action without hidden results (never the bought dev card or the
    stolen card; dice and discards are public in this engine);
  * ``shared_events``: the listener's per-viewer events reduced to public fields. A stolen card is
    kept only when the listener is thief or victim (then it is known to both the listener and the
    other party; intents.py uses it only when that other party is the speaker). Dev-buy identities
    are always dropped.
  * ``StaticBoard``: the public map (tile resources and numbers, node adjacency).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from catanatron.models.enums import ActionType

from catan_rl.belief import events as ev
from catan_rl.env.observation import observed_state

PRIVATE_PLAYER_KEYS = ("hand", "dev_cards", "actual_victory_points", "has_played_dev_this_turn")
PUBLIC_STATE_KEYS = ("seat_order", "current_player", "prompt", "turn", "is_initial_build_phase",
                     "discard_counts", "robber", "buildings", "roads", "bank", "dev_deck_size", "players")
ENGINE_RES = {"WOOD": "wood", "BRICK": "brick", "SHEEP": "sheep", "WHEAT": "wheat", "ORE": "ore"}
EVENT_RES = {"LUMBER": "wood", "BRICK": "brick", "WOOL": "sheep", "GRAIN": "wheat", "ORE": "ore"}
RES5 = ("wood", "brick", "sheep", "wheat", "ore")
DEV_NAMES = {"KNIGHT": "knight", "YEAR_OF_PLENTY": "year of plenty", "MONOPOLY": "monopoly",
             "ROAD_BUILDING": "road building", "VICTORY_POINT": "victory point"}


def public_state(state, listener) -> Dict[str, Any]:
    """Public game state (the same for every viewer). ``listener`` is a Color."""
    obs = observed_state(state, listener)
    out = {k: obs[k] for k in PUBLIC_STATE_KEYS}
    out["players"] = {c: {k: v for k, v in p.items() if k not in PRIVATE_PLAYER_KEYS}
                      for c, p in obs["players"].items()}
    return out


class StaticBoard:
    """Public, static map facts (built once per game)."""

    def __init__(self, m):
        self.tiles: Dict[Any, Dict[str, Any]] = {}
        for coord in sorted(m.land_tiles):
            t = m.land_tiles[coord]
            self.tiles[coord] = {"id": t.id, "resource": ENGINE_RES.get(t.resource), "number": t.number}
        self.node_tiles: Dict[int, List[Any]] = {}
        for coord in sorted(m.land_tiles):
            for n in sorted(m.land_tiles[coord].nodes.values()):
                self.node_tiles.setdefault(n, []).append(coord)
        adj: Dict[int, set] = {}
        for coord in sorted(m.land_tiles):
            for a, b in m.land_tiles[coord].edges.values():
                adj.setdefault(a, set()).add(b)
                adj.setdefault(b, set()).add(a)
        self.adj: Dict[int, List[int]] = {n: sorted(v) for n, v in sorted(adj.items())}

    def open_spots(self, color: str, buildings, roads) -> List[int]:
        """Nodes at the ends of ``color``'s roads where a settlement is legal now (empty, distance rule)."""
        taken = {n for n, _, _ in buildings}
        near = taken | {m for n in taken for m in self.adj.get(n, [])}
        ends = {x for (a, b), c in roads if c == color for x in (a, b)}
        return sorted(n for n in ends if n not in near)

    def node_yield(self, node: int) -> Dict[str, List]:
        """Resources and numbers around a node (desert excluded), sorted."""
        res, nums = set(), set()
        for c in self.node_tiles.get(node, []):
            t = self.tiles[c]
            if t["resource"] is not None:
                res.add(t["resource"])
                nums.add(int(t["number"]))
        return {"resources": [r for r in RES5 if r in res], "numbers": sorted(nums)}

    def tile_owners(self, coord, buildings) -> List[str]:
        """Colours with a building on the tile at ``coord`` (sorted)."""
        nodes = {n for n, c in self.node_tiles.items() if coord in c}
        return sorted({c for n, c, _ in buildings if n in nodes})


def _cards(d: Optional[Dict[str, int]]) -> Dict[str, int]:
    return {EVENT_RES.get(r, r.lower()): int(n) for r, n in sorted((d or {}).items()) if n}


def _vec_res(vec) -> Dict[str, int]:
    return {r: int(n) for r, n in zip(RES5, vec) if n}


def public_action(rec, trade: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The applied action's public part. ``trade`` is the session's open offer (public in Catan)."""
    a, t = rec.action, rec.action.action_type
    out: Dict[str, Any] = {"actor": a.color.value, "type": t.value}
    if t == ActionType.ROLL:
        out["dice"] = [int(x) for x in a.value]
    elif t in (ActionType.BUILD_SETTLEMENT, ActionType.BUILD_CITY):
        out["node"] = int(a.value)
    elif t == ActionType.BUILD_ROAD:
        out["edge"] = sorted(int(x) for x in a.value)
    elif t == ActionType.MOVE_ROBBER:
        coord, victim = a.value
        out["coord"] = coord
        out["victim"] = None if victim is None else victim.value
    elif t == ActionType.PLAY_YEAR_OF_PLENTY:
        out["cards"] = [ENGINE_RES[x] for x in a.value]
    elif t == ActionType.PLAY_MONOPOLY:
        out["resource"] = ENGINE_RES[a.value]
    elif t == ActionType.MARITIME_TRADE:
        give = [x for x in a.value[:4] if x is not None]
        out.update(give=ENGINE_RES[give[0]], n=len(give), get=ENGINE_RES[a.value[4]])
    elif t == ActionType.DISCARD_RESOURCE:
        out["resource"] = ENGINE_RES[a.value]
    elif t in (ActionType.OFFER_TRADE, ActionType.ACCEPT_TRADE, ActionType.REJECT_TRADE, ActionType.CONFIRM_TRADE):
        if trade:
            out.update(offerer=trade["offerer"], give=_vec_res(trade["give"]), get=_vec_res(trade["get"]),
                       to=trade["to"], typed=bool(trade.get("typed")))  # VA5: typed in the chat (you said it)
        if t == ActionType.CONFIRM_TRADE:
            out["partner"] = a.value[10].value
    return out


def shared_events(events: List[object], listener: str) -> List[Dict[str, Any]]:
    """The listener's per-viewer events reduced to what the listener and a bot can both know."""
    out: List[Dict[str, Any]] = []
    for e in events:
        if isinstance(e, ev.ProductionEvent):
            out.append({"kind": "production", "player": e.player, "cards": _cards(e.cards)})
        elif isinstance(e, ev.StealEvent):
            party = listener in (e.thief, e.victim)
            card = EVENT_RES.get(e.card) if (party and e.card) else None
            out.append({"kind": "steal", "thief": e.thief, "victim": e.victim, "card": card})
        elif isinstance(e, ev.MonopolyEvent):
            out.append({"kind": "monopoly", "player": e.player, "resource": EVENT_RES[e.resource],
                        "total": int(e.total), "per_victim": {c: int(n) for c, n in sorted((e.per_victim or {}).items())}})
        elif isinstance(e, ev.YearOfPlentyEvent):
            out.append({"kind": "year_of_plenty", "player": e.player, "cards": _cards(e.resources)})
        elif isinstance(e, ev.DiscardEvent):
            out.append({"kind": "discard", "player": e.player, "count": int(e.count)})
        elif isinstance(e, ev.DevPlayEvent):
            out.append({"kind": "dev_play", "player": e.player, "card": DEV_NAMES[e.card]})
        elif isinstance(e, ev.DevBuyEvent):
            out.append({"kind": "dev_buy", "player": e.player})  # identity known to the buyer only: never shared
    return out
