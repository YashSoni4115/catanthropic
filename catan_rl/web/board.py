"""Static, public board geometry and human-readable action labels / UI targets.

Pointy-top hexes, unit circumradius. 2D layout coordinates (x right, y down = south).
Everything here is public information (map, numbers, ports); iteration is over sorted
keys so the output never depends on hash order.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from catanatron.models.enums import ActionType
from catanatron.models.map import LandTile, Port

SQ3 = math.sqrt(3.0)
NODE_OFFSETS = {  # NodeRef name -> (dx, dy), y down
    "NORTH": (0.0, -1.0), "NORTHEAST": (SQ3 / 2, -0.5), "SOUTHEAST": (SQ3 / 2, 0.5),
    "SOUTH": (0.0, 1.0), "SOUTHWEST": (-SQ3 / 2, 0.5), "NORTHWEST": (-SQ3 / 2, -0.5),
}
PORT_SIDE = {  # port direction (side facing land) -> its two node refs
    "WEST": ("NORTHWEST", "SOUTHWEST"), "EAST": ("NORTHEAST", "SOUTHEAST"),
    "NORTHEAST": ("NORTH", "NORTHEAST"), "NORTHWEST": ("NORTH", "NORTHWEST"),
    "SOUTHEAST": ("SOUTHEAST", "SOUTH"), "SOUTHWEST": ("SOUTH", "SOUTHWEST"),
}
RES_NAME = {None: "desert", "WOOD": "wood", "BRICK": "brick", "SHEEP": "sheep", "WHEAT": "wheat", "ORE": "ore"}


def tile_xy(coord) -> tuple:
    q, r = coord[0], coord[2]
    return (SQ3 * (q + r / 2.0), 1.5 * r)


def _rnd(v: float) -> float:
    return round(v, 4)


def static_board(m) -> Dict[str, Any]:
    tiles, nodes, edges = [], {}, {}
    for coord in sorted(m.land_tiles):
        t: LandTile = m.land_tiles[coord]
        cx, cy = tile_xy(coord)
        tiles.append({"id": t.id, "coord": list(coord), "x": _rnd(cx), "y": _rnd(cy),
                      "resource": RES_NAME[t.resource], "number": t.number})
        for ref in sorted(t.nodes, key=lambda r: r.value):
            dx, dy = NODE_OFFSETS[ref.value]
            nodes.setdefault(t.nodes[ref], (_rnd(cx + dx), _rnd(cy + dy)))
        for ref in sorted(t.edges, key=lambda r: r.value):
            a, b = sorted(t.edges[ref])
            edges.setdefault(f"{a}-{b}", (a, b))
    ports = []
    for coord in sorted(m.tiles):
        p = m.tiles[coord]
        if not isinstance(p, Port):
            continue
        px, py = tile_xy(coord)
        pn = sorted(p.nodes[ref] for ref in p.nodes if ref.value in PORT_SIDE[p.direction.value])
        ports.append({"x": _rnd(px), "y": _rnd(py), "resource": RES_NAME[p.resource],
                      "ratio": 3 if p.resource is None else 2, "nodes": pn})
    tiles.sort(key=lambda t: t["id"])
    return {
        "tiles": tiles,
        "nodes": [{"id": n, "x": nodes[n][0], "y": nodes[n][1]} for n in sorted(nodes)],
        "edges": [{"id": k, "a": v[0], "b": v[1]} for k, v in sorted(edges.items(), key=lambda kv: kv[1])],
        "ports": ports,
    }


def _r(res) -> str:
    return RES_NAME.get(res, str(res).lower())


def describe_action(action, tile_ids: Dict[Any, int]) -> Dict[str, Any]:
    """Label, UI group and board target for one of the HUMAN's legal actions."""
    t, v = action.action_type, action.value
    target: Optional[Dict[str, Any]] = None
    if t == ActionType.ROLL:
        group, label = "roll", "Roll dice"
    elif t == ActionType.END_TURN:
        group, label = "end", "End turn"
    elif t == ActionType.DISCARD_RESOURCE:
        group, label = "discard", f"Discard {_r(v)}"
        target = {"kind": "resource", "id": _r(v)}
    elif t == ActionType.BUILD_ROAD:
        a, b = sorted(v)
        group, label, target = "road", f"Road {a}-{b}", {"kind": "edge", "id": f"{a}-{b}"}
    elif t == ActionType.BUILD_SETTLEMENT:
        group, label, target = "settlement", f"Settlement at {v}", {"kind": "node", "id": v}
    elif t == ActionType.BUILD_CITY:
        group, label, target = "city", f"City at {v}", {"kind": "node", "id": v}
    elif t == ActionType.BUY_DEVELOPMENT_CARD:
        group, label = "buy_dev", "Buy development card"
    elif t == ActionType.PLAY_KNIGHT_CARD:
        group, label = "play_dev", "Knight"
    elif t == ActionType.PLAY_ROAD_BUILDING:
        group, label = "play_dev", "Road building"
    elif t == ActionType.PLAY_YEAR_OF_PLENTY:  # Spec UX1: the pickers read these targets, never the labels
        group, label = "play_dev", "Year of plenty: " + " + ".join(_r(x) for x in v)
        target = {"kind": "yop", "res": [_r(x) for x in v]}
    elif t == ActionType.PLAY_MONOPOLY:
        group, label = "play_dev", f"Monopoly: {_r(v)}"
        target = {"kind": "monopoly", "res": _r(v)}
    elif t == ActionType.MOVE_ROBBER:
        coord, victim = v
        group = "robber"
        tid = tile_ids[coord]
        label = f"Robber to tile {tid}" + (f", steal from {victim.value}" if victim is not None else ", no steal")
        target = {"kind": "tile", "id": tid, "victim": None if victim is None else victim.value}
    elif t == ActionType.MARITIME_TRADE:
        give = [x for x in v[:4] if x is not None]
        group, label = "trade", f"Give {len(give)} {_r(give[0])}, get 1 {_r(v[4])}"
        target = {"kind": "trade", "give": _r(give[0]), "n": len(give), "get": _r(v[4])}
    else:
        raise ValueError(f"unsupported action {action}")
    return {"type": t.value, "group": group, "label": label, "target": target}
