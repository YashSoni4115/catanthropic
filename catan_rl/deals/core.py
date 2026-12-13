"""Spec VA6 core: promises, the shared public predicates, R1, credibility, card-unit threat costs, the breaker draw.

Everything here reads the public board and public counts only (piece counts, dev-card counts, played dev cards),
except where a function says it takes the caller's own hand. One predicate per promise type serves masking,
follow-through and break detection alike:
  * no_rob is broken iff the promiser moves the robber to a tile adjacent to any of the promisee's buildings, or
    steals from the promisee;
  * no_block is broken iff a build by the promiser shrinks R1(promisee): the nodes where the promisee could legally
    build a settlement with at most one more road (cards ignored; it needs a settlement piece, and a road piece for
    the one more road).
A promise binds when its deal's trade executes and lasts for the rest of that turn plus the promiser's next 2 full
turns (``window_turns``: END_TURNs by the promiser before it expires). Iteration is always in sorted or seat order.
"""
from __future__ import annotations

from typing import FrozenSet, Iterable, Optional, Set

import numpy as np
from catanatron.models.enums import CITY, ActionType

NO_ROB, NO_BLOCK = "no_rob", "no_block"
TYPES = (NO_ROB, NO_BLOCK)
WINDOW = 2  # the promiser's full turns after the turn the deal executed in
P_NO_SEVEN_2 = (5 / 6) ** 2  # the threatener rolls no 7 in its next 2 rolls
DEV_DECK = {"KNIGHT": 14, "YEAR_OF_PLENTY": 2, "MONOPOLY": 2, "ROAD_BUILDING": 2, "VICTORY_POINT": 5}
PLAYED = ("KNIGHT", "YEAR_OF_PLENTY", "MONOPOLY", "ROAD_BUILDING")
K_ROB = 4  # rolls the robber is counted on a tile within the window (card units, +resp rule)
K_BLOCK = 8  # rolls of a lost spot's production counted within the window (card units, +resp rule)
DEAL_TAG = 0x4445414C  # "DEAL": the deals RNG, separate from every game and voice stream
BREAK_STREAM = 1
BREAK_SHARE = 0.5  # a promiser plans to break with probability bluff index x 0.5


def pips(n: Optional[int]) -> int:
    return 0 if n is None else 6 - abs(7 - n)


def _k(state, color) -> str:
    return f"P{state.color_to_index[color]}_"


def net(board, color) -> Set[int]:
    """Nodes the engine counts as reached by ``color``'s roads and buildings (its connected components)."""
    comps = board.connected_components.get(color, [])
    return set().union(*comps) if comps else set()


def reach1(board, color) -> FrozenSet[int]:
    """Nodes within one road of ``color``'s roads or buildings: its network plus the far ends of its buildable edges."""
    out = net(board, color)
    for e in board.buildable_edges(color):
        out.update(e)
    return frozenset(out)


def r1(state, color, board=None) -> FrozenSet[int]:
    """R1: nodes where ``color`` could legally build a settlement with at most one more road (cards ignored). The
    engine's own rule: a node of its network, or the far end of a road it could build, that passes the distance rule;
    none without a settlement piece, and no one-road extension without a road piece. ``board`` (default the state's)
    lets a predicate ask about a board with a build applied."""
    b = state.board if board is None else board
    ps, k = state.player_state, _k(state, color)
    if ps[f"{k}SETTLEMENTS_AVAILABLE"] <= 0:
        return frozenset()
    reach = net(b, color)
    if ps[f"{k}ROADS_AVAILABLE"] > 0:
        for e in b.buildable_edges(color):
            reach.update(e)
    return frozenset(reach & b.board_buildable_ids)


def tile_owners(state, coord) -> Set:
    """Colours with a building on the tile at ``coord``."""
    b = state.board
    return {b.buildings[n][0] for n in b.map.land_tiles[coord].nodes.values() if n in b.buildings}


def breaks_no_rob(state, promiser, promisee, action) -> bool:
    if action.color != promiser or action.action_type != ActionType.MOVE_ROBBER:
        return False
    coord, victim = action.value
    return victim == promisee or promisee in tile_owners(state, coord)


def breaks_no_block(state, promiser, promisee, action) -> bool:
    """A road or settlement by the promiser that removes a node from R1(promisee) (the engine's own build applied to
    a copy of the board)."""
    t = action.action_type
    if action.color != promiser or t not in (ActionType.BUILD_ROAD, ActionType.BUILD_SETTLEMENT):
        return False
    if state.is_initial_build_phase:
        return False
    before = r1(state, promisee)
    if not before:
        return False
    b2 = state.board.copy()
    if t == ActionType.BUILD_ROAD:
        b2.build_road(promiser, action.value)
    else:
        b2.build_settlement(promiser, action.value, False)
    return bool(before - r1(state, promisee, b2))


def breaks(state, typ: str, promiser, promisee, action) -> bool:
    """The shared predicate: does ``action`` break a ``typ`` promise from ``promiser`` to ``promisee``?"""
    if typ == NO_ROB:
        return breaks_no_rob(state, promiser, promisee, action)
    return breaks_no_block(state, promiser, promisee, action)


# ---------------------------------------------------------------------------- credibility (public)
def dev_count(state, color) -> int:
    """Unplayed dev cards ``color`` holds (a public count)."""
    k = _k(state, color)
    return int(sum(state.player_state[f"{k}{d}_IN_HAND"] for d in DEV_DECK))


def p_no_knight(state, threatener) -> float:
    """P(none of the threatener's unplayed dev cards is a knight), drawn from the cards nobody has played publicly
    (the 25-card deck minus every played dev card; knights: 14 minus the knights played)."""
    n = dev_count(state, threatener)
    played = {d: sum(int(state.player_state.get(f"{_k(state, c)}PLAYED_{d}", 0)) for c in state.colors) for d in PLAYED}
    u = sum(DEV_DECK.values()) - sum(played.values())
    kn = DEV_DECK["KNIGHT"] - played["KNIGHT"]
    p = 1.0
    for i in range(n):
        if u - i <= 0:
            return 0.0
        p *= max(u - kn - i, 0) / (u - i)
    return p


def c_rob(state, threatener) -> float:
    return 1.0 - P_NO_SEVEN_2 * p_no_knight(state, threatener)


def c_block(state, threatener, target) -> float:
    return 1.0 if reach1(state.board, threatener) & r1(state, target) else 0.0


def credibility(state, typ: str, threatener, target) -> float:
    return c_rob(state, threatener) if typ == NO_ROB else c_block(state, threatener, target)


# ---------------------------------------------------------------------------- production (public)
def tile_production(state, color, coord) -> float:
    """``color``'s pips on the tile (a city counts twice); 0 for the desert."""
    b = state.board
    tile = b.map.land_tiles[coord]
    if tile.resource is None:
        return 0.0
    k = 0
    for n in tile.nodes.values():
        bl = b.buildings.get(n)
        if bl is not None and bl[0] == color:
            k += 2 if bl[1] == CITY else 1
    return float(k * pips(tile.number))


def rob_tile(state, target) -> Optional[tuple]:
    """The target's best-producing tile the robber can move to (not its current tile); among tiles touching the
    target's buildings, most production first, then the lowest tile id. None if the robber can't reach the target."""
    b = state.board
    best = None
    for coord, tile in sorted(b.map.land_tiles.items(), key=lambda kv: kv[1].id):
        if coord == b.robber_coordinate or target not in tile_owners(state, coord):
            continue
        key = (tile_production(state, target, coord), -tile.id)
        if best is None or key > best[0]:
            best = (key, coord)
    return best[1] if best else None


def node_pips(state, node: int) -> int:
    return sum(pips(t.number) for t in state.board.map.adjacent_tiles[node] if t.resource is not None)


def block_node(state, threatener, target) -> Optional[int]:
    """The target's best R1 node within one road of the threatener (most pips, then the lowest node id), or None."""
    cand = r1(state, target) & reach1(state.board, threatener)
    return max(sorted(cand), key=lambda n: (node_pips(state, n), -n)) if cand else None


def threat_cards(state, typ: str, threatener, target) -> float:
    """Card units for ``value_function+resp`` targets: the cards the threat would cost the target over the window.
    no_rob: the steal plus ``K_ROB`` rolls of its best tile's production; no_block: ``K_BLOCK`` rolls of the
    production of its best R1 node within the threatener's reach."""
    if typ == NO_ROB:
        t = rob_tile(state, target)
        return 0.0 if t is None else 1.0 + K_ROB * tile_production(state, target, t) / 36.0
    n = block_node(state, threatener, target)
    return 0.0 if n is None else K_BLOCK * node_pips(state, n) / 36.0


# ---------------------------------------------------------------------------- the breaker draw
def break_rng(seed: int, seat: int, deal_id: int) -> np.random.Generator:
    vals = [int(x) for x in (seed, seat, deal_id)]
    if any(v < 0 for v in vals):
        raise ValueError(f"deal RNG keys must be non-negative integers: {vals}")
    return np.random.default_rng(np.random.SeedSequence([DEAL_TAG, BREAK_STREAM] + vals))


def plans_break(seed: int, seat: int, deal_id: int, bluff: float) -> bool:
    """Decided once, when the deal executes: a promiser with this bluff index breaks with probability index x 0.5.
    Keyed by integers only, so it never depends on chat, quiet mode, worker order or the hash seed."""
    return bool(break_rng(seed, seat, deal_id).random() < BREAK_SHARE * float(bluff))


def valid_trade(give: Iterable[int], get: Iterable[int]) -> bool:
    """The engine's ``is_valid_trade`` (catanatron/game.py), restated for checks before an offer is made."""
    g, r = list(give), list(get)
    return sum(g) > 0 and sum(r) > 0 and not any(a > 0 and b > 0 for a, b in zip(g, r))
