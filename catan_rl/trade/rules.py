"""Hands, public estimates and the scripted trade rule (``<bot>+resp``, Spec T1).

Only the deciding player's own hand is read as private data. Everything about another player
comes from public information: card count, buildings, board, robber, visible VP, played dev cards.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from catanatron.models.enums import CITY, DEVELOPMENT_CARDS, RESOURCES, SETTLEMENT

RES: Tuple[str, ...] = tuple(RESOURCES)  # WOOD, BRICK, SHEEP, WHEAT, ORE
COST: Dict[str, Tuple[int, ...]] = {  # dict order = tie-break order (spec: city, settlement, dev, road)
    "city": (0, 0, 0, 2, 3), "settlement": (1, 1, 1, 1, 0), "dev": (0, 0, 1, 1, 1), "road": (1, 1, 0, 0, 0)}
DEV_DECK = {"KNIGHT": 14, "YEAR_OF_PLENTY": 2, "MONOPOLY": 2, "ROAD_BUILDING": 2, "VICTORY_POINT": 5}
NEAR_WIN_VP = 8
SURPLUS_W = 0.3  # value of a card the target build does not need, relative to a needed one
PRIOR = 0.02  # income prior so players without production of a resource can still hold it
Hand = Tuple[int, ...]


def _k(state, color) -> str:
    return f"P{state.color_to_index[color]}_"


def own_hand(state, color) -> Hand:
    """PRIVATE: only for the player itself (or the engine-side driver checks)."""
    k = _k(state, color)
    return tuple(int(state.player_state[f"{k}{r}_IN_HAND"]) for r in RES)


def card_count(state, color) -> int:
    """Public: the number of resource cards a player holds."""
    return sum(own_hand(state, color))


def visible_vp(state, color) -> int:
    return int(state.player_state[f"{_k(state, color)}VICTORY_POINTS"])


def pips(n) -> int:
    return 0 if n is None else 6 - abs(7 - n)


def income(state, color) -> List[float]:
    """Expected cards per roll by resource from the player's buildings; the robber tile yields nothing."""
    b = state.board
    robber = b.map.land_tiles[b.robber_coordinate].id
    out = [0.0] * 5
    for node, (c, kind) in sorted(b.buildings.items()):
        if c != color:
            continue
        mult = 2 if kind == CITY else 1
        for t in b.map.adjacent_tiles[node]:
            if t.resource is not None and t.id != robber:
                out[RES.index(t.resource)] += pips(t.number) * mult / 36
    return out


def reachable(state, color) -> List[str]:
    """Builds the player could place now if it had the cards (public board state only)."""
    k, ps, b = _k(state, color), state.player_state, state.board
    out = []
    if ps[f"{k}CITIES_AVAILABLE"] > 0 and any(c == color and t == SETTLEMENT for c, t in b.buildings.values()):
        out.append("city")
    if ps[f"{k}SETTLEMENTS_AVAILABLE"] > 0 and b.buildable_node_ids(color):
        out.append("settlement")
    if len(state.development_listdeck) > 0:
        out.append("dev")
    if ps[f"{k}ROADS_AVAILABLE"] > 0 and b.buildable_edges(color):
        out.append("road")
    return [n for n in COST if n in out]


def missing(hand: Sequence[float], build: str) -> Tuple[float, ...]:
    return tuple(max(c - h, 0) for c, h in zip(COST[build], hand))


def target_build(hand: Sequence[float], builds: Sequence[str]) -> Optional[str]:
    """The reachable build with the fewest missing cards (ties: COST order)."""
    best = None
    for b in builds:
        m = sum(missing(hand, b))
        if best is None or m < best[1]:
            best = (b, m)
    return best[0] if best else None


def affordable(hand: Sequence[float], builds: Sequence[str]) -> bool:
    return any(sum(missing(hand, b)) == 0 for b in builds)


def public_estimate(state, color, must_have: Sequence[int] = (0,) * 5) -> Optional[Hand]:
    """A public guess of ``color``'s hand: ``must_have`` plus the rest of its (public) card count
    spread by its income (largest remainder, ties in resource order). None if the count is too small."""
    rest = card_count(state, color) - sum(must_have)
    if rest < 0:
        return None
    w = [x + PRIOR for x in income(state, color)]
    share = [rest * x / sum(w) for x in w]
    alloc = [int(s) for s in share]
    order = sorted(range(5), key=lambda i: (-(share[i] - alloc[i]), i))
    for i in order[: rest - sum(alloc)]:
        alloc[i] += 1
    return tuple(a + m for a, m in zip(alloc, must_have))


def dev_estimate(state, color, viewer) -> List[float]:
    """Expected unplayed dev cards of ``color`` by type (DEVELOPMENT_CARDS order), from the public
    count, the publicly played cards and the viewer's own dev hand."""
    ps = state.player_state
    unseen = dict(DEV_DECK)
    for c in state.colors:
        for d in DEVELOPMENT_CARDS:
            unseen[d] -= ps.get(f"{_k(state, c)}PLAYED_{d}", 0)
    for d in DEVELOPMENT_CARDS:
        unseen[d] -= ps[f"{_k(state, viewer)}{d}_IN_HAND"]
    n = sum(ps[f"{_k(state, color)}{d}_IN_HAND"] for d in DEVELOPMENT_CARDS)  # public count
    tot = sum(max(v, 0) for v in unseen.values())
    return [n * max(unseen[d], 0) / tot if tot else 0.0 for d in DEVELOPMENT_CARDS]


def near_win_refusal(state, partner, partner_gives: Sequence[int], partner_gets: Sequence[int]) -> bool:
    """True if ``partner`` has >= NEAR_WIN_VP visible VP and the trade could complete a build for it
    (public estimate of its hand, conditioned on holding what it gives)."""
    if visible_vp(state, partner) < NEAR_WIN_VP:
        return False
    est = public_estimate(state, partner, partner_gives)
    if est is None:
        return False
    after = [h - g + r for h, g, r in zip(est, partner_gives, partner_gets)]
    return affordable(after, reachable(state, partner))


def plus(a: Sequence[int], b: Sequence[int]) -> Hand:
    return tuple(x + y for x, y in zip(a, b))


def minus(a: Sequence[int], b: Sequence[int]) -> Hand:
    return tuple(x - y for x, y in zip(a, b))


# ---------------------------------------------------------------------------- scripted rule (+resp)
def trade_value(state, color, give: Sequence[int], get: Sequence[int]) -> float:
    """Marginal value of receiving ``get`` for ``give``: cards the cheapest reachable build needs count
    1, others SURPLUS_W (halved above 7 cards), each weighted by scarcity 1 / (1 + own income)."""
    h = own_hand(state, color)
    target = target_build(h, reachable(state, color))
    cost = COST[target] if target else (0,) * 5
    inc = income(state, color)
    surplus = SURPLUS_W * (0.5 if sum(h) > 7 else 1.0)
    v = 0.0
    for i in range(5):
        s = 1.0 / (1.0 + inc[i])
        need = max(cost[i] - h[i], 0)
        got_needed = min(get[i], need)
        v += s * (got_needed + surplus * (get[i] - got_needed))
        spare = h[i] - min(h[i], cost[i])
        gave_needed = max(give[i] - spare, 0)
        v -= s * (gave_needed + surplus * (give[i] - gave_needed))
    return v


class RuleTrader:
    """``<bot>+resp``: answers offers with ``trade_value`` and proposes at most one 1:1 offer per turn
    when its cheapest reachable build is 1 or 2 cards away. Deterministic."""

    max_offers = 1

    def __init__(self, color):
        self.color = color

    def respond(self, env, offerer, give, get) -> bool:
        st = env.game.state
        if near_win_refusal(st, offerer, give, get):
            return False
        return trade_value(st, self.color, give=get, get=give) > 0

    def proposals(self, env) -> List[Tuple[Hand, Hand]]:
        st = env.game.state
        h = own_hand(st, self.color)
        target = target_build(h, reachable(st, self.color))
        if target is None:
            return []
        miss = missing(h, target)
        if not 0 < sum(miss) <= 2:
            return []
        inc = income(st, self.color)
        want = min((i for i in range(5) if miss[i] > 0), key=lambda i: (inc[i], i))
        spare = [h[i] - min(h[i], COST[target][i]) for i in range(5)]
        give_i = max((i for i in range(5) if spare[i] > 0 and i != want), key=lambda i: (spare[i], inc[i], -i), default=None)
        if give_i is None:
            return []
        give = tuple(int(i == give_i) for i in range(5))
        get = tuple(int(i == want) for i in range(5))
        return [(give, get)] if trade_value(st, self.color, give, get) > 0 else []

    def choose(self, env, acceptees, give, get):
        """Confirm with the acceptee that passes the near-win rule and has the fewest visible VP."""
        st = env.game.state
        ok = [c for c in acceptees if not near_win_refusal(st, c, get, give)]
        return min(ok, key=lambda c: (visible_vp(st, c), st.colors.index(c))) if ok else None
