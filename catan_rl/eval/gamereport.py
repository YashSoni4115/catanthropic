"""Candidate features for a luck-adjusted bot-quality report, computed from a FINISHED game's action records and its map.

Nothing here replays the engine: the records hold every dice result, building, robber move (with the stolen card) and
dev card. Every feature is a CANDIDATE: it enters a report only after catan_rl/eval/noise_test.py shows it is repeatable,
tracks skill (or, for luck features, does not) and is calibrated (see memory note catan-bot-metrics-plan).

``analyze(state) -> dict`` with, per colour, luck / skill / context features, plus ``board`` (static scarcity and a greedy
setup) and ``timeline`` (building points per turn). Visible points here are a PROXY: settlements 1, cities 2, +2 for the
largest army once someone has 3 knights (longest road is not counted; the proxy is the same for every bot, so it is fine
for comparing versions, not for quoting a true score).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

DOTS = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}
DECK = {"KNIGHT": 14, "VICTORY_POINT": 5, "ROAD_BUILDING": 2, "YEAR_OF_PLENTY": 2, "MONOPOLY": 2}  # 25 cards
GOOD_NODE_DOTS = 8   # a spot is "good" overall with at least this many dots ...
STRONG_RES_DOTS = 4  # ... and gives STRONG access to a resource when that resource's own hexes there carry this many dots (a 5, 6, 8 or 9)
SCARCE_AT = 1        # a resource with this many independent strong spots or fewer is scarce on this board (0: dead)
SNAKE = (0, 1, 2, 3, 3, 2, 1, 0)  # seat order of the eight starting settlements


def _tiles(m) -> Tuple[Dict[Any, Any], Dict[int, List[Any]], Any]:
    land = dict(m.land_tiles)
    by_node: Dict[int, List[Any]] = defaultdict(list)
    desert = None
    for coord, t in land.items():
        if t.resource is None:
            desert = coord
        for n in t.nodes.values():
            by_node[n].append((coord, t))
    return land, by_node, desert


def node_dots(by_node, n: int) -> int:
    return sum(DOTS.get(t.number, 0) for _, t in by_node[n] if t.resource is not None)


def node_value(by_node, n: int) -> float:
    """A spot's worth for the setup: its dots, +1.5 for each extra resource it touches (diversity)."""
    res = {t.resource for _, t in by_node[n] if t.resource is not None}
    return node_dots(by_node, n) + 1.5 * max(0, len(res) - 1)


def _edges(m) -> List[Tuple[int, int]]:
    return sorted({tuple(sorted(e)) for t in m.land_tiles.values() for e in t.edges.values()})


def _adjacency(m) -> Dict[int, set]:
    adj: Dict[int, set] = defaultdict(set)
    for a, b in _edges(m):
        adj[a].add(b)
        adj[b].add(a)
    return adj


# ---------------------------------------------------------------------------------------------------- the board alone
def board_features(m) -> Dict[str, Any]:
    """Static scarcity and a greedy setup: what the board offers before anyone chooses (no game needed)."""
    land, by_node, _ = _tiles(m)
    adj = _adjacency(m)
    nodes = sorted(by_node)
    val = {n: node_value(by_node, n) for n in nodes}
    resources = sorted({t.resource for t in land.values() if t.resource is not None})

    def desc(n):
        return ", ".join(f"{t.resource.lower()} {t.number}" if t.resource else "desert" for _, t in by_node[n])

    good: Dict[str, List[int]] = {}
    access: Dict[str, int] = {}
    for r in resources:  # strong-access spots: a decent spot overall that is also a strong spot FOR this resource
        cand = [n for n in nodes if node_dots(by_node, n) >= GOOD_NODE_DOTS
                and sum(DOTS.get(t.number, 0) for _, t in by_node[n] if t.resource == r) >= STRONG_RES_DOTS]
        cand.sort(key=lambda n: (-node_dots(by_node, n), n))
        taken_n: set = set()
        k = 0
        for n in cand:  # independent spots: two neighbours (the distance rule) are one spot
            if n not in taken_n:
                k += 1
                taken_n |= {n} | adj[n]
        good[r], access[r] = cand, k
    good_nodes = {r: [{"node": n, "dots": node_dots(by_node, n), "desc": desc(n)} for n in good[r]] for r in resources}
    scarcity = dict(access)
    scarce = sorted(r for r, k in scarcity.items() if k <= SCARCE_AT)
    # a greedy setup: every seat takes the best spot left in snake order (the distance rule blocks neighbours)
    taken: set = set()
    blocked: set = set()
    picks: List[Tuple[int, int, float]] = []  # (seat, node, value)
    for seat in SNAKE:
        avail = [n for n in nodes if n not in taken and n not in blocked]
        n = max(avail, key=lambda x: (val[x], -x))
        picks.append((seat, n, val[n]))
        taken.add(n)
        blocked |= adj[n]
    seat_value = [round(sum(v for s, _, v in picks if s == seat), 2) for seat in range(4)]
    captured = [sorted({t.resource for s, n, _ in picks if s == seat for _, t in by_node[n]
                        if t.resource in scarce and n in good.get(t.resource, [])}) for seat in range(4)]
    return {"scarcity": scarcity, "scarce": scarce, "good_nodes": good_nodes, "greedy_seat_value": seat_value,
            "fairness_spread": round(max(seat_value) - min(seat_value), 2),
            "first_seat_edge": round(seat_value[0] - sum(seat_value) / 4, 2), "scarce_captured_by_seat": captured}


# ---------------------------------------------------------------------------------------------------- one finished game
def analyze(state) -> Dict[str, Any]:
    m = state.board.map
    land, by_node, desert = _tiles(m)
    adj = _adjacency(m)
    colours = [c.value for c in state.colors]
    owner: Dict[int, Tuple[str, int]] = {}  # node -> (colour, 1 settlement | 2 city)
    robber = desert
    knights: Counter = Counter()
    army: Optional[str] = None
    f = {c: Counter() for c in colours}
    lists: Dict[str, Dict[str, list]] = {c: defaultdict(list) for c in colours}
    rolls: List[int] = []
    timeline: List[Dict[str, Any]] = []
    turn = 0
    tile_rolled: Counter = Counter()
    tile_blocked: Counter = Counter()
    setup_nodes: List[Tuple[int, str, int]] = []  # (pick 0-7, colour, node)
    setup_picks = 0
    placement: Dict[str, List[Dict[str, Any]]] = {c: [] for c in colours}

    def bvp() -> Dict[str, int]:
        out = {c: 0 for c in colours}
        for c, k in owner.values():
            out[c] += k
        if army:
            out[army] += 2
        return out

    def leader(v: Dict[str, int]) -> Optional[str]:
        top = max(v.values())
        who = [c for c, x in v.items() if x == top]
        return who[0] if len(who) == 1 and top >= 3 else None

    for rec in state.action_records:
        a, t, c = rec.action, rec.action.action_type.value, rec.action.color.value
        if t == "BUILD_SETTLEMENT":
            n = a.value
            if setup_picks < 8:  # the starting settlements: what was on offer, and what was taken
                taken = set(owner)
                blocked = set().union(*(adj[x] for x in taken)) if taken else set()
                avail = [x for x in by_node if x not in taken and x not in blocked]
                best = max(node_value(by_node, x) for x in avail)
                placement[c].append({"pick": setup_picks, "value": node_value(by_node, n), "best_available": best})
                setup_nodes.append((setup_picks, c, n))
                setup_picks += 1
            owner[n] = (c, 1)
        elif t == "BUILD_CITY":
            owner[a.value] = (c, 2)
        elif t == "BUY_DEVELOPMENT_CARD":
            f[c]["dev_bought"] += 1
            f[c]["dev_" + str(rec.result).lower()] += 1
        elif t == "PLAY_KNIGHT_CARD":
            knights[c] += 1
            if knights[c] >= 3 and (army is None or knights[c] > knights[army]) and army != c:
                army = c
        elif t == "DISCARD_RESOURCE":
            f[c]["discarded"] += 1
        elif t == "ROLL":
            s = sum(rec.result)
            rolls.append(s)
            v = bvp()
            lead = leader(v)
            for col in colours:  # expected cards this roll from what each colour owns right now (robber ignored)
                f[col]["expected_cards"] += sum(sum(m.node_production[n].values()) * k for n, (o, k) in owner.items() if o == col)
            if s == 7:
                f[c]["sevens_rolled"] += 1
            else:
                for coord, tile in land.items():
                    if tile.number != s or tile.resource is None:
                        continue
                    tile_rolled[coord] += 1
                    tile_blocked[coord] += coord == robber
                    for n in tile.nodes.values():
                        if n in owner:
                            o, k = owner[n]
                            if coord == robber:
                                f[o]["cards_blocked"] += k
                                if o == lead:
                                    f[o]["leader_blocked"] += k
                            else:
                                f[o]["cards_received"] += k
                                if o == lead:
                                    f[o]["leader_unblocked"] += k
        elif t == "MOVE_ROBBER":
            coord, victim = a.value
            v = bvp()
            lead = leader(v)
            harms: Dict[Any, float] = {}
            for hc, tile in land.items():
                if hc == robber or tile.resource is None:
                    continue
                h = 0.0
                for n in tile.nodes.values():
                    if n in owner and owner[n][0] != c:
                        o, k = owner[n]
                        h += (v[o] ** 2) * DOTS.get(tile.number, 0) * k
                harms[hc] = h
            ranked = sorted(harms.values(), reverse=True)
            chosen = harms.get(coord, 0.0)
            best = ranked[0] if ranked else 0.0
            second = ranked[1] if len(ranked) > 1 else 0.0
            f[c]["robber_moves"] += 1
            if best > 0:
                f[c]["robber_regret"] += (best - chosen) / best  # 0: the best hex, 1: a hex that hurt nobody
                f[c]["robber_best_taken"] += chosen >= best - 1e-9
                f[c]["robber_decisions"] += 1
                if second > 0 and best / second >= 1.5:  # an obvious target: the best hex clearly beats the next
                    f[c]["obvious_targets"] += 1
                    f[c]["obvious_taken"] += chosen >= best - 1e-9
            others = {o: x for o, x in v.items() if o != c}
            if victim is not None:
                vv = victim.value
                f[c]["steals"] += 1
                f[c]["steal_on_leader"] += vv == lead
                f[c]["steal_on_weakest"] += others[vv] == min(others.values()) and list(others.values()).count(others[vv]) == 1
            f[c]["robber_on_leader_hex"] += bool(lead and lead != c and any(owner.get(n, ("", 0))[0] == lead for n in land[coord].nodes.values()))
            f[c]["leader_available"] += bool(lead and lead != c)
            robber = coord
        elif t == "END_TURN":
            turn += 1
            v = bvp()
            srt = sorted(v.values(), reverse=True)
            timeline.append({"turn": turn, "bvp": dict(v), "gap": srt[0] - srt[1], "leader": leader(v)})
    out_c: Dict[str, Dict[str, Any]] = {}
    for c in colours:
        d = dict(f[c])
        d["dice_luck"] = round((d.get("cards_received", 0) + d.get("cards_blocked", 0)) - d.get("expected_cards", 0.0), 3)
        d["robber_exposure"] = d.get("cards_blocked", 0)  # cards lost to the robber: depends on opponents, so exposure, not luck
        # dev luck: victory-point cards pulled minus what the number of cards bought predicts (5 of the 25)
        d["dev_vp_luck"] = round(d.get("dev_victory_point", 0) - d.get("dev_bought", 0) * DECK["VICTORY_POINT"] / 25, 3)
        heat = []  # the colour's hottest hexes (final buildings): how often each was rolled and how often the robber sat on it
        for coord, tile in land.items():
            if tile.resource is None:
                continue
            mult = sum(k for n, (o, k) in owner.items() if o == c and n in tile.nodes.values())
            if mult:
                heat.append({"number": tile.number, "resource": tile.resource, "weight": mult * DOTS.get(tile.number, 0),
                             "rolled": tile_rolled[coord], "blocked": tile_blocked[coord]})
        d["hex_heat"] = sorted(heat, key=lambda h: -h["weight"])[:3]
        d["placement"] = placement[c]
        out_c[c] = d
    n = len(rolls)
    expect = {s: n * (6 - abs(s - 7)) / 36 for s in range(2, 13)}
    chi2 = sum((rolls.count(s) - e) ** 2 / e for s, e in expect.items()) if n else 0.0
    board = board_features(m)
    picked = {n: (i, col) for i, col, n in setup_nodes}
    flags = []
    for res in board["scarce"]:
        spots = []
        for g in board["good_nodes"][res]:
            i, col = picked.get(g["node"], (None, None))
            spots.append({**g, "taken_by": col, "pick": None if i is None else i + 1,
                          "final_owner": owner.get(g["node"], (None, 0))[0]})
        flags.append({"resource": res, "good_spots": len(spots), "independent": board["scarcity"][res], "spots": spots})
    runaway = sum(1 for x in timeline if x["gap"] >= 2 and max(x["bvp"].values()) >= 6)
    return {"colours": out_c, "rolls": n, "roll_chi2": round(chi2, 3), "sevens": rolls.count(7),
            "sevens_expected": round(n / 6, 2), "runaway_turns": runaway, "turns": turn,
            "board": board, "board_flags": flags, "timeline": timeline}
