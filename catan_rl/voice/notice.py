"""Notable facts: what is worth a comment on the board right now, found from PUBLIC state only.

``notable(pub, board)`` -> a list of facts, most remarkable first. Each fact is a dict:
``kind`` (a short slug), ``who`` (colour or None), ``score`` (higher = more worth saying), ``text`` (plain wording,
colours in lower case) and ``data`` (the numbers behind it). Nothing here reads a hand, a hidden dev card or a model:
the same state always gives the same facts (a later chat model sees this list beside the board and picks from it;
a line that cites something not in the list can be checked against it).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from catan_rl.voice.shared import StaticBoard

PIPS = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}  # dots on a number token
HOARD = 8            # cards held: a 7 now makes them discard
BIG_HAND = 6
LEAD_BY = 2          # points ahead of the next player to count as running away with it
NEAR_WIN = 8
ROAD_RACE = 4        # a road this long is a contender for the title (5 takes it)
KNIGHTS_FOR_ARMY = 3
HELD_TURNS = 12     # about three rounds with no dev card played: the cards are probably not knights
HIDDEN_TOP = 8       # visible points + dev cards held: this high and they might be about to win
MAX_VP_CARDS = 5
STRONG, WEAK = 11, 5  # a player's pips across their buildings (a city counts twice)


class DevHistory:
    """How long each player has held dev cards without playing them, from the public counts alone (cards held, cards
    played). ``observe(pub)`` after every action (a replayed game rebuilds it the same way). A card played is taken to
    be the oldest one held, so an age here is a lower bound: the card may have been held longer, never shorter."""

    def __init__(self) -> None:
        self.bought: Dict[str, List[int]] = {}    # colour -> the turn each still-held card was bought, oldest first
        self.last_play: Dict[str, Optional[int]] = {}
        self._held: Dict[str, int] = {}
        self._played: Dict[str, int] = {}

    def observe(self, pub: Dict[str, Any]) -> None:
        turn = int(pub["turn"])
        for c, p in pub["players"].items():
            held, played = int(p["num_dev_cards"]), sum(int(v) for v in p["played_dev"].values())
            dh, dp = held - self._held.get(c, 0), played - self._played.get(c, 0)
            stack = self.bought.setdefault(c, [])
            stack.extend([turn] * max(0, dh + dp))
            for _ in range(min(max(0, dp), len(stack))):
                stack.pop(0)
            if dp > 0:
                self.last_play[c] = turn
            del stack[held:]  # never more cards than are held (a monopoly-style jump in the counts)
            self._held[c], self._played[c] = held, played

    def held_for(self, c: str, turn: int) -> int:
        """Turns since the oldest card ``c`` still holds was bought (0: none held)."""
        s = self.bought.get(c) or []
        return turn - s[0] if s else 0

    def quiet_for(self, c: str, turn: int) -> int:
        """Turns since ``c`` last played a dev card (since it bought its oldest held one if it never has)."""
        lp = self.last_play.get(c)
        s = self.bought.get(c) or []
        return turn - lp if lp is not None else (turn - s[0] if s else 0)


def _fact(kind: str, who: Optional[str], score: float, text: str, **data) -> Dict[str, Any]:
    return {"kind": kind, "who": who, "score": float(score), "text": text, "data": data}


def _nm(c: Optional[str]) -> str:
    return (c or "").lower()


def production(pub: Dict[str, Any], board: StaticBoard) -> Dict[str, Dict[str, Any]]:
    """Per colour: pips (a city counts twice), the numbers its buildings touch and the best (number, resource)."""
    out: Dict[str, Dict[str, Any]] = {c: {"pips": 0, "spots": []} for c in pub["players"]}
    for node, colour, kind in pub["buildings"]:
        w = 2 if kind == "CITY" else 1
        for coord in board.node_tiles.get(node, []):
            t = board.tiles[coord]
            if t["number"]:
                out[colour]["pips"] += w * PIPS[int(t["number"])]
                out[colour]["spots"].append((int(t["number"]), t["resource"], kind, node))
    return out


def notable(pub: Dict[str, Any], board: StaticBoard, history: Optional[DevHistory] = None) -> List[Dict[str, Any]]:
    players = pub["players"]
    order = list(pub["seat_order"])
    facts: List[Dict[str, Any]] = []
    vp = {c: int(players[c]["victory_points"]) for c in order}
    prod = production(pub, board)

    ranked = sorted(order, key=lambda c: (-vp[c], order.index(c)))
    lead, second = ranked[0], ranked[1]
    if vp[lead] > vp[second] and vp[lead] - vp[second] >= LEAD_BY or vp[lead] >= NEAR_WIN:
        tie = [c for c in order if vp[c] == vp[lead]]
        if len(tie) == 1:
            facts.append(_fact("leader", lead, 3 + vp[lead] / 4, f"{_nm(lead)} leads on {vp[lead]}, next is {vp[second]}",
                               vp=vp[lead], next_vp=vp[second]))
    for c in order:
        if vp[c] >= NEAR_WIN:
            facts.append(_fact("near_win", c, 6 + vp[c] - NEAR_WIN, f"{_nm(c)} is on {vp[c]}, close to winning", vp=vp[c]))
    trail = ranked[-1]
    if vp[lead] - vp[trail] >= 3:
        facts.append(_fact("trailing", trail, 1.5, f"{_nm(trail)} is last on {vp[trail]}", vp=vp[trail]))

    for c in order:
        p = players[c]
        n = int(p["num_resources"])
        if n >= HOARD:
            facts.append(_fact("hoarding", c, 2 + (n - HOARD) / 4, f"{_nm(c)} is holding {n} cards (a 7 hurts)", cards=n))
        elif n <= 1 and not pub["is_initial_build_phase"]:
            facts.append(_fact("broke", c, 1, f"{_nm(c)} has {n} cards", cards=n))
        if int(p["num_dev_cards"]) >= 3:
            facts.append(_fact("dev_stash", c, 1.5, f"{_nm(c)} is sitting on {p['num_dev_cards']} dev cards",
                               devs=int(p["num_dev_cards"])))

    for c in order:
        devs = int(players[c]["num_dev_cards"])
        top = min(vp[c] + min(devs, MAX_VP_CARDS), NEAR_WIN + 1)  # 9 at most: on 10 the game is already over
        if devs >= 2 and top >= HIDDEN_TOP and vp[c] < NEAR_WIN:
            held = history.held_for(c, int(pub["turn"])) if history else None
            quiet = history.quiet_for(c, int(pub["turn"])) if history else None
            if history is None or (held >= HELD_TURNS and quiet >= HELD_TURNS):  # (no history: the plain count)
                since = f", no dev card played in {quiet} turns" if history else ""
                facts.append(_fact("hidden_points", c, 3 + (top - HIDDEN_TOP) / 2,
                                   f"{_nm(c)} is on {vp[c]} but holds {devs} dev cards{since}, could be at {top}",
                                   vp=vp[c], devs=devs, top=top, held_turns=held, quiet_turns=quiet))
    for c in order:
        pips, spots = prod[c]["pips"], prod[c]["spots"]
        if pub["is_initial_build_phase"]:
            continue
        if pips >= STRONG and sorted(x["pips"] for x in prod.values())[-2] < pips:  # alone at the top
            facts.append(_fact("strong_income", c, min(2.5, 1.5 + (pips - STRONG) / 12), f"{_nm(c)} has the best numbers ({pips} dots)", pips=pips))
        if pips <= WEAK and sum(1 for b in pub["buildings"] if b[1] == c) >= 2:
            facts.append(_fact("weak_income", c, 1.5, f"{_nm(c)} sits on bad numbers ({pips} dots)", pips=pips))
        seen = set()
        for number, res, kind, node in spots:
            if number in (2, 12) and number not in seen:
                seen.add(number)
                facts.append(_fact("dead_spot", c, 1.2, f"{_nm(c)} built on a {number}", number=number, resource=res, node=node))
            elif number in (6, 8) and kind == "CITY" and (c, number) not in seen:
                seen.add((c, number))
                facts.append(_fact("city_on_hot", c, 1.6, f"{_nm(c)} has a city on a {number} ({res})", number=number, resource=res, node=node))

    # the robber: whose tile it sits on
    rob = pub["robber"]
    if rob in board.tiles and board.tiles[rob]["number"]:
        t = board.tiles[rob]
        owners = board.tile_owners(rob, pub["buildings"])
        if owners:
            facts.append(_fact("robber_on", owners[0] if len(owners) == 1 else None,
                               1 + PIPS[int(t["number"])] / 5,
                               f"the robber is on the {t['number']} ({t['resource']}) next to {' and '.join(_nm(o) for o in owners)}",
                               number=int(t["number"]), resource=t["resource"], owners=owners))

    # titles and the race for them
    for c in order:
        p = players[c]
        length = int(p["longest_road_length"])
        knights = int(p["played_dev"]["KNIGHT"])
        if p["has_road"]:
            facts.append(_fact("longest_road", c, 1.4, f"{_nm(c)} holds longest road ({length})", length=length))
        elif length >= ROAD_RACE:
            facts.append(_fact("road_race", c, 1.2, f"{_nm(c)} has a road of {length}, close to longest road", length=length))
        if p["has_army"]:
            facts.append(_fact("largest_army", c, 1.4, f"{_nm(c)} holds largest army ({knights} knights)", knights=knights))
        elif knights == KNIGHTS_FOR_ARMY - 1:
            facts.append(_fact("army_race", c, 1.0, f"{_nm(c)} has played {knights} knights, one from largest army", knights=knights))

    # city-heavy, boxed in
    for c in order:
        cities = 4 - int(players[c]["cities_available"])
        if cities >= 2 and not pub["is_initial_build_phase"]:
            facts.append(_fact("city_heavy", c, 1.0, f"{_nm(c)} has {cities} cities", cities=cities))

    facts.sort(key=lambda f: (-f["score"], f["kind"], f["who"] or ""))
    return facts


def board_text(pub: Dict[str, Any], board: StaticBoard) -> str:
    """The board as short text for a model: one line per player (points, cards, devs, roads, buildings with their
    numbers), then the robber. Public information only."""
    prod = production(pub, board)
    lines = [f"turn {pub['turn']}, {_nm(pub['current_player'])} to play"]
    for c in pub["seat_order"]:
        p = pub["players"][c]
        mine = [(n, k) for n, col, k in pub["buildings"] if col == c]
        spots = []
        for n, k in mine:
            nums = sorted((int(board.tiles[t]["number"]) for t in board.node_tiles.get(n, []) if board.tiles[t]["number"]), reverse=True)
            res = sorted({board.tiles[t]["resource"] for t in board.node_tiles.get(n, []) if board.tiles[t]["resource"]})
            spots.append(f"{'city' if k == 'CITY' else 'settlement'} {'/'.join(map(str, nums))} ({','.join(res)})")
        tags = [x for x, on in (("longest road", p["has_road"]), ("largest army", p["has_army"])) if on]
        lines.append(f"{_nm(c)}: {p['victory_points']} pts, {p['num_resources']} cards, {p['num_dev_cards']} devs, "
                     f"road {p['longest_road_length']}, {prod[c]['pips']} dots; " + "; ".join(spots) + (f" [{', '.join(tags)}]" if tags else ""))
    rob = pub["robber"]
    t = board.tiles.get(rob)
    if t:
        lines.append(f"robber on {t['number'] or 'desert'} ({t['resource'] or 'desert'})")
    return "\n".join(lines)


def boxed_in(pub: Dict[str, Any], board: StaticBoard, c: str, reach: int = 2) -> bool:
    """``c`` cannot get a new settlement spot within ``reach`` new roads of its network (its only growth left is
    cities and dev cards): empty nodes next to no building, walking along edges no one else's road holds and through
    nodes no one else's building holds."""
    if pub["is_initial_build_phase"] or int(pub["players"][c]["settlements_available"]) <= 0:
        return False
    taken = {n: col for n, col, _ in pub["buildings"]}
    near = set(taken) | {m for n in taken for m in board.adj.get(n, [])}
    used = {frozenset(e): col for e, col in pub["roads"]}
    mine = {x for e, col in pub["roads"] if col == c for x in e} | {n for n, col in taken.items() if col == c}
    seen, frontier = set(mine), set(mine)
    for step in range(reach + 1):
        if any(n not in near for n in frontier if n not in taken):
            return False
        nxt = set()
        for n in frontier:
            for m in board.adj.get(n, []):
                e = frozenset((n, m))
                if m not in seen and used.get(e, c) == c and taken.get(m, c) == c:
                    nxt.add(m)
        seen |= nxt
        frontier = nxt
    return True


def threats(pub: Dict[str, Any], board: StaticBoard, speaker: str,
            ranking: Optional[List[str]] = None, history: Optional[DevHistory] = None) -> List[Dict[str, Any]]:
    """How dangerous each other player looks to ``speaker`` (public state), most dangerous first: a score, the
    reasons to worry and the reasons to worry less. ``ranking``: the speaker's own threat order (its signals), used
    when given so the talk matches how it really plays; the reasons are still computed here."""
    players, prod = pub["players"], production(pub, board)
    out = []
    for c in pub["seat_order"]:
        if c == speaker:
            continue
        p = players[c]
        vp, devs = int(p["victory_points"]), int(p["num_dev_cards"])
        top = vp + min(devs, MAX_VP_CARDS)
        worry, ease, score = [], [], vp + prod[c]["pips"] / 10
        quiet = history.quiet_for(c, int(pub["turn"])) if history else None
        if devs >= 2 and top >= HIDDEN_TOP and vp < NEAR_WIN and (history is None or quiet >= HELD_TURNS):
            worry.append(f"could be at {top} ({vp} + {min(devs, MAX_VP_CARDS)} dev cards"
                         + (f", none played in {quiet} turns)" if history else ")"))
            score += min(devs, MAX_VP_CARDS) * 0.7
        if vp >= NEAR_WIN:
            worry.append(f"already at {vp}")
            score += 3
        if prod[c]["pips"] >= STRONG:
            worry.append("great numbers")
            score += 1
        for key, label in (("has_road", "longest road"), ("has_army", "largest army")):
            if p[key]:
                worry.append(label)
                score += 1
        if int(p["num_resources"]) >= HOARD:
            worry.append(f"sitting on {p['num_resources']} cards")
            score += 0.5
        if boxed_in(pub, board, c):
            ease.append("boxed in")
            score -= 1.5
        if prod[c]["pips"] <= WEAK:
            ease.append("bad numbers")
            score -= 1
        out.append({"who": c, "score": round(score, 2), "worry": worry, "ease": ease, "vp": vp})
    out.sort(key=lambda t: -t["score"])
    if ranking:
        pos = {c: i for i, c in enumerate(ranking)}
        out.sort(key=lambda t: pos.get(t["who"], len(pos)))
    return out


def table_talk(pub: Dict[str, Any], board: StaticBoard, speaker: str,
               ranking: Optional[List[str]] = None, history: Optional[DevHistory] = None) -> List[Dict[str, Any]]:
    """What ``speaker`` would say at the table with its own interest in mind: who to go after and why, who it is
    less worried about and why, and a plea to be left alone when it is behind. Each fact is ``kind``, ``who`` (the
    player it is about), ``text`` (plain wording, "me" is the speaker) and ``why`` (the public reasons)."""
    ts = threats(pub, board, speaker, ranking, history)
    me = int(pub["players"][speaker]["victory_points"])
    out: List[Dict[str, Any]] = []
    if ts:
        t = ts[0]
        why = t["worry"] or [f"ahead of everyone else on {t['vp']}"]
        out.append({"kind": "target", "who": t["who"], "why": why, "text": f"target {_nm(t['who'])}, {', '.join(why)}"})
        for u in ts[1:]:
            if u["ease"]:
                out.append({"kind": "less_worried", "who": u["who"], "why": u["ease"],
                            "text": f"more worried about {_nm(t['who'])} than {_nm(u['who'])} cuz {_nm(u['who'])} is {', '.join(u['ease'])}"})
    if ts and all(me <= x["vp"] for x in ts) and me < ts[0]["vp"]:
        out.append({"kind": "not_me", "who": speaker, "why": [f"last on {me}"], "text": f"dont target me, im only on {me}"})
    elif ts and me > max(x["vp"] for x in ts):
        out.append({"kind": "leading", "who": speaker, "why": [f"ahead on {me}"], "text": f"im ahead on {me} so expect everyone on me"})
    return out
