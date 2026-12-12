"""Model signals (Spec VA4): what each bot's own playing model thinks, read-only, used only for its talk.

For an L2 bot (V is L2's value head, about a win probability):
  * ``own``: V on the bot's own per-viewer features (``winprob.features.public_features(game, bot)``: the public
    state plus its own hand and dev cards, its own information);
  * ``threat``: for every other player p, V on p's PUBLIC view: ``public_features(game, p)`` with p's hand and dev
    columns overwritten by public estimates (``trade.rules.public_estimate`` / ``dev_estimate``), the trade valuer's
    partner-view machinery, so no true identity of p's cards is read. Its ranking (biggest first) is the bot's own
    view of who is winning;
  * ``marginal``: V with one more card of a resource in the bot's hand, minus ``own``. ``needs`` are the (at most
    2) resources with the largest positive marginal value; ``number`` is the dice number whose production helps
    most (the bot's own buildings on that number, a city counting twice, weighted by those marginal values; the
    robber's tile produces nothing). ``decoy`` is the number a bluffing bot asks for instead: the likeliest roll
    (most pips) that does it no good (nothing of its own on it), else the one that helps least.
Other bots use public heuristics: visible VP and card counts for odds and threats, the bot's own hand for needs.
Signals are deterministic (no RNG; ties break in seat order, then resource order). Nothing reads another player's
hidden cards (the leak test redeals them). Only the voice reads signals; no agent, trader or env does.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
from catanatron.models.player import Color

from catan_rl.trade import rules as R

RES = ("wood", "brick", "sheep", "wheat", "ore")  # catanatron RESOURCES order
_CAT = ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")


def pips(n: Optional[int]) -> int:
    return 0 if n is None else 6 - abs(7 - n)


@dataclass(frozen=True)
class Signals:
    own: float
    threat: Tuple[Tuple[str, float], ...]  # (colour, odds) for every other player, in seat order
    needs: Tuple[str, ...]  # 0-2 resources, most wanted first
    number: Optional[int]  # the dice number that would help most
    marginal: Tuple[float, ...]  # per resource (RES order)
    source: str  # "l2" or "public"
    decoy: Optional[int] = None  # a number that does not help (a bluffing roll plea)

    @property
    def ranking(self) -> Tuple[str, ...]:
        """Other players, biggest threat first (ties: seat order)."""
        idx = sorted(range(len(self.threat)), key=lambda i: (-self.threat[i][1], i))
        return tuple(self.threat[i][0] for i in idx)

    @property
    def top(self) -> Optional[str]:
        return self.ranking[0] if self.threat else None

    def odds_of(self, colour: str) -> float:
        return next(v for c, v in self.threat if c == colour)

    def is_top_threat(self) -> bool:
        """The bot thinks it is the biggest threat itself (its own odds beat its top threat's)."""
        return not self.threat or self.own >= self.odds_of(self.top)

    def rank(self, colour: str) -> int:
        """1 for the bot's top threat; 0 for the bot itself."""
        return self.ranking.index(colour) + 1 if colour in self.ranking else 0

    def to_dict(self) -> Dict[str, object]:
        return {"own": round(self.own, 6), "threat": {c: round(v, 6) for c, v in self.threat},
                "ranking": list(self.ranking), "needs": list(self.needs), "number": self.number,
                "decoy": self.decoy, "source": self.source}


def number_score(state, me: Color, weight: Iterable[float]) -> Dict[int, float]:
    """For each dice number, the bot's production on it (a city counts twice), weighted per resource."""
    w = list(weight)
    robber = state.board.robber_coordinate
    out: Dict[int, float] = {}
    for coord, tile in state.board.map.land_tiles.items():
        if tile.number is None or tile.resource is None or coord == robber:
            continue
        k = sum(2 if b[1] == "CITY" else 1 for node in tile.nodes.values()
                for b in [state.board.buildings.get(node)] if b is not None and b[0] == me)
        if k:
            out[tile.number] = out.get(tile.number, 0.0) + k * w[_CAT.index(tile.resource)]
    return out


def best_number(state, me: Color, weight: Iterable[float]) -> Optional[int]:
    sc = number_score(state, me, [max(x, 0.0) for x in weight])
    best = max(sorted(sc), key=lambda n: (sc[n], pips(n), -n), default=None)
    return best if best is not None and sc[best] > 0 else None


NUMBERS = (6, 8, 5, 9, 4, 10, 3, 11, 2, 12)  # most pips first


def decoy_number(state, me: Color, weight: Iterable[float], number: Optional[int]) -> int:
    sc = number_score(state, me, [max(x, 0.0) for x in weight])
    return min((n for n in NUMBERS if n != number), key=lambda n: (sc.get(n, 0.0) > 0, sc.get(n, 0.0), NUMBERS.index(n)))


def _needs(marg: List[float]) -> Tuple[str, ...]:
    order = sorted(range(5), key=lambda i: (-marg[i], i))
    return tuple(RES[i] for i in order[:2] if marg[i] > 0)


def public_signals(state, colour: str) -> Signals:
    """A non-L2 bot: visible VP plus a tenth of a point per card as everyone's odds; its fewest-held resources as
    its needs (its own hand)."""
    me = Color(colour)
    score = {c: R.visible_vp(state, c) + 0.1 * R.card_count(state, c) for c in state.colors}
    tot = sum(score.values()) or 1.0
    hand = R.own_hand(state, me)
    order = sorted(range(5), key=lambda i: (hand[i], i))
    marg = [0.0] * 5
    marg[order[0]], marg[order[1]] = 1.0, 0.5
    num = best_number(state, me, marg)
    return Signals(own=score[me] / tot, threat=tuple((c.value, score[c] / tot) for c in state.colors if c != me),
                   needs=(RES[order[0]], RES[order[1]]), number=num, marginal=tuple(marg), source="public",
                   decoy=decoy_number(state, me, marg, num))


def l2_signals(game, colours: List[str], values: Callable[[np.ndarray], np.ndarray]) -> Dict[str, Signals]:
    """Signals of the L2 bots ``colours`` in one batched value-head call (``values``: features -> V)."""
    from catan_rl.trade.valuer import HAND_TOTAL, OWN, OWN_DEV
    from catan_rl.winprob.features import public_features
    if not colours:
        return {}
    st = game.state
    views = {c.value: public_features(game, c) for c in st.colors}
    rows: List[np.ndarray] = []
    for colour in colours:
        me = Color(colour)
        x0 = views[colour]
        rows.append(x0)
        for r in range(5):  # one more card of each resource
            x = x0.copy()
            x[OWN[r]] += 1
            x[HAND_TOTAL[0]] += 1
            rows.append(x)
        for p in st.colors:  # the others' public views
            if p == me:
                continue
            xp = views[p.value].copy()
            xp[OWN_DEV] = R.dev_estimate(st, p, me)
            xp[OWN] = R.public_estimate(st, p)
            rows.append(xp)
    v = values(np.stack(rows))
    out: Dict[str, Signals] = {}
    k = 0
    for colour in colours:
        me = Color(colour)
        own = float(v[k])
        marg = [float(v[k + 1 + r] - own) for r in range(5)]
        others = [p for p in st.colors if p != me]
        threat = tuple((p.value, float(v[k + 6 + j])) for j, p in enumerate(others))
        num = best_number(st, me, marg)
        out[colour] = Signals(own=own, threat=threat, needs=_needs(marg), number=num, marginal=tuple(marg), source="l2",
                              decoy=decoy_number(st, me, marg, num))
        k += 6 + len(others)
    return out


class SignalSource:
    """Signals of every bot for the current state, computed together on first use (``kinds``: colour -> seat kind; L2
    seats use ``values``, the others the public heuristic). All L2 bots always go through the value head in one batch,
    so a state's signals are bit-identical whichever bot is asked first (a resumed game matches an uninterrupted one).
    Call ``freeze()`` before the state changes when the old state's signals must stay readable."""

    def __init__(self, game, kinds: Dict[str, str], values: Optional[Callable[[np.ndarray], np.ndarray]]):
        self.game, self.kinds, self.values = game, dict(kinds), values
        self._cache: Dict[str, Signals] = {}

    def get(self, colour: str) -> Signals:
        if not self._cache:
            self.freeze()
        return self._cache[colour]

    def freeze(self) -> "SignalSource":
        if not self._cache:
            l2 = [c for c in self.kinds if self.kinds[c] == "L2" and self.values is not None]
            self._cache.update(l2_signals(self.game, l2, self.values))
            for c in self.kinds:
                if c not in self._cache:
                    self._cache[c] = public_signals(self.game.state, c)
        return self

    def __call__(self, colour: str) -> Signals:
        return self.get(colour)
