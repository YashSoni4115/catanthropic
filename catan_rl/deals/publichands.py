"""What anyone at the table can guess about a player's hand: the belief tracker fed only public events.

Used so a bot's threat asks for cards the target plausibly holds (a 7-time threat for 2 bricks from a player who has none is a
bad threat and a bad experience). Non-peeking: it never reads a hand. Production, spends, trades, discards (the log names each discarded card) and
steals (card hidden) come from the same event stream the voice uses, and each player's total card count (public) reconciles it.
Every colour is estimated the same way; the human is just one of the colours.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

from catan_rl.belief import events as ev
from catan_rl.belief.tracker import ResourceBeliefTrackerV1

# our hand order (WOOD, BRICK, SHEEP, WHEAT, ORE) -> the tracker's order (BRICK, WOOL, ORE, GRAIN, LUMBER)
TO_TRACKER = (4, 0, 1, 3, 2)
HOLD_MIN = 0.8  # a threat may ask only for cards the target holds with at least this probability, as far as anyone can tell


class PublicHands:
    def __init__(self, colors: Sequence[str]) -> None:
        self.colors = list(colors)
        self.t = ResourceBeliefTrackerV1(strict=False)
        for c in self.colors:
            self.t.initialize_player(c, 0)
        self.broken = False

    def observe(self, events: Iterable[object], totals: Dict[str, int]) -> None:
        """One action's events as the human saw them, reduced to what a third party knows, then the public card totals."""
        if self.broken:
            return
        try:
            for e in events:
                if isinstance(e, ev.StealEvent):
                    e = ev.StealEvent(e.thief, e.victim, None)  # which card is hidden from a third party
                self.t.apply(e)
            for c, n in totals.items():
                self.t.reconcile_public_totals(c, int(n))
        except Exception:  # noqa: BLE001 - an estimate only: if it ever breaks, fall back to "unknown" (no filter), never stop the game
            self.broken = True

    def p_hold(self, color: str, need: Sequence[int]) -> float:
        """Probability ``color`` holds at least ``need`` (our hand order), given only public information; 1.0 when unknown."""
        if self.broken or color not in self.t.players:
            return 1.0
        want = [0] * 5
        for i, n in enumerate(need):
            want[TO_TRACKER[i]] = int(n)
        return float(sum(p for h, p in self.t.players[color].pmf.items() if all(h[k] >= want[k] for k in range(5))))
