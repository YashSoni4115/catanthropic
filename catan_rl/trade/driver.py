"""Turn-level trade window over the engine's own domestic-trade flow (unpatched fork).

``TradeDriver`` is a ``CatanEnv.pre_decision`` hook. At the first main-phase decision of a turn
after the roll (so before any build), a seat with a trader may make up to ``max_offers`` offers.
Each offer is OFFER_TRADE, then every other seat answers ACCEPT_TRADE / REJECT_TRADE (seats
without a trader always reject), then the offerer CONFIRM_TRADEs one acceptee or CANCEL_TRADEs.

Engine quirks handled here: the engine asks the offerer to answer its own offer when it is not
in seat 0 (it always rejects), and it does not check that the offerer holds the offered cards
(the driver does). Trades reach per-viewer event streams as public Spend/Production events.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from catanatron.models.enums import Action, ActionPrompt, ActionType
from catanatron.state_functions import player_has_rolled

from catan_rl.trade import rules as R


class TradeDriver:
    def __init__(self, traders: Dict[object, object]):
        self.traders = traders  # Color -> trader (proposals, respond, choose, max_offers)
        self.opened = set()
        self.log: List[dict] = []

    def __call__(self, env) -> None:
        st = env.game.state
        if (st.current_prompt != ActionPrompt.PLAY_TURN or st.is_initial_build_phase or st.is_road_building
                or st.is_resolving_trade):
            return
        c = st.current_color()
        t = self.traders.get(c)
        if t is None or not player_has_rolled(st, c) or (st.num_turns, c) in self.opened:
            return
        self.opened.add((st.num_turns, c))
        tried = set()
        for _ in range(t.max_offers):
            props = [p for p in t.proposals(env) if p not in tried]
            if not props:
                return
            tried.add(props[0])
            self.offer(env, c, *props[0])

    def offer(self, env, offerer, give, get) -> Optional[object]:
        """Run one offer through the engine; returns the partner if the trade was executed."""
        st = env.game.state
        give, get = tuple(int(x) for x in give), tuple(int(x) for x in get)
        if any(g > h for g, h in zip(give, R.own_hand(st, offerer))):
            raise ValueError(f"{offerer} offered cards it does not hold: {give}")
        env._apply(Action(offerer, ActionType.OFFER_TRADE, give + get))
        accepted: List[object] = []
        while st.current_prompt == ActionPrompt.DECIDE_TRADE:
            c = st.current_color()
            acts = env.game.playable_actions
            r = self.traders.get(c)
            yes = (c != offerer and r is not None and any(a.action_type == ActionType.ACCEPT_TRADE for a in acts)
                   and r.respond(env, offerer, give, get))
            want = ActionType.ACCEPT_TRADE if yes else ActionType.REJECT_TRADE
            env._apply(next(a for a in acts if a.action_type == want))
            if yes:
                accepted.append(c)
        partner = None
        if st.current_prompt == ActionPrompt.DECIDE_ACCEPTEES:
            acts = env.game.playable_actions
            options = [a.value[10] for a in acts if a.action_type == ActionType.CONFIRM_TRADE]
            partner = self.traders[offerer].choose(env, options, give, get)
            pick = next(a for a in acts if (a.action_type == ActionType.CONFIRM_TRADE and a.value[10] == partner)
                        or (partner is None and a.action_type == ActionType.CANCEL_TRADE))
            env._apply(pick)
        self.log.append({"turn": st.num_turns, "offerer": offerer.value, "give": give, "get": get,
                         "accepted": [c.value for c in accepted], "partner": partner.value if partner else None})
        return partner

    def summary(self, slot_of: Dict[object, int]) -> dict:
        """Per-slot counts for match results (JSON-safe)."""
        by = {c.value: s for c, s in slot_of.items()}
        offers = [0] * 4
        accepts = [0] * 4
        for e in self.log:
            offers[by[e["offerer"]]] += 1
            for c in e["accepted"]:
                accepts[by[c]] += 1
        executed: List[Tuple[int, int, list, list]] = [
            (by[e["offerer"]], by[e["partner"]], list(e["give"]), list(e["get"])) for e in self.log if e["partner"]]
        return {"offers": offers, "accepts": accepts, "offers_accepted": [
            sum(1 for e in self.log if by[e["offerer"]] == s and e["accepted"]) for s in range(4)],
            "executed": executed}
