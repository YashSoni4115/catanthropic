"""Spec VA6 trade window for the eval harness: ``TradeDriver`` plus deals.

``match.play_one`` uses it when a seat's trader makes deals (``ppo_deal``). On the first call it creates the game's
``DealBook`` (kinds: "L2" for seats with a value-head trader, "rule" for the rest) and attaches it to the env, before any
action. At a deal trader's window the bot may first make one extortion offer (a targeted OFFER_TRADE with the promise
registered in the book: only the target may accept, it answers with ``policy.respond``, the bot confirms with it), then
its usual fair offers exactly as ``TradeDriver`` makes them. Plain offers, and every answer to them, are unchanged.
"""
from __future__ import annotations

from typing import Dict, Optional

from catanatron.models.enums import Action, ActionPrompt, ActionType
from catanatron.state_functions import player_has_rolled

from catan_rl.deals import policy
from catan_rl.deals.book import DealBook
from catan_rl.deals.value import DealValuer
from catan_rl.trade import rules as R
from catan_rl.trade.driver import TradeDriver


class DealDriver(TradeDriver):
    def __init__(self, traders: Dict[object, object], mode: str = "on"):
        super().__init__(traders)
        self.mode = mode
        self.book: Optional[DealBook] = None
        self._dvals: Dict[object, DealValuer] = {}

    def _init(self, env) -> None:
        st = env.game.state
        kinds = {c.value: "L2" if hasattr(self.traders.get(c), "valuer") else "rule" for c in st.colors}
        self.book = DealBook(env.seed, list(st.colors), kinds, self.mode).attach(env)

    def _dval(self, c) -> Optional[DealValuer]:
        t = self.traders.get(c)
        if t is None or not hasattr(t, "valuer"):
            return None
        if c not in self._dvals:
            self._dvals[c] = getattr(t, "dval", None) or DealValuer(t.valuer)
        return self._dvals[c]

    def __call__(self, env) -> None:
        if self.book is None:
            self._init(env)
        st = env.game.state
        if not env.done and not env.game.playable_actions:
            self.book.empty_states += 1  # an engine state with no legal action (the supplemental run counts them)
        if (st.current_prompt != ActionPrompt.PLAY_TURN or st.is_initial_build_phase or st.is_road_building
                or st.is_resolving_trade):
            return
        c = st.current_color()
        t = self.traders.get(c)
        if t is None or not player_has_rolled(st, c) or (st.num_turns, c) in self.opened:
            return
        self.opened.add((st.num_turns, c))
        if getattr(t, "deals", False):
            ext = t.extortion(env, self.book)
            if ext is not None:
                self.offer(env, c, ext["give"], ext["get"], to=ext["to"], promise=ext["promise"])
        tried = set()
        for _ in range(t.max_offers):
            props = [p for p in t.proposals(env) if p not in tried]
            if not props:
                return
            tried.add(props[0])
            self.offer(env, c, *props[0])

    def offer(self, env, offerer, give, get, to=None, promise=None) -> Optional[object]:
        if promise is None:
            return super().offer(env, offerer, give, get)
        st = env.game.state
        give, get = tuple(int(x) for x in give), tuple(int(x) for x in get)
        if any(g > h for g, h in zip(give, R.own_hand(st, offerer))):
            raise ValueError(f"{offerer} offered cards it does not hold: {give}")
        d = self.book.register_offer(offerer, give, get, to, promise)
        env._apply(Action(offerer, ActionType.OFFER_TRADE, give + get))
        accepted = []
        while st.current_prompt == ActionPrompt.DECIDE_TRADE:
            c = st.current_color()
            acts = env.game.playable_actions
            r = self.traders.get(c)
            yes = (c != offerer and (to is None or c == to) and r is not None
                   and any(a.action_type == ActionType.ACCEPT_TRADE for a in acts)
                   and policy.respond(self.book, env, c, d, r, self._dval(c)))
            want = ActionType.ACCEPT_TRADE if yes else ActionType.REJECT_TRADE
            env._apply(next(a for a in acts if a.action_type == want))
            if yes:
                accepted.append(c)
        partner = None
        if st.current_prompt == ActionPrompt.DECIDE_ACCEPTEES:
            acts = env.game.playable_actions
            options = [a.value[10] for a in acts if a.action_type == ActionType.CONFIRM_TRADE]
            partner = to if to in options else None
            pick = next(a for a in acts if (a.action_type == ActionType.CONFIRM_TRADE and a.value[10] == partner)
                        or (partner is None and a.action_type == ActionType.CANCEL_TRADE))
            env._apply(pick)
        self.log.append({"turn": st.num_turns, "offerer": offerer.value, "give": give, "get": get,
                         "accepted": [c.value for c in accepted], "partner": partner.value if partner else None,
                         "deal": d["id"]})
        return partner

    def summary(self, slot_of: Dict[object, int]) -> dict:
        out = super().summary(slot_of)
        if self.book is not None:
            by = {c.value: s for c, s in slot_of.items()}
            deals = {}
            for k, v in self.book.stats().items():
                if isinstance(v, dict):
                    row = [0] * 4
                    for c, n in v.items():
                        row[by[c]] += int(n)
                    deals[k] = row
                else:
                    deals[k] = v
            out["deals"] = deals
        return out
