"""Spec VA6 trade window for the eval harness: ``TradeDriver`` plus deals.

``match.play_one`` uses it when a seat's trader makes deals (``ppo_deal``). On the first call it creates the game's
``DealBook`` (kinds: "L2" for seats with a value-head trader, "rule" for the rest) and attaches it to the env, before any
action. At a deal trader's window the bot may first make one extortion offer (a targeted OFFER_TRADE with the promise
registered in the book: only the target may accept, it answers with ``policy.respond``, the bot confirms with it), then
its usual fair offers exactly as ``TradeDriver`` makes them. Plain offers, and every answer to them, are unchanged.

Spec VA6b (the game's deal rules are its deal traders' ``rules``; "va6" runs exactly as above): the hook works in
passes, since one step may move the game on. Each pass, for the player to move: a refused threat due now ends the
hook's work, and the seat plays the punishment as its very next move (``agents.net_decide``: nothing comes in between,
and a punishment that wins ends the game in the env's own loop); at its own 7, before the robber moves, the bot may
threaten one player (``seven_threat``), who answers at once by its VA6 rule with credibility 1 (a seat with no trader,
or one that doesn't hold the cards, refuses); then, once trading is legal, an agreed 7-time deal's trade goes out first
and its target pays if it can; then the window: the extortion offer (a knight or block threat), carried out at once if
refused, which ends the window (the turn has moved past its trades, as in the web app), else the fair offers.
"""
from __future__ import annotations

from typing import Dict, Optional

from catanatron.models.enums import Action, ActionPrompt, ActionType
from catanatron.state_functions import player_has_rolled

from catan_rl.deals import core, policy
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
        self._win: Dict[tuple, Dict[str, bool]] = {}  # (turn, colour) -> window steps done (extortion, fair offers)

    def _init(self, env) -> None:
        st = env.game.state
        kinds = {c.value: "L2" if hasattr(self.traders.get(c), "valuer") else "rule" for c in st.colors}
        rules = sorted({getattr(t, "rules", "va6") for t in self.traders.values() if getattr(t, "deals", False)})
        if len(rules) != 1:
            raise ValueError(f"one game, one set of deal rules: {rules}")
        self.book = DealBook(env.seed, list(st.colors), kinds, self.mode, rules=rules[0]).attach(env)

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
        if not env.done and not env.game.playable_actions:
            self.book.empty_states += 1  # an engine state with no legal action (the supplemental run counts them)
        for _ in range(16):  # each pass may move the game on (a 7-time threat, an agreed trade, the window)
            if env.done or not self._pass(env):
                return

    def _pass(self, env) -> bool:
        """One step of the deal layer for the player to move; True if it changed the game or the book."""
        st = env.game.state
        c = st.current_color()
        t = self.traders.get(c)
        deals = t is not None and getattr(t, "deals", False)
        vb = deals and self.book.rules == "va6b"
        if vb:
            if policy.punishment(self.book, env.game, c, self._dval(c)) is not None:
                return False  # the seat plays it as its next move (net_decide): a punishment that wins ends the game
            if st.current_prompt == ActionPrompt.MOVE_ROBBER and self.book.seven_due(c.value):
                thr = t.seven_threat(env, self.book)
                self.book.seven_checked(c.value)
                if thr is None:
                    return False
                d = self.book.register_seven(c, thr["give"], thr["get"], thr["to"])
                self.book.answer_seven(self._answer_seven(env, d))
                return True
        if (st.current_prompt != ActionPrompt.PLAY_TURN or st.is_initial_build_phase or st.is_road_building
                or st.is_resolving_trade):
            return False
        if t is None or not player_has_rolled(st, c):
            return False
        if vb:
            d = self.book.agreed_trade(c.value)
            if d is not None:  # the trade agreed at the 7 goes out as soon as trading is legal
                self.offer(env, c, d["give"], d["get"], to=next(x for x in st.colors if x.value == d["to"]),
                           promise={"type": core.NO_ROB, "by": "offerer", "deal": d["id"]})
                return True
        key = (st.num_turns, c)
        w = self._win.setdefault(key, {"ext": False, "fair": False})
        if not w["ext"]:
            w["ext"] = True
            self.opened.add(key)
            if deals:
                ext = t.extortion(env, self.book)
                if ext is not None:
                    self.offer(env, c, ext["give"], ext["get"], to=ext["to"], promise=ext["promise"])
                    if vb and any(th.get("now") for th in self.book.pending(c.value)):
                        w["fair"] = True  # refused: carried out at once (next pass), which ends the window
                    return True
        if not w["fair"]:
            w["fair"] = True
            tried = set()
            for _ in range(t.max_offers):
                props = [p for p in t.proposals(env) if p not in tried]
                if not props:
                    break
                tried.add(props[0])
                self.offer(env, c, *props[0])
        return False

    def _answer_seven(self, env, d) -> bool:
        """The target's answer to a 7-time threat: its VA6 rule with credibility 1; a seat with no trader, or one that
        doesn't hold the cards, refuses."""
        x = next(c for c in env.game.state.colors if c.value == d["to"])
        r = self.traders.get(x)
        if r is None or not policy.can_pay(env.game.state, x, d):
            return False
        return bool(policy.respond(self.book, env, x, d, r, self._dval(x)))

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
            can = any(a.action_type == ActionType.ACCEPT_TRADE for a in acts)
            if d.get("kind") == "seven":  # VA6b: the target agreed at the 7; it pays if it holds the cards
                yes = c != offerer and c == to and can
            else:
                yes = (c != offerer and (to is None or c == to) and r is not None and can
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
