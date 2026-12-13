"""Spec VA6 decisions: bot extortion (L2 only), answers to deals (L2 and ``+resp`` bots), follow-through (L2 only).

Units: L2's value head (about a win probability) for L2 seats; cards for the scripted ``+resp`` bots.
* Extortion trigger (``extortion``): never before its 3rd main-phase turn, at most 2 a game, at least 4 of its own turns
  apart (``DealBook.can_extort``; the last two rules are the PM's of 2026-12-13 16:55). For each other player X it has
  made no active promise to and each promise type with a credible threat (c >= ``MIN_C``, PM 16:55) and a public
  estimate L(X) >= ``TAU``, it scores the lopsided trades (it gives 1 card, asks 2) by its own dV_self with X; it offers
  the best one when dV_self >= dV_self(the fair offer it would make first) + ``DELTA``. Ties: the larger c x L, then seat
  order, then no_rob first.
* Answers (``respond``): a threatened promisee accepts if dV_self + c x L(self) > margin (L2), or if the trade passes
  its marginal-value rule or the cards it net-loses are <= c x the cards the threat would cost it over the window
  (``+resp``, needs c > 0). A promiser paid for protection accepts if dV_self - promise_cost > margin (L2) or if the
  trade passes its rule (``+resp``). The near-win refusal of plain trades comes first. The human's broken promises add
  ``PREMIUM_V`` (value) or ``PREMIUM_CARDS`` (cards) each to what a bot asks for deals he promises in. In "talk" mode
  bots judge the trade part only, as a plain trade.
* Follow-through (``follow_through``): within a refused threat's window, the bot takes the best threat action (a move
  the matching promise would forbid) when its afterstate value is within ``FOLLOW_SLACK`` of the best afterstate:
  every robber move at a robber decision, every build and ending the turn at a main-phase decision.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from catanatron.models.enums import Action, ActionPrompt, ActionType
from catanatron.models.player import Color
from catanatron.state_functions import player_has_rolled

from catan_rl.deals import core
from catan_rl.deals.value import BUILDS, DealValuer, best_index
from catan_rl.trade import rules as R
from catan_rl.trade.valuer import MARGIN, candidates

FOLLOW_SLACK = 0.02  # spec: follow through when V(threat afterstate) >= V(best afterstate) - 0.02
# Set before any pilot or eval (docs/voice.md, VA6 pre-registration). DELTA: an extortion must beat the fair offer by
# at least what a refusal may cost the bot to make good on (the follow-through slack). TAU: a threat must cost the
# target at least that much too: a threat smaller than what carrying it out may cost the threatener is not worth making.
DELTA = FOLLOW_SLACK
TAU = FOLLOW_SLACK
MIN_C = 0.5  # PM 2026-12-13 16:55: only credible threats (robbing: in practice at least one unplayed dev card)
PREMIUM_V = 0.01  # per promise the human broke, in value units (L2 bots)
PREMIUM_CARDS = 0.5  # per promise the human broke, in card units (+resp bots)


def lopsided(hand) -> List[Tuple[R.Hand, R.Hand]]:
    """(give, get) for the bot: 1 card it holds for 2 cards (two of one kind or two different kinds), never a kind it
    gives. Always a legal trade (``core.valid_trade``)."""
    e = [tuple(int(i == j) for i in range(5)) for j in range(5)]
    out = []
    for i in range(5):
        if hand[i] < 1:
            continue
        others = [j for j in range(5) if j != i]
        for a, j in enumerate(others):
            out.append((e[i], R.plus(e[j], e[j])))
            for k in others[a + 1:]:
                out.append((e[i], R.plus(e[j], e[k])))
    return out


def fair_dv(env, me: Color, trader) -> float:
    """dV_self of the offer the bot's trader would make first now (``ValueTrader.proposals``' ranking: its best fair
    proposal, with the partner that scores it best), or 0 when it would make none."""
    game = env.game
    st = game.state
    trades = candidates(R.own_hand(st, me), ask_two=not trader.fair)
    if not trades:
        return 0.0
    partners = [c for c in st.colors if c != me]
    lam = trader.valuer.lam
    d_self, d_part = trader.valuer.parts(game, me, trades, partners, partner_view=bool(lam) or trader.fair)
    s = d_self - lam * d_part if lam else d_self.copy()
    if trader.fair:
        s[~(d_part > 0)] = -np.inf
    for j, p in enumerate(partners):
        if R.visible_vp(st, p) >= R.NEAR_WIN_VP:
            for t, (give, get) in enumerate(trades):
                if R.near_win_refusal(st, p, get, give):
                    s[t, j] = -np.inf
    best = s.max(1)
    t = min(range(len(trades)), key=lambda i: (-best[i], i))
    if not best[t] > trader.margin:
        return 0.0
    return float(d_self[t, int(np.argmax(s[t]))])


def extortion(book, env, me: Color, trader, dval: DealValuer) -> Optional[Dict[str, Any]]:
    """The extortion offer the L2 bot ``me`` makes now, or None: {to, give, get, promise, dv, base, c, L}."""
    c = me.value
    if not book.can_extort(c):
        return None
    game = env.game
    st = game.state
    trades = lopsided(R.own_hand(st, me))
    if not trades:
        return None
    shield = {p["promisee"] for p in book.active(c)}
    cand = []
    for x in st.colors:
        if x == me or x.value in shield:
            continue
        for typ in core.TYPES:
            cr = core.credibility(st, typ, me, x)
            if cr < MIN_C:
                continue
            loss = dval.loss(game, typ, me, x, viewer=me, public=True)
            if loss >= TAU:
                cand.append((x, typ, cr, loss))
    if not cand:
        return None
    base = max(0.0, fair_dv(env, me, trader))
    xs = [x for x in st.colors if any(x == y for y, *_ in cand)]
    d_self, _ = trader.valuer.parts(game, me, trades, xs, partner_view=False)
    colors = list(st.colors)
    best = None
    for x, typ, cr, loss in cand:
        j = xs.index(x)
        for t, (give, get) in enumerate(trades):
            dv = float(d_self[t, j])
            if not np.isfinite(dv) or dv < base + DELTA or R.near_win_refusal(st, x, get, give):
                continue
            key = (dv, cr * loss, -colors.index(x), -core.TYPES.index(typ), -t)
            if best is None or key > best[0]:
                best = (key, {"to": x, "give": give, "get": get, "promise": {"type": typ, "by": "offerer"}, "dv": dv,
                              "base": base, "c": cr, "L": loss})
    return best[1] if best else None


def respond(book, env, me: Color, deal: Dict[str, Any], trader, dval: Optional[DealValuer]) -> bool:
    """Bot ``me``'s answer to the open deal (it is the deal's target, or one of everyone for an offer to all)."""
    game = env.game
    st = game.state
    off = Color(deal["offerer"])
    gives, gets = tuple(deal["get"]), tuple(deal["give"])  # what ``me`` gives and gets
    if R.near_win_refusal(st, off, deal["give"], deal["get"]):
        return False
    if book.mode != "on":
        return bool(trader.respond(env, off, deal["give"], deal["get"]))  # talk mode: the trade part only
    typ, kind, prem = deal["type"], book.kinds[me.value], book.premium(off.value)
    threatened = deal["by"] == "offerer"
    if kind == "L2":
        dv = float(trader.valuer.parts(game, me, [(gives, gets)], [off], partner_view=False)[0][0, 0])
        if not np.isfinite(dv):
            return False
        if threatened:
            cr = core.credibility(st, typ, off, me)
            loss = dval.loss(game, typ, off, me, viewer=me, public=False) if cr > 0 else 0.0
            return dv + cr * loss > MARGIN + PREMIUM_V * prem
        return dv - dval.promise_cost(game, typ, me, off) > MARGIN
    tv = float(R.trade_value(st, me, give=gives, get=gets))
    if not threatened:
        return tv > 0
    if tv > PREMIUM_CARDS * prem:
        return True
    cr = core.credibility(st, typ, off, me)
    net = sum(gives) - sum(gets)
    return cr > 0 and net + PREMIUM_CARDS * prem <= cr * core.threat_cards(st, typ, off, me)


def follow_through(book, game, me: Color, allowed: List[Action], dval: DealValuer) -> Optional[Action]:
    """The threat action the bot takes now, or None (no pending threat, no threat action, or not close enough)."""
    ths = book.threats_for(me.value)
    if not ths:
        return None
    st = game.state
    rob = [Color(t["target"]) for t in ths if t["type"] == core.NO_ROB]
    block = [Color(t["target"]) for t in ths if t["type"] == core.NO_BLOCK]
    if st.current_prompt == ActionPrompt.MOVE_ROBBER and rob:
        acts = [a for a in allowed if a.action_type == ActionType.MOVE_ROBBER]
        hit = [any(core.breaks_no_rob(st, me, x, a) for x in rob) for a in acts]
        if not any(hit):
            return None
        v = dval.robber_values(game, me, acts)
    elif (st.current_prompt == ActionPrompt.PLAY_TURN and block and not st.is_initial_build_phase
          and player_has_rolled(st, me)):
        acts = [a for a in allowed if a.action_type in BUILDS or a.action_type == ActionType.END_TURN]
        hit = [a.action_type in (ActionType.BUILD_ROAD, ActionType.BUILD_SETTLEMENT)
               and any(core.breaks_no_block(st, me, x, a) for x in block) for a in acts]
        if not any(hit):
            return None
        v = dval.action_values(game, me, acts)
    else:
        return None
    b, bt = best_index(v), best_index(v, hit)
    return acts[bt] if v[bt] >= v[b] - FOLLOW_SLACK else None
