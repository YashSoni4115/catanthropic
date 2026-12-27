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

Spec VA6b (``book.rules == "va6b"``; the VA6 rules above are unchanged): threats that mean something.
* Leverage now, not odds: a robber threat needs a knight the bot may play now (``PLAY_KNIGHT_CARD`` is legal) or its
  own 7 (``seven_threat``, at its robber move after the 7 and any discards); a block threat needs a blocking road or
  settlement it can build now with its own cards. In each case the punishing move must be legal now and break none of
  the bot's binding promises (``rob_action``, ``blocking_builds``). Credibility is 1. Targets, the lopsided trades,
  ``DELTA``, ``TAU``, the caps and the tie order are VA6's.
* Answers: VA6's rules with the deal's credibility (1). A 7-time threat's target answers before the robber moves; it
  can accept only if it holds the cards (``can_pay``).
* Certain follow-through (``punishment``): a refused threat is carried out at once: the robber on the target's best
  tile it may use, stealing from the target (a knight is played first for a knight threat), or the best blocking build
  by the bot's own afterstate value.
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
SEVEN, KNIGHT, BLOCK = "seven", "knight", "block"  # VA6b: what a threat stands on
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


def extortion(book, env, me: Color, trader, dval: DealValuer, plausible=None) -> Optional[Dict[str, Any]]:
    """The extortion offer the L2 bot ``me`` makes now, or None: {to, give, get, promise, dv, base, c, L, kind}."""
    c = me.value
    if not book.can_extort(c):
        return None
    game = env.game
    st = game.state
    trades = lopsided(R.own_hand(st, me))
    if not trades:
        return None
    shield = {p["promisee"] for p in book.active(c)}
    vb = book.rules == "va6b"
    cand = []
    for x in st.colors:
        if x == me or x.value in shield:
            continue
        for typ in core.TYPES:
            if vb:  # VA6b: only what it can do at once
                kind = leverage(book, game, me, x, typ)
                if kind is None:
                    continue
                cr = 1.0
            else:
                kind = None
                cr = core.credibility(st, typ, me, x)
                if cr < MIN_C:
                    continue
            loss = dval.loss(game, typ, me, x, viewer=me, public=True)
            if loss >= TAU:
                cand.append((x, typ, cr, loss, kind))
    return _pick(env, me, trader, trades, cand, plausible)


def _pick(env, me: Color, trader, trades, cand, plausible=None) -> Optional[Dict[str, Any]]:
    """The best lopsided trade among the candidate (target, type, c, L, kind) threats: its dV_self must beat the fair
    offer by ``DELTA``; ties by c x L, then seat order, then no_rob first, then trade order. ``plausible(target, get)`` (web
    games: the public estimate of the target's hand) drops an ask the target probably cannot pay; None keeps every trade."""
    if not cand:
        return None
    game = env.game
    st = game.state
    base = max(0.0, fair_dv(env, me, trader))
    xs = [x for x in st.colors if any(x == y for y, *_ in cand)]
    d_self, _ = trader.valuer.parts(game, me, trades, xs, partner_view=False)
    colors = list(st.colors)
    best = None
    for x, typ, cr, loss, kind in cand:
        j = xs.index(x)
        for t, (give, get) in enumerate(trades):
            dv = float(d_self[t, j])
            if not np.isfinite(dv) or dv < base + DELTA or R.near_win_refusal(st, x, get, give):
                continue
            if plausible is not None and not plausible(x, get):
                continue
            key = (dv, cr * loss, -colors.index(x), -core.TYPES.index(typ), -t)
            if best is None or key > best[0]:
                promise = {"type": typ, "by": "offerer"}
                if kind in (KNIGHT, BLOCK):
                    promise["kind"] = kind
                best = (key, {"to": x, "give": give, "get": get, "promise": promise, "dv": dv,
                              "base": base, "c": cr, "L": loss, "kind": kind})
    return best[1] if best else None


# ---------------------------------------------------------------------------- VA6b: leverage and punishment
def rob_action(book, state, me: Color, target: Color) -> Optional[Action]:
    """The punishing robber move: the target's best-producing tile (``core.rob_tile``'s order) the robber may go to
    without breaking one of ``me``'s binding promises, stealing from the target; None if there is none or the target
    holds no card (no steal is legal then)."""
    if target == me or R.card_count(state, target) < 1:
        return None
    b = state.board
    tiles = sorted(((core.tile_production(state, target, coord), -tile.id, coord)
                    for coord, tile in b.map.land_tiles.items()
                    if coord != b.robber_coordinate and target in core.tile_owners(state, coord)), reverse=True)
    keeps = book._keeps(me.value) if book is not None else []
    for _, _, coord in tiles:
        a = Action(me, ActionType.MOVE_ROBBER, (coord, target))
        if not any(core.breaks(state, typ, me, Color(who), a) for typ, who in keeps):
            return a
    return None


def knight_now(game, me: Color) -> bool:
    """``me`` may play a knight now (one it held at the start of its turn, no dev card played this turn)."""
    return any(a.action_type == ActionType.PLAY_KNIGHT_CARD and a.color == me for a in game.playable_actions)


def blocking_builds(book, game, me: Color, target: Color) -> List[Action]:
    """Roads and settlements ``me`` can build now (legal, its own cards) that shrink R1(target), breaking none of its
    binding promises."""
    st = game.state
    acts = [a for a in game.playable_actions if a.color == me
            and a.action_type in (ActionType.BUILD_ROAD, ActionType.BUILD_SETTLEMENT)
            and core.breaks_no_block(st, me, target, a)]
    return book._allowed(game, me, acts) if book is not None else acts


def leverage(book, game, me: Color, target: Color, typ: str) -> Optional[str]:
    """What a VA6b threat of type ``typ`` against ``target`` would stand on now at ``me``'s trade window: "knight" (a
    playable knight and a legal punishing robber move) or "block" (a blocking piece it can build now), else None."""
    if typ == core.NO_ROB:
        return KNIGHT if knight_now(game, me) and rob_action(book, game.state, me, target) is not None else None
    return BLOCK if blocking_builds(book, game, me, target) else None


def seven_threat(book, env, me: Color, trader, dval: DealValuer, plausible=None) -> Optional[Dict[str, Any]]:
    """VA6b: the threat L2 bot ``me`` makes at its own 7 (its robber move, after any discards), or None: a lopsided
    trade with one player, or the robber goes on that player. Same targets, trades, rules and caps as ``extortion``,
    credibility 1, and only against a player the punishing robber move can reach."""
    c = me.value
    game = env.game
    st = game.state
    if (book.rules != "va6b" or not book.seven_open(c) or not book.can_extort(c)
            or st.current_prompt != ActionPrompt.MOVE_ROBBER or st.current_color() != me):
        return None
    trades = lopsided(R.own_hand(st, me))
    if not trades:
        return None
    shield = {p["promisee"] for p in book.active(c)}
    legal = set(a for a in game.playable_actions if a.action_type == ActionType.MOVE_ROBBER)
    cand = []
    for x in st.colors:
        if x == me or x.value in shield:
            continue
        a = rob_action(book, st, me, x)
        if a is None or a not in legal:
            continue
        loss = dval.loss(game, core.NO_ROB, me, x, viewer=me, public=True)
        if loss >= TAU:
            cand.append((x, core.NO_ROB, 1.0, loss, SEVEN))
    return _pick(env, me, trader, trades, cand, plausible)


def can_pay(state, target: Color, deal: Dict[str, Any]) -> bool:
    """``target`` holds what a deal asks of it (it gives the offerer's ``get``)."""
    return all(h >= n for h, n in zip(R.own_hand(state, target), deal["get"]))


def punishment(book, game, me: Color, dval: DealValuer) -> Optional[Action]:
    """VA6b: the next action of ``me``'s refused threat, carried out at once (None if it has none pending now)."""
    if book is None or book.rules != "va6b" or book.mode != "on":
        return None
    st = game.state
    if st.current_color() != me:
        return None
    for th in book.pending(me.value):
        if not th.get("now"):
            continue
        x = Color(th["target"])
        if st.current_prompt == ActionPrompt.MOVE_ROBBER and th["kind"] in (SEVEN, KNIGHT):
            legal = [a for a in game.playable_actions if a.action_type == ActionType.MOVE_ROBBER]
            a = rob_action(book, st, me, x)
            return a if a is not None and a in legal else None  # checked before the threat; else it shows as missed
        if (st.current_prompt == ActionPrompt.PLAY_TURN and not st.is_resolving_trade
                and not st.is_initial_build_phase):
            if th["kind"] == KNIGHT:
                return next((a for a in game.playable_actions if a.action_type == ActionType.PLAY_KNIGHT_CARD), None)
            if th["kind"] == BLOCK:
                opts = blocking_builds(book, game, me, x)
                if opts:
                    return opts[best_index(dval.action_values(game, me, opts))]
    return None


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
            cr = deal["c"] if deal.get("c") is not None else core.credibility(st, typ, off, me)
            loss = dval.loss(game, typ, off, me, viewer=me, public=False) if cr > 0 else 0.0
            return dv + cr * loss > MARGIN + PREMIUM_V * prem
        return dv - dval.promise_cost(game, typ, me, off) > MARGIN
    tv = float(R.trade_value(st, me, give=gives, get=gets))
    if not threatened:
        return tv > 0
    if tv > PREMIUM_CARDS * prem:
        return True
    cr = deal["c"] if deal.get("c") is not None else core.credibility(st, typ, off, me)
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
