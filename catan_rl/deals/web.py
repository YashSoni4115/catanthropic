"""Spec VA6 in the web app: the session's hooks into the deal layer (one ``DealBook`` per game, rebuilt by replay).

Switch: ``CATAN_DEALS`` = ``on`` (deals: bot extortion, answers, promise keeping, follow-through), ``talk`` (typed deals
are trades with the promise kept as talk; bots judge the trade part only and never extort, follow through or keep
promises), or ``off`` (none of the deal code runs: the game is exactly the VA5b game). The web server
(``python -m catan_rl.web.app``) defaults to ``on`` since the VA6 win-rate gate passed (``app.SERVER_DEALS``; its
``--deals`` flag or ``CATAN_DEALS`` override it); a ``GameSession`` made directly (tests, tools) defaults to
``CATAN_DEALS``, else off. A game keeps the mode it was created with (saved with it); games saved before VA6 load with
deals off.

Offer entries with a promise are ``["offer", give5, get5, to, {type, by: offerer | partner}]`` (four elements without
one, as before), so a saved game replays its deals exactly. Nothing here sends a breaker flag or a bluff index to the
browser: the payload has the open deal's terms, the active promises and the public broken-promise counts.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from catanatron.models.enums import ActionPrompt, ActionType
from catanatron.models.player import Color, Player

from catan_rl.deals import agents as DA
from catan_rl.deals import core, policy, publichands, talk
from catan_rl.deals import parse as deal_parse
from catan_rl.deals.book import DealBook
from catan_rl.deals.value import DealValuer
from catan_rl.env.actions import to_index
from catan_rl.trade import rules as TR
from catan_rl.voice import chat_text
from catan_rl.voice import trade_parse as TP
from catan_rl.voice.profile import REPLY_STREAM, voice_rng

MODES = ("on", "talk", "off")
DEFAULT_MODE = "off"  # the library default; the web server's is app.SERVER_DEALS ("on" after the VA6 PASS)
RULES = ("va6", "va6b")
DEFAULT_RULES = "va6"  # the library default (Spec VA6b): VA6's rules; the web server's is app.SERVER_DEAL_RULES
RES5 = ("wood", "brick", "sheep", "wheat", "ore")


def mode(requested: Optional[str] = None) -> str:
    m = requested if requested is not None else os.environ.get("CATAN_DEALS", DEFAULT_MODE)
    if m not in MODES:
        raise ValueError(f"deals mode must be one of {MODES}")
    return m


def rules(requested: Optional[str] = None) -> str:
    """Spec VA6b: the deal rules of a new game (``CATAN_DEAL_RULES`` = va6 | va6b), saved with it."""
    r = requested if requested is not None else os.environ.get("CATAN_DEAL_RULES", DEFAULT_RULES)
    if r not in RULES:
        raise ValueError(f"deal rules must be one of {RULES}")
    return r


def book_for(s) -> Optional[DealBook]:
    if s.deals_mode == "off":
        return None
    kinds = {c: "human" if k == "human" else "L2" if k == "L2" else "rule" for c, k in s.seat_kind.items()}
    return DealBook(s.seed, s._order, kinds, s.deals_mode, rules=s.deal_rules).attach(s.env)


def _vec(d: Dict[str, int]) -> List[int]:
    return [int(d.get(r, 0)) for r in RES5]


def _dval(s) -> DealValuer:
    if getattr(s, "_deal_dval", None) is None:
        s._deal_dval = DealValuer(s._trader(next(c for c, k in s.seat_kind.items() if k == "L2")).valuer)
    return s._deal_dval


def _dv_for(s, c: str) -> Optional[DealValuer]:
    return _dval(s) if s.seat_kind[c] == "L2" else None


def book_promise(p: Optional[Dict[str, str]]) -> Optional[Dict[str, str]]:
    """A promise from your side ({type, by: me | you}) in the book's form ({type, by: offerer | partner})."""
    if p is None:
        return None
    if not isinstance(p, dict) or p.get("type") not in core.TYPES or p.get("by") not in ("me", "you"):
        raise ValueError("promise must be {type: no_rob | no_block, by: me | you}")
    return {"type": p["type"], "by": "offerer" if p["by"] == "me" else "partner"}


def public_promise(s, tr: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The open offer's promise as the browser sees it: who promises whom what (public in the deal)."""
    p = tr.get("promise")
    if not p:
        return None
    off, to = tr["offerer"], tr["to"]
    promiser, promisee = (off, to) if p["by"] == "offerer" else (to, off)
    name = lambda c: "you" if c == s.human else c.lower() if c else "whoever takes it"
    verb = "rob" if p["type"] == core.NO_ROB else "block"
    text = (f"{name(promiser)} won't {verb} {name(promisee)} for 2 turns" if promiser
            else f"whoever takes it won't {verb} {name(promisee)} for 2 turns")
    out = {"type": p["type"], "by": p["by"], "promiser": promiser, "promisee": promisee, "text": text}
    kind = p.get("kind")
    if kind in ("knight", "block") and off and to:  # VA6b: what the threat stands on, carried out at once if refused
        whose = "your" if to == s.human else f"{name(to)}'s"
        out["kind"] = kind
        out["or"] = (f"or {name(off)} plays a knight on {name(to)} right away" if kind == "knight"
                     else f"or {name(off)} builds on {whose} spot right away")
    return out


# ---------------------------------------------------------------------------- bots
def _plausible(s):
    """A threat may ask only for cards the target probably holds, by the public estimate (deals/publichands.py): the same for
    every colour, never the target's real hand."""
    ph = getattr(s, "_public", None)
    if ph is None or s._book is None or s._book.rules != "va6b":
        return None  # VA6's own rules move exactly as recorded (a gate): only VA6b threats use the estimate
    return lambda target, get: ph.p_hold(target.value, get) >= publichands.HOLD_MIN


def extortion(s, c: str) -> Optional[list]:
    """The extortion offer entry L2 bot ``c`` opens its trade window with, or None."""
    b = s._book
    if b is None or s.seat_kind[c] != "L2" or not b.can_extort(c):
        return None
    ext = policy.extortion(b, s.env, Color(c), s._trader(c), _dval(s), _plausible(s))
    if ext is None:
        return None
    return ["offer", list(ext["give"]), list(ext["get"]), ext["to"].value, dict(ext["promise"])]


def answer(s, c: str, tr: Dict[str, Any]) -> bool:
    """Bot ``c``'s answer to the open deal (the plain trade part in talk mode)."""
    b = s._book
    return policy.respond(b, s.env, Color(c), b.open, s._trader(c), _dv_for(s, c))


# ---------------------------------------------------------------------------- VA6b: threats that mean something
def _vb(s) -> bool:
    b = s._book
    return b is not None and b.rules == "va6b" and b.mode == "on"


def seven_step(s, c: str) -> Optional[list]:
    """At bot ``c``'s robber move after its own 7: its threat (``["seven", target, give, get]``, the bot's side), a bot
    target's answer (``["seven_answer", yes]``: its VA6 rule with credibility 1; it refuses if it can't pay), or None
    (no threat, or the threat waits for your answer)."""
    if not _vb(s):
        return None
    b, st = s._book, s.env.game.state
    d = b.asked_seven()
    if d is not None:
        if d["to"] == s.human:
            return None
        x = Color(d["to"])
        yes = policy.can_pay(st, x, d) and policy.respond(b, s.env, x, d, s._trader(d["to"]), _dv_for(s, d["to"]))
        return ["seven_answer", bool(yes)]
    if st.current_prompt != ActionPrompt.MOVE_ROBBER or s.seat_kind.get(c) != "L2" or not b.seven_due(c):
        return None
    thr = policy.seven_threat(b, s.env, Color(c), s._trader(c), _dval(s), _plausible(s))
    b.seven_checked(c)
    return None if thr is None else ["seven", thr["to"].value, list(thr["give"]), list(thr["get"])]


def punish(s, c: str) -> Optional[int]:
    """The next action of bot ``c``'s refused threat, carried out at once (None if none is pending)."""
    if not _vb(s) or s.seat_kind.get(c) != "L2":
        return None
    a = policy.punishment(s._book, s.env.game, Color(c), _dval(s))
    return None if a is None else to_index(a)


def agreed_entry(s, c: str) -> Optional[list]:
    """The offer of the trade bot ``c`` agreed at its 7 (it goes out as soon as trading is legal), or None."""
    if not _vb(s):
        return None
    d = s._book.agreed_trade(c)
    if d is None:
        return None
    return ["offer", list(d["give"]), list(d["get"]), d["to"], {"type": core.NO_ROB, "by": "offerer", "deal": d["id"]}]


def threat_for_you(s) -> Optional[Dict[str, Any]]:
    """The 7-time threat waiting for your answer, if any."""
    if not _vb(s):
        return None
    d = s._book.asked_seven()
    return d if d is not None and d["to"] == s.human else None


def check_answer(s, accept: bool) -> None:
    """Your answer to a 7-time threat is possible: there is one, and you hold the cards if you accept."""
    d = threat_for_you(s)
    if d is None:
        raise PermissionError("no threat to answer")
    if accept and not policy.can_pay(s.env.game.state, Color(s.human), d):
        raise ValueError("you don't have the cards asked for")


def public_threat(s) -> Optional[Dict[str, Any]]:
    """The 7-time threat aimed at you, as the browser sees it (the offerer's side: it gives ``give`` and asks ``get``)."""
    d = threat_for_you(s)
    if d is None:
        return None
    who = d["offerer"].lower()
    res = lambda v: {r: int(n) for r, n in zip(RES5, v) if n}
    return {"offerer": d["offerer"], "kind": "seven", "give": res(d["give"]), "get": res(d["get"]),
            "can_accept": policy.can_pay(s.env.game.state, Color(s.human), d),
            "text": f"{who} won't rob you for 2 turns", "or": f"or the robber goes on you and {who} steals a card"}


def move(s, c: str, cur, agent) -> int:
    """Bot ``c``'s move with its promises kept and threats followed through (its plain move when nothing binds it)."""
    b = s._book
    if isinstance(agent, Player):
        return to_index(DA.player_decide(agent, s.env, cur, b))
    if s.seat_kind[c] == "L2":
        return int(DA.net_decide(agent, s.env, cur, b, _dval(s)))
    return int(agent(s.env, cur))


# ---------------------------------------------------------------------------- your chat
def draft(s, deal: Dict[str, Any]) -> Dict[str, Any]:
    """The pre-filled trade window for a deal you typed (nothing is sent until you press Offer)."""
    to = deal["to"]
    name = lambda c: c.lower() if c else "everyone"
    out = {"give": deal["give"], "get": deal["get"], "to": to, "promise": dict(deal["promise"])}
    out["promise_text"] = talk.promise_text(deal["promise"], to)
    out["desc"] = f"{deal_parse_desc(out, name)}, and {out['promise_text']}"
    hand = TR.own_hand(s.env.game.state, Color(s.human))
    short = any(n > hand[RES5.index(r)] for r, n in deal["give"].items())
    out["text"] = f"deal ready: {out['desc']}. " + ("but you don't have those cards" if short else "press Offer to send")
    return out


def deal_parse_desc(o: Dict[str, Any], name) -> str:
    side = lambda d: " and ".join(f"{n} {r}" for r, n in sorted(d.items(), key=lambda kv: RES5.index(kv[0])))
    return f"{side(o['give'])} for {side(o['get'])} to {name(o.get('to'))}"


def counter(s, c: str, gift: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The trade bot ``c`` would take instead of a gift (from your side: {give, get, to, promise}), or None. It gives
    what you asked for (it must hold it: its own hand), for 1 or 2 cards of one other kind you could hold (your public
    card count); with a threat attached it is a deal with your promise. Among the ones its own rule accepts, the best
    for it (its value head for L2, its trade value for rule bots), then fewer cards, then resource order."""
    st = s.env.game.state
    me, you = Color(c), Color(s.human)
    get = _vec(gift["get"])
    if any(g > h for g, h in zip(get, TR.own_hand(st, me))):
        return None
    thr = gift.get("threat")
    promise = {"type": thr["type"], "by": "offerer"} if thr and thr.get("by") == "me" and s._book.mode == "on" else None
    best = None
    for k in (1, 2):
        if TR.card_count(st, you) < k:
            continue
        for j in range(5):
            if get[j]:
                continue
            give = [k if i == j else 0 for i in range(5)]
            deal = {"offerer": s.human, "give": tuple(give), "get": tuple(get), "to": c,
                    "type": (promise or {"type": core.NO_ROB})["type"], "by": "offerer" if promise else "partner"}
            if promise is None:
                ok = bool(s._trader(c).respond(s.env, you, tuple(give), tuple(get)))
            else:
                ok = policy.respond(s._book, s.env, me, deal, s._trader(c), _dv_for(s, c))
            if not ok:
                continue
            if s.seat_kind[c] == "L2":
                val = float(s._trader(c).valuer.parts(s.env.game, me, [(tuple(get), tuple(give))], [you],
                                                      partner_view=False)[0][0, 0])
            else:
                val = float(TR.trade_value(st, me, give=tuple(get), get=tuple(give)))
            key = (val, -k, -j)
            if best is None or key > best[0]:
                best = (key, {"give": {RES5[j]: k}, "get": dict(gift["get"]), "to": c,
                              "promise": {"type": promise["type"], "by": "me"} if promise else None})
    return best[1] if best else None


def chat(s, text: str) -> Optional[List[Dict[str, Any]]]:
    """Your chat line as a deal (a draft with its promise; the bots answer once you send it) or a gift request (the
    asked bot says gifts aren't trades, with a counter it would take); None: not a deal, the usual chat path. VA5d:
    ``text`` is already cleaned (what is stored); the parser reads it folded (look-alike letters as the letters they
    show), and once the game is over nothing is a deal. A line VA5d's offer parser never drafts (an odd count like 1.5,
    1/2 or -1, or a colour not in the game) is no deal or gift either: the usual chat path answers it."""
    if s.env.done:
        return None
    folded = chat_text.fold(text)
    if TP.ODD_COUNT.search(folded) or any(w in TP.NOT_PLAYING for w in TP.tokens(folded)):
        return None
    got = deal_parse.parse(folded)
    if got is None:
        return None
    to = got["to"].upper() if got.get("to") else None
    if to is not None and (to == s.human or to not in s._order):
        return None
    n = s.version
    if got.get("gift"):
        bots = [c for c in s._order if c != s.human]
        sp = to or bots[int(voice_rng(REPLY_STREAM, s.seed, n, 77).integers(len(bots)))]
        lines = s.voice.human(n, text, s._vpub, reply=False)
        alt = counter(s, sp, got)
        line = talk.gift_answer(s, n, got, alt, sp)
        if alt is not None:
            s._draft = {"give": tuple(_vec(alt["give"])), "get": tuple(_vec(alt["get"])), "to": sp,
                        "promise": book_promise(alt["promise"]), "turn": int(s.env.game.state.num_turns)}
            d = {"give": alt["give"], "get": alt["get"], "to": sp, "promise": alt["promise"]}
            d["desc"] = deal_parse_desc(d, lambda c: c.lower() if c else "everyone")
            if alt["promise"]:
                d["promise_text"] = talk.promise_text(alt["promise"], sp)
                d["desc"] += f", and {d['promise_text']}"
            d["text"] = f"{sp.lower()}'s counter: {d['desc']}. press Offer to send"
            s.offer_draft = d
        return lines + ([line] if line else [])
    deal = {"give": got["give"], "get": got["get"], "to": to, "promise": got["promise"]}
    d = draft(s, deal)
    s._draft = {"give": tuple(_vec(deal["give"])), "get": tuple(_vec(deal["get"])), "to": to,
                "promise": book_promise(deal["promise"]), "turn": int(s.env.game.state.num_turns)}
    s.offer_draft = d
    return s.voice.human(n, text, s._vpub, reply=False)
