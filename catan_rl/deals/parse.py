"""Spec VA6: a chat line -> a deal draft, a gift request, or None (rules only; nothing touches a game).

A deal is a trade plus a promise: ``{"give": {res: n}, "get": {res: n}, "to": colour or None, "promise": {"type":
"no_rob" | "no_block", "by": "me" | "you"}}`` from the writer's side (``by`` "me": the writer promises, i.e. extorts:
"... or the robber's on u"; "you": the bot dealt with promises, i.e. the writer pays for protection: "... if u keep the
robber off me"). A gift request is ``{"gift": True, "get": {...}, "to": colour or None, "threat": a promise or None}``
("just give me a wheat"; gifts are not legal trades, so the bots say so). Anything else (plain trades, bare threats,
unclear lines) is None, and the VA5 offer parser and the VA5b replies handle it as before.

Rules: the promise is found from its cue words (block words, else rob words) and its direction from the nearest victim
pronoun ("u"/"ur": the writer threatens the bot; "me"/"my": the bot is asked to spare the writer); the promise clause is
cut out and the rest must be one trade (``trade_parse``'s tokens and resource bundles; "X for Y" here, two-part
shapes by ``trade_parse.parse_rules``). Who gives what: an
owner word ("my X", "ur X"), else a role word before the first side ("gimme", "give me", "ill give", "u get", "take",
"u can have"), else, in a lopsided trade, the promiser gets the better side ("2 wheat for a sheep or the robber's on
u": the writer gets the 2 wheat); an equal trade with no role word is ambiguous and not a deal. Hedges, take-backs,
the past and vague or unreadable counts are never deals.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from catan_rl.voice import trade_parse as TP

ROB = {"rob", "robs", "robbing", "robbed", "robber", "robbers", "steal", "steals", "stealing"}
BLOCK = {"block", "blocks", "blocking", "blocked", "spot", "spots", "settle", "settling", "cut"}
BLOCK_PAIRS = {("build", "near"), ("build", "on"), ("building", "on"), ("building", "near"), ("roads", "away"),
               ("road", "goes")}
VICTIM = {"u": "me", "ur": "me", "me": "you", "my": "you"}  # the pronoun the promise protects -> who promises
BOUNDARY = {"and", "if", "or", ",", ".", "!", "?", ";", ":"}
LEAD = {"who", "doesnt", "dont", "wont", "not", "never", "no", "i", "ill", "im", "u", "ur", "the", "or", "if", "and",
        "to", "just", "keep", "keeps", "put", "move", "take", "steal", "stay", "stays", "leave", "promise", "will",
        "getting", "losing", "a", "card", "next", "on", "off", "see", "cut", "build", "building", "settle", "my", "me",
        "that", "have", "let", "touch", "with", "alone", "away", "from", "roads", "road", "spot", "settlement", "is",
        "robber", "robbers", "go", "gonna", "dare", "even"}
TAIL = {"off", "on", "onto", "alone", "away", "from", "with", "the", "robber", "robbers", "for", "turns", "turn", "this",
        "round", "rounds", "next", "again", "safe", "is", "mine", "spot", "spots", "road", "roads", "settlement", "u",
        "me", "ur", "my", "sits", "goes", "stays", "leaves", "comes", "going", "coming", "s", "a", "card", "to",
        "through", "right", "where", "wanted", "anymore", "ever", "near", "at", "all", "game", "rest", "of", "either"}
VETO = {"jk", "nvm", "nevermind", "might", "maybe", "idk", "shoulda", "should", "given", "gave", "traded", "wouldve",
        "couldve", "already", "earlier", "later"}
FIRST = {"i", "ill", "im", "id", "lemme", "we"}
OTHER = {"u", "anyone", "anybody", "any1", "someone", "somebody", "everyone", "everybody", "who", "whoever", "yall"}
COLOURS = ("red", "blue", "orange", "white")
EVERYONE = {"anyone", "anybody", "any1", "everyone", "everybody", "someone", "somebody", "whoever", "yall"}


def _promise(toks: List[str]) -> Optional[Tuple[str, str, int, int]]:
    """(type, by, start, end) of the promise clause, or None. Block words win over rob words ("steal ur spot")."""
    cue, typ = None, None
    for k, w in enumerate(toks):
        if w in BLOCK or (k + 1 < len(toks) and (w, toks[k + 1]) in BLOCK_PAIRS):
            cue, typ = k, "no_block"
            break
    if cue is None:
        cue = next((k for k, w in enumerate(toks) if w in ROB), None)
        typ = "no_rob"
    if cue is None:
        return None
    by = None
    for k in range(cue + 1, min(len(toks), cue + 6)):
        if toks[k] in BOUNDARY:
            break
        if toks[k] in VICTIM:
            by = VICTIM[toks[k]]
            break
    if by is None:
        for k in range(cue - 1, max(-1, cue - 6), -1):
            if toks[k] in BOUNDARY:
                break
            if toks[k] in VICTIM:
                by = VICTIM[toks[k]]
                break
    if by is None:
        return None
    s = cue
    while s > 0 and toks[s - 1] in LEAD:
        s -= 1
    e = cue + 1
    while e < len(toks) and (toks[e] in TAIL or (toks[e] in TP.NUM and e + 1 < len(toks) and toks[e + 1] in ("turns", "rounds"))
                             or (toks[e] in TP.SYN and e >= 2 and toks[e - 1] in ("ur", "my") and toks[e - 2] in ("on", "onto"))):
        e += 1
    return typ, by, s, e


def _role(toks: List[str], lo: int, hi: int) -> Optional[str]:
    """The writer's role for the bundle starting at ``hi``, from the words in [lo, hi): get, give or None (last cue)."""
    role = None
    for k in range(lo, hi):
        w = toks[k]
        nxt = toks[k + 1] if k + 1 < len(toks) else ""
        prv = toks[k - 1] if k > 0 else ""
        if w == "gimme":
            role = "get"
        elif w in ("give", "send", "hand", "pass", "trade", "toss", "gift") and nxt in ("me", "over"):
            role = "get"
        elif w in ("need", "needs", "want") and prv in FIRST:
            role = "get"
        elif w in ("get", "gets", "have"):
            if w == "have" and prv not in ("can", "u"):
                continue
            role = "give" if prv in OTHER or prv == "can" and w == "have" else "get"
        elif w in ("take", "takes"):
            role = "get" if prv in FIRST else "give"
        elif w in ("give", "giving", "pay", "paying", "offer", "offering", "do", "trade", "trading"):
            role = "give"
    return role


def _gift_cue(toks: List[str]) -> bool:
    """Asking to be handed cards: gimme, give / send / hand / pass / toss / gift me, hand over, spare, free, can i get /
    have, lemme get / have ("i need brick" is not a request for a gift, nor is a "why" question)."""
    for k, w in enumerate(toks):
        nxt = toks[k + 1] if k + 1 < len(toks) else ""
        nxt2 = toks[k + 2] if k + 2 < len(toks) else ""
        if w in ("gimme", "spare", "free") or (w in ("give", "send", "hand", "pass", "toss", "gift") and nxt in ("me", "over")):
            return True
        if (w == "can" and nxt == "i" and nxt2 in ("get", "have")) or (w == "lemme" and nxt in ("get", "have")):
            return True
    return False


def _target(toks: List[str]) -> Tuple[Optional[str], bool]:
    """(colour or None for everyone, clear). Two colours named is unclear."""
    cols = sorted({w for w in toks if w in COLOURS}, key=toks.index)
    if len(cols) > 1:
        return None, False
    if any(w in EVERYONE for w in toks):
        return None, not cols
    return (cols[0] if cols else None), True


def parse(text: str) -> Optional[Dict[str, Any]]:
    if not isinstance(text, str) or not text.strip():
        return None
    toks = TP.tokens(text)
    if any(w in VETO for w in toks):
        return None
    to, clear = _target(toks)
    if not clear:
        return None
    pr = _promise(toks)
    rest = toks
    promise = None
    if pr is not None:
        typ, by, s, e = pr
        promise = {"type": typ, "by": by}
        rest = toks[:s] + toks[e:]
    if any(w in TP.NEGATION for w in rest) or any(TP._bad_count(rest, i) for i in range(len(rest))) or any(
            w == "or" and (a in TP.SYN or a in TP.NUM) and (b in TP.SYN or b in TP.NUM)
            for a, w, b in zip(rest, rest[1:], rest[2:])):
        return None
    bs = TP.bundles(rest)
    if any(b.vague for b in bs):
        return None
    if len(bs) == 1:
        b = bs[0]
        if b.owner != "me" and _gift_cue(rest) and not any(w in ("for", "4", "why", "whyd") for w in rest):
            return {"gift": True, "get": dict(b.res), "to": to, "threat": promise}
        return None
    if promise is None or len(bs) != 2:
        return None
    a, b = bs
    between = rest[a.end:b.start]
    if not between or between[-1] not in ("for", "4", "with"):  # two parts ("u got wheat? ill give a sheep"): VA5's rules
        off = TP.parse_rules(" ".join(rest))
        return None if off is None else {"give": off["give"], "get": off["get"], "to": to, "promise": promise}
    if a.owner == "you" or b.owner == "me":
        give, get = b.res, a.res
    elif a.owner == "me" or b.owner == "you":
        give, get = a.res, b.res
    else:
        role = _role(rest, 0, a.start)
        na, nb = sum(a.res.values()), sum(b.res.values())
        if role == "get":
            give, get = b.res, a.res
        elif role == "give":
            give, get = a.res, b.res
        elif na != nb:  # lopsided with no role word: the promiser gets the better side
            big, small = (a.res, b.res) if na > nb else (b.res, a.res)
            give, get = (small, big) if promise["by"] == "me" else (big, small)
        else:
            return None
    if not give or not get or set(give) & set(get) or not all(1 <= n <= 9 for n in list(give.values()) + list(get.values())):
        return None
    return {"give": dict(give), "get": dict(get), "to": to, "promise": promise}

