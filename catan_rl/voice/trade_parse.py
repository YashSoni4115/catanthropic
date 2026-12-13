"""Spec VA5: a chat line -> a trade-offer draft (rules first, then the local reply model for fuzzy trade talk).

Nothing here touches a game: a parsed offer only pre-fills the trade window, and the human sends it with the normal
Offer button. ``parse(text)`` returns ``{"give": {res: n}, "get": {res: n}, "to": colour or None}`` from the typing
player's side (``to`` None: everyone), or None when the line is not a clear offer (the bots just chat back).

Rules: resource words and synonyms with counts (a, an, one to four, digits, "x2"), "my" / "ur" ownership, the shapes
"X for Y", "my X for your Y", "give X get Y", "anyone got Y? ill give X", "wanna trade X for Y", "need Y, have X",
"can i get Y for X", and a target (a colour, or "anyone" / "everyone" / none for everyone). Past trades, bank or port
talk, alternatives ("ore or wheat") and vague counts are never offers. A line that looks like trade talk but does not
parse may go to the local model (``llm``) with a strict JSON schema; its answer is checked like a rule parse
(``check``): both sides present and disjoint, every resource and every count above one written in the line, and the
target named in it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

RES = ("wood", "brick", "sheep", "wheat", "ore")
COLOURS = ("red", "blue", "white", "orange")
SYN: Dict[str, str] = {}
for _r, _ws in (("wood", "wood woods lumber log logs tree trees"), ("brick", "brick bricks clay"),
                ("sheep", "sheep sheeps wool"), ("wheat", "wheat wheats grain grains hay"),
                ("ore", "ore ores rock rocks stone stones")):
    for _w in _ws.split():
        SYN[_w] = _r
NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7,
       "8": 8, "9": 9, "x1": 1, "x2": 2, "x3": 3, "x4": 4, "1x": 1, "2x": 2, "3x": 3, "4x": 4}
EVERYONE = {"anyone", "anybody", "any1", "everyone", "everybody", "yall", "someone", "somebody", "whoever", "who", "guys"}
OTHERS = EVERYONE | {"u", "ya"}  # "u got / anyone got / who has": asking someone else
VAGUE = {"some", "few", "bunch", "lots", "lot", "many", "whatever", "anything", "something", "extra"}
VETO = {"gave", "traded", "trades", "bank", "port", "harbor", "should", "never", "dont", "wont", "later", "earlier",
        "already", "maybe"}  # past, refused, bank / port, hypothetical
VETO_PAIRS = {("last", "turn"), ("next", "turn"), ("no", "more")}
# Post-gate (review rounds 1-2, after the one held-out scoring; no labelled message changes): refusals and take-backs
# anywhere in the message ("not giving wheat for ore", "wheat for ore jk"; also "wheat for ore, not picky") and
# counts of a resource the parser cannot read exactly ("12 wheat", "five ore") are never offers. Vetoes only turn
# offers into non-offers.
NEGATION = {"not", "cant", "wouldnt", "couldnt", "shouldnt", "aint", "isnt", "didnt", "doesnt", "havent", "hasnt",
            "wasnt", "werent", "nope", "stop", "jk", "nvm", "nevermind"}
BIG_COUNT = {"zero", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "dozen", "hundred"}
# VA5d (the chat fuzz): counts that are not a whole number of cards ("-1 sheep", "1.5 brick", "1/2 wheat", "1e3 wheat",
# "minus one", "half my ore", "all my wheat") and colours that are not in the game ("green 2 wheat for 1 ore") are never
# offers either; before, these drafted 1 or 5 cards, or an offer to everyone. Like the vetoes above, they only turn
# offers into non-offers, and they also keep such lines away from the model.
VAGUE |= {"all", "half", "halves", "minus", "negative", "every", "whole"}
NOT_PLAYING = {"green", "yellow", "purple", "pink", "black", "brown", "grey", "gray"}
# an odd number right before a resource word (past "my", "of", ...) or right after one ("wheat x1.5", "ore -1"): a sign
# attached to the digit (or the minus sign U+2212), a decimal or a fraction. A dash used as punctuation ("red - 2 wheat")
# or a number about anything else ("im at 7.5") is no odd count.
_ODD_NUM = r"(?:[-\u2013\u2014]\d+|\u2212\s*\d+|\d+[.,]\d+|\d+\s*[/\u2044\u2215]\s*\d+)"
_RES = "|".join(sorted(SYN, key=len, reverse=True))
ODD_COUNT = re.compile(r"(?:^|[\s(,:;@])" + _ODD_NUM + r"(?:\s+(?:of|my|mine|ur|urs|the|that|those|these|any))*\s+(?:"
                       + _RES + r")\b|\b(?:" + _RES + r")\s*x?\s*" + _ODD_NUM, re.I)
JOIN = {"and", "n", "+", "&"}
STOP = {"?", ".", "!", ";", ","}
CONTRACT = {"i'll": "ill", "i'd": "id", "you": "u", "your": "ur", "you're": "ur", "yours": "urs", "ya": "u",
            "let's": "lets", "gimme": "gimme", "lemme": "lemme", "y'all": "yall", "u'll": "ull"}


def tokens(text: str) -> List[str]:
    t = text.lower().replace("\u2019", "'").replace("@", " ")
    out = []
    for w in re.findall(r"[a-z0-9']+|[?,.!;:+&]", t):
        w = CONTRACT.get(w, w)
        out.append(w.replace("'", "") or w)  # "don't" reads "dont", "can't" reads "cant"
    return out


@dataclass
class Bundle:
    start: int
    end: int  # exclusive
    res: Dict[str, int] = field(default_factory=dict)
    owner: Optional[str] = None  # "me" (my X) or "you" (ur X)
    vague: bool = False


def _count_before(toks: List[str], i: int) -> Tuple[Optional[int], int, Optional[str], bool]:
    """The count, first token index, owner and vagueness of the resource word at ``i`` (looking back over
    "my 2", "2 of ur", "a couple", "the", "that")."""
    j, n, owner, vague = i, None, None, False
    k = i - 1
    while k >= 0 and i - k <= 4:
        w = toks[k]
        if w in NUM and n is None:
            n, j = NUM[w], k
        elif w == "couple" and n is None:
            n, j = 2, k
            if k > 0 and toks[k - 1] == "a":
                j = k - 1
            k = j
        elif w in ("my", "mine"):
            owner, j = "me", k
        elif w in ("ur", "urs", "that", "the", "ur's"):
            owner = "you" if w in ("ur", "urs", "ur's") else owner
            j = k
        elif w == "of" and k > 0 and (toks[k - 1] in NUM or toks[k - 1] in ("couple",)):
            j = k
        elif w in VAGUE:
            vague, j = True, k
        elif w in ("any",) and n is None:
            j = k
        else:
            break
        k -= 1
    return n, j, owner, vague


def bundles(toks: List[str]) -> List[Bundle]:
    out: List[Bundle] = []
    for i, w in enumerate(toks):
        if w not in SYN:
            continue
        n, j, owner, vague = _count_before(toks, i)
        end = i + 1
        if end < len(toks) and toks[end] in NUM and toks[end].startswith("x"):  # "ore x2"
            n, end = NUM[toks[end]], end + 1
        r = SYN[w]
        prev = out[-1] if out else None
        joined = prev is not None and all(t in JOIN or t == "," for t in toks[prev.end:j]) and toks[prev.end:j] != [] \
            and any(t in JOIN for t in toks[prev.end:j])
        if joined and r not in prev.res:
            prev.res[r] = n or 1
            prev.end = end
            prev.vague = prev.vague or vague
            continue
        out.append(Bundle(j, end, {r: n or 1}, owner, vague))
    return out


GET_SUBJ = {"i", "im", "me", "we"}


def _cue(toks: List[str], lo: int, hi: int) -> Optional[str]:
    """The role cue for a bundle starting at ``hi`` from the words in [lo, hi): "get" (the writer wants it), "give"
    (the writer offers it), or None. The last cue wins."""
    role = None
    for k in range(lo, hi):
        w, nxt = toks[k], toks[k + 1] if k + 1 < len(toks) else ""
        prv = toks[k - 1] if k > lo else ""
        prv2 = toks[k - 2] if k - 1 > lo else ""
        if w in ("need", "needs", "want", "wants", "wanna"):
            if w in ("wanna", "want") and nxt in ("trade", "swap", "do", "to"):
                continue
            subj = prv if prv not in ("still", "even", "really") else prv2
            role = "give" if subj in OTHERS else "get"
        elif w in ("lf", "wtb", "buying", "gimme", "grab", "take"):
            role = "get"
        elif w == "looking" and nxt == "for":
            role = "get"
        elif w == "give" and nxt == "me":
            role = "get"
        elif w in ("send", "trade") and nxt == "me":
            role = "get"
        elif w == "get":
            role = "get"
        elif w in ("got", "have", "has"):
            subj = prv if prv not in ("still", "even", "really") else prv2
            role = "get" if subj in OTHERS or (w == "got" and nxt == "any") else "give"
        elif w == "any" and k == hi - 1 or (w == "any" and nxt in SYN):
            role = "get"
        elif w in ("give", "giving", "selling", "wts", "paying", "pay", "offering", "do", "trading", "swap", "trade"):
            role = "give"
    return role


def _target(toks: List[str]) -> Tuple[Optional[str], bool]:
    """(colour or None, ambiguous). A colour names the target; everyone-words or two colours mean everyone."""
    cols = sorted({w for w in toks if w in COLOURS}, key=toks.index)
    if any(w in EVERYONE for w in toks) or len(cols) != 1:
        return None, False
    return cols[0], False


def _bad_count(toks: List[str], i: int) -> bool:
    """A count the parser can't read exactly, counting a resource ("12 wheat", "five of my ore", "ore x5"); a number
    about anything else ("im on 11 cards") or an ordinal ("ore 2nd time asking") is not a count."""
    w = toks[i]
    if w in NUM or re.fullmatch(r"\d+(?:st|nd|rd|th)", w) or not (
            w in BIG_COUNT or re.fullmatch(r"\d+|x\d+|\d+x|\d+[a-z][a-z0-9]*", w)):  # VA5d: "1e3"
        return False
    k = i + 1
    while k < len(toks) and k - i <= 3 and toks[k] in ("of", "my", "mine", "ur", "urs", "the", "that", "those", "these",
                                                         "any"):  # the words _count_before reads past
        k += 1
    return (k < len(toks) and toks[k] in SYN) or (i > 0 and toks[i - 1] in SYN)


def _vetoed(toks: List[str]) -> bool:
    if any(w in VETO or w in NEGATION or w in NOT_PLAYING for w in toks) or any(p in VETO_PAIRS for p in zip(toks, toks[1:])) or any(
            _bad_count(toks, i) for i in range(len(toks))):
        return True
    return any(w == "or" and (a in SYN or a in NUM) and (b in SYN or b in NUM or b in ("two", "so"))
               for a, w, b in zip(toks, toks[1:], toks[2:]))


def _offer(give: Dict[str, int], get: Dict[str, int], to: Optional[str]) -> Optional[Dict[str, Any]]:
    if not give or not get or set(give) & set(get):
        return None
    if not all(1 <= n <= 9 for n in list(give.values()) + list(get.values())):
        return None
    return {"give": dict(give), "get": dict(get), "to": to}


def parse_rules(text: str) -> Optional[Dict[str, Any]]:
    toks = tokens(text)
    if _vetoed(toks) or ODD_COUNT.search(text):
        return None
    bs = bundles(toks)
    if len(bs) != 2 or any(b.vague for b in bs):
        return None
    a, b = bs
    to, _ = _target(toks)
    between = toks[a.end:b.start]
    if between and between[-1] in ("for", "4", "with"):
        if a.owner == "you" or b.owner == "me":
            return _offer(b.res, a.res, to)
        if a.owner == "me" or b.owner == "you":
            return _offer(a.res, b.res, to)
        lo = max((k + 1 for k in range(a.start) if toks[k] in STOP), default=0)
        if _cue(toks, lo, a.start) == "get":
            return _offer(b.res, a.res, to)
        return _offer(a.res, b.res, to)
    # two parts, each with its own cue ("anyone got brick? ill give sheep", "need ore, have wheat", "give X get Y")
    lo = max((k + 1 for k in range(a.start) if toks[k] in STOP), default=0)
    ra = _cue(toks, lo, a.start) or ("give" if a.owner == "me" else "get" if a.owner == "you" else None)
    rb = _cue(toks, a.end, b.start) or ("give" if b.owner == "me" else "get" if b.owner == "you" else None)
    if ra is None and rb == "give" and a.end < len(toks) and toks[a.end] in ("?", "pls", "please"):
        ra = "get"  # "any ore? paying wheat", "ore pls ill pay in sheep": a bare request, then what you give
    if {ra, rb} != {"give", "get"}:
        return None
    give, get = (a.res, b.res) if ra == "give" else (b.res, a.res)
    return _offer(give, get, to)


# ---------------------------------------------------------------------- the local model (fuzzy trade talk)
# words that put two sides together ("need" or "want" alone is one-sided: "i need ore and brick so bad" is no offer)
TRADE_WORDS = {"for", "4", "give", "giving", "trade", "trading", "swap", "swp", "have", "got", "pay", "paying", "selling",
               "buying", "wts", "with"}


def looks_like_offer(text: str) -> bool:
    """Worth asking the model: two different resources and an exchange word, and nothing that rules an offer out."""
    toks = tokens(text)
    return (len({SYN[w] for w in toks if w in SYN}) >= 2 and any(w in TRADE_WORDS for w in toks)
            and not _vetoed(toks) and not ODD_COUNT.search(text))


LLM_SYSTEM = """You read one chat message from a player in the board game Catan and decide whether it is a trade offer.
Resources: wood, brick, sheep, wheat, ore. "give" is what the writer gives away, "get" is what the writer wants.
"to" is the colour the writer addresses (red, blue, white, orange) or null for everyone.
Answer with JSON only, on one line, exactly in this form:
{"offer": true, "give": {"wheat": 2}, "get": {"ore": 1}, "to": null}
If the message is not one clear offer with both sides, answer {"offer": false}."""


def llm_messages(text: str) -> List[Dict[str, str]]:
    return [{"role": "system", "content": LLM_SYSTEM}, {"role": "user", "content": text}]


def _grounded_counts(toks: List[str]) -> set:
    out = {NUM[w] for w in toks if w in NUM}
    if "couple" in toks:
        out.add(2)
    return out


def check(text: str, raw: Optional[str]) -> Optional[Dict[str, Any]]:
    """A model answer as an offer, checked like a rule parse; None when it is not a clean offer grounded in the line."""
    if not raw:
        return None
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        d = json.loads(m.group(0)) if m else None
    except (ValueError, TypeError):
        return None
    if not isinstance(d, dict) or d.get("offer") is not True:
        return None
    toks = tokens(text)
    said = {SYN[w] for w in toks if w in SYN}
    counts = _grounded_counts(toks)
    sides = []
    for key in ("give", "get"):
        side = d.get(key)
        if not isinstance(side, dict) or not side:
            return None
        out = {}
        for r, n in side.items():
            if r not in RES or isinstance(n, bool) or not isinstance(n, int) or r not in said:
                return None
            if n > 1 and n not in counts:
                return None
            out[r] = n
        sides.append(out)
    to = d.get("to")
    if to is not None and (not isinstance(to, str) or to.lower() not in COLOURS or to.lower() not in toks):
        return None
    rule_to, _ = _target(toks)
    if (to.lower() if to else None) != rule_to:
        return None
    return _offer(sides[0], sides[1], rule_to)


def parse(text: str, llm: Optional[Callable[[str], Optional[str]]] = None) -> Optional[Dict[str, Any]]:
    """The served parser: rules, then (for trade talk the rules miss) the local model's checked JSON."""
    if not isinstance(text, str) or not text.strip():
        return None
    got = parse_rules(text)
    if got is not None or llm is None or not looks_like_offer(text):
        return got
    return check(text, llm(text))


def describe(offer: Dict[str, Any], name: Callable[[Optional[str]], str] = lambda c: c or "everyone") -> str:
    """'2 wheat for 1 ore to red' (counts always written)."""
    side = lambda d: " and ".join(f"{n} {r}" for r, n in sorted(d.items(), key=lambda kv: RES.index(kv[0])))
    return f"{side(offer['give'])} for {side(offer['get'])} to {name(offer.get('to'))}"
