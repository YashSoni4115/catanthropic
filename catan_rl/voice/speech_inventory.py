"""Spec VA8d: every line the bots can say, for the pronunciation audit (docs/voice.md, Spec VA8d).

``lines()`` yields every template line with each slot filled over its values, one slot at a time (the others at their
first value): the event and reply pools (VA2, VA4 politics, VA5/VA5b answers), VA6's deal talk, each in its caps
rendering when the entry is written in caps; every regional word in every position its accent uses; the serve-time
swears (``templates.with_swear`` opens a line with one); and ``RUNTIME``, forms the reply model's rewrites can carry
(texting words, stretched and all-caps words, numbers and symbols, contractions typed without the apostrophe,
heteronyms). ``spoken_lines()`` passes them through ``tts.speakable`` and keeps each spoken line once, with where it
came from. Deterministic: pools in their written order, slot values in fixed tuples.
"""
from __future__ import annotations

import re
import string
from typing import Dict, Iterator, List, NamedTuple, Optional, Tuple

from catan_rl.voice import templates as TM
from catan_rl.voice.template_pools import DMN, MARKERS, POOLS, REPLY, WOW, E

NAMES = ("red", "blue", "orange", "white", "you")
RES = ("wood", "brick", "sheep", "wheat", "ore")
DICE = tuple(str(n) for n in range(2, 13))
VP = tuple(str(n) for n in range(0, 13))
COUNT = tuple(str(n) for n in range(0, 21))
TITLES = ("longest road", "largest army")
SWEARS = tuple(dict.fromkeys([w for lvl in WOW for w in lvl] + [d.strip() for d in DMN if d.strip()]))


def _voice_cards() -> Tuple[str, ...]:
    """``templates._cards_text``: "2 wood", "1 wood and 2 sheep"."""
    out = [f"{n} {r}" for r in RES for n in range(1, 5)]
    out += [f"1 {a} and 2 {b}" for a, b in zip(RES, RES[1:] + RES[:1])]
    return tuple(out)


def _deal_cards() -> Tuple[str, ...]:
    """``deals.talk.cards``: "a sheep", "an ore", "2 wheat", "a wheat and a sheep"."""
    one = lambda r: ("an" if r[0] in "aeiou" else "a") + f" {r}"  # noqa: E731
    out = [one(r) for r in RES] + [f"{n} {r}" for r in RES for n in range(2, 5)]
    out += [f"{one(a)} and {one(b)}" for a, b in zip(RES, RES[1:] + RES[:1])]
    return tuple(out)


def _joined(items: Tuple[str, ...]) -> Tuple[str, ...]:
    """One item, two ("wood and brick") and three ("wood, brick and sheep")."""
    out = list(items) + [f"{a} and {b}" for a, b in zip(items, items[1:] + items[:1])]
    out += [f"{a}, {b} and {c}" for a, b, c in zip(items, items[1:] + items[:1], items[2:] + items[:2])]
    return tuple(out)


DOMAINS: Dict[str, Tuple[str, ...]] = {}
for _k in ("roller", "mover", "victim", "holder", "previous", "player", "winner", "leader", "blocker", "partner", "to",
           "target", "actor", "runner", "threat", "current", "offerer", "breaker"):
    DOMAINS[_k] = NAMES
for _k in ("sum", "number", "tile_num"):
    DOMAINS[_k] = DICE
for _k in ("vp", "my_vp", "leader_vp", "target_vp", "threat_vp", "you_vp"):
    DOMAINS[_k] = VP
for _k in ("count", "rolls", "length", "knights", "dev", "total", "my_cards", "you_cards", "target_cards", "my_devs",
           "target_devs", "taken_me"):
    DOMAINS[_k] = COUNT
for _k in ("res", "tile_res", "stolen", "want_res", "spare_res", "lack_res"):
    DOMAINS[_k] = RES
for _k in ("spot_res", "i_gave_res", "i_got_res", "you_get_res", "offer_give_res"):
    DOMAINS[_k] = _joined(RES)
DOMAINS["spot_nums"] = _joined(("6", "8", "5", "9", "10", "4"))
for _k in ("give", "get", "you_give", "you_get", "cards"):
    DOMAINS[_k] = _voice_cards()
DEAL_CARDS = _deal_cards()  # deal talk's card slots (``deals.talk.slots``)
DOMAINS["title"] = TITLES
DOMAINS["dmn"] = tuple(dict.fromkeys(DMN))
DOMAINS["wow"] = tuple(dict.fromkeys(w for lvl in WOW for w in lvl))

# Forms the reply model's rewrites can carry (runtime text): each in a short line of the bots' style.
RUNTIME: Tuple[str, ...] = (
    "ngl this board looks cursed", "he cursed at the dice", "this board is cursed", "blessed roll",
    "i learned my lesson",
    "aged like milk", "my beloved wheat", "read the room", "i read that coming", "u live in my head rent free",
    "live footage of me losing", "i lead now", "lead the way", "the wind is against me", "my road wound around",
    "thats a wound", "tear it down", "a tear for my sheep", "close one", "close the trade", "use ur knight",
    "no use crying", "give me a minute", "a minute chance", "row of roads", "take a bow", "present for u",
    "ill present my offer", "new record", "record this", "object all u want", "no object", "im content", "the desert",
    "dont desert me", "produce more wheat", "fresh produce", "my project", "i refuse", "the refuse", "what does it do",
    "the does are fine", "i dove in", "a dove", "polish my roads", "polish sausage",
    "tbh fr idk smh lmao gg ez bruh pls ty", "gooo", "nooo", "ughhh", "STOP IT", "TARGET RED RN", "8vp", "at 9vp",
    "1:1 trade?", "2:1 port", "wait...", "really?!", "+1", "2 wood for 1 ore", "rolled a 7", "we love 6s",
    "were cooked", "were winning this", "well see", "shell be fine", "its over", "its ur turn", "id take that",
    "ill take it", "hes cooked", "wont happen", "cant believe it", "dont", "im out",
)


class Line(NamedTuple):
    source: str  # "pool", "reply", "deal", "marker", "swear" or "runtime"
    key: str  # the template id (or the runtime form)
    text: str  # as served


_FMT = string.Formatter()


def _fills(text: str, domains: Dict[str, Tuple[str, ...]]) -> Iterator[str]:
    """The template with every slot at its first value, then each slot over its values (the others at the first)."""
    names = list(dict.fromkeys(n for _, n, _, _ in _FMT.parse(text) if n))
    base = {n: domains[n][0] for n in names}
    yield text.format(**base) if names else text
    for n in names:
        for v in domains[n][1:]:
            yield text.format(**{**base, n: v})


def _render(e: E, filled: str) -> str:
    t = " ".join(filled.split())
    return t.upper() if e.caps else t


def _deal_domains() -> Dict[str, Tuple[str, ...]]:
    d = dict(DOMAINS)
    for k in ("get", "give", "you_get", "you_give", "offer_get", "offer_give"):
        d[k] = DEAL_CARDS
    return d


def lines() -> Iterator[Line]:
    from catan_rl.deals import talk as deal_talk
    firsts: List[Tuple[str, str, bool]] = []  # each template's first fill, for the markers and swears
    for typ, pool in POOLS.items():
        for e in pool:
            key = TM.tid(typ, e.text)
            for k, filled in enumerate(_fills(e.text, DOMAINS)):
                t = _render(e, filled)
                if k == 0:
                    firsts.append((key, t, e.caps))
                yield Line("pool", key, t)
    for kind, texts in REPLY.items():
        for t in texts:
            firsts.append((f"reply:{kind}", t, False))
            yield Line("reply", f"reply:{kind}", t)
    dd = _deal_domains()
    for typ, pool in deal_talk.POOLS.items():
        for e in pool:
            key = TM.tid(typ, e.text)
            for k, filled in enumerate(_fills(e.text, dd)):
                t = _render(e, filled)
                if k == 0:
                    firsts.append((key, t, e.caps))
                yield Line("deal", key, t)
    marks = list(dict.fromkeys(m for ms in MARKERS.values() for m in ms))
    for key, t, caps in firsts:
        bare = re.sub(r"\b(?:%s)\b" % "|".join(sorted({w for _, w in marks})), "", t, flags=re.I)
        bare = " ".join(bare.split()) or t  # a line that has its own regional word gets the others in its place
        for m in marks:
            yield Line("marker", key, TM.apply_marker(bare, m, caps))
        for w in SWEARS:
            yield Line("swear", key, f"{w.upper()}, {t}" if t.isupper() else f"{w}, {t[:1].lower() + t[1:]}")
    for t in RUNTIME:
        yield Line("runtime", t, t)


class Spoken(NamedTuple):
    spoken: str
    served: Tuple[str, ...]  # every served line that sounds like this (first few)
    sources: Tuple[str, ...]  # their sources ("pool", "deal", ...), sorted


def spoken_lines(speakable=None) -> List[Spoken]:
    """Every distinct spoken line (``tts.speakable`` of the served text), in first-seen order."""
    if speakable is None:
        from catan_rl.voice.tts import speakable
    seen: Dict[str, Tuple[List[str], set]] = {}
    for ln in lines():
        s = speakable(ln.text)
        if not s:
            continue
        served, src = seen.setdefault(s, ([], set()))
        if len(served) < 3 and ln.text not in served:
            served.append(ln.text)
        src.add(ln.source)
    return [Spoken(s, tuple(v[0]), tuple(sorted(v[1]))) for s, v in seen.items()]


def words(text: str) -> List[str]:
    """The words of a spoken line as the audit counts them (letters, apostrophes inside, digits)."""
    from catan_rl.voice.pronounce import WORDS_RE
    return WORDS_RE.findall(text)


def lexicon(speakable=None) -> List[str]:
    """Every distinct word of every spoken line, lowercased and sorted: the audited lexicon."""
    return sorted({w.lower() for s in spoken_lines(speakable) for w in words(s.spoken)})


def counts(speakable=None) -> Dict[str, int]:
    sp = spoken_lines(speakable)
    out: Dict[str, int] = {}
    for s in sp:
        for src in s.sources:
            out[src] = out.get(src, 0) + 1
    return {"spoken_lines": len(sp), **dict(sorted(out.items()))}


def first_fill(text: str) -> Optional[str]:
    """A template's first fill (tests)."""
    return next(_fills(text, DOMAINS), None)
