"""Spec VA5b: the local reply model rephrases a planned reply line, under the plan as hard constraints.

The plan (responder, act, stance, who it names, cited facts) is decided by game logic and realized by a template line
first. The model only rewrites that line in a friend's texting voice. ``check`` keeps its line only if:
  * its words, fillers aside, are the template line's words in the same order, some maybe dropped (so a "no" or a
    "not" can't move to another player or clause: "nah ur the threat" never becomes "ur the threat? nah"), and it uses
    no word of the message it answers (so it can't add a claim like "ur the leader");
  * it still mentions every player, the speaker ("i", "im", "me", ...) and number the template line does, in order,
    and keeps every negation word ("not red, blue" never becomes "blue", "in" never becomes "out");
  * it uses plain characters and adds at most one texting filler the line lacks ("ngl", "tho", ...).
The caller also applies the content validator and the no-repeat memory. Otherwise the template line is served.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

PHRASE_SYSTEM = """You rewrite one chat line from a casual Catan game night so it sounds like a friend texting. Keep the exact meaning and keep the line's own words in the same order: the same players and numbers, the same "no" and "not" words, and no new facts. You may drop a word or add at most one filler like ngl, fr, tbh, lol, bro or tho. Lowercase texting style, no final period, under 14 words, no emojis, no quotes. Output only the rewritten line."""


def phrase_messages(message: str, line: str) -> List[Dict[str, str]]:
    return [{"role": "system", "content": PHRASE_SYSTEM},
            {"role": "user", "content": f'Your friend wrote: "{message}"\nYour reply: {line}\nRewritten reply:'}]


NAMES = ("red", "blue", "orange", "white")
SECOND = frozenset({"u", "ur", "you", "your", "youre", "urs", "yourself", "urself"})
FIRST = frozenset({"i", "im", "me", "my", "mine", "ive", "ill", "id", "myself"})
NEGATIONS = frozenset({"nah", "no", "nope", "not", "never", "dont", "isnt", "aint", "wasnt", "didnt", "cant", "wont",
                       "nobody", "nothing", "doesnt", "shouldnt", "wouldnt"})
# The only words a rewrite may add to the template line's own: texting fillers that carry no stance (at most one the
# line lacks, none more often than there; regional words like "dude" or "mate" stay with the template's accent, and
# "yeah", "ok", "bet" or "idk" would agree or hedge, so they come only from the line).
TEXTING = frozenset("""ngl fr tbh lol lmao bro bruh man tho rn uh hmm haha like so really kinda literally honestly
    lowkey""".split())
MAX_NEW_FILLERS = 1
PLAIN = re.compile(r"[a-z0-9 ,.?!']+")


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9']+\??", text.lower().replace("\u2019", "'"))


def _norm(text: str) -> List[str]:
    return [w.rstrip("?").replace("'", "") for w in _words(text)]


def names_in(text: str) -> List[str]:
    """The players a line names: colours, plus "you" for the human when it speaks to them (u, ur, you)."""
    w = _norm(text)
    out = [n for n in NAMES if n in w]
    if any(x in SECOND for x in w):
        out.append("you")
    return out


def numbers_in(text: str) -> List[str]:
    return re.findall(r"\d+", text)


def mentions(text: str) -> List[str]:
    """The players (a colour, "you", "me" for the speaker) and numbers a line mentions, in order, each run of the
    same mention counted once ("u know ur winning": you)."""
    out: List[str] = []
    for w in _norm(text):
        m = w if w in NAMES or w.isdigit() else "you" if w in SECOND else "me" if w in FIRST else None
        if m is not None and (not out or out[-1] != m):
            out.append(m)
    return out


def negations(text: str) -> List[str]:
    """The line's negation words in order ("nah", "not", "dont", ...)."""
    return [w for w in _norm(text) if w in NEGATIONS]


def ordered(out: str, template: str) -> bool:
    """The rewrite's words, fillers aside, are a subsequence of the template line's (its own words, in its order)."""
    rest = iter([w for w in _norm(template) if w not in TEXTING])
    return all(w in rest for w in _norm(out) if w not in TEXTING)


def fillers_ok(out: str, template: str) -> bool:
    """At most ``MAX_NEW_FILLERS`` fillers the template line lacks, and no filler more often than there."""
    o, t = _norm(out), _norm(template)
    fill = [w for w in o if w in TEXTING]
    return (sum(w not in t for w in fill) <= MAX_NEW_FILLERS
            and all(fill.count(w) <= max(1, t.count(w)) for w in set(fill)))


def check(out: Optional[str], template: str) -> bool:
    """The model's rewrite keeps the plan: plain characters, the template line's words in its order (fillers aside),
    all of its mentions (players, speaker, numbers) and negation words, and at most one added filler. The content
    validator and the no-repeat memory are applied by the caller."""
    if not out or not out.strip() or not PLAIN.fullmatch(out):
        return False
    return (ordered(out, template) and mentions(out) == mentions(template)
            and negations(out) == negations(template) and fillers_ok(out, template))
