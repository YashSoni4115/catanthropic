"""Checks on a generated table-talk line against the situation it was written for (public facts only).

``check(line, rec, seed_lines=())`` -> a list of problems (empty: keep it). A line is kept only if it names players
that are in the game, quotes only numbers its situation has, is short, says nothing about a hand, uses "they"
for a player, and is not a copy of a seed line or one already kept (``seen``).
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Set

COLOURS = ("red", "blue", "white", "orange", "green", "yellow", "purple", "pink", "black", "brown")  # any could be named
MAX_WORDS = 16
HAND_WORDS = re.compile(r"\b(your hand|ur hand|you have \d+ (wood|brick|sheep|wheat|ore)|you hold|holding a (knight|monopoly|victory))\b")
GENDER = re.compile(r"\b(he|she|him|her|his|hers)\b")


def numbers_in(rec: Dict[str, Any]) -> Set[int]:
    nums: Set[int] = set(range(0, 4))  # small counts are always fine ("once", "twice", "3 cards")
    for k in ("vps", "cards"):
        nums.update(int(v) for v in rec[k].values())
    for f in rec["facts"]:
        nums.update(int(v) for v in f["data"].values() if isinstance(v, int) and not isinstance(v, bool))
    for t in rec["table_talk"]:
        nums.update(int(x) for x in re.findall(r"\d+", t["text"]))
    nums.update(int(x) for x in re.findall(r"\d+", rec["board"]))
    nums.update(int(x) for x in re.findall(r"\d+", " ".join(rec["moves"] + rec["memory"]["facts"])))
    return nums


def check(line: str, rec: Dict[str, Any], seen: Iterable[str] = ()) -> List[str]:
    out: List[str] = []
    text = line.strip()
    low = text.lower()
    words = re.findall(r"[a-z']+|\d+", low)
    if not text or len(words) > MAX_WORDS:
        out.append("empty or too long")
    if "\n" in text or any(ord(ch) > 127 for ch in text):
        out.append("not plain one-line text")
    named = {w for w in words if w in COLOURS}
    if rec["speaker"].lower() in named:
        out.append("names itself")
    if any(c not in {x.lower() for x in rec["vps"]} for c in named):
        out.append("names a player not in the game")
    if any(int(n) not in numbers_in(rec) for n in re.findall(r"\d+", low)):
        out.append("number not in the situation")
    if HAND_WORDS.search(low):
        out.append("talks about a hidden hand")
    if GENDER.search(low):
        out.append("gendered pronoun for a player")
    if low in {s.lower().strip() for s in seen}:
        out.append("repeat")
    return out


# per situation: (a pattern the line must keep, a pattern that would flip or invent the meaning)
VENT_BAN = r"\b(again|cheat\w*|tiles?|desert|archenem\w*|nice|oh nice|total|hates?)\b"
EVENT = r"\b(rolled|roll|got|claimed|scored|landed|won|stole|robbed|hit|lucky|streak|surround|overwhelm)\b"
MEANING = {
    "deflect_when_ahead": (r"\b(on|at|has|have|with) \d", EVENT),
    "leader_close": (r"\d", r"\b(rolled|roll|claimed|scored|landed|won|stole|robbed|lucky|streak)\b"),
    "hidden_points": (r"\bdev|card|knight|\b9\b", r"\b(rolled|usually|most games|skip)\b"),
    "i_lead": (r"\b(me|my|i)\b", r"\b(them|their)\b|" + VENT_BAN),
    "robber_on_me": (r"\b(me|my|i|i'm)\b", r"\b(them|their|kill)\b|" + VENT_BAN),
    "last_fair_trade": (r"\bnot (winning|ahead|leading)|\b(behind|losing|last)\b", r"\b(ahead|streak|rolling|taking over|concede|give up|got this|screwed)\b"),
    "last_robber": (r"\b(robber|cards?)\b", r"\b(them|their)\b"),
    "discard": (r"\b(discard|toss|drop|get rid|lose|losing)\b", r"\b(screwed|totally)\b"),
}

STRETCH = re.compile(r"(.)\1{3,}")  # "TALLLLLLLE"


def check_rewrite(line: str, base: str, rec: Dict[str, Any], seen: Iterable[str] = (), seed_id: str = "") -> List[str]:
    """A reworded version of ``base`` (a line with its facts already filled in by code): the normal checks, plus it may
    name only the colours and numbers the base line names, and may not stretch letters."""
    out = check(line, rec, seen)
    low, b = line.lower(), base.lower()
    if set(re.findall(r"[a-z]+", low)) & set(COLOURS) - set(re.findall(r"[a-z]+", b)):
        out.append("colour not in the base line")
    if set(re.findall(r"\d+", low)) - set(re.findall(r"\d+", b)):
        out.append("number not in the base line")
    if STRETCH.search(low):
        out.append("stretched letters")
    must, never = MEANING.get(seed_id, (None, None))
    if must and not re.search(must, low):
        out.append("lost the meaning")
    if never and re.search(never, low):
        out.append("changed the meaning")
    if low.strip(" .!?") == b.strip(" .!?"):
        out.append("same as the base line")
    return out
