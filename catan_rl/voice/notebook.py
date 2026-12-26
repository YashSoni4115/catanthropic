"""The memory block: what has happened between the players, written short for a chat model.

``notebook(marks, chat, listener, speaker, now)`` -> {"facts", "older", "recent"}: ``facts`` (who robbed whom and
how often, grudges, a deal ignored, what a player claimed about themselves, a promise), ``recent`` (the last few chat
lines word for word) and ``older`` (every earlier chat line squished into one short sentence of counts, so the
block stays the same size however long the game runs). Built only from the public record the director already keeps
(its marks and its chat), the same every time, with "me" the speaker and every other player, the human included, by colour.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

RECENT_LINES = 6     # chat lines kept word for word
RECENT_MOVES = 15    # a robbery this recent is "just now"
STALE_MOVES = 120    # an older robbery is forgotten
MAX_FACTS = 8
SQUISH = {  # chat intent -> (singular, plural) words for the squished older chat
    "deal_pitch": "pitched a deal", "deal_follow": "reminded about a deal", "deal_answer": "answered a deal",
    "roll_plea": "begged for a roll", "blocked": "complained about being blocked", "robber_by_me": "robbed someone",
    "leader_target": "called for a target", "idle_nudge": "nudged", "greeting": "said hi", "exchange": "joined an exchange",
    "reply": "replied", "question_offer": "questioned a trade", "settle_offer": "ruled on a trade",
}


def _who(c: Optional[str], speaker: str, listener: str) -> str:
    """"me" for the speaker, the colour for everyone else: the human is a player like any other (``listener`` is kept
    for the callers' sake)."""
    return "me" if c == speaker else (c or "").lower()


def notebook(marks: Sequence[Dict[str, Any]], chat: Sequence[Dict[str, Any]], listener: str, speaker: str, now: int,
             promised: Sequence[str] = ()) -> Dict[str, Any]:
    nm = lambda c: _who(c, speaker, listener)
    facts: List[str] = []

    robs = [m for m in marks if m["kind"] == "rob" and m.get("victim")]
    pairs = Counter((m["actor"], m["victim"]) for m in robs)
    last = {}
    for m in robs:
        last[(m["actor"], m["victim"])] = m["n"]
    for (a, v), k in sorted(pairs.items(), key=lambda kv: (-last[kv[0]], kv[0])):
        ago = now - last[(a, v)]
        if ago > STALE_MOVES:
            continue
        when = "just now" if ago <= RECENT_MOVES else f"{ago} moves ago"
        times = "once" if k == 1 else f"{k} times"
        who = "i" if a == speaker else nm(a)
        facts.append(f"{who} robbed {nm(v)} {times}, last {when}")
        if v != speaker and (k >= 2 or ago <= RECENT_MOVES):
            facts.append(f"{nm(v)} has a grudge on {nm(a)}")
        if v == speaker and (k >= 2 or ago <= RECENT_MOVES):
            facts.append(f"i owe {nm(a)} one")

    humans = [x for x in chat if x["kind"] == "human"]
    for x in reversed(humans):
        cl = x.get("claim")
        if cl and now - int(x.get("n", 0)) <= 60:
            facts.append(f"{nm(x['color'])} claimed \"{cl['kind']}\" (they were on {cl.get('vp')} points then)")
            break
    for bot in promised:
        if bot == speaker:
            facts.append(f"{nm(listener)} promised me they wouldnt rob me")
    pitched = [x for x in chat if x.get("intent") == "deal_follow" and x["kind"] == "bot"]
    if pitched and pitched[-1]["color"] == speaker:
        facts.append(f"i pitched {nm(listener)} a deal and they ignored it")

    lines = [x for x in chat if x["kind"] in ("bot", "human")]
    recent = lines[-RECENT_LINES:]
    older = lines[:-RECENT_LINES]
    squished = ""
    if older:
        c = Counter((x["color"], SQUISH.get(x.get("intent"), "talked") if x["kind"] == "bot" else "talked") for x in older)
        squished = "earlier: " + ", ".join(f"{nm(col)} {what}" + (f" x{k}" if k > 1 else "")
                                           for (col, what), k in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:5])
    return {"facts": facts[:MAX_FACTS], "older": squished,
            "recent": [f"{nm(x['color'])}: {x['text']}" for x in recent]}


def render(block: Dict[str, Any]) -> str:
    out = list(block["facts"])
    if block["older"]:
        out.append(block["older"])
    if block["recent"]:
        out.append("last said: " + " | ".join(block["recent"]))
    return "\n".join(out)
