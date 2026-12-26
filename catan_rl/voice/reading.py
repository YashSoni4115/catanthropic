"""The meaning of what a player typed, and what the bot does about it.

A model turns the typed text into a *reading* (a small dict, below); this module checks a reading is well formed and
decides yes/no from public facts. The model never decides: the bot's answer line has to match ``decide``.

reading = {"act": ..., plus the fields that act uses}
  counter_offer {give|add: {resource: n}}   reason {reason: build|need|other}   claim {claim: behind|few_cards|bot_ahead}
  promise {promise: no_rob|no_block|help_later}   plea   refuse   accept   question {about: why_trade|what_want}
  accuse {about: robbed_me|blocked_me|lying}   smalltalk {kind: hello|how_are_you|gg|thanks|good_luck|bye}
  recruit {targets: [colour]}   insult   other
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

RES = ("wood", "brick", "sheep", "wheat", "ore")
ACTS = {"counter_offer", "reason", "claim", "promise", "plea", "refuse", "accept", "question", "accuse", "smalltalk",
        "recruit", "insult", "other"}
FIELDS = {"counter_offer": {"give", "add"}, "reason": {"reason"}, "claim": {"claim"}, "promise": {"promise"},
          "question": {"about"}, "accuse": {"about"}, "smalltalk": {"kind"}, "recruit": {"targets"}}
CHOICES = {"reason": {"build", "need", "other"}, "claim": {"behind", "few_cards", "bot_ahead"},
           "promise": {"no_rob", "no_block", "help_later"}, "question": {"about": {"why_trade", "what_want"}},
           "accuse": {"robbed_me", "blocked_me", "lying"},
           "smalltalk": {"hello", "how_are_you", "gg", "thanks", "good_luck", "bye"}}
FEW_CARDS = 3


def valid(r: Any) -> bool:
    """Is ``r`` a well-formed reading? (A bad one is treated as ``other`` by the caller.)"""
    if not isinstance(r, dict) or r.get("act") not in ACTS:
        return False
    act = r["act"]
    extra = set(r) - {"act"} - FIELDS.get(act, set())
    if extra:
        return False
    if act in ("counter_offer",):
        d = r.get("give") or r.get("add")
        return isinstance(d, dict) and bool(d) and all(k in RES and isinstance(v, int) and 0 < v <= 4 for k, v in d.items())
    if act == "reason":
        return r.get("reason") in CHOICES["reason"]
    if act == "claim":
        return r.get("claim") in CHOICES["claim"]
    if act == "promise":
        return r.get("promise") in CHOICES["promise"]
    if act in ("question", "accuse"):
        return r.get("about") in (CHOICES[act] if act == "accuse" else CHOICES["question"]["about"])
    if act == "smalltalk":
        return r.get("kind") in CHOICES["smalltalk"]
    if act == "recruit":
        t = r.get("targets")
        return isinstance(t, list) and bool(t) and all(isinstance(c, str) for c in t)
    return True


def decide(r: Dict[str, Any], *, you_lead: bool, your_cards: int, trusted: bool, value_ok: bool = False,
           target_lead: Optional[bool] = None) -> Tuple[str, str]:
    """(decision, reason): decision is ``accept``, ``decline`` or ``none`` (nothing to decide).
    ``you_lead``: the other player has the most visible points (or ties); ``trusted``: they have not robbed this bot
    since it last took their word; ``value_ok``: the trade, with what they offered, is worth it to the bot (the value
    head says so); ``target_lead``: for ``recruit``, the player they name is leading or near winning."""
    act = r["act"]
    if act == "promise":
        return ("accept", "promise") if trusted else ("decline", "distrust")
    if act == "claim":
        c = r["claim"]
        if c == "behind":
            return ("decline", "lie_behind") if you_lead else ("accept", "behind")
        if c == "few_cards":
            return ("accept", "broke") if your_cards <= FEW_CARDS else ("decline", "lie_broke")
        return ("none", "bot_ahead")
    if act == "plea":
        return ("decline", "weak") if you_lead else ("accept", "plea")
    if act == "counter_offer":
        return ("accept", "offer") if value_ok else ("decline", "offer")
    if act == "reason":
        return ("decline", "weak")
    if act == "refuse":
        return ("decline", "dropped")
    if act == "accept":
        return ("accept", "deal")
    if act == "recruit":
        return ("accept", "target") if target_lead else ("decline", "target")
    if act == "accuse":
        return ("none", "leader" if you_lead else "other")
    return ("none", act)


def meaning(r: Dict[str, Any]) -> str:
    """A short plain description of a reading, used as the focus note in training and in live prompts."""
    a = r["act"]
    if a == "counter_offer":
        d = r.get("give") or r.get("add")
        what = " and ".join(f"{n} {k}" for k, n in d.items())
        return f"they {'offer' if 'give' in r else 'add'} {what}"
    if a == "reason":
        return {"build": "they say they need it to build", "need": "they say they need it", "other": "they give a reason"}[r["reason"]]
    if a == "claim":
        return {"behind": "they say they are behind", "few_cards": "they say they have almost no cards",
                "bot_ahead": "they say I am ahead"}[r["claim"]]
    if a == "promise":
        return {"no_rob": "they promise not to rob me", "no_block": "they promise not to block me",
                "help_later": "they promise to help me later"}[r["promise"]]
    if a == "question":
        return "they ask why I want this trade" if r["about"] == "why_trade" else "they ask what I want for it"
    if a == "accuse":
        return {"robbed_me": "they complain I robbed them", "blocked_me": "they complain I blocked them",
                "lying": "they say I am lying"}[r["about"]]
    if a == "smalltalk":
        return {"hello": "they say hello", "how_are_you": "they ask how I am", "gg": "they say gg", "thanks": "they thank me",
                "good_luck": "they wish me luck", "bye": "they say bye"}[r["kind"]]
    if a == "recruit":
        return "they ask me to go after " + " and ".join(r["targets"])
    return {"plea": "they plead", "refuse": "they turn the deal down", "accept": "they agree to the deal",
            "insult": "they trash talk me", "other": "I am not sure what they mean"}[a]
