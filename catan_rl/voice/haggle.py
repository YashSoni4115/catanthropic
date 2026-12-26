"""Haggling: ask a bot why it wants a trade, and argue when a bot questions yours.

A bot questions your offer only when it gains from it but thinks you gain more (its own value head). Your typed answer
can turn that "no" into a "yes"; it can never make a bot take a trade that hurts it, and the near-win rule is
unchanged. Claims about who is ahead or how many cards you hold are checked against public counts. Lines are written
(rules, no model).
"""
from __future__ import annotations

import re
from typing import Dict, Optional, Sequence

WHY = re.compile(r"\b(why|how come|what for|what do (you|u) need|need (it|this|that) for|whats (it|this|that) for)\b")
PROMISE = re.compile(r"\b(promise|swear|i (wont|will not) (rob|block)|ill (leave|not rob|not block)|i got (you|u)|alliance|team up)\b")
BEHIND = re.compile(r"\b(not (even )?(winning|close|ahead|op)|im (so |way )?(behind|losing|last)|(youre|ur) (winning|ahead)|less points)\b")
BROKE = re.compile(r"\b(broke|no cards|barely (have )?(any|anything)|nothing in (my )?hand|hardly any)\b")
PLEA = re.compile(r"\b(please|pls|plz|come on|cmon|help me|i (really )?need|do me a favou?r|be nice)\b")
FEW_CARDS = 3

QUESTIONS = (
    "hmm ur doing pretty well tho, why should i help u?",
    "that helps u more than me ngl. convince me",
    "u kinda op rn, why would i trade?",
    "wait, whats in it for me? u look strong",
    "nah hold on, give me one good reason",
)
YES = {
    "promise": ("ok deal, but i'm holding u to that", "fine, dont make me regret it", "alright, u better keep ur word"),
    "behind": ("ok fair, ur not the problem rn", "true, fine, deal", "yeah alright, ur not that scary"),
    "broke": ("lol ok u do look broke, deal", "fine, take it, poor thing", "ok ok, i feel bad"),
    "plea": ("fine, since u asked nicely", "ok ok, just this once", "alright, deal"),
}
NO = {
    "lie_behind": ("lol ur literally ahead, no", "nice try, i can count points", "u are not behind, pass"),
    "lie_broke": ("u have plenty of cards lol, no", "broke? i can see ur hand size", "nah u got cards"),
    "distrust": ("u said that last time and robbed me", "not falling for that again", "ur word means nothing now lol"),
    "weak": ("not convinced, pass", "nah, thats not a reason", "hard pass", "no shot"),
}


def judge(text: str, you_lead: bool, your_cards: int, trusted: bool) -> tuple:
    """(accept, reason) for your answer. ``you_lead``: you have the most visible points (or tie); ``trusted``: you have
    not robbed this bot since it last took your word."""
    t = (text or "").lower().replace("'", "").replace("\u2019", "")
    if PROMISE.search(t):
        return (True, "promise") if trusted else (False, "distrust")
    if BEHIND.search(t):
        return (False, "lie_behind") if you_lead else (True, "behind")
    if BROKE.search(t):
        return (True, "broke") if your_cards <= FEW_CARDS else (False, "lie_broke")
    if PLEA.search(t) and not you_lead:
        return (True, "plea")
    return (False, "weak")


def pick(pool: Sequence[str], k: int) -> str:
    return pool[k % len(pool)]


def why(want: Dict[str, int], spare: Dict[str, int], needs: Sequence[str], k: int) -> str:
    """A bot's reason for the trade it offered: ``want`` it gets, ``spare`` it gives, ``needs`` its own most wanted."""
    needed = next((r for r in needs if r in want), None)
    w, s = needed or next(iter(want)), next(iter(spare))
    if needed:
        return pick((f"i really need {w} for my next build", f"short on {w}, thats all",
                     f"need {w} bad, i can spare the {s}"), k)
    return pick((f"{w} is worth more to me than {s} rn", f"got {s} to spare, rather have {w}",
                 f"just evening out my hand, want {w}"), k)


def asks_why(text: str) -> bool:
    return bool(WHY.search((text or "").lower().replace("'", "")))
