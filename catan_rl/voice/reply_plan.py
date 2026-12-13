"""Spec VA5b: who answers a chat message, in which role, and what each responder says (game logic plans the reply;
templates, and optionally the local model, only phrase it).

Responders come from public information only (the reading of the message, the public state, the saved chat and the
public actions, and the voice RNG), except one case the spec asks for: a defence when no bot targeted you recently is
answered by "the bot whose top threat you are", which each bot decides alone from its own signals in a public order
(the VA4 per-bot rule). Each responder's stance and the facts it cites come from its own signals and public facts:
``stance`` maps its claimed top threat (its real one, or a bluff per its VA4 schedule) to a template condition.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

ACCUSE_WINDOW = 100  # actions: a bot that targeted or robbed you this recently answers your defence
TALK_WINDOW = 4  # chat lines: what counts as "just said" (agree, the topic of a follow-up)
P_PILE = 0.35  # a taunt at a bot: another bot piles on
P_BACK = 0.3  # a bot you recruited against, when another joins in: it gets the last word
LR, LA = "longest road", "largest army"
STATING = {"pushback", "in_out", "defend", "who_winning", "is_winning"}  # roles whose line states the bot's threat


@dataclass
class Step:
    bot: str  # the responder (engine colour)
    role: str
    about: Optional[str] = None  # the engine colour the message is about (its target), if any
    wish: bool = False  # a defence with no recent accuser: answers only if its own top threat is you
    accuser: bool = False  # a defence: this bot went after you recently (it may say "my bad" when it backs off)


def leader(pub: Dict[str, Any], human: Optional[str] = None) -> str:
    """The player with the most visible VP. On a tie a bot is preferred (then seat order), so you are "the leader"
    only when you strictly lead."""
    order = pub["seat_order"]
    return max(order, key=lambda c: (int(pub["players"][c]["victory_points"]), c != human, -order.index(c)))


def resolve(reading: Dict[str, Any], human: str, bots: Sequence[str], pub: Dict[str, Any]) -> List[str]:
    """The reading's targets as engine colours ("leader" is whoever has the most visible VP, maybe you)."""
    out: List[str] = []
    for t in reading.get("targets") or []:
        c = leader(pub, human) if t == "leader" else str(t).upper()
        if (c in bots or c == human) and c not in out:
            out.append(c)
    return out


def responders(reading: Dict[str, Any], qkind: str, human: str, bots: Sequence[str], targets: List[str],
               accusers: List[str], last_replier: Optional[str], last_speaker: Optional[str], wronged: Optional[str],
               rng) -> List[Step]:
    """1-2 responders and their roles (public; the defence fallback lists every bot as a wish, in a public order)."""
    act = reading["act"]
    addr = str(reading["addressee"]).upper() if reading.get("addressee") else None
    e = addr if addr in bots else None
    x = targets[0] if targets else None
    mentions = [m.upper() for m in reading.get("mentions") or [] if m.upper() in bots]

    def pick(excl=()) -> Optional[str]:
        cands = [b for b in bots if b not in excl]
        pref = [b for b in cands if b != last_replier] or cands
        return pref[int(rng.integers(len(pref)))] if pref else None

    first = e or (mentions[0] if mentions else None)
    if act in ("recruit", "accuse"):
        if x is None:
            return [Step(first or pick(), "unclear")]
        if x == human:
            return [Step(e or pick(), "you_lead", about=human)]
        steps = [Step(e, "in_out", about=x)] if e and e != x else []
        steps.append(Step(x, "pushback", about=x))
        if len(steps) < 2:
            o = pick({x, e})
            if o:
                steps.append(Step(o, "in_out", about=x))
        return steps
    if act == "defend":
        order: List[str] = []
        for c in ([e] if e else []) + [t for t in targets if t in bots] + list(accusers):
            if c and c not in order:
                order.append(c)
        if order:
            return [Step(c, "defend", about=human, accuser=c in accusers) for c in order[:2]]
        perm = [bots[int(i)] for i in rng.permutation(len(bots))]
        return [Step(c, "defend", about=human, wish=True) for c in perm]
    if act == "taunt":
        if x in bots:
            steps = [Step(e, "pile_on", about=x)] if e and e != x else []
            steps.append(Step(x, "comeback", about=x))
            if len(steps) < 2 and rng.random() < P_PILE:
                o = pick({x, e})
                if o:
                    steps.append(Step(o, "pile_on", about=x))
            return steps
        return [Step(e or pick(), "comeback", about=None)]
    if act == "question":
        c = e or (x if x in bots else None) or first or pick()
        role = {"who_winning": "who_winning", "is_winning": "is_winning", "longest_road": "title",
                "largest_army": "title", "points": "count", "cards": "count", "dev_cards": "count", "why": "why",
                "advice": "advice",
                "plan": "plan", "trade": "trade", "turn": "turn"}.get(qkind, "question")
        if role == "is_winning" and (x is None or x == c):
            role = "who_winning" if x is None else "pushback"
        return [Step(c, role, about=x)]
    if act == "agree":
        return [Step(e or last_speaker or first or pick(), "ack")]
    if act == "apology":
        return [Step(first or wronged or pick(), "apology")]
    if act == "smalltalk":
        return [Step(first or pick(), "small")]
    return [Step(first or pick(), "other")]


def stance(role: str, said: Optional[str], about: Optional[str], human: str, speaker: str, accuser: bool = False
           ) -> Optional[str]:
    """The template condition for a responder's line, from its claimed top threat ``said`` (None: no signals). A bot
    that did not go after you backs off calmly ("relax, red is the one we're watching"), never with a "my bad"."""
    if said is None:
        return None
    you = said == human
    if role == "pushback":
        return "pb_you" if you else "pb_bot"
    if role == "in_out":
        return "in" if said == about else "out_you" if you else "out_bot"
    if role == "defend":
        return "argue" if you else "back_off" if accuser else "calm"
    if role == "who_winning":
        return "ww_you" if you else "ww_bot"
    if role == "is_winning":
        return "isw_yes" if said == about else "isw_no_you" if you else "isw_no_bot"
    if role == "why":
        return "why_you" if you else "why_other"
    if role == "advice":
        return "advice_self" if you else "advice"
    if role == "comeback":
        return "cb_you" if you else "cb"
    return None


def states(cond: Optional[str]) -> bool:
    """The line names who the bot thinks the threat is (one step of its VA4 bluff schedule)."""
    return cond in ("pb_you", "pb_bot", "in", "out_you", "out_bot", "argue", "back_off", "calm", "ww_you", "ww_bot",
                    "isw_yes", "isw_no_you", "isw_no_bot", "why_you", "advice", "cb_you")


def named(cond: Optional[str], role: str, about: Optional[str], said: Optional[str], human: str) -> Optional[str]:
    """The player the line is about (for the topic of a follow-up and the accusers of a later defence)."""
    if cond in ("in", "isw_yes") or role in ("pile_on",):
        return about
    if cond in ("pb_you", "out_you", "argue", "ww_you", "isw_no_you", "why_you", "cb_you") or role == "you_lead":
        return human
    if cond in ("pb_bot", "out_bot", "back_off", "calm", "ww_bot", "isw_no_bot", "advice"):
        return said
    return about


def public_facts(pub: Dict[str, Any], c: Optional[str]) -> Dict[str, Any]:
    """Public facts about player ``c``: visible VP, resource cards and dev cards held, and a title it holds."""
    if c is None or c not in pub["players"]:
        return {}
    p = pub["players"][c]
    title = LR if p.get("has_road") else LA if p.get("has_army") else None
    return {"vp": int(p["victory_points"]), "cards": int(p["num_resources"]), "devs": int(p["num_dev_cards"]),
            "title": title}
