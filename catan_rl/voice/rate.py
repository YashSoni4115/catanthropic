"""Talk-rate policy (Spec VA2): only big moments speak, plus exchanges; target 15-25 bot lines per game.

Every candidate intent gets a chance ``prob(intent)`` (by type and facts: being robbed beats a tile hit, being
robbed twice in a row beats being robbed), times the bot's chattiness. Leader callouts get one caller per milestone,
robber pleas at most ``MAX_PLEAS`` bots, greetings at most 2 of 3 bots (director). Optional lines respect a
per-bot ``COOLDOWN`` (actions since the bot's last line) unless the chance is 1. At most
``MAX_LINES_PER_ACTION`` event lines per action; exchanges come on top (director). Soft cap (PM decisions
2026-12-11): once a game has ``SOFT_CAP`` unprompted bot lines (event lines and exchanges; the human drives replies and
idle nudges, so they never count and are never suppressed), only game over and a robbery or a block between the human
and the speaking bot may still speak; no exchanges (director). The only state is the stored chat, so a resumed game
behaves the same; draws come from the voice RNG (seed, action, seat).
"""
from __future__ import annotations

from typing import Dict, List, Sequence

from catan_rl.voice.intents import RANK, Intent
from catan_rl.voice.profile import RATE_STREAM, VoiceProfile, voice_rng

MAX_LINES_PER_ACTION = 2
MAX_PLEAS = 2
COOLDOWN = 15  # actions between a bot's optional lines
SOFT_CAP = 28  # unprompted bot lines in a game, then only the lines in after_cap()
PROMPTED = ("reply", "idle_nudge")  # lines the human drives: never counted toward the cap, never suppressed
P: Dict[str, float] = {
    "leader_callout": 0.8, "robber_plea": 0.05, "blocked": 0.75, "trade_bots": 0.1, "win_mine": 1.0, "win_yours": 1.0,
    "win_other": 1.0, "lr_mine": 0.45, "la_mine": 0.45, "lr_lost": 0.45, "la_lost": 0.45, "lr_yours": 0.25, "la_yours": 0.25,
    "lr_other": 0.06, "la_other": 0.06, "vp_mine": 0.25, "answer_yours": 0.15, "trade_done": 0.12, "big_production": 0.04,
    "drought": 0.06, "my_city": 0.05, "my_settlement": 0.02, "your_city": 0.05, "your_settlement": 0.02, "your_road": 0.01,
    "your_production": 0.03, "dev_bought_mine": 0.02, "dev_bought_yours": 0.04, "discard_mine": 0.06, "discard_yours": 0.03,
    "seven_mine": 0.02, "seven_yours": 0.02, "seven_other": 0.01, "my_placement": 0.03, "your_placement": 0.05,
}


def prob(i: Intent) -> float:
    f, t = i.facts, i.type
    if t in ("robber_on_me", "you_robbed_me"):
        if f.get("victim") == "me":
            return 0.6 if f.get("again") else 0.15 if t == "robber_on_me" else 0.4
        return 0.03  # the robber only sits on one of the bot's tiles
    if t == "robber_by_me":
        return 0.25 if f.get("victim") == "you" else 0.1 if f.get("victim") else 0.0
    if t == "dev_played_yours":
        return 0.8 if (f.get("taken") or {}).get("me") else 0.06
    if t == "dev_played_mine":
        return 0.35 if f.get("card") == "monopoly" else 0.05
    if t in ("win_yours", "win_other") and f.get("close"):
        return 1.0
    if t == "answer_yours" and f.get("answer") == "no":
        return 0.05
    return P.get(t, 0.0)


def last_spoke(chat: Sequence[dict]) -> Dict[str, int]:
    """Action index of each bot's latest line (greetings at version 0 do not start a cooldown)."""
    out: Dict[str, int] = {}
    for line in chat:
        if line["kind"] == "bot" and int(line["n"]) > 0:
            out[line["color"]] = int(line["n"])
    return out


def capped(chat: Sequence[dict]) -> bool:
    """The game has said ``SOFT_CAP`` unprompted bot lines (event lines and exchanges)."""
    return sum(1 for x in chat if x.get("kind") == "bot" and x.get("intent") not in PROMPTED) >= SOFT_CAP


def after_cap(i: Intent) -> bool:
    """An event line a capped game still says (at its usual chance): game over, the human stealing from the speaking
    bot, the speaking bot stealing from the human, the human's settlement blocking the speaking bot."""
    f = i.facts
    return (i.type in ("win_mine", "win_yours", "win_other") or (i.type == "you_robbed_me" and f.get("victim") == "me")
            or (i.type == "robber_by_me" and f.get("victim") == "you") or (i.type == "blocked" and f.get("blocker") == "you"))


def select(cands: List[Intent], n: int, seed: int, seats: Dict[str, int], profiles: Dict[str, VoiceProfile],
           chat: Sequence[dict]) -> List[Intent]:
    if capped(chat):
        cands = [i for i in cands if after_cap(i)]
    last = last_spoke(chat)
    chosen: List[Intent] = []
    rngs = {c: voice_rng(RATE_STREAM, seed, n, seats[c]) for c in sorted({i.speaker for i in cands}, key=lambda x: seats[x])}
    group = voice_rng(RATE_STREAM, seed, n, 9)  # one draw per action for one-of-many choices

    def chance(i: Intent) -> float:
        return min(1.0, prob(i) * profiles[i.speaker].chattiness)

    def rested(c: str) -> bool:
        return c not in last or n - last[c] >= COOLDOWN

    # a leader milestone: one caller (chattier bots more likely)
    calls = [i for i in cands if i.type == "leader_callout"]
    if calls and group.random() < P["leader_callout"]:
        w = [profiles[i.speaker].chattiness for i in calls]
        chosen.append(calls[int(group.choice(len(calls), p=[x / sum(w) for x in w]))])
    # robber pleas: at most MAX_PLEAS bots, each by its own chance
    pleas = [i for i in cands if i.type == "robber_plea"]
    for i in sorted(pleas, key=lambda i: group.random()):
        if sum(1 for c in chosen if c.type == "robber_plea") < MAX_PLEAS and rested(i.speaker) and \
                rngs[i.speaker].random() < chance(i):
            chosen.append(i)
    taken = {i.speaker for i in chosen}
    for c in rngs:
        if c in taken:
            continue
        for i in sorted((i for i in cands if i.speaker == c and i.type not in ("leader_callout", "robber_plea")),
                        key=lambda i: RANK[i.type]):
            u = rngs[c].random()
            if prob(i) >= 1.0 or (rested(c) and u < chance(i)):  # a must-say moment ignores chattiness and cooldown
                chosen.append(i)
                break
    chosen.sort(key=lambda i: (RANK[i.type], seats[i.speaker]))
    return chosen[:MAX_LINES_PER_ACTION]
