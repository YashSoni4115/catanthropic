"""Talk-rate policy (Spec VA0): which candidate intents become lines after an action.

Priority intents (the speaker robbed or you robbed by the speaker, game over, a trade with you, a reply
to you, longest road or largest army changes that involve the speaker or you) are always eligible. Other
intents fire with probability P[type] x chattiness, only if the bot is off cooldown and no bot spoke
in the last QUIET actions. At most 1 line per bot and 2 bot lines per action. The only state is the
stored chat history (each bot's last line), so a resumed game behaves the same. Draws come from
the voice RNG (seed, action index, seat), never from a game stream.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

from catan_rl.voice.intents import RANK, Intent
from catan_rl.voice.profile import RATE_STREAM, VoiceProfile, voice_rng

MAX_LINES_PER_ACTION = 2
COOLDOWN = 40  # actions between a bot's optional lines
QUIET = 8  # no optional line if any bot spoke within this many actions
P: Dict[str, float] = {
    "greeting": 0.9, "my_placement": 0.25, "your_placement": 0.2, "seven_mine": 0.35, "seven_yours": 0.3,
    "seven_other": 0.1, "big_production": 0.25, "your_production": 0.15, "drought": 0.35, "robber_on_me": 0.35,
    "you_robbed_me": 0.6, "robber_by_me": 0.3, "my_city": 0.5, "my_settlement": 0.35, "your_city": 0.4,
    "your_settlement": 0.3, "your_road": 0.05, "lr_other": 0.4, "la_other": 0.4, "dev_bought_mine": 0.15,
    "dev_bought_yours": 0.2, "dev_played_mine": 0.35, "dev_played_yours": 0.35, "offer_mine": 0.04,
    "answer_yours": 0.3, "discard_mine": 0.35, "discard_yours": 0.2, "vp_threat": 0.5, "vp_mine": 0.7,
}


def last_spoke(chat: Sequence[dict]) -> Dict[str, int]:
    """Action index of each bot's latest line (greetings at version 0 do not start a cooldown)."""
    out: Dict[str, int] = {}
    for line in chat:
        if line["kind"] == "bot" and int(line["n"]) > 0:
            out[line["color"]] = int(line["n"])
    return out


def select(cands: List[Intent], n: int, seed: int, seats: Dict[str, int], profiles: Dict[str, VoiceProfile],
           chat: Sequence[dict]) -> List[Intent]:
    last = last_spoke(chat)
    quiet = bool(last) and n - max(last.values()) < QUIET
    chosen: List[Intent] = []
    for c in sorted({i.speaker for i in cands}, key=lambda x: seats[x]):
        mine = sorted((i for i in cands if i.speaker == c), key=lambda i: RANK[i.type])
        pri = [i for i in mine if i.priority]
        if pri:
            chosen.append(pri[0])
            continue
        if quiet or (c in last and n - last[c] < COOLDOWN):
            continue
        rng = voice_rng(RATE_STREAM, seed, n, seats[c])
        for i in mine:
            if rng.random() < min(1.0, P.get(i.type, 0.0) * profiles[c].chattiness):
                chosen.append(i)
                break
    chosen.sort(key=lambda i: (not i.priority, RANK[i.type], seats[i.speaker]))
    return chosen[:MAX_LINES_PER_ACTION]
