"""Spec VA6 no-regress: digests of the moves of fixed games, to compare deals-off play with the base commit (342bac5).

Runs on any checkout (only APIs the base commit has): eval-harness games (L2 with trading vs 3 value_function+resp) and
web-session games (three L2 bots, a scripted human that types offers and chats). Prints {game: [n_actions, sha256]}.

    .venv-rl/bin/python scripts/va6_base_moves.py > catan_rl/tests/fixtures/va6_base_moves.json
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from catan_rl.env import CatanEnv  # noqa: E402
from catan_rl.eval import match as M  # noqa: E402

CK = "checkpoints/ppo_FINAL.pt"
EVAL = [(301514, r) for r in range(4)] + [(301515, 0)]
WEB = [301516, 301517]


def digest(records) -> list:
    rows = [f"{r.action.color.value}|{r.action.action_type.value}|{r.action.value}" for r in records]
    return [len(rows), hashlib.sha256("\n".join(rows).encode()).hexdigest()]


def eval_game(seed: int, rot: int) -> list:
    """``match.play_one`` itself (the eval line VA6 touches), with its env kept to read the moves."""
    lineup = (f"ppo_trade:{CK}", "value_function+resp", "value_function+resp", "value_function+resp")
    envs = []

    class Kept(CatanEnv):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            envs.append(self)
    M.CatanEnv = Kept
    try:
        M.play_one((lineup, seed, rot))
    finally:
        M.CatanEnv = CatanEnv
    return digest(envs[-1].game.state.action_records)


def web_game(seed: int) -> list:
    from catan_rl.tests.test_voice import human_step
    from catan_rl.voice.backends import TemplateBackend
    from catan_rl.web.session import GameSession
    kw = {"deals": "off"} if "deals" in inspect.signature(GameSession).parameters else {}
    rng, srng = random.Random(seed), random.Random(seed + 7)
    s = GameSession("t", seed, seed % 4, ["L2"] * 3, voice_backend=TemplateBackend(), replier=None, **kw)
    clock, k = 0.0, 0
    msgs = ["red gimme 2 wheat for a sheep or the robber's on u", "ill give u 2 ore for a brick if u keep the robber off me",
            "just give me a wheat", "anyone got brick? ill give sheep", "get this guy orange bro", "gg"]
    while s.awaiting() != "over" and k < 5000:
        k += 1
        if k % 40 == 0:
            clock += 2.0
            s.chat_human(msgs[(k // 40) % len(msgs)], now=clock)
            s._draft = None  # a draft never sends itself; the script never presses Offer for it
        if s.awaiting() == "ai":
            s.step_ai()
        else:
            human_step(s, srng if k % 2 else rng)
    return digest(s.env.game.state.action_records)


def main() -> None:
    out = {f"eval:{s}:{r}": eval_game(s, r) for s, r in EVAL}
    out.update({f"web:{s}": web_game(s) for s in WEB})
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
