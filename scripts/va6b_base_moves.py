"""Spec VA6b no-regress: digests of the moves of fixed games played with VA6's deal rules, to show VA6b leaves them
unchanged (VA6's rules stay in the web app until the VA6b verdict, and they are the information-only arm C).

Runs on any checkout from the VA6 merge on (only APIs the base branch has): eval-harness games (``ppo_deal``, VA6
rules, vs 3 ``value_function+resp``, and one game of 4 ``ppo_deal`` seats) and web-session games (three L2 bots with
deals on and VA6 rules, a scripted human that answers the bots' offers and deals and types deal-like chat). Prints
{game: [n_actions, sha256]}. Test seeds 301930-301933 (docs/baselines.md, VA6b).

    .venv-rl/bin/python scripts/va6b_base_moves.py > catan_rl/tests/fixtures/va6b_base_va6_moves.json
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
RESP = "value_function+resp"
EVAL = [("deal_vs_resp", (f"ppo_deal:{CK}", RESP, RESP, RESP), 301930, r) for r in range(4)] + [
    ("deal_x4", (f"ppo_deal:{CK}",) * 4, 301931, 0)]
WEB = [301932, 301933]


def digest(records) -> list:
    rows = [f"{r.action.color.value}|{r.action.action_type.value}|{r.action.value}" for r in records]
    return [len(rows), hashlib.sha256("\n".join(rows).encode()).hexdigest()]


def eval_game(lineup, seed: int, rot: int) -> list:
    """``match.play_one`` itself, with its env kept to read the moves."""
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
    kw = {"deal_rules": "va6"} if "deal_rules" in inspect.signature(GameSession).parameters else {}
    rng, srng = random.Random(seed), random.Random(seed + 7)
    s = GameSession("t", seed, seed % 4, ["L2"] * 3, voice_backend=TemplateBackend(), replier=None, deals="on", **kw)
    clock, k = 0.0, 0
    msgs = ["red gimme 2 wheat for a sheep or the robber's on u", "ill give u 2 ore for a brick if u keep the robber off me",
            "just give me a wheat", "anyone got brick? ill give sheep", "get this guy orange bro", "gg"]
    while s.awaiting() != "over" and k < 6000:
        k += 1
        if k % 40 == 0:
            clock += 2.0
            s.chat_human(msgs[(k // 40) % len(msgs)], now=clock)
            s._draft = None  # a draft never sends itself; the script never presses Offer for it
        if s.awaiting() == "ai":
            s.step_ai()
        else:
            human_step(s, srng if k % 2 else rng, accept_p=0.5)
    return digest(s.env.game.state.action_records)


def main() -> None:
    out = {f"eval:{name}:{s}:{r}": eval_game(lu, s, r) for name, lu, s, r in EVAL}
    out.update({f"web:{s}": web_game(s) for s in WEB})
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
