"""Sample chat situations from simulated games: for a bot at a moment, the board, the notable facts, what it would say
at the table, its memory block, the last moves and the last chat, plus which seed situations (data/chat_seeds)
apply. Every player, the human seat included, is treated the same: a colour.

Heavy (it plays whole games): run it on Colab (see build_notebook.py), not on a laptop you are using.
usage: python scripts/chat_data/sample_situations.py OUT.jsonl --games 50 --every 9 [--seed0 1000] [--steps 3000]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from catan_rl.voice.tabletalk import eligible, move_text, records  # noqa: E402,F401

snapshot = records  # one record per bot (catan_rl/voice/tabletalk.py: the same code the game uses)


def play_and_sample(seed: int, game: int, every: int, max_steps: int, sink) -> int:
    from catan_rl.tests.test_voice import human_step
    from catan_rl.voice.backends import TemplateBackend
    from catan_rl.web.session import GameSession
    rng = random.Random(seed)
    s = GameSession("s", seed, seed % 4, ["L2"] * 3, voice_backend=TemplateBackend(), replier=None)
    moves: List[str] = []
    orig = s.voice.observe

    def observe(*a, **kw):
        act = a[3] if len(a) > 3 else kw["act"]
        moves.append(move_text(act, s.voice.extractor.board))
        return orig(*a, **kw)
    s.voice.observe = observe
    k = n = 0
    while s.awaiting() != "over" and k < max_steps:
        if s.awaiting() == "ai":
            s.step_ai()
        else:
            human_step(s, rng)
        k += 1
        seven = bool(moves) and moves[-1].endswith("rolled a 7")  # also look right after a 7 (discards, robber)
        if (k % every == 0 or seven) and s._vpub is not None and int(s._vpub["turn"]) > 8:
            for rec in snapshot(s, moves, game, k):
                sink.write(json.dumps(rec) + "\n")
                n += 1
    w = s.env.winner
    if w is not None and s._vpub is not None:  # the end of the game: the winner and the others
        for rec in snapshot(s, moves, game, k, w.value):
            sink.write(json.dumps(rec) + "\n")
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--games", type=int, default=10)
    ap.add_argument("--every", type=int, default=9)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=3000)
    a = ap.parse_args()
    total = 0
    with open(a.out, "w") as f:
        for g in range(a.games):
            total += play_and_sample(a.seed0 + g, g, a.every, a.steps, f)
            print(f"game {g + 1}/{a.games}: {total} situations", flush=True)


if __name__ == "__main__":
    main()
