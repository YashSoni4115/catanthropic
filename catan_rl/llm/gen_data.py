"""SFT data for Spec E1: L2 (argmax) in seat COLORS[(seed // 4) % 4] vs a per-seed opponent mix; record
L2's non-forced decisions as mlx_lm completions JSONL
{"prompt": <user text>, "completion": "<i>", "seed": <game seed>, "color": <teacher colour>}
(mlx_lm reads only prompt/completion; seed is the cluster id for the agreement bootstrap).

Opponents cycle with the game seed: seed % 4 -> 3x value_function, alpha_beta,
weighted_random, L2. Split by game seed: the last ``--valid-frac`` of seeds -> valid.jsonl.

    python -m catan_rl.llm.gen_data --seed-base 500000 --games 4000 --workers 8 --out DIR
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor

from catan_rl.env import COLORS, CatanEnv
from catan_rl.env.actions import to_index
from catan_rl.eval import agents as A
from catan_rl.llm.prompt import build_prompt
from catan_rl.policy.dataset import legal_actions

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
L2_PATH = os.path.join(REPO, "runs/rl/L2_ab/final.pt")
OPPONENTS = ("value_function", "alpha_beta", "weighted_random", None)  # None -> L2 copies


def opponent_for(seed: int, l2: str) -> str:
    o = OPPONENTS[seed % len(OPPONENTS)]
    return f"ppo:{l2}" if o is None else o


def teacher_seat(seed: int) -> int:
    """Teacher seat/colour = (seed // 4) % 4; opponent uses seed % 4, so every
    (colour, opponent) combination appears once in any 16 consecutive seeds."""
    return (seed // len(OPPONENTS)) % len(COLORS)


def play_game(job) -> dict:
    seed, l2 = job
    random.seed(seed)  # bots that draw from the global `random` module
    ts = teacher_seat(seed)
    tcolor = COLORS[ts]
    teacher = A.get(f"ppo:{l2}").factory(tcolor)
    opp = opponent_for(seed, l2)
    rows = []

    def seat_t(env, color):
        game = env.game
        acts = legal_actions(game)
        prompt, _ = build_prompt(game, color, acts)
        idx = teacher(env, color)
        i = next(k for k, a in enumerate(acts) if to_index(a) == idx)
        rows.append({"prompt": prompt, "completion": str(i), "seed": seed, "color": color.value})
        return idx

    agents = [seat_t if k == ts else A.get(opp).factory(c) for k, c in enumerate(COLORS)]
    t = time.perf_counter()
    env = CatanEnv(record_events=False).reset(seed, agents)
    env.play()
    w = env.winner
    return {"seed": seed, "opponent": opp, "color": tcolor.value, "rows": rows, "won": w == tcolor,
            "wall": time.perf_counter() - t}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seed-base", type=int, required=True)
    p.add_argument("--games", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--valid-frac", type=float, default=0.05)
    p.add_argument("--l2", default=L2_PATH)
    a = p.parse_args(argv)
    l2 = os.path.abspath(a.l2)
    os.makedirs(a.out, exist_ok=True)
    seeds = list(range(a.seed_base, a.seed_base + a.games))
    n_valid = max(1, math.ceil(a.valid_frac * a.games)) if a.games > 1 else 0
    valid_from = seeds[-n_valid] if n_valid else seeds[-1] + 1
    t0 = time.time()
    jobs = [(s, l2) for s in seeds]
    stats = {"train": 0, "valid": 0}
    per_game, wins, colors = [], {}, {}
    with open(os.path.join(a.out, "train.jsonl"), "w") as ft, \
            open(os.path.join(a.out, "valid.jsonl"), "w") as fv:
        if a.workers == 1:
            it = map(play_game, jobs)
            ex = None
        else:
            ex = ProcessPoolExecutor(a.workers)
            it = ex.map(play_game, jobs, chunksize=1)  # ordered by seed
        for k, g in enumerate(it):
            split = "valid" if g["seed"] >= valid_from else "train"
            f = fv if split == "valid" else ft
            for r in g["rows"]:
                f.write(json.dumps(r, sort_keys=True) + "\n")
            stats[split] += len(g["rows"])
            per_game.append(len(g["rows"]))
            w = wins.setdefault(g["opponent"].split(":")[0], [0, 0])
            w[0] += g["won"]
            w[1] += 1
            colors[g["color"]] = colors.get(g["color"], 0) + 1
            if (k + 1) % 50 == 0:
                el = time.time() - t0
                print(f"games {k + 1}/{a.games}  examples {sum(per_game)}  {(k + 1) / el:.3f} games/s  "
                      f"{sum(per_game) / el:.1f} ex/s", flush=True)
        if ex is not None:
            ex.shutdown()
    el = time.time() - t0
    summary = {"games": a.games, "seed_base": a.seed_base, "valid_from_seed": valid_from,
               "examples": stats, "decisions_per_game": sum(per_game) / len(per_game),
               "games_per_s": a.games / el, "examples_per_s": sum(per_game) / el, "wall_s": el,
               "workers": a.workers, "teacher_color_games": dict(sorted(colors.items())), "l2": l2, "l2_win_rate_by_opponent": {k: v[0] / v[1] for k, v in sorted(wins.items())}}
    with open(os.path.join(a.out, "gen_stats.json"), "w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(json.dumps(summary, sort_keys=True))
    return summary


if __name__ == "__main__":
    main()
