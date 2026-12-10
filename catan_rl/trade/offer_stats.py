"""Offer shapes (cards given : cards asked) and how often each is accepted.

    python -m catan_rl.trade.offer_stats --web runs/web_games
    python -m catan_rl.trade.offer_stats --sim ppo_trade:checkpoints/ppo_FINAL.pt,value_function+resp,value_function+resp,value_function+resp --seeds 300560-300569 --workers 8
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

from catanatron.models.player import Color

from catan_rl.env import COLORS, CatanEnv
from catan_rl.eval import agents as A
from catan_rl.eval.match import turn_order
from catan_rl.trade.driver import TradeDriver


def shape(give, get) -> str:
    return f"{sum(give)}:{sum(get)}"


def from_web(store: str) -> List[dict]:
    """Replay saved web games (entries only, no agent consulted) and collect every offer."""
    from catan_rl.web.session import GameSession
    rows: List[dict] = []
    for f in sorted(glob.glob(os.path.join(store, "*.json"))):
        d = json.load(open(f))
        if not any(isinstance(e, list) for e in d["actions"]):
            continue
        s = GameSession(d["id"], int(d["seed"]), int(d["human_seat"]), list(d["opponents"]))
        cur = None
        for e in d["actions"]:
            if isinstance(e, list) and e[0] == "offer":
                cur = {"who": s.seat_kind[s._current()], "shape": shape(e[1], e[2]), "accepts": 0, "done": False}
                rows.append(cur)
            elif isinstance(e, list) and cur is not None:
                cur["accepts"] += e[0] == "accept"
                cur["done"] |= e[0] == "confirm"
            s._apply(e)
    return rows


def _sim(job) -> List[dict]:
    lineup, seed, rot = job
    order = turn_order(seed)
    slot_of = {order[(s + rot) % 4]: s for s in range(4)}
    random.seed(seed * 4 + rot)
    specs = {c: A.get(lineup[slot_of[c]]) for c in COLORS}
    env = CatanEnv(record_events=False)
    drv = env.pre_decision = TradeDriver({c: s.trader(c) for c, s in specs.items() if s.trader})
    env.reset(seed, {c: s.factory(c) for c, s in specs.items()})
    return [{"who": lineup[slot_of[Color(e["offerer"])]], "shape": shape(e["give"], e["get"]),
             "accepts": len(e["accepted"]), "done": e["partner"] is not None} for e in drv.log]


def from_sim(lineup, seeds, workers: int) -> List[dict]:
    jobs = [(tuple(lineup), s, r) for s in seeds for r in range(4)]
    with ProcessPoolExecutor(workers) as ex:
        return [row for rows in ex.map(_sim, jobs) for row in rows]


def table(rows: List[dict], games: int = 0) -> str:
    by: Dict[str, Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["who"]][r["shape"]].append(r)
    out = []
    for who, shapes in sorted(by.items()):
        n = sum(len(v) for v in shapes.values())
        per = f", {n / games:.1f} per game" if games else ""
        out.append(f"{who}: {n} offers{per}")
        for sh, v in sorted(shapes.items(), key=lambda kv: -len(kv[1])):
            acc = sum(x["accepts"] > 0 for x in v) / len(v)
            done = sum(x["done"] for x in v) / len(v)
            out.append(f"  give:ask {sh}  {len(v):5d} ({len(v) / n:4.0%})  someone accepted {acc:4.0%}  executed {done:4.0%}")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--web")
    ap.add_argument("--sim")
    ap.add_argument("--seeds", default="300560-300569")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    if a.web:
        print(f"web games in {a.web}\n{table(from_web(a.web))}")
    if a.sim:
        s0, s1 = (int(x) for x in a.seeds.split("-"))
        seeds = range(s0, s1 + 1)
        print(f"simulated, seeds {a.seeds} x 4 rotations\n{table(from_sim(a.sim.split(','), seeds, a.workers), 4 * len(seeds))}")


if __name__ == "__main__":
    main()
