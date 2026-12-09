"""Spec D0: dead-end road audit (measurement only).

A post-setup road is DEAD if, right after it is placed:
  * no node within distance 1 of either endpoint is a legal settlement spot
    (unoccupied, distance rule satisfied; connectivity not required), and
  * it did not raise the builder's longest-road length to a value that takes or keeps
    the longest-road card, and
  * neither endpoint is a port node of a port the builder does not already have.
Also logged (not gated): "spare" = paid road with >= 1 wood and >= 1 brick in hand and
nothing else (settlement, city, dev card) affordable before the build; "blocks" = the edge
lengthened some opponent's shortest path to an open spot.

Each subject agent sits in slot 0 vs 3 value_function, seed x 4 rotations, paired seeds
(same seating as catan_rl.eval.match). CIs resample seeds (clusters).

    python -m catan_rl.eval.road_audit --seeds 18000-18249 --workers 8 --out runs/D0_audit
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Sequence

import numpy as np
from catanatron.models.board import get_edges
from catanatron.models.enums import ActionType

from catan_rl.env import COLORS, CatanEnv
from catan_rl.eval import agents as A
from catan_rl.eval.match import provenance, turn_order
from catan_rl.eval.stats import _pct, bootstrap_mean_ci, cluster_bootstrap

L2 = "ppo:checkpoints/ppo_FINAL.pt"  # sha256 f9ad1d59...5716, same file as runs/rl/L2_ab/final.pt
DEFAULT_SUBJECTS = (L2, "alpha_beta", "value_function")
OPPONENT = "value_function"
RES = ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")


# ---------------------------------------------------------------------------- geometry
def adjacency(board) -> Dict[int, List[int]]:
    adj: Dict[int, set] = defaultdict(set)
    for u, v in get_edges(board.map.land_nodes):
        adj[u].add(v)
        adj[v].add(u)
    return {n: sorted(s) for n, s in sorted(adj.items())}


def is_open_spot(board, adj, n) -> bool:
    b = board.buildings
    return n not in b and not any(m in b for m in adj[n])


def _owner(board, u, v):
    return board.roads.get((u, v), board.roads.get((v, u)))


def path_to_open(board, adj, color, blocked_edge=None) -> float:
    """0-1 BFS: fewest new roads ``color`` needs to reach an open spot (own roads cost 0).
    Cannot cross other colors' roads, ``blocked_edge``, or pass through enemy buildings."""
    b = board.buildings
    starts = sorted({n for e, c in board.roads.items() if c == color for n in e}
                    | {n for n, (c, _) in b.items() if c == color})
    dist = {n: 0 for n in starts}
    dq = deque(starts)
    blk = set(blocked_edge) if blocked_edge else None
    while dq:
        n = dq.popleft()
        d = dist[n]
        if is_open_spot(board, adj, n):
            return d
        if n in b and b[n][0] != color:
            continue
        for m in adj[n]:
            if blk is not None and {n, m} == blk:
                continue
            o = _owner(board, n, m)
            if o is not None and o != color:
                continue
            w = 0 if o == color else 1
            if d + w < dist.get(m, 1e9):
                dist[m] = d + w
                (dq.appendleft if w == 0 else dq.append)(m)
    return float("inf")


def hand(state, color) -> Dict[str, int]:
    i = state.color_to_index[color]
    return {r: state.player_state[f"P{i}_{r}_IN_HAND"] for r in RES}


def spare_wood_brick(h) -> bool:
    if h["WOOD"] < 1 or h["BRICK"] < 1:
        return False
    sett = h["SHEEP"] >= 1 and h["WHEAT"] >= 1  # wood+brick already present
    city = h["WHEAT"] >= 2 and h["ORE"] >= 3
    dev = h["SHEEP"] >= 1 and h["WHEAT"] >= 1 and h["ORE"] >= 1
    return not (sett or city or dev)


def classify(board, adj, color, edge, len_before: int, hand_before, free: bool,
             opp_before: Dict) -> dict:
    """Classify a road of ``color`` on ``edge`` given the board AFTER it was placed."""
    u, v = edge
    near = sorted({u, v} | set(adj[u]) | set(adj[v]))
    useful_spot = any(is_open_spot(board, adj, n) for n in near)
    after = board.road_lengths.get(color, 0)
    longest = after > len_before and board.road_color == color
    owned = board.get_player_port_resources(color)
    new_port = any(n in nodes and res not in owned
                   for res, nodes in board.map.port_nodes.items() for n in (u, v))
    blocks = any(path_to_open(board, adj, c) > d for c, d in opp_before.items())
    return {"dead": not (useful_spot or longest or new_port), "spot": useful_spot,
            "longest": longest, "port": new_port, "free": free,
            "spare": (not free) and spare_wood_brick(hand_before), "blocks": blocks}


# ---------------------------------------------------------------------------- playing
def attach_audit(env, subject_colors) -> List[dict]:
    """Wrap ``env._apply`` on this instance to classify every post-setup road of
    ``subject_colors``. Pure observer: the action applied is unchanged."""
    log: List[dict] = []
    orig = env._apply

    def _apply(action):
        st = env.game.state
        hit = (action.action_type == ActionType.BUILD_ROAD and not st.is_initial_build_phase
               and action.color in subject_colors)
        if hit:
            b = st.board
            adj = adjacency(b)
            len_before = b.road_lengths.get(action.color, 0)
            h = hand(st, action.color)
            free = bool(st.is_road_building)
            opp = {c: path_to_open(b, adj, c, blocked_edge=action.value)
                   for c in st.colors if c != action.color}
        orig(action)
        if hit:
            rec = classify(st.board, adj, action.color, tuple(action.value), len_before, h, free, opp)
            rec["color"] = action.color.value
            log.append(rec)

    env._apply = _apply
    return log


def play_one(job) -> dict:
    lineup, seed, rot = job
    order = turn_order(seed)
    slot_of = {order[(s + rot) % 4]: s for s in range(4)}
    random.seed(seed * 4 + rot)
    specs = {c: A.get(lineup[slot_of[c]]) for c in COLORS}
    seat_agents = {c: s.factory(c) for c, s in specs.items()}
    track = [c for c, s in specs.items() if s.needs_belief]
    env = CatanEnv(track_viewers=track, record_events=False)
    subj = {c for c in COLORS if slot_of[c] == 0}
    roads = attach_audit(env, subj)  # before reset: reset() already plays all-agent games
    env.reset(seed, seat_agents)
    env.play()
    w = env.winner
    return {"subject": lineup[0], "seed": seed, "rotation": rot,
            "winner_slot": slot_of[w] if w else None, "roads": roads}


def run(subjects: Sequence[str], seeds: Sequence[int], workers: int) -> List[dict]:
    jobs = [((s, OPPONENT, OPPONENT, OPPONENT), sd, r) for s in subjects for sd in seeds for r in range(4)]
    for s in subjects:
        A.get(s)
    if workers == 1:
        return [play_one(j) for j in jobs]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(play_one, jobs, chunksize=2))


# ---------------------------------------------------------------------------- statistics
def per_seed(results: List[dict], subject: str) -> Dict[int, dict]:
    acc: Dict[int, dict] = defaultdict(lambda: defaultdict(int))
    for r in results:
        if r["subject"] != subject:
            continue
        a = acc[r["seed"]]
        a["games"] += 1
        a["roads"] += len(r["roads"])
        for x in r["roads"]:
            a["dead"] += x["dead"]
            a["dead_spare"] += x["dead"] and x["spare"]
            a["dead_blocks"] += x["dead"] and x["blocks"]
            a["dead_free"] += x["dead"] and x["free"]
        a["wins"] += r["winner_slot"] == 0
    return {k: dict(v) for k, v in sorted(acc.items())}


def summarize(results: List[dict], subject: str) -> dict:
    ps = per_seed(results, subject)
    sd = sorted(ps)
    g = [ps[s]["games"] for s in sd]
    roads = [ps[s].get("roads", 0) for s in sd]
    dead = [ps[s].get("dead", 0) for s in sd]
    rpg = bootstrap_mean_ci([r / n for r, n in zip(roads, g)])
    dpg = bootstrap_mean_ci([d / n for d, n in zip(dead, g)])
    share = cluster_bootstrap(dead, roads) if sum(roads) else None
    tot = lambda k: sum(ps[s].get(k, 0) for s in sd)
    return {"agent": subject, "n_seeds": len(sd), "games": sum(g), "roads": sum(roads), "dead": sum(dead),
            "roads_per_game": list(rpg), "dead_per_game": list(dpg),
            "dead_share": share and {"p": share["p"], "ci95": share["ci95"]},
            "dead_spare": tot("dead_spare"), "dead_blocks": tot("dead_blocks"), "dead_free": tot("dead_free"),
            "win_rate": cluster_bootstrap([ps[s]["wins"] for s in sd], g)["p"]}


def paired_share_diff(results: List[dict], a: str, b: str, n_boot: int = 10000, seed: int = 0) -> dict:
    """Dead share (ratio of sums) of A minus B; seeds resampled jointly for both agents."""
    pa, pb = per_seed(results, a), per_seed(results, b)
    sd = sorted(set(pa) & set(pb))
    da, ra = (np.array([pa[s].get(k, 0) for s in sd], float) for k in ("dead", "roads"))
    db, rb = (np.array([pb[s].get(k, 0) for s in sd], float) for k in ("dead", "roads"))
    idx = np.random.default_rng(seed).integers(0, len(sd), size=(n_boot, len(sd)))
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = da[idx].sum(1) / ra[idx].sum(1) - db[idx].sum(1) / rb[idx].sum(1)
    boot = boot[np.isfinite(boot)]
    return {"a": a, "b": b, "n_seeds": len(sd), "diff": float(da.sum() / ra.sum() - db.sum() / rb.sum()),
            "ci95": list(_pct(boot, 0.05))}


def gate(summ: Dict[str, dict], a: str = L2, b: str = "alpha_beta") -> str:
    lo = summ[a]["dead_share"]["ci95"][0]
    hi = summ[b]["dead_share"]["ci95"][1]
    return "REAL" if lo > hi else "NORMAL"


def parse_seeds(s: str) -> List[int]:
    lo, hi = s.split("-")
    return list(range(int(lo), int(hi) + 1))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", required=True, help="inclusive range, e.g. 18000-18249")
    p.add_argument("--agents", default=",".join(DEFAULT_SUBJECTS))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    seeds, subjects = parse_seeds(a.seeds), a.agents.split(",")
    t = time.time()
    results = run(subjects, seeds, a.workers)
    summ = {s: summarize(results, s) for s in subjects}
    out = {"summary": summ, "wall_s": time.time() - t,
           "provenance": provenance([*subjects, OPPONENT], seeds)}
    if L2 in subjects and "alpha_beta" in subjects:
        out["paired_L2_minus_alpha_beta"] = paired_share_diff(results, L2, "alpha_beta")
        out["gate"] = gate(summ)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "results.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    for s in subjects:
        x = summ[s]
        f = lambda v: f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"
        sh = x["dead_share"]
        print(f"{s:32} roads/g {f(x['roads_per_game'])}  dead/g {f(x['dead_per_game'])}  "
              f"share {sh['p']:.3f} [{sh['ci95'][0]:.3f}, {sh['ci95'][1]:.3f}]  "
              f"dead {x['dead']}/{x['roads']}  spare {x['dead_spare']}  blocks {x['dead_blocks']}  "
              f"free {x['dead_free']}  win {x['win_rate']:.3f}")
    if "paired_L2_minus_alpha_beta" in out:
        d = out["paired_L2_minus_alpha_beta"]
        print(f"paired L2 - alpha_beta dead share {d['diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"
              f"  gate {out['gate']}")
    print(f"wall {out['wall_s']:.0f}s")
    return out


if __name__ == "__main__":
    main()
