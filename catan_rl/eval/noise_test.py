"""Noise tests for the candidate report features in gamereport.py: which ones are real signal, which are noise?

Plays seat-rotated, seed-paired games for one or more lineups (reusing eval/match.py's seeding), extracts each colour's
features from the finished game, then tests every feature:

  skill feature  KEEP if  (1) the agent explains the feature more than chance (permutation test of eta-squared, agents
                              shuffled within each game so board and dice stay fixed),
                          (2) it is repeatable: per-agent means on odd seeds vs even seeds correlate (split-half r >= 0.3),
                          (3) the strongest agent differs from the weakest with a seed-cluster bootstrap CI that excludes 0.
  luck feature   KEEP if  (1) it is calibrated: its mean over all players is 0 (CI contains 0), and
                          (2) the agent does NOT explain it (permutation p > 0.05): luck must not depend on skill.
  board feature  KEEP if  it follows the board and seat (seat explains it), not the agent.
  also reported: AUC of "won the game" from the feature (within-game standardised), for context only.

usage (Colab/Kaggle, not a laptop): python -m catan_rl.eval.noise_test OUT.json --seeds 200 --lineup A
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Sequence

import numpy as np

from catan_rl.env import COLORS, CatanEnv
from catan_rl.eval import agents as A
from catan_rl.eval import gamereport as G
from catan_rl.eval.match import turn_order

L2 = "ppo:checkpoints/ppo_FINAL.pt"
LINEUPS = {
    "A": (L2, "value_function", "weighted_random", "random"),  # one-time validity check: strong to weak
    "SELF": (L2, L2, L2, L2),                                    # the long-term setting: version vs itself / version
}
SKILL = ["robber_regret", "robber_best_rate", "obvious_taken_rate", "steal_on_leader_rate", "robber_on_leader_hex_rate",
         "placement_skill", "discarded"]
LUCK = ["dice_luck", "dev_vp_luck", "robber_exposure"]
BOARD = ["seat_setup_edge"]
DROPPED = ["leader_blocked_share", "dev_knight_rate"]  # failed the first noise run (kept in the rows so it can be re-checked)


# ---------------------------------------------------------------------------------------------------- playing
def play_features(job) -> List[Dict[str, Any]]:
    lineup, seed, rot = job
    order = turn_order(seed)
    slot_of = {order[(s + rot) % 4]: s for s in range(4)}
    random.seed(seed * 4 + rot)
    specs = {c: A.get(lineup[slot_of[c]]) for c in COLORS}
    env = CatanEnv(track_viewers=[c for c, s in specs.items() if s.needs_belief], record_events=False)
    env.reset(seed, {c: s.factory(c) for c, s in specs.items()})
    env.play()
    st = env.game.state
    r = G.analyze(st)
    w = env.winner
    rows = []
    for c in order:
        d = r["colours"][c.value]
        pl = d["placement"]
        dec = d.get("robber_decisions", 0)
        rows.append({
            "seed": seed, "rot": rot, "agent": lineup[slot_of[c]], "slot": slot_of[c], "position": order.index(c),
            "won": bool(w == c), "game": f"{seed}/{rot}", "vp": int(st.player_state[f"P{st.color_to_index[c]}_ACTUAL_VICTORY_POINTS"]),
            "dice_luck": d["dice_luck"], "robber_exposure": d["robber_exposure"], "dev_vp_luck": d["dev_vp_luck"],
            "discarded": d.get("discarded", 0),
            "robber_regret": d["robber_regret"] / dec if dec else None,
            "robber_best_rate": d["robber_best_taken"] / dec if dec else None,
            "obvious_taken_rate": d["obvious_taken"] / d["obvious_targets"] if d.get("obvious_targets") else None,
            "steal_on_leader_rate": d["steal_on_leader"] / d["steals"] if d.get("steals") else None,
            "robber_on_leader_hex_rate": d["robber_on_leader_hex"] / d["leader_available"] if d.get("leader_available") else None,
            "leader_blocked_share": (d.get("leader_blocked", 0) / (d.get("leader_blocked", 0) + d.get("leader_unblocked", 0))
                                     if d.get("leader_blocked", 0) + d.get("leader_unblocked", 0) else None),
            "placement_skill": float(np.mean([p["value"] / p["best_available"] for p in pl])) if pl else None,
            "seat_setup_edge": r["board"]["greedy_seat_value"][order.index(c)] - float(np.mean(r["board"]["greedy_seat_value"])),
            "dev_knight_rate": d.get("dev_knight", 0) / d["dev_bought"] if d.get("dev_bought") else None,
            "roll_chi2": r["roll_chi2"], "fairness_spread": r["board"]["fairness_spread"],
            "truncated": w is None,
        })
    return rows


def run(lineup: Sequence[str], seeds: Sequence[int], workers: int = 1) -> List[Dict[str, Any]]:
    jobs = [(tuple(lineup), s, r) for s in seeds for r in range(4)]
    if workers == 1:
        out = [play_features(j) for j in jobs]
    else:
        with ProcessPoolExecutor(workers) as ex:
            out = list(ex.map(play_features, jobs, chunksize=2))
    return [row for g in out for row in g]


# ---------------------------------------------------------------------------------------------------- statistics
def _valid(rows, feat):
    return [r for r in rows if r.get(feat) is not None and not (isinstance(r[feat], float) and math.isnan(r[feat]))]


def eta_sq(vals: np.ndarray, groups: np.ndarray) -> float:
    tot = ((vals - vals.mean()) ** 2).sum()
    if tot == 0:
        return 0.0
    between = sum(len(vals[groups == g]) * (vals[groups == g].mean() - vals.mean()) ** 2 for g in np.unique(groups))
    return float(between / tot)


def perm_p(rows, feat, key="agent", n_perm=500, seed=0) -> Dict[str, float]:
    """eta-squared of ``feat`` by ``key`` and its permutation p-value (labels shuffled within each game)."""
    rows = _valid(rows, feat)
    vals = np.array([r[feat] for r in rows], float)
    labels = np.array([r[key] for r in rows])
    games = np.array([r["game"] for r in rows])
    obs = eta_sq(vals, labels)
    rng = np.random.default_rng(seed)
    idx = {g: np.where(games == g)[0] for g in np.unique(games)}
    ge = 0
    for _ in range(n_perm):
        sh = labels.copy()
        for ix in idx.values():
            sh[ix] = labels[ix][rng.permutation(len(ix))]
        ge += eta_sq(vals, sh) >= obs
    return {"eta2": round(obs, 4), "p": round((ge + 1) / (n_perm + 1), 4)}


def split_half(rows, feat, key="agent") -> float:
    """Pearson r of per-group means on odd seeds vs even seeds (across agents): is the ranking of agents repeatable?"""
    rows = _valid(rows, feat)
    groups = sorted({r[key] for r in rows})
    a = [np.mean([r[feat] for r in rows if r[key] == g and r["seed"] % 2]) for g in groups]
    b = [np.mean([r[feat] for r in rows if r[key] == g and not r["seed"] % 2]) for g in groups]
    if len(groups) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def boot_diff(rows, feat, hi, lo, n=300, seed=0) -> Dict[str, Any]:
    """Mean(feat | agent hi) - mean(feat | agent lo), resampling whole seeds."""
    rows = _valid(rows, feat)
    seeds = sorted({r["seed"] for r in rows})
    by = {s: [r for r in rows if r["seed"] == s] for s in seeds}
    rng = np.random.default_rng(seed)

    def diff(ss):
        a = [r[feat] for s in ss for r in by[s] if r["agent"] == hi]
        b = [r[feat] for s in ss for r in by[s] if r["agent"] == lo]
        return (np.mean(a) - np.mean(b)) if a and b else float("nan")
    d = diff(seeds)
    bs = [diff(list(rng.choice(seeds, len(seeds)))) for _ in range(n)]
    lo_ci, hi_ci = np.nanpercentile(bs, [2.5, 97.5])
    return {"diff": round(float(d), 4), "ci": [round(float(lo_ci), 4), round(float(hi_ci), 4)]}


def boot_mean(rows, feat, n=300, seed=0) -> Dict[str, Any]:
    rows = _valid(rows, feat)
    seeds = sorted({r["seed"] for r in rows})
    by = {s: [r[feat] for r in rows if r["seed"] == s] for s in seeds}
    rng = np.random.default_rng(seed)
    m = lambda ss: float(np.mean([v for s in ss for v in by[s]]))
    bs = [m(list(rng.choice(seeds, len(seeds)))) for _ in range(n)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"mean": round(m(seeds), 4), "ci": [round(float(lo), 4), round(float(hi), 4)]}


def auc_win(rows, feat) -> float:
    """P(a winner has a higher feature than a non-winner in the same game): within-game, ties count half."""
    rows = _valid(rows, feat)
    by: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(r["game"], []).append(r)
    num = den = 0.0
    for g in by.values():
        w = [r[feat] for r in g if r["won"]]
        l = [r[feat] for r in g if not r["won"]]
        for x in w:
            for y in l:
                num += 1.0 if x > y else 0.5 if x == y else 0.0
                den += 1
    return round(num / den, 3) if den else float("nan")


def judge(rows: List[Dict[str, Any]], strong: str, weak: str, n_perm: int = 500) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for feat in SKILL + LUCK + BOARD + DROPPED:
        n = len(_valid(rows, feat))
        e = perm_p(rows, feat, "agent", n_perm)
        res: Dict[str, Any] = {"n": n, "by_agent": e, "split_half_r": round(split_half(rows, feat), 3),
                               "auc_win": auc_win(rows, feat)}
        if feat in SKILL or feat in DROPPED:
            res["strong_vs_weak"] = boot_diff(rows, feat, strong, weak)
            ci = res["strong_vs_weak"]["ci"]
            r_ = res["split_half_r"]
            res["verdict"] = ("KEEP" if e["p"] < 0.01 and r_ == r_ and r_ >= 0.3 and (ci[0] > 0 or ci[1] < 0)
                              else "DROP (noise or not skill)")
        elif feat in LUCK:
            res["mean"] = boot_mean(rows, feat)
            res["verdict"] = ("KEEP (luck)" if res["mean"]["ci"][0] <= 0 <= res["mean"]["ci"][1] and e["p"] > 0.05
                              else "CHECK (miscalibrated or depends on agent)")
        else:
            seat = perm_p(rows, feat, "position", n_perm)
            res["by_position"] = seat
            res["verdict"] = "KEEP (board)" if e["p"] > 0.05 and seat["p"] < 0.05 else "CHECK"
        out[feat] = res
    chi = [r["roll_chi2"] for r in rows if r["slot"] == 0]
    out["roll_chi2"] = {"mean": round(float(np.mean(chi)), 2), "expected": 10.0,
                        "verdict": "KEEP (dice sanity)" if abs(np.mean(chi) - 10) < 1.0 else "CHECK"}
    return out


def table(res: Dict[str, Dict[str, Any]]) -> str:
    lines = [f"{'feature':28s} {'n':>6s} {'eta2':>7s} {'p':>7s} {'split-r':>8s} {'AUC':>6s}  verdict"]
    for k, v in res.items():
        if "by_agent" not in v:
            lines.append(f"{k:28s} mean chi2 {v['mean']} (expect {v['expected']})  {v['verdict']}")
            continue
        lines.append(f"{k:28s} {v['n']:6d} {v['by_agent']['eta2']:7.3f} {v['by_agent']['p']:7.3f} {v['split_half_r']:8.2f} "
                     f"{v['auc_win']:6.2f}  {v['verdict']}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=70000)
    ap.add_argument("--lineup", default="A", choices=sorted(LINEUPS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--perms", type=int, default=500)
    a = ap.parse_args()
    lineup = LINEUPS[a.lineup]
    rows = run(lineup, range(a.seed0, a.seed0 + a.seeds), a.workers)
    json.dump(rows, open(a.out, "w"))
    if a.lineup == "A":
        res = judge(rows, lineup[0], lineup[3], a.perms)
        print(table(res))
        json.dump(res, open(a.out.replace(".json", "_verdicts.json"), "w"), indent=1)
    print(len(rows), "player-games saved to", a.out)


if __name__ == "__main__":
    sys.exit(main())
