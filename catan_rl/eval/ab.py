"""Paired A/B: is a change to the bots positive or negative? (Version against its own previous version.)

Each seed is played by version A (four seats of A) and by version B (four seats of B) on the SAME board, dice and dev deck
(match.py seeds), seat-rotated. Per seed we average each kept feature, take B - A, and bootstrap over seeds, so board and dice
luck cancel instead of adding noise. Only features that passed noise_test are used; win % is reported beside them, never as
the verdict. A change is POSITIVE when at least one skill feature improves with a CI that excludes 0 and none gets worse
with a CI that excludes 0 (NEGATIVE the other way, MIXED if both, FLAT if neither).

usage: python -m catan_rl.eval.ab A B --seeds 100      (A and B are agent names, e.g. ppo:checkpoints/old.pt ppo:checkpoints/new.pt)
"""
from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Sequence

import numpy as np

from catan_rl.eval import noise_test as N

HIGHER_IS_BETTER = {"robber_regret": False, "robber_best_rate": True, "obvious_taken_rate": True,
                    "steal_on_leader_rate": True, "robber_on_leader_hex_rate": True, "placement_skill": True}
# "discarded" is NOT here: winners discard more (a rich hand), so fewer is not better (noise run 2, AUC 0.78)
CONTEXT = ["dice_luck", "dev_vp_luck", "robber_exposure", "discarded"]  # luck / exposure: shown, never part of the verdict


def per_seed(rows: List[Dict[str, Any]], feat: str) -> Dict[int, float]:
    acc: Dict[int, List[float]] = {}
    for r in N._valid(rows, feat):
        acc.setdefault(r["seed"], []).append(r[feat])
    return {s: float(np.mean(v)) for s, v in acc.items()}


def paired(rows_a, rows_b, feat: str, n: int = 1000, seed: int = 0) -> Dict[str, Any]:
    a, b = per_seed(rows_a, feat), per_seed(rows_b, feat)
    seeds = sorted(set(a) & set(b))
    d = np.array([b[s] - a[s] for s in seeds])
    if len(d) < 5:
        return {"n_seeds": len(d)}
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"a": round(float(np.mean([a[s] for s in seeds])), 4), "b": round(float(np.mean([b[s] for s in seeds])), 4),
            "diff": round(float(d.mean()), 4), "ci": [round(float(lo), 4), round(float(hi), 4)], "n_seeds": len(d)}


def verdict(res: Dict[str, Dict[str, Any]]) -> str:
    better = worse = 0
    for f, up in HIGHER_IS_BETTER.items():
        r = res.get(f)
        if not r or "ci" not in r:
            continue
        lo, hi = r["ci"]
        if lo > 0 or hi < 0:
            good = (r["diff"] > 0) == up
            better += good
            worse += not good
    return "POSITIVE" if better and not worse else "NEGATIVE" if worse and not better else "MIXED" if better else "FLAT"


def _paired(mixed, a, b, key, n=1000, seed=0) -> Dict[str, Any]:
    per: Dict[int, List[float]] = {}
    for r in mixed:
        v = per.setdefault(r["seed"], [0.0, 0.0, 0, 0])
        i = 0 if r["agent"] == a else 1
        v[i] += float(r[key])
        v[2 + i] += 1
    d = np.array([v[1] / v[3] - v[0] / v[2] for v in per.values() if v[2] and v[3]])
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"a": round(float(np.mean([v[0] / v[2] for v in per.values()])), 4),
            "b": round(float(np.mean([v[1] / v[3] for v in per.values()])), 4),
            "diff": round(float(d.mean()), 4), "ci": [round(float(lo), 4), round(float(hi), 4)], "n_seeds": len(d)}


def outcome(mixed: List[Dict[str, Any]], a: str, b: str, n: int = 1000, seed: int = 0) -> Dict[str, Any]:
    """B minus A at a shared table (a, b, a, b seats, rotated), paired per seed, bootstrap over seeds: win share, final VP, the two luck
    scores (did one arm get luckier dice or dev cards?) and a luck-adjusted VP (VP minus its fitted dependence on the luck scores,
    fitted on all games), so a difference that is just luck shows up as a difference that disappears after adjustment."""
    out: Dict[str, Any] = {k: _paired(mixed, a, b, k, n, seed) for k in ("won", "vp")}
    if mixed and "dice_luck" in mixed[0]:
        X = np.array([[r["dice_luck"], r["dev_vp_luck"], 1.0] for r in mixed])
        y = np.array([float(r["vp"]) for r in mixed])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        for r, x in zip(mixed, X):
            r["vp_adj"] = float(r["vp"] - beta[0] * x[0] - beta[1] * x[1])
        out["dice_luck"], out["dev_vp_luck"] = _paired(mixed, a, b, "dice_luck", n, seed), _paired(mixed, a, b, "dev_vp_luck", n, seed)
        out["vp_adj"] = _paired(mixed, a, b, "vp_adj", n, seed)
        out["luck_weights"] = {"vp_per_dice_card": round(float(beta[0]), 4), "vp_per_dev_vp_luck": round(float(beta[1]), 4)}
    return out


def outcome_verdict(o: Dict[str, Any]) -> str:
    w, v = o["won"]["ci"], o["vp"]["ci"]
    if (w[0] > 0 and v[1] >= 0) or (v[0] > 0 and w[1] >= 0 and o["won"]["diff"] >= 0):
        return "POSITIVE"
    if (w[1] < 0 and v[0] <= 0) or (v[1] < 0 and w[0] <= 0 and o["won"]["diff"] <= 0):
        return "NEGATIVE"
    return "INCONCLUSIVE (the intervals include no change)"


def compare(a: str, b: str, seeds: Sequence[int], workers: int = 1, judge: str = "features") -> Dict[str, Any]:
    """``judge='features'``: verdict from the skill features (self-play). ``judge='outcome'``: verdict from win share and final VP at a
    shared table; use this for a change that optimises the features themselves (a rule that hits the leader improves 'hit the leader'
    by construction, so only outcomes can tell whether it helps)."""
    seeds = list(seeds)
    rows_a = N.run((a,) * 4, seeds, workers) if judge == "features" else []
    rows_b = N.run((b,) * 4, seeds, workers) if judge == "features" else []
    res = {f: paired(rows_a, rows_b, f) for f in list(HIGHER_IS_BETTER) + CONTEXT} if judge == "features" else {}
    mixed = N.run((a, b, a, b), seeds, workers)
    o = outcome(mixed, a, b)
    wins = {a: o["won"]["a"], b: o["won"]["b"]}
    return {"a": a, "b": b, "seeds": len(seeds), "judge": judge, "features": res, "outcome": o,
            "verdict": verdict(res) if judge == "features" else outcome_verdict(o), "mixed_table_win_rate": wins}


def render(r: Dict[str, Any]) -> str:
    out = [f"# A/B: {r['a']}  ->  {r['b']}   ({r['seeds']} paired seeds)", "", f"**Verdict: {r['verdict']}**", "",
           "| feature | better when | A | B | B - A | 95% CI |", "|---|---|---|---|---|---|"]
    for f, v in r["features"].items():
        if "ci" not in v:
            continue
        up = HIGHER_IS_BETTER.get(f)
        flag = "" if f in CONTEXT else (" **" if (v["ci"][0] > 0 or v["ci"][1] < 0) else "")
        out.append(f"| {f} | {'higher' if up else 'lower' if up is False else 'context'} | {v['a']} | {v['b']} | {v['diff']}{flag} | {v['ci']} |")
    if r.get("outcome"):
        o = r["outcome"]
        out += ["", f"Outcomes at a shared table (A, B, A, B seats, rotated; verdict {'based on this' if r.get('judge') == 'outcome' else 'context only'}):", "",
                "| measure | A | B | B - A | 95% CI |", "|---|---|---|---|---|"]
        for k, label in (("won", "win share (25% = even)"), ("vp", "final VP"), ("dice_luck", "dice luck (cards, +lucky)"),
                         ("dev_vp_luck", "dev VP luck"), ("vp_adj", "final VP, luck removed")):
            if k in o:
                out.append(f"| {label} | {o[k]['a']} | {o[k]['b']} | {o[k]['diff']} | {o[k]['ci']} |")
        if "luck_weights" in o:
            lucky = [k for k in ("dice_luck", "dev_vp_luck") if o[k]["ci"][0] > 0 or o[k]["ci"][1] < 0]
            out += ["", f"Luck check: fitted weights {o['luck_weights']}. " + (
                f"The arms differed in luck ({', '.join(lucky)}): compare the raw and luck-removed VP rows." if lucky else
                "The arms got the same luck (both intervals include 0), so the outcome gap is not luck.")]
    out += ["", f"Win rate when A and B share a table (context only, high variance): {r['mixed_table_win_rate']}",
            "", "Luck/exposure rows are context: a real change should not move dice or dev luck (same dice by construction)."]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=90000)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--judge", default="features", choices=["features", "outcome"])
    x = ap.parse_args()
    r = compare(x.a, x.b, range(x.seed0, x.seed0 + x.seeds), x.workers, x.judge)
    print(render(r))
    if x.out:
        json.dump(r, open(x.out, "w"), indent=1)


if __name__ == "__main__":
    main()
