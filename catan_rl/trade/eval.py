"""Spec T1 eval: L2 with player trading (A), without (B) and partner-blind (C, lambda 0), each in
slot 0 vs 3 ``<opp>`` (default value_function+resp, which trade among themselves in every arm).
Seed x 4 rotations, same seeds for all arms, CIs resample seeds.

    python -m catan_rl.trade.eval --seeds 17000-17249 --workers 8 --out runs/T1_eval
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import List

from catan_rl.eval.match import metrics, paired_comparison, provenance, run_match, save
from catan_rl.eval.stats import bootstrap_mean_ci

ARMS = {"A": "ppo_trade:{ckpt}", "B": "ppo:{ckpt}", "C": "ppo_trade_naive:{ckpt}", "G": "ppo_trade_greedy:{ckpt}"}
MIN_TRADES = 0.5  # executed L2 trades per game, else INVALID


def trade_stats(results: List[dict]) -> dict:
    """Slot 0 is L2. Executed trades count when L2 is the offerer or the partner."""
    per_seed = defaultdict(list)
    offers = offers_acc = bot_exec = 0
    for r in results:
        t = r["trades"]
        mine = sum(1 for o, p, *_ in t["executed"] if 0 in (o, p))
        per_seed[r["seed"]].append(mine)
        offers += t["offers"][0]
        offers_acc += t["offers_accepted"][0]
        bot_exec += sum(1 for o, p, *_ in t["executed"] if 0 not in (o, p))
    m, lo, hi = bootstrap_mean_ci([sum(v) / len(v) for _, v in sorted(per_seed.items())])
    n = len(results)
    return {"l2_trades_per_game": m, "l2_trades_ci95": [lo, hi], "l2_offers_per_game": offers / n,
            "l2_offer_acceptance": offers_acc / offers if offers else None, "bot_bot_trades_per_game": bot_exec / n}


def gate(diff: dict, trades: float) -> str:
    lo, hi = diff["ci95"]
    if trades < MIN_TRADES:
        return "INVALID"
    return "PASS" if lo > 0 else "FAIL" if hi < 0 else "NULL"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="17000-17249")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="runs/T1_eval")
    ap.add_argument("--ckpt", default="checkpoints/ppo_FINAL.pt")
    ap.add_argument("--opp", default="value_function+resp")
    ap.add_argument("--arms", default="A,B,C")
    a = ap.parse_args(argv)
    s0, s1 = (int(x) for x in a.seeds.split("-"))
    seeds = list(range(s0, s1 + 1))
    res, summary = {}, {"seeds": a.seeds, "opp": a.opp, "ckpt": a.ckpt, "arms": {}}
    for arm in a.arms.split(","):
        lineup = (ARMS[arm].format(ckpt=a.ckpt), a.opp, a.opp, a.opp)
        r = res[arm] = run_match(lineup, len(seeds), seeds[0], a.workers)
        m = metrics(r, lineup)
        m["trade"] = trade_stats(r)
        m["provenance"] = provenance(lineup, seeds)
        save(os.path.join(a.out, arm), r, m)
        w = m["per_slot"][0]["win_rate"]
        summary["arms"][arm] = {"lineup": list(lineup), "win": w, "trade": m["trade"]}
        t = m["trade"]
        print(f"{arm} {lineup[0]:40s} win {w['p']:.3f} [{w['ci95'][0]:.3f}, {w['ci95'][1]:.3f}]  "
              f"L2 trades/g {t['l2_trades_per_game']:.2f}  offers/g {t['l2_offers_per_game']:.2f}  "
              f"accept {t['l2_offer_acceptance'] if t['l2_offer_acceptance'] is None else round(t['l2_offer_acceptance'], 3)}  "
              f"bot-bot/g {t['bot_bot_trades_per_game']:.2f}", flush=True)
    for x, y in (("A", "B"), ("A", "C"), ("A", "G")):
        if x in res and y in res:
            d = summary[f"paired_{x}_minus_{y}"] = paired_comparison(res[x], res[y], slot=0)
            print(f"paired {x} - {y}: {d['mean_diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]", flush=True)
    if "paired_A_minus_B" in summary:
        summary["gate"] = gate(summary["paired_A_minus_B"], summary["arms"]["A"]["trade"]["l2_trades_per_game"])
        print(f"gate {summary['gate']}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
