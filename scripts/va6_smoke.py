"""Spec VA6 exposure smoke (PM decision 2026-12-13 16:55): deal counts only, never a winner, on the functional-smoke
seeds 301500-301519.

- eval lineup: arm A of the win-rate eval (``ppo_deal`` vs 3 ``value_function+resp``), seed x 4 rotations: L2's
  extortion offers, acceptances and executed promise deals per game (the eval's own ``deal_rates``; results saved
  blinded);
- web lineup: three L2 bots and a scripted human (``test_voice.human_step``), deals on, voice off (deal moves don't
  depend on chat): each bot's extortion offers per game, and the deals around them.

The PM's floors: eval lineup >= 0.15 executed promise deals per game, web lineup >= 0.5 offers per bot per game; under
either, stop and report before the pilot.

    .venv-rl/bin/python scripts/va6_smoke.py --seeds 301500-301519 --workers 4 --out runs/VA6_smoke
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from catan_rl.deals import eval as E  # noqa: E402
from catan_rl.eval.match import run_match, save  # noqa: E402

MIN_EVAL_EXECUTED = 0.15
MIN_WEB_OFFERS = 0.5


def web_game(seed: int) -> dict:
    from catan_rl.tests.test_voice import human_step
    from catan_rl.voice.backends import get_backend
    from catan_rl.web.session import GameSession
    rng = random.Random(seed)
    s = GameSession("smoke", seed, seed % 4, ["L2", "L2", "L2"], voice_backend=get_backend("off"), replier=None,
                    deals="on")
    k = 0
    while s.awaiting() != "over" and k < 6000:
        k += 1
        if s.awaiting() == "ai":
            s.step_ai()
        else:
            human_step(s, rng)
    b = s._book
    st = b.stats()
    bots = [c for c in s._order if c != s.human]
    ext = [d for d in b.deals if d["extortion"] and d["status"] != "registered"]
    return {"seed": seed, "over": s.awaiting() == "over", "steps": k, "extortions": {c: st["extortions"][c] for c in bots},
            "at_human": sum(d["to"] == s.human for d in ext),
            "accepted": sum(bool(d["to"] and d["answers"].get(d["to"])) for d in ext),
            "executed": sum(d["status"] == "executed" for d in b.deals),
            "follows": sum(st["follows"].values()), "bluffs": sum(st["bluffs"].values()),
            "broken": sum(st["broken"].values()), "masked_executed": st["masked_executed"],
            "empty_states": st["empty_states"]}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=E.CK)
    a = ap.parse_args(argv)
    seeds = E._seeds(a.seeds)
    t0 = time.time()
    la = (E.ARM_A.format(ck=a.ckpt), E.OPP, E.OPP, E.OPP)
    ra = run_match(la, len(seeds), seeds[0], a.workers)
    save(os.path.join(a.out, "eval_A"), E._blind(ra), {})
    rates = E.deal_rates(ra)
    n = len(ra)
    acc = sum(r["trades"]["deals"]["extortions_accepted"][0] for r in ra)
    ev = {"games": n, "offers_per_game": rates["extortions_per_game"], "accepted_per_game": acc / n,
          "acceptance": rates["acceptance"], "executed_per_game": rates["executed_per_game"],
          "follows_per_game": rates["follows_per_game"], "bluffs_per_game": rates["bluffs_per_game"],
          "broken_per_game": rates["broken_per_game"], "masked_executed": rates["masked_executed"],
          "empty_states": rates["empty_states"], "seconds": time.time() - t0}
    t1 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        web = list(ex.map(web_game, seeds, chunksize=1))
    g = len(web)
    offers = sum(sum(w["extortions"].values()) for w in web)
    wb = {"games": g, "finished": sum(w["over"] for w in web), "offers_per_bot_per_game": offers / (3 * g),
          "offers_per_game": offers / g, "at_human_per_game": sum(w["at_human"] for w in web) / g,
          "accepted_per_game": sum(w["accepted"] for w in web) / g,
          "executed_per_game": sum(w["executed"] for w in web) / g,
          "follows_per_game": sum(w["follows"] for w in web) / g, "bluffs_per_game": sum(w["bluffs"] for w in web) / g,
          "broken_per_game": sum(w["broken"] for w in web) / g,
          "max_offers_one_bot": max(max(w["extortions"].values()) for w in web),
          "masked_executed": sum(w["masked_executed"] for w in web),
          "empty_states": sum(w["empty_states"] for w in web), "seconds": time.time() - t1}
    ok = ev["executed_per_game"] >= MIN_EVAL_EXECUTED and wb["offers_per_bot_per_game"] >= MIN_WEB_OFFERS
    out = {"seeds": a.seeds, "eval_lineup": ev, "web_lineup": wb, "web_games": web,
           "floors": {"eval_executed_per_game": MIN_EVAL_EXECUTED, "web_offers_per_bot_per_game": MIN_WEB_OFFERS},
           "go": ok}
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(json.dumps({k: v for k, v in out.items() if k != "web_games"}, indent=1, sort_keys=True), flush=True)
    return out


if __name__ == "__main__":
    main()
