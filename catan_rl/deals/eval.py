"""Spec VA6 win-rate eval: L2 with deals (arm A, ``ppo_deal``) vs L2 without (arm B, ``ppo_trade``: the T1b
behaviour), each in slot 0 vs 3 ``value_function+resp``; seed x 4 cyclic rotations, paired seeds, seed-clustered
bootstrap CIs (``match.paired_comparison``).

Exposure comes first and is blind to outcomes: arm A is played, its deal counts are read (L2's extortion offers and
executed promise deals per game), and the run is INVALID if either is under its floor. Then nothing else runs: arm B is
not played and no win rate is computed. Otherwise arm B is played and the gate is the paired A - B CI's lower bound.

    python -m catan_rl.deals.eval --seeds 19000-19499 --workers 8 --out runs/VA6_eval/run
    python -m catan_rl.deals.eval --pilot --seeds 301520-301559 --workers 8 --out runs/VA6_pilot/run
    python -m catan_rl.deals.eval --lineup4 --seeds 301580-301599 --workers 8 --out runs/VA6_l2x4/run

``--pilot``: both arms on test seeds; prints exposure, the paired per-seed SD and the projected CI half-width at 500 and
1,000 seeds (not the difference itself), and the seconds per game. ``--lineup4``: 4 L2 seats with deals (one rotation
per seed: identical seats make the rotations the same game), deal rates per seat, crashes and empty-action states.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List

import numpy as np

from catan_rl.eval.match import metrics, paired_comparison, play_one, provenance, run_match, save

CK = "checkpoints/ppo_FINAL.pt"
ARM_A, ARM_B, OPP = "ppo_deal:{ck}", "ppo_trade:{ck}", "value_function+resp"
MIN_EXTORTIONS = 0.3  # L2 extortion offers per game in arm A, else INVALID
MIN_EXECUTED = 0.1  # executed promise deals per game (L2 a party) in arm A, else INVALID
FLOOR = -0.04  # PASS if the paired A - B CI lower bound is >= this
HALF_WIDTH_500 = 0.03  # pilot: above this projected half-width at 500 seeds, use 1,000 seeds


def deal_rates(results: List[dict], slot: int = 0) -> Dict[str, float]:
    """Per-game deal counts for ``slot`` (L2), from the driver's summaries. Never reads a winner."""
    n = len(results)
    tot = lambda k: sum(r["trades"]["deals"][k][slot] for r in results)
    ext = tot("extortions")
    return {"games": n, "extortions_per_game": ext / n, "executed_per_game": tot("deals_executed") / n,
            "acceptance": tot("extortions_accepted") / ext if ext else None,
            "follows_per_game": tot("follows") / n, "bluffs_per_game": tot("bluffs") / n,
            "broken_per_game": tot("broken") / n, "broken_forced": tot("broken_forced"),
            "broken_planned": tot("broken_planned"), "kept_per_game": tot("kept") / n,
            "promises_per_game": tot("promises") / n, "planned_flags": tot("planned_flags"),
            "masked_executed": sum(r["trades"]["deals"]["masked_executed"] for r in results),
            "empty_states": sum(r["trades"]["deals"]["empty_states"] for r in results)}


def exposure(rates: Dict[str, float]) -> Dict[str, object]:
    ok = rates["extortions_per_game"] >= MIN_EXTORTIONS and rates["executed_per_game"] >= MIN_EXECUTED
    return {"valid": ok, "extortions_per_game": rates["extortions_per_game"], "executed_per_game": rates["executed_per_game"],
            "floors": {"extortions_per_game": MIN_EXTORTIONS, "executed_per_game": MIN_EXECUTED}}


def gate(diff: dict) -> str:
    return "PASS" if diff["ci95"][0] >= FLOOR else "FAIL"


def _seeds(spec: str) -> List[int]:
    s0, s1 = (int(x) for x in spec.split("-"))
    return list(range(s0, s1 + 1))


def _dump(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _blind(results: List[dict]) -> List[dict]:
    """Results with every outcome field removed (an INVALID run keeps no winner)."""
    return [{k: v for k, v in r.items() if k not in ("winner", "winner_slot", "vp", "truncated")} for r in results]


def _bootstrap_only(w: dict) -> dict:
    """A win-rate entry without the Wilson reference: only the seed-clustered bootstrap CI is quoted."""
    return {k: v for k, v in w.items() if k != "wilson_ci95_reference"}


def _safe(job):
    try:
        return play_one(job)
    except Exception:  # noqa: BLE001 - the supplemental run counts crashes instead of stopping
        return {"seed": job[1], "rotation": job[2], "crash": traceback.format_exc()}


def run_eval(a) -> dict:
    seeds = _seeds(a.seeds)
    la = (ARM_A.format(ck=a.ckpt), OPP, OPP, OPP)
    t0 = time.time()
    ra = run_match(la, len(seeds), seeds[0], a.workers)
    rates = deal_rates(ra)
    exp = exposure(rates)
    out = {"seeds": a.seeds, "lineup_A": list(la), "exposure": exp, "deals": rates, "seconds_A": time.time() - t0,
           "provenance": provenance(la, seeds), "checkpoint_sha256": _sha256(a.ckpt)}
    print(f"exposure: extortions/game {rates['extortions_per_game']:.3f} (floor {MIN_EXTORTIONS}), executed deals/game "
          f"{rates['executed_per_game']:.3f} (floor {MIN_EXECUTED}) -> {'VALID' if exp['valid'] else 'INVALID'}", flush=True)
    if not exp["valid"]:
        out["gate"] = "INVALID"
        save(os.path.join(a.out, "A"), _blind(ra), {"deals": rates, "exposure": exp})
        print("gate INVALID: arm B not played, no win rate computed", flush=True)
        _dump(os.path.join(a.out, "summary.json"), out)
        return out
    lb = (ARM_B.format(ck=a.ckpt), OPP, OPP, OPP)
    t1 = time.time()
    rb = run_match(lb, len(seeds), seeds[0], a.workers)
    out["seconds_B"] = time.time() - t1
    mb = metrics(rb, lb)
    save(os.path.join(a.out, "B"), rb, mb)
    ma = metrics(ra, la)
    save(os.path.join(a.out, "A"), ra, {**ma, "deals": rates, "exposure": exp})
    d = paired_comparison(ra, rb, slot=0)
    out.update(win_A=_bootstrap_only(ma["per_slot"][0]["win_rate"]), win_B=_bootstrap_only(mb["per_slot"][0]["win_rate"]),
               paired_A_minus_B=d, gate=gate(d), lineup_B=list(lb))
    print(f"A win {out['win_A']['p']:.3f} {out['win_A']['ci95']}  B win {out['win_B']['p']:.3f} {out['win_B']['ci95']}",
          flush=True)
    print(f"paired A - B: {d['mean_diff']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] over {d['n_seeds']} seeds "
          f"-> gate {out['gate']} (PASS if the lower bound >= {FLOOR})", flush=True)
    _dump(os.path.join(a.out, "summary.json"), out)
    return out


def run_pilot(a) -> dict:
    seeds = _seeds(a.seeds)
    la, lb = (ARM_A.format(ck=a.ckpt), OPP, OPP, OPP), (ARM_B.format(ck=a.ckpt), OPP, OPP, OPP)
    t0 = time.time()
    ra = run_match(la, len(seeds), seeds[0], a.workers)
    t1 = time.time()
    rb = run_match(lb, len(seeds), seeds[0], a.workers)
    t2 = time.time()
    save(os.path.join(a.out, "A"), _blind(ra), {})  # the pilot keeps no outcome: only its spread is used
    save(os.path.join(a.out, "B"), _blind(rb), {})
    rates = deal_rates(ra)
    by = lambda rs: {s: np.mean([r["winner_slot"] == 0 for r in rs if r["seed"] == s]) for s in seeds}
    wa, wb = by(ra), by(rb)
    sd = float(np.std([wa[s] - wb[s] for s in seeds], ddof=1))
    hw = {n: 1.96 * sd / math.sqrt(n) for n in (500, 1000)}
    out = {"seeds": a.seeds, "deals": rates, "exposure": exposure(rates), "paired_sd": sd,
           "projected_half_width": hw, "eval_seeds": 500 if hw[500] <= HALF_WIDTH_500 else 1000,
           "seconds_per_game": {"A": (t1 - t0) * a.workers / len(ra), "B": (t2 - t1) * a.workers / len(rb)},
           "wall_seconds": {"A": t1 - t0, "B": t2 - t1}, "workers": a.workers}
    print(json.dumps(out, indent=1, sort_keys=True, default=str), flush=True)
    _dump(os.path.join(a.out, "summary.json"), out)
    return out


def run_lineup4(a) -> dict:
    seeds = _seeds(a.seeds)
    lineup = (ARM_A.format(ck=a.ckpt),) * 4
    jobs = [(lineup, s, 0) for s in seeds]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_safe, jobs, chunksize=1))
    ok = [r for r in res if "crash" not in r]
    per_seat = {s: deal_rates(ok, s) for s in range(4)} if ok else {}
    tot = {k: sum(per_seat[s][k] for s in per_seat) for k in ("extortions_per_game", "executed_per_game",
                                                               "follows_per_game", "bluffs_per_game", "broken_per_game")}
    out = {"seeds": a.seeds, "games": len(res), "crashes": [r for r in res if "crash" in r], "per_seat": per_seat,
           "table": tot, "masked_executed": sum(r["trades"]["deals"]["masked_executed"] for r in ok),
           "empty_states": sum(r["trades"]["deals"]["empty_states"] for r in ok), "seconds": time.time() - t0}
    save(os.path.join(a.out, "games"), ok, {})
    print(json.dumps({k: v for k, v in out.items() if k != "per_seat"}, indent=1, sort_keys=True, default=str), flush=True)
    _dump(os.path.join(a.out, "summary.json"), out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=CK)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--lineup4", action="store_true")
    a = ap.parse_args(argv)
    if a.pilot:
        return run_pilot(a)
    if a.lineup4:
        return run_lineup4(a)
    return run_eval(a)


if __name__ == "__main__":
    main()
