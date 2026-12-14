"""Spec VA6b win-rate eval: L2 with VA6b's deal rules (arm A, ``ppo_dealb``) vs L2 without deals (arm B, ``ppo_trade``),
each in slot 0 vs 3 ``value_function+resp``; seed x 4 cyclic rotations, paired seeds, seed-clustered bootstrap CIs
(``match.paired_comparison``). Arm C (``ppo_deal``, VA6's rules) on the same seeds is the information-only comparison.

Exposure comes first and is blind to outcomes: arm A is played and its deal counts are read (L2's extortion offers,
executed deals with L2 a party, and threats carried out, per game); if any is under its floor the run is INVALID, no
other arm is played, no win rate is computed and arm A's results are saved without outcomes. Otherwise arms B and C are
played and the gate is the paired A - B CI's lower bound (A - C is reported only).

    python -m catan_rl.deals.eval6b --seeds 19500-19999 --workers 4 --out runs/VA6b_eval/run
    python -m catan_rl.deals.eval6b --pilot --seeds 301945-301964 --workers 4 --out runs/VA6b_pilot/run

``--pilot``: arms A and B on test seeds; prints exposure, the deal counts by kind, the carried-out rate, the paired
per-seed SD and the projected CI half-width at 500 seeds (not the difference itself) and the seconds per game; keeps no
outcome on disk.
"""
from __future__ import annotations

import argparse
import math
import os
import time
from typing import Dict, List

import numpy as np

from catan_rl.deals.eval import _blind, _bootstrap_only, _dump, _seeds, _sha256
from catan_rl.eval.match import metrics, paired_comparison, provenance, run_match, save

CK = "checkpoints/ppo_FINAL.pt"
ARM_A, ARM_B, ARM_C, OPP = "ppo_dealb:{ck}", "ppo_trade:{ck}", "ppo_deal:{ck}", "value_function+resp"
MIN_EXTORTIONS = 0.2  # L2 extortion offers per game in arm A, else INVALID
MIN_EXECUTED = 0.05  # executed deals per game (L2 a party) in arm A, else INVALID
MIN_CARRIED = 0.05  # refused threats L2 carried out, per game in arm A, else INVALID
FLOOR = -0.04  # PASS if the paired A - B CI lower bound is >= this


def deal_rates(results: List[dict], slot: int = 0) -> Dict[str, object]:
    """Per-game deal counts for ``slot`` (L2) from the driver's summaries. Never reads a winner."""
    n = len(results)
    tot = lambda k: sum(r["trades"]["deals"][k][slot] for r in results)
    ext, ref, cut = tot("extortions"), tot("threats_refused"), tot("cut_short")
    unpaid = sum(r["trades"]["deals"]["unpaid"][s] for r in results for s in range(4) if s != slot)
    return {"games": n, "extortions_per_game": ext / n, "executed_per_game": tot("deals_executed") / n,
            "carried_out_per_game": tot("carried_out") / n,
            "threats_per_game": {k: tot(f"threats_{k}") / n for k in ("seven", "knight", "block")},
            "acceptance": tot("extortions_accepted") / ext if ext else None,
            # carried out / refused, leaving out threats cut short (the knight itself won the game)
            "refused_per_game": ref / n, "carried_out_rate": tot("carried_out") / (ref - cut) if ref > cut else None,
            "missed": tot("missed"), "cut_short": cut, "unpaid_by_targets": unpaid,
            "broken_per_game": tot("broken") / n, "broken_forced": tot("broken_forced"),
            "broken_planned": tot("broken_planned"), "kept_per_game": tot("kept") / n,
            "promises_per_game": tot("promises") / n, "bluffs": tot("bluffs"),
            "masked_executed": sum(r["trades"]["deals"]["masked_executed"] for r in results),
            "empty_states": sum(r["trades"]["deals"]["empty_states"] for r in results)}


def exposure(rates: Dict[str, object]) -> Dict[str, object]:
    ok = (rates["extortions_per_game"] >= MIN_EXTORTIONS and rates["executed_per_game"] >= MIN_EXECUTED
          and rates["carried_out_per_game"] >= MIN_CARRIED)
    return {"valid": ok, **{k: rates[k] for k in ("extortions_per_game", "executed_per_game", "carried_out_per_game")},
            "floors": {"extortions_per_game": MIN_EXTORTIONS, "executed_per_game": MIN_EXECUTED,
                       "carried_out_per_game": MIN_CARRIED}}


def gate(diff: dict) -> str:
    return "PASS" if diff["ci95"][0] >= FLOOR else "FAIL"


def _lineup(arm: str, ck: str) -> tuple:
    return (arm.format(ck=ck), OPP, OPP, OPP)


def run_eval(a) -> dict:
    seeds = _seeds(a.seeds)
    la = _lineup(ARM_A, a.ckpt)
    t0 = time.time()
    ra = run_match(la, len(seeds), seeds[0], a.workers)
    rates = deal_rates(ra)
    exp = exposure(rates)
    out = {"seeds": a.seeds, "lineup_A": list(la), "exposure": exp, "deals": rates, "seconds_A": time.time() - t0,
           "provenance": provenance(la, seeds), "checkpoint_sha256": _sha256(a.ckpt)}
    print(f"exposure: extortions/game {rates['extortions_per_game']:.3f} (floor {MIN_EXTORTIONS}), executed deals/game "
          f"{rates['executed_per_game']:.3f} (floor {MIN_EXECUTED}), carried-out threats/game "
          f"{rates['carried_out_per_game']:.3f} (floor {MIN_CARRIED}) -> {'VALID' if exp['valid'] else 'INVALID'}",
          flush=True)
    if not exp["valid"]:
        out["gate"] = "INVALID"
        save(os.path.join(a.out, "A"), _blind(ra), {"deals": rates, "exposure": exp})
        print("gate INVALID: arms B and C not played, no win rate computed", flush=True)
        _dump(os.path.join(a.out, "summary.json"), out)
        return out
    lb, lc = _lineup(ARM_B, a.ckpt), _lineup(ARM_C, a.ckpt)
    t1 = time.time()
    rb = run_match(lb, len(seeds), seeds[0], a.workers)
    t2 = time.time()
    rc = run_match(lc, len(seeds), seeds[0], a.workers)
    out.update(seconds_B=t2 - t1, seconds_C=time.time() - t2, lineup_B=list(lb), lineup_C=list(lc))
    ma, mb, mc = metrics(ra, la), metrics(rb, lb), metrics(rc, lc)
    save(os.path.join(a.out, "A"), ra, {**ma, "deals": rates, "exposure": exp})
    save(os.path.join(a.out, "B"), rb, mb)
    save(os.path.join(a.out, "C"), rc, mc)
    d_ab, d_ac = paired_comparison(ra, rb, slot=0), paired_comparison(ra, rc, slot=0)
    out.update(win_A=_bootstrap_only(ma["per_slot"][0]["win_rate"]), win_B=_bootstrap_only(mb["per_slot"][0]["win_rate"]),
               win_C=_bootstrap_only(mc["per_slot"][0]["win_rate"]), paired_A_minus_B=d_ab,
               paired_A_minus_C_information=d_ac, gate=gate(d_ab))
    print(f"A win {out['win_A']['p']:.4f} {out['win_A']['ci95']}  B win {out['win_B']['p']:.4f} {out['win_B']['ci95']}  "
          f"C win {out['win_C']['p']:.4f} {out['win_C']['ci95']}", flush=True)
    print(f"paired A - B: {d_ab['mean_diff']:+.4f} [{d_ab['ci95'][0]:+.4f}, {d_ab['ci95'][1]:+.4f}] over {d_ab['n_seeds']} "
          f"seeds -> gate {out['gate']} (PASS if the lower bound >= {FLOOR})", flush=True)
    print(f"paired A - C (VA6 rules, information only): {d_ac['mean_diff']:+.4f} [{d_ac['ci95'][0]:+.4f}, "
          f"{d_ac['ci95'][1]:+.4f}]", flush=True)
    _dump(os.path.join(a.out, "summary.json"), out)
    return out


def run_pilot(a) -> dict:
    seeds = _seeds(a.seeds)
    la, lb = _lineup(ARM_A, a.ckpt), _lineup(ARM_B, a.ckpt)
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
    out = {"seeds": a.seeds, "deals": rates, "exposure": exposure(rates), "paired_sd": sd,
           "projected_half_width_500": 1.96 * sd / math.sqrt(500),
           "seconds_per_game": {"A": (t1 - t0) * a.workers / len(ra), "B": (t2 - t1) * a.workers / len(rb)},
           "wall_seconds": {"A": t1 - t0, "B": t2 - t1}, "workers": a.workers}
    print(__import__("json").dumps(out, indent=1, sort_keys=True, default=str), flush=True)
    _dump(os.path.join(a.out, "summary.json"), out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=CK)
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args(argv)
    return run_pilot(a) if a.pilot else run_eval(a)


if __name__ == "__main__":
    main()
