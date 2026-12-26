"""A readable report for one finished game: outcome, luck, skill, who was the target and which hexes were hot, the board.

Every number is shown next to the L2 self-play baseline (data/metrics/baseline_self_L2.json, built from 800 games by
``make_baseline``) so "unusual" always has a reference; small samples are marked. Only features that passed the noise test
(noise_test.py) are used for skill; descriptive items (hex heat, timeline, board) are labelled as such.

usage: python -m catan_rl.eval.report runs/web_games/<id>.json        (a saved web game; replayed, nothing is played)
       python -m catan_rl.eval.report --baseline runs/metrics/self_L2b.json    (rebuild the baseline file)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from catan_rl.eval import gamereport as G
from catan_rl.eval import noise_test as N

BASELINE = Path(__file__).resolve().parents[2] / "data" / "metrics" / "baseline_self_L2.json"
MIN_DECISIONS = 6  # fewer robber decisions than this: a rate means little


def make_baseline(rows_path: str, out: Path = BASELINE) -> Dict[str, Any]:
    rows = json.load(open(rows_path))
    base: Dict[str, Any] = {"games": len(rows) // 4}
    for f in N.SKILL + N.LUCK + N.BOARD:
        v = [r[f] for r in N._valid(rows, f)]
        base[f] = {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v)), 4), "n": len(v)}
    base["roll_chi2"] = {"mean": round(float(np.mean([r["roll_chi2"] for r in rows])), 3)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(base, indent=1))
    return base


def _z(x: Optional[float], b: Dict[str, float]) -> str:
    if x is None or not b or not b.get("sd"):
        return ""
    z = (x - b["mean"]) / b["sd"]
    return f" (z {z:+.1f})"


def features_of(d: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """One colour's report features, the same definitions noise_test uses."""
    dec = d.get("robber_decisions", 0)
    div = lambda a, b: a / b if b else None
    return {
        "robber_regret": div(d.get("robber_regret", 0), dec), "robber_best_rate": div(d.get("robber_best_taken", 0), dec),
        "obvious_taken_rate": div(d.get("obvious_taken", 0), d.get("obvious_targets", 0)),
        "steal_on_leader_rate": div(d.get("steal_on_leader", 0), d.get("steals", 0)),
        "robber_on_leader_hex_rate": div(d.get("robber_on_leader_hex", 0), d.get("leader_available", 0)),
        "discarded": float(d.get("discarded", 0)), "dice_luck": d["dice_luck"], "dev_vp_luck": d["dev_vp_luck"],
        "robber_exposure": float(d["robber_exposure"]),
    }


def board_flags(r: Dict[str, Any]) -> List[str]:
    """A banner only when scarcity decided something: the ONLY strong spot of a resource taken by one of the first two picks
    (draft-position luck; about one game in five). A resource with no strong spot at all is common (about one board in four), so it
    is only counted in the board section, not bannered. Descriptive."""
    out: List[str] = []
    for f in r.get("board_flags", []):
        first = [sp for sp in f["spots"] if sp["pick"] and sp["pick"] <= 2]
        if f["independent"] == 1 and first:
            sp = first[0]
            out.append(f"- **{f['resource'].lower()} has only one strong spot** ({sp['desc']}; {sp['dots']} dots) and "
                       f"{sp['taken_by'].lower()} took it with pick {sp['pick']} of 8: nobody could contest it. That is draft-position luck, not skill.")
    return (["## ⚠ Board flag", ""] + out + [""]) if out else []


def game_report(state, human: Optional[str] = None, baseline: Optional[Dict[str, Any]] = None) -> str:
    r = G.analyze(state)
    base = baseline if baseline is not None else (json.loads(BASELINE.read_text()) if BASELINE.exists() else {})
    cols = r["colours"]
    last = r["timeline"][-1]["bvp"] if r["timeline"] else {}
    out: List[str] = ["# Game report", ""] + board_flags(r) + ["## Outcome",
                      f"{r['turns']} turns, {r['rolls']} rolls. Building points at the end (proxy: settlements, cities, army): "
                      + ", ".join(f"{c.lower()} {v}" for c, v in last.items()) + ".", ""]
    out += ["## Luck (actual minus expected; positive = lucky)", "",
            f"Rolls: {r['sevens']} sevens against {r['sevens_expected']} expected; roll-sequence chi-square {r['roll_chi2']} "
            f"(about 10 is normal).", "", "| player | dice luck (cards) | dev VP luck | robber exposure (cards blocked) |", "|---|---|---|---|"]
    for c, d in cols.items():
        f = features_of(d)
        tag = " (you)" if human == c else ""
        out.append(f"| {c.lower()}{tag} | {f['dice_luck']:+.1f}{_z(f['dice_luck'], base.get('dice_luck', {}))} | {f['dev_vp_luck']:+.2f} | {f['robber_exposure']:.0f} |")
    out += ["", "## Skill: robber and targeting (per bot; baseline = L2 self-play)", "",
            "| player | robber moves | regret (lower better) | best hex taken | obvious targets taken | hit the leader's hex | discards |",
            "|---|---|---|---|---|---|---|"]
    for c, d in cols.items():
        if human == c:
            continue
        f, n = features_of(d), d.get("robber_decisions", 0)
        small = " *few*" if 0 < n < MIN_DECISIONS else ""
        cell = lambda k, fmt="{:.2f}": ("-" if f[k] is None else fmt.format(f[k]) + _z(f[k], base.get(k, {})))
        out.append(f"| {c.lower()} | {n}{small} | {cell('robber_regret')} | {cell('robber_best_rate')} | {cell('obvious_taken_rate')} | "
                   f"{cell('robber_on_leader_hex_rate')} | {cell('discarded', '{:.0f}')} |")
    b = base
    if b:
        out += ["", "Baseline (L2 playing itself, " + str(b.get("games", "?")) + " games): regret " + f"{b['robber_regret']['mean']:.2f}, best hex "
                f"{b['robber_best_rate']['mean']:.0%}, leader's hex {b['robber_on_leader_hex_rate']['mean']:.0%}. "
                "Rates from a handful of robber moves are noisy; z-scores here are against per-game spread, so read them loosely."]
    out += ["", "## Competition (descriptive, not a skill score)", ""]
    tl = r["timeline"]
    out.append("Leader by turn (proxy points): " + "; ".join(
        f"t{x['turn']}: {x['leader'].lower() if x['leader'] else 'none'} {max(x['bvp'].values())}" for x in tl[::max(1, len(tl) // 8)]))
    out.append(f"Turns with a runaway leader (gap >= 2 and 6+ points): {r['runaway_turns']} of {r['turns']}.")
    out += ["", "## Hex heat (each player's hottest hexes; descriptive)", "", "| player | hex | rolled | robber on it when rolled |", "|---|---|---|---|"]
    for c, d in cols.items():
        for h in d["hex_heat"]:
            out.append(f"| {c.lower()} | {h['number']} {h['resource'].lower()} | {h['rolled']} | {h['blocked']} |")
    bd = r["board"]
    out += ["", "## Board and placement", "",
            f"Independent strong spots per resource (a 5/6/8/9 of it at a spot with 8+ dots): {bd['scarcity']}. "
            f"Scarce (one or none): {bd['scarce'] or 'none'}.",
            f"A greedy setup would give the four seats {bd['greedy_seat_value']} (spread {bd['fairness_spread']}; seat 1's edge {bd['first_seat_edge']:+}). "
            f"Scarce resources the greedy setup captures by seat: {bd['scarce_captured_by_seat']}.", "",
            "| player | starting spot value vs best available at that pick |", "|---|---|"]
    for c, d in cols.items():
        out.append(f"| {c.lower()} | " + ", ".join(f"{p['value']:.1f}/{p['best_available']:.1f}" for p in d["placement"]) + " |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("game", nargs="?")
    ap.add_argument("--baseline", default=None, help="rows file from noise_test (SELF lineup): rebuild the baseline json")
    a = ap.parse_args()
    if a.baseline:
        print(json.dumps(make_baseline(a.baseline), indent=1))
        return
    from catan_rl.web.session import GameSession
    s = GameSession.from_dict(json.load(open(a.game)))
    print(game_report(s.env.game.state, human=s.human))


if __name__ == "__main__":
    main()
