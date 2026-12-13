"""Spec VA5b: the on-topic, truth and bluff-fit checks of the gate simulations, run on 20 other seeds (a confirmation
run on fresh seeds, recorded in docs/voice.md before it runs). The same 200 scripted messages, definitions and
thresholds as the suite's gate tests (catan_rl/tests/test_va5b.py), templates only.
Writes runs/VA5b/confirm_<start>.json; exits 1 if a gate fails.
Usage: .venv-rl/bin/python scripts/va5b_confirm.py 301280
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from catan_rl.tests.test_va5b import bluff_fit, on_topic_count, simulate, truth_errors  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("start", type=int, help="first of 20 seeds")
    a = ap.parse_args()
    seeds = range(a.start, a.start + 20)
    games = simulate(seeds)
    ok, n, bad = on_topic_count(games)
    stating, false, wrong = truth_errors(games)
    m, rate, index = bluff_fit(games)
    gates = {"messages": n == 200, "on_topic": ok / n >= 0.95, "facts": not false, "stances": not wrong,
             "stating_lines": stating >= 100, "bluff_fit": abs(rate - index) <= 0.10}
    out = {"seeds": [seeds.start, seeds.stop - 1], "messages": n, "on_topic": ok, "off_topic": bad,
           "stating_lines": stating, "false_facts": false, "wrong_stances": wrong, "bluff_rate": round(rate, 3),
           "bluff_index": round(index, 3), "gates": gates, "pass": all(gates.values())}
    os.makedirs(os.path.join(ROOT, "runs", "VA5b"), exist_ok=True)
    with open(os.path.join(ROOT, "runs", "VA5b", f"confirm_{a.start}.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k not in ("off_topic",)}, indent=1, default=str))
    for text, lines in bad:
        print("off-topic:", text, lines)
    sys.exit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
