"""Spec VA5b: score the labelled understanding set (dev or held-out) for the rules alone and for the served pipeline
(rules, then the local reply model's checked JSON for messages the rules can't read).

The held-out half is scored once, on the frozen code (docs/voice.md). Writes runs/VA5b/understand_<split>.json.
Usage: .venv-rl/bin/python scripts/va5b_understand_eval.py heldout
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from catan_rl.voice import understand as R  # noqa: E402
from catan_rl.voice import understand_labels as U  # noqa: E402
from catan_rl.voice.reply import DEFAULT_MODEL, ReplyModel  # noqa: E402


def summary(sc):
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in sc.items() if k != "misses"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=("dev", "heldout"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args()
    rows = U.split(U.load())[a.split]
    rules = U.score(lambda t, f: R.read_rules(t, U.BOTS, f), rows)
    m = ReplyModel(a.model, budget_s=5.0)
    m.load()
    if not m.ready.is_set():
        sys.exit(f"model not ready: {m.error}")
    calls = []

    def llm(text):
        t0 = time.monotonic()
        raw = m.message_json(text)
        calls.append({"text": text, "raw": raw, "s": round(time.monotonic() - t0, 3)})
        return raw

    served = U.score(lambda t, f: R.read(t, U.BOTS, f, llm=llm), rows)
    out = {"split": a.split, "model": a.model, "rules": rules, "served": served, "llm_calls": calls}
    os.makedirs(os.path.join(ROOT, "runs", "VA5b"), exist_ok=True)
    with open(os.path.join(ROOT, "runs", "VA5b", f"understand_{a.split}.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    for name, sc in (("rules", rules), ("served", served)):
        print(name, summary(sc))
        for text, got, lab in sc["misses"]:
            print(f"   {text!r} -> {got} (label {lab})")
    print("model calls", len(calls), [(c["text"], c["raw"], c["s"]) for c in calls])


if __name__ == "__main__":
    main()
