"""Spec VA5 parser evaluation: score the labelled set's dev or held-out half, rules only and served (rules, then the
local reply model for trade talk the rules miss), and write the report to runs/VA5/parser_<split>.json.

    .venv-rl/bin/python scripts/va5_parser_eval.py dev
    .venv-rl/bin/python scripts/va5_parser_eval.py heldout   # once, on the frozen parser (docs/voice.md protocol)
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from catan_rl.voice import trade_labels as T  # noqa: E402
from catan_rl.voice import trade_parse as P  # noqa: E402
from catan_rl.voice.reply import DEFAULT_MODEL, ReplyModel  # noqa: E402


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    assert split in ("dev", "heldout"), split
    rows = T.split(T.load())[split]
    model = ReplyModel(os.environ.get("CATAN_REPLY_MODEL", DEFAULT_MODEL), budget_s=10.0)
    model.load()
    assert model.ready.is_set(), model.error
    calls, lat = [], []

    def llm(text):
        t0 = time.monotonic()
        raw = model.offer_json(text)
        lat.append(time.monotonic() - t0)
        calls.append({"text": text, "raw": raw, "checked": P.check(text, raw)})
        return raw

    out = {"split": split, "model": model.name, "rules": T.score(P.parse_rules, rows),
           "served": T.score(lambda t: P.parse(t, llm=llm), rows), "llm_calls": calls,
           "llm_latency_s": [round(x, 3) for x in lat]}
    os.makedirs("runs/VA5", exist_ok=True)
    with open(f"runs/VA5/parser_{split}.json", "w") as f:
        json.dump(out, f, indent=1)
    for k in ("rules", "served"):
        s = out[k]
        print(k, {x: (round(v, 3) if isinstance(v, float) else v) for x, v in s.items() if not x.endswith("misses")})
        for m in ("clear_misses", "none_misses", "hard_misses"):
            for text, got in s[m]:
                print(f"   {m[:5]} {text!r} -> {got}")
    print(f"model calls {len(calls)}, latency p50 {sorted(lat)[len(lat) // 2] if lat else 0:.2f} s")


if __name__ == "__main__":
    main()
