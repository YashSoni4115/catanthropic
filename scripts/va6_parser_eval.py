"""Spec VA6 parser gate: score the frozen deal parser once on the held-out half (and dev, for the record).

    .venv-rl/bin/python scripts/va6_parser_eval.py --out runs/VA6/parser_heldout.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from catan_rl.deals import labels as L  # noqa: E402
from catan_rl.deals import parse as P  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/VA6/parser_heldout.json")
    a = ap.parse_args()
    sp = L.split(L.load())
    out = {"parse_sha256": hashlib.sha256(open(P.__file__, "rb").read()).hexdigest(),
           "labels_sha256": hashlib.sha256(open(L.PATH, "rb").read()).hexdigest(),
           "dev": L.score(sp["dev"], P.parse), "heldout": L.score(sp["heldout"], P.parse)}
    h = out["heldout"]
    out["gate"] = {"deal_acc": h["deal_acc"], "false_deals": h["false_deals"],
                   "pass": h["deal_acc"] >= 0.90 and h["false_deals"] == 0}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print(json.dumps({"heldout": {k: h[k] for k in ("deals", "deals_ok", "deal_acc", "nondeals", "false_deals", "gifts",
                                                    "gifts_ok")}, "misses": h["misses"], "false": h["false"],
                      "gate": out["gate"]}, indent=1))


if __name__ == "__main__":
    main()
