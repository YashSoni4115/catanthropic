"""Held-out top-1 agreement of the LLM with L2's recorded action (Spec E1).

    python -m catan_rl.llm.agreement --adapter DIR --data valid.jsonl [--limit N] --out JSON
The number of legal actions is read from the prompt's numbered action lines.
"""
from __future__ import annotations

import argparse
import json
import re
import time

from catan_rl.llm.agent import generate_text, load_model, parse_action

_ACT = re.compile(r"^([0-9]+): ", re.M)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--limit", type=int, default=0, help="first N examples (0 = all)")
    p.add_argument("--out")
    a = p.parse_args(argv)
    model, tok = load_model(a.adapter)
    with open(a.data) as f:
        rows = [json.loads(line) for line in f]
    if a.limit:
        rows = rows[:a.limit]
    agree = invalid = toks = 0
    t = time.perf_counter()
    for r in rows:
        n = len(_ACT.findall(r["prompt"]))
        out, nt = generate_text(model, tok, r["prompt"])
        i = parse_action(out, n)
        invalid += i is None
        agree += i is not None and str(i) == r["completion"]
        toks += nt
    n = max(len(rows), 1)
    res = {"examples": len(rows), "top1_agreement": agree / n, "invalid_rate": invalid / n,
           "mean_prompt_tokens": toks / n, "sec_per_example": (time.perf_counter() - t) / n,
           "adapter": a.adapter, "data": a.data}
    print(json.dumps(res, sort_keys=True))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2, sort_keys=True)
    return res


if __name__ == "__main__":
    main()
