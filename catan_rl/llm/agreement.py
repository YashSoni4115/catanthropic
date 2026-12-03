"""Held-out top-1 agreement of the LLM with L2's recorded action (Spec E1).

    python -m catan_rl.llm.agreement --adapter DIR --data valid.jsonl [--limit N] --out JSON
The number of legal actions is read from the prompt's numbered action lines.
"""
from __future__ import annotations

import argparse
import json
import re
import time

from catan_rl.eval.stats import cluster_bootstrap
from catan_rl.llm.agent import generate_text, load_model, parse_action

_ACT = re.compile(r"^([0-9]+): ", re.M)


def spread_sample(rows: list, limit: int) -> list:
    """Deterministic, evenly spaced subset of ``limit`` rows (covers every game, not the first N)."""
    if limit <= 0 or limit >= len(rows):
        return list(rows)
    return [rows[(k * len(rows)) // limit] for k in range(limit)]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--limit", type=int, default=0, help="N evenly spaced examples (0 = all)")
    p.add_argument("--out")
    a = p.parse_args(argv)
    model, tok = load_model(a.adapter)
    with open(a.data) as f:
        rows = [json.loads(line) for line in f]
    if a.limit:
        rows = spread_sample(rows, a.limit)
    agree = invalid = toks = 0
    per_game: dict = {}
    t = time.perf_counter()
    for k, r in enumerate(rows):
        n = len(_ACT.findall(r["prompt"]))
        out, nt = generate_text(model, tok, r["prompt"])
        i = parse_action(out, n)
        ok = i is not None and str(i) == r["completion"]
        invalid += i is None
        agree += ok
        toks += nt
        g = per_game.setdefault(r.get("seed", -1 - k), [0, 0])  # legacy rows: own cluster
        g[0] += ok
        g[1] += 1
    n = max(len(rows), 1)
    keys = sorted(per_game)
    cb = cluster_bootstrap([per_game[s][0] for s in keys], [per_game[s][1] for s in keys]) \
        if rows else {"ci95": [None, None]}
    res = {"examples": len(rows), "games": len(keys), "top1_agreement": agree / n,
           "top1_agreement_ci95": cb["ci95"], "ci_method": "game-clustered bootstrap",
           "invalid_rate": invalid / n,
           "mean_prompt_tokens": toks / n, "sec_per_example": (time.perf_counter() - t) / n,
           "adapter": a.adapter, "data": a.data}
    print(json.dumps(res, sort_keys=True))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2, sort_keys=True)
    return res


if __name__ == "__main__":
    main()
