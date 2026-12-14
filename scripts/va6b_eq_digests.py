"""Spec VA6b design-equivalence check: digests of eval-harness games under VA6b's rules (each game's action records, its
deal book's stats and threats), to compare two implementations of the same rules move for move.

Used once (2026-12-14, before the pre-registration commit; PM review 09:40). The punishment of a refused threat was
first applied by the eval driver, with an env change (``env._advance`` stopping when its hook ended the game) that
failed VA5's frozen-engine gate. The committed design hands it to the bot as its next move (``agents.net_decide``).
Both gave identical digests for these 75 games (142 threats carried out, 0 missed, 0 cut short). Test seeds
301930-301944 (docs/baselines.md, VA6b), per seed: L2 (``ppo_dealb``) vs 3 ``value_function+resp`` in 4 rotations,
and one game of four ``ppo_dealb`` seats. No winner is written.

    .venv-rl/bin/python scripts/va6b_eq_digests.py OUT.json        # on each checkout
    .venv-rl/bin/python scripts/va6b_eq_digests.py --compare A.json B.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SEEDS = range(301930, 301945)


def digests() -> dict:
    from catan_rl.tests.test_va6 import RESP, eval_game
    from catan_rl.tests.test_va6b import VB
    out = {}
    for s in SEEDS:
        for lineup, rots, tag in (((VB, RESP, RESP, RESP), range(4), "A"), ((VB,) * 4, (0,), "L2x4")):
            for r in rots:
                env, drv, _ = eval_game(lineup, s, r)
                recs = [repr((x.action, x.result)) for x in env.game.state.action_records]
                st = drv.book.stats()
                blob = json.dumps([recs, st, drv.book.threats], sort_keys=True, default=str)
                out[f"{tag}:{s}:{r}"] = {"d": hashlib.sha256(blob.encode()).hexdigest(), "n": len(recs),
                                         "carried": sum(st["carried_out"].values()),
                                         "missed": sum(st["missed"].values()),
                                         "cut": sum(st.get("cut_short", {}).values())}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", help="write the digests here")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two digest files")
    a = ap.parse_args()
    if a.compare:
        x, y = (json.load(open(p)) for p in a.compare)
        diff = sorted(k for k in set(x) | set(y) if (x.get(k) or {}).get("d") != (y.get(k) or {}).get("d"))
        print(f"{len(x)} vs {len(y)} games, {len(diff)} differ", *diff[:10])
        return 1 if diff or len(x) != len(y) else 0
    if not a.out:
        ap.error("give an output file or --compare A B")
    out = digests()
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    tot = lambda k: sum(v[k] for v in out.values())
    print(f"{len(out)} games, {tot('carried')} carried out, {tot('missed')} missed, {tot('cut')} cut short")
    return 0


if __name__ == "__main__":
    sys.exit(main())
