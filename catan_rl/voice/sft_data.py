"""VA1 SFT data (docs/voice.md): validator-passing teacher lines -> mlx_lm prompt/completion JSONL for the
student, split 90/10 by GAME SEED (valid: (seed - seed_base) % 10 == 9), so no game is in both splits.

    python -m catan_rl.voice.sft_data --lines DIR/teacher_lines.jsonl --out DIR/sft [--seed-base 520000]

Rows: {"prompt": student prompt, "completion": teacher line, "seed", "type", "family", "tone"} (mlx_lm reads only
prompt and completion; the chat template is applied by mlx_lm, as for E1).
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

from catan_rl.voice.prompts import student_prompt


def is_valid_seed(seed: int, seed_base: int) -> bool:
    return (int(seed) - seed_base) % 10 == 9


def build(lines: List[Dict], out_dir: str, seed_base: int = 520000) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    counts = {"train": 0, "valid": 0}
    types: Dict[str, int] = {}
    seen = set()
    dup = 0
    with open(os.path.join(out_dir, "train.jsonl"), "w") as ft, open(os.path.join(out_dir, "valid.jsonl"), "w") as fv:
        for r in lines:
            if not r["ok"]:
                continue
            key = (r["seed"], r["n"], r["intent"]["speaker"], r["intent"]["type"], r["line"])
            if key in seen:
                dup += 1
                continue
            seen.add(key)
            split = "valid" if is_valid_seed(r["seed"], seed_base) else "train"
            row = {"prompt": student_prompt(r["intent"], r["profile"]), "completion": r["line"], "seed": r["seed"],
                   "type": r["intent"]["type"], "family": r["profile"]["family"], "tone": r["profile"]["tone"],
                   "accent": r["profile"]["accent_label"]}
            (fv if split == "valid" else ft).write(json.dumps(row, separators=(",", ":")) + "\n")
            counts[split] += 1
            types[row["type"]] = types.get(row["type"], 0) + 1
    st = {"lines_in": len(lines), "ok_in": sum(1 for r in lines if r["ok"]), "duplicates_dropped": dup, **counts,
          "types": dict(sorted(types.items())), "seed_base": seed_base}
    with open(os.path.join(out_dir, "sft_stats.json"), "w") as f:
        json.dump(st, f, indent=2)
    return st


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--lines", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed-base", type=int, default=520000)
    a = p.parse_args(argv)
    lines = [json.loads(x) for x in open(a.lines) if x.strip()]
    print(json.dumps(build(lines, a.out, a.seed_base)))


if __name__ == "__main__":
    main()
