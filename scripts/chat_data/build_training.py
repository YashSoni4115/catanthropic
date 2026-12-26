"""Turn the Colab output (filled.jsonl + used.jsonl) into a training set: prompt = what the bot sees (board, last moves,
notable facts, its own view, memory), completion = a one-line focus note and the table-talk line.

Light (no model, no games): lines are re-filled from the saved situations with the current seeds, so a fixed seed line
reaches the data without a new Colab run.
usage: python scripts/chat_data/build_training.py FILLED.jsonl USED.jsonl [--out data/chat_train] [--per 4]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from catan_rl.voice.fill import fill  # noqa: E402
from catan_rl.voice.tabletalk import focus, prompt  # noqa: E402  (the same prompts the game uses)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("filled")
    ap.add_argument("used")
    ap.add_argument("--out", default="data/chat_train")
    ap.add_argument("--per", type=int, default=4, help="most lines kept per situation record")
    a = ap.parse_args()
    seeds = {s["id"]: s for s in map(json.loads, open("data/chat_seeds/seeds.jsonl"))}
    recs = {u["key"]: u["record"] for u in map(json.loads, open(a.used))}
    pairs = sorted({(k["key"], k["situation"]) for k in map(json.loads, open(a.filled))})
    rng = random.Random(0)
    rows = []
    for key, sid in pairs:
        rec = recs[key]
        if rec.get("winner") and sid not in ("won", "lost", "other_won"):
            continue  # older samples: a game-over board is not a place for table talk about the race
        lines = [f for f in (fill(sid, l, rec) for l in seeds[sid]["lines"]) if f]
        for line in rng.sample(lines, min(a.per, len(lines))):
            rows.append({"situation": sid, "game": rec["game"], "prompt": prompt(rec, sid),
                         "completion": f"focus: {focus(sid, rec)}\nsay: {line}"})
    val = [r for r in rows if r["game"] % 10 == 0]  # whole games held out
    train = [r for r in rows if r["game"] % 10 != 0]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val)):
        with open(out / f"table_{name}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps(r) + "\n")
    print(len(train), "train,", len(val), "val ->", out)


if __name__ == "__main__":
    main()
