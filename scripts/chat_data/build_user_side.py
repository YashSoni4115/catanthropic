"""Training examples for the user side, from real sampled boards (used.jsonl) and the hand-written phrase and reply banks.

  read  : what the other player typed -> its reading (JSON, validated by catan_rl.voice.reading.valid)
  reply : the typed text + its reading + the code's decision -> "focus: ...\\nsay: ..." (the line must match the decision)

Merges with the table-talk set (table_train/val.jsonl, from build_training.py) into train.jsonl / val.jsonl.
usage: python scripts/chat_data/build_user_side.py USED.jsonl [--out data/chat_train] [--per 8]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from catan_rl.voice import reading as R  # noqa: E402
from catan_rl.voice.tabletalk import DECISION_TEXT, dumps, head, reply_focus, reply_prompt  # noqa: E402
from user_phrases import PHRASES  # noqa: E402
from user_replies import REPLIES  # noqa: E402

ASKED_MORE = ["I think it gives you more than it gives me, maybe offer more", "I need the {res} for later, can u add something?"]
QUESTIONED = ["hmm ur doing pretty well tho, why should i help u?", "that helps u more than me ngl. convince me",
              "u kinda op rn, why would i trade?", "wait, whats in it for me? u look strong", "nah hold on, give me one good reason"]


def fill_slots(obj, sub):
    if isinstance(obj, dict):
        return {fill_slots(k, sub): fill_slots(v, sub) for k, v in obj.items()}
    if isinstance(obj, list):
        return [fill_slots(v, sub) for v in obj]
    if isinstance(obj, str):
        if obj in sub and obj in ("{n}",):
            return int(sub[obj])
        for k, v in sub.items():
            obj = obj.replace(k, str(v))
        if obj.isdigit():
            return int(obj)
    return obj


def perturb(text: str, rng: random.Random) -> str:
    x = rng.random()
    if x < 0.07:
        return text.upper()
    if x < 0.15:
        return text + "!"
    if x < 0.20 and text[-1:].isalpha():
        return text + text[-1] * 2
    if x < 0.26:
        return text.capitalize()
    return text


def human_leads(rec):
    """The same board with the human and the leader swapping points (so 'you lead' cases exist; the sampled human plays at random)."""
    vps = dict(rec["vps"])
    top = max(vps, key=vps.get)
    vps[rec["human"]], vps[top] = vps[top], vps[rec["human"]]
    return dict(rec, vps=vps)


def make(rec, rng, ctx, text, reading_t):
    bot, human = rec["speaker"], rec["human"]
    if reading_t["act"] in ("claim", "plea", "accuse") and rng.random() < 0.5:
        rec = human_leads(rec)
    if bot == human:
        return None
    colours = [c for c in rec["vps"] if c not in (bot, human)]
    res = rng.sample(R.RES, 2)
    sub = {"{r}": res[0], "{r2}": res[1], "{n}": rng.randint(1, 3), "{c}": rng.choice(colours).lower()}
    typed = perturb(fill_slots(text, sub), rng)
    reading = fill_slots(reading_t, sub)
    if not R.valid(reading):
        return None
    said = None
    if ctx == "trade":
        said = rng.choice(ASKED_MORE + QUESTIONED).format(res=rng.choice(R.RES))
    rrow = {"task": "read", "game": rec["game"], "situation": "read:" + reading["act"],
            "prompt": head(rec, bot, human, said, typed, "read"),
            "completion": json.dumps(reading, sort_keys=True, separators=(",", ":"))}
    vps = rec["vps"]
    you_lead = vps[human] >= max(vps.values())
    target_lead = None
    if reading["act"] == "recruit":
        t = reading["targets"][0].upper()
        target_lead = vps[t] >= 7 or vps[t] == max(vps.values())
    dec, why = R.decide(reading, you_lead=you_lead, your_cards=rec["cards"][human], trusted=rng.random() < 0.7,
                        value_ok=rng.random() < 0.5, target_lead=target_lead)
    act = reading["act"]
    if act == "smalltalk":
        key = reading["kind"]
    elif act == "accuse":
        key = f"accuse_{reading['about']}/{why}"
    elif act == "question":
        key = reading["about"]
    elif act == "recruit":
        key = f"recruit/{dec}"
    elif act in ("insult", "other"):
        key = act
    elif why in ("bot_ahead", "weak", "dropped", "deal") and act != "plea":
        key = why
    else:
        base = {"promise": "promise", "plea": "plea", "counter_offer": "offer"}.get(act) or \
            {"behind": "behind", "few_cards": "broke"}[reading["claim"]]
        key = f"{base}/" + ("accept" if dec == "accept" else {"offer": "decline"}.get(why, why))
        key = {"broke/lie_broke": "broke/lie_broke"}.get(key, key)
    if key not in REPLIES:
        return None
    p = reading["targets"][0].lower() if act == "recruit" else ""
    line = rng.choice(REPLIES[key]).format(p=p, vp=vps[reading["targets"][0].upper()] if act == "recruit" else "",
                                           res=rng.choice(R.RES))
    note = reply_focus(reading, dec, why)
    reply = {"task": "reply", "game": rec["game"], "situation": "reply:" + key,
             "prompt": reply_prompt(rec, bot, human, said, typed, reading, dec, why),
             "completion": f"focus: {note}\nsay: {line}"}
    return rrow, reply


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("used")
    ap.add_argument("--out", default="data/chat_train")
    ap.add_argument("--per", type=int, default=8, help="variants per phrase")
    a = ap.parse_args()
    recs = [u["record"] for u in map(json.loads, open(a.used))]
    recs = [r for r in recs if not r.get("winner") and r.get("human") and r["speaker"] != r["human"]]
    rng = random.Random(0)
    rows = []
    for i, (ctx, text, reading_t) in enumerate(PHRASES):
        for _ in range(a.per if ("{" in text or "{" in json.dumps(reading_t)) else max(2, a.per // 2)):
            pair = make(rng.choice(recs), rng, ctx, text, reading_t)
            if pair:
                for r in pair:
                    r["unseen"] = i % 7 == 0  # one phrase in seven is validation only: a test on wordings the model never saw
                    rows.append(r)
    out = Path(a.out)
    for name in ("train", "val"):
        part = [r for r in rows if (r["unseen"] or r["game"] % 10 == 0) == (name == "val")]
        table = [json.loads(l) for l in open(out / f"table_{name}.jsonl")]
        with open(out / f"user_{name}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps(r) + "\n")
        allr = table + part
        random.Random(1).shuffle(allr)
        with open(out / f"{name}.jsonl", "w") as f:
            for r in allr:
                f.write(json.dumps(r) + "\n")
        print(name, len(table), "table +", len(part), "user =", len(allr))


if __name__ == "__main__":
    main()
