"""Spec VA5b latency gate: the 200 scripted messages answered in 20 L2 games (seeds 301230-301249) with the local
reply model loaded, so it reads the messages the rules can't and rephrases planned lines while the reply's budget
allows. Reports the p95 of each reply's time (``VoiceDirector.last_reply_s``: reading, plan and every line; gate
<= 1.0 s), the whole ``chat_human`` call's time too (without the test-side truth hook), the share of lines the model
phrased, and the on-topic and truth checks of the served lines with phrasing on (the suite's checks, docs/voice.md
"VA5b gate definitions"; the suite itself runs them on templates only).
Writes runs/VA5b/reply_eval.json. Usage: .venv-rl/bin/python scripts/va5b_reply_eval.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from catanatron.models.player import Color  # noqa: E402

from catan_rl.tests.test_va5b import on_topic, robbers_of, script, talk_play, truth_errors  # noqa: E402
from catan_rl.voice.backends import TemplateBackend  # noqa: E402
from catan_rl.voice.reply import DEFAULT_MODEL, ReplyModel  # noqa: E402
from catan_rl.voice.shared import public_state  # noqa: E402

SEEDS = range(301230, 301250)
GATE_P95_S = 1.0


def p95(xs):
    """Nearest-rank 95th percentile."""
    v = sorted(xs)
    return v[max(0, math.ceil(0.95 * len(v)) - 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    a = ap.parse_args()
    m = ReplyModel(a.model)
    m.load()
    if not m.ready.is_set():
        sys.exit(f"model not ready: {m.error}")
    msgs, used, recs, games = script(200), 0, [], []
    for seed in SEEDS:
        timing = []

        def hook(s, timing=timing):
            s.truth, orig, inner = [], s.voice.human, s.chat_human

            def hooked(n, text, pub, reply=True, sig=None):  # ground truth before the reply's clock starts
                t0, st = time.monotonic(), s.env.game.state
                src = s._signal_source()
                t = {"pub": public_state(st, Color(s.human)), "rank": {c: list(src.get(c).ranking) for c in s.voice.bots},
                     "robbers": robbers_of(st, s.human)}
                t["hook_s"] = time.monotonic() - t0
                s.truth.append(t)
                return orig(n, text, pub, reply=reply, sig=sig)

            def timed(text, now=None):
                t0 = time.monotonic()
                out = inner(text, now=now)
                wall = time.monotonic() - t0 - s.truth[-1]["hook_s"]
                timing.append({"wall_s": wall, "reply_s": s.voice.last_reply_s, "pub": s.truth[-1]["pub"]})
                return out
            s.voice.human, s.chat_human = hooked, timed

        s, said = talk_play(seed, msgs[used:used + 10], backend=TemplateBackend(), hook=hook, replier=m)
        used += len(said)
        games.append((s, said))
        for (row, lines), t in zip(said, timing):
            recs.append({"seed": seed, "text": row["text"], "act": row["label"]["act"],
                         "reply_s": round(t["reply_s"], 4), "wall_s": round(t["wall_s"], 4),
                         "on_topic": on_topic(row, lines, s.human, t["pub"]),
                         "lines": [{"color": x["color"], "plan": x.get("plan"), "src": x["src"], "text": x["text"]}
                                   for x in lines]})
        print(f"seed {seed}: {len(said)} messages, {len(s.actions)} actions", flush=True)
    reply, wall = [r["reply_s"] for r in recs], [r["wall_s"] for r in recs]
    lines = [x for r in recs for x in r["lines"]]
    phrased = sum(x["src"] == "reply_model" for x in lines)
    stating, false, wrong = truth_errors(games)
    model_texts = {x["text"] for x in lines if x["src"] == "reply_model"}
    summary = {"messages": len(recs), "lines": len(lines), "model_phrased": phrased,
               "model_phrased_share": round(phrased / max(1, len(lines)), 3),
               "on_topic": sum(r["on_topic"] for r in recs), "stating_lines": stating, "false_facts": false,
               "wrong_stances": wrong, "false_or_wrong_in_model_lines": sum(x[0] in model_texts for x in false + wrong),
               "reply_p50_s": round(sorted(reply)[len(reply) // 2], 3),
               "reply_p95_s": round(p95(reply), 3), "reply_max_s": round(max(reply), 3),
               "wall_p95_s": round(p95(wall), 3), "wall_max_s": round(max(wall), 3), "model_counts": dict(m.counts),
               "gate_p95_s": GATE_P95_S, "pass": len(recs) == 200 and p95(reply) <= GATE_P95_S}
    os.makedirs(os.path.join(ROOT, "runs", "VA5b"), exist_ok=True)
    with open(os.path.join(ROOT, "runs", "VA5b", "reply_eval.json"), "w") as f:
        json.dump({"model": a.model, "seeds": [SEEDS.start, SEEDS.stop - 1], "summary": summary, "messages": recs}, f,
                  indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
