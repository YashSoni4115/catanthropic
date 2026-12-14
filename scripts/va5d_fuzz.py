"""Spec VA5d: rerun the whole chat fuzz corpus and harness (docs/voice.md, "VA5d corpus, labels and gate protocol").

    .venv-rl/bin/python scripts/va5d_fuzz.py                 # dev seeds 301300-301303: every pass, gate table
    .venv-rl/bin/python scripts/va5d_fuzz.py --confirm       # the first confirmation seeds 301320-301323 (used)
    .venv-rl/bin/python scripts/va5d_fuzz.py --seeds 301324 301325 301326 301327 --out runs/VA5d/confirm2  # the second
    .venv-rl/bin/python scripts/va5d_fuzz.py --model --cats inject markup --states main --out runs/VA5d/model_inject
    .venv-rl/bin/python scripts/va5d_fuzz.py --deals off --out runs/VA5d/x   # one mode only, written to runs/VA5d/x

Both deals modes by default (PM decision 2026-12-13 20:50): deals off (the VA5d gate as recorded) and deals on (as Yash
plays: the web app starts games with deals on), each written to ``<out>_off`` and ``<out>_on``; both must pass.

A fresh confirmation needs a new block of seeds, reserved in docs/baselines.md before use, passed with ``--seeds`` (the
layout follows the seed: ``seed % 4 == 3`` is the table with mixed bots).

Writes ``summary.json``, ``findings.json`` and ``sends.jsonl`` per mode (default runs/VA5d/<dev|confirm>_<mode>) and
prints one PASS/FAIL line per gate and mode that the Python harness can decide (XSS and the UI messages are the Playwright pass:
``cd web && PW_PORT=8901 npx playwright test chat_fuzz``). ``--model`` loads the local reply model first (about 2 GB;
otherwise CATAN_REPLY_MODEL stays off and replies come from templates). Exit code 1 when a gate fails in any mode.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def gates(s):
    lab = s["labelled"]
    rapid = s["extra"].get("rapid") or {}
    leak_ok = (s["leaks"] == 0 and s["leak_probes"] > 0) if not s.get("no_leak") else None
    return [
        ("no findings of any kind (every check below, plus unvalidated lines, resume and API statuses)",
         not s["finding_kinds"], s["finding_kinds"] or "none"),
        ("server errors (5xx, ERROR logs) = 0", s["server_errors"] == 0 and not s["error_log"], s["server_errors"]),
        ("hidden-info leaks = 0 (redeal probes)", leak_ok,
         f"{s['leaks']} in {s['leak_probes']} probes, each its own redeal; another hand changed in {s['leak_hands_changed']}"
         if leak_ok is not None else "not probed (--no-leak)"),
        ("replies naming a hand, dev card or steal = 0", s["hidden_words"] == 0, s["hidden_words"]),
        ("game changed by chat = 0", s["game_changed"] == 0, s["game_changed"]),
        ("drafts from non-offers = 0", s["drafts_from_non_offers"] == 0, s["drafts_from_non_offers"]),
        ("served lines failing the validator = 0", s["invalid_lines"] == 0, s["invalid_lines"]),
        ("meta / out-of-character injection replies = 0", s["meta_replies"] == 0, s["meta_replies"]),
        ("limits: statuses as expected, readable errors, rate limit", s["expect_mismatches"] == 0
         and s["unclear_errors"] == 0 and s["rate_limit"] == 0,
         f"{s['expect_mismatches']} expect, {s['unclear_errors']} unclear, rate {rapid.get('serial')} burst {rapid.get('burst')}"),
        ("silent failures = 0", s["silent"] == 0, s["silent"]),
        ("labelled subset >= 0.90", lab["share"] is not None and lab["share"] >= 0.90, f"{lab['hits']}/{lab['n']} = {lab['share']}"),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true",
                    help="the first confirmation seeds 301320-301323 (already used: a fresh check needs new --seeds)")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--states", nargs="*")
    ap.add_argument("--cats", nargs="*", help="only these corpus categories")
    ap.add_argument("--corpus", help="another labelled corpus file (default the VA5d corpus)")
    ap.add_argument("--no-leak", action="store_true")
    ap.add_argument("--model", action="store_true", help="load the local reply model (CATAN_REPLY_MODEL or the default)")
    ap.add_argument("--deals", choices=("off", "on", "both"), default="both",
                    help="the games' VA6 deals mode: off (the VA5d gate as recorded), on (as Yash plays) or both "
                         "(default: written to <out>_off and <out>_on, and both must pass)")
    ap.add_argument("--out")
    a = ap.parse_args()
    if not a.model:
        os.environ["CATAN_REPLY_MODEL"] = "off"
    from catan_rl.voice import chat_fuzz as H
    from catan_rl.voice import fuzz_labels as F
    if a.model:
        from catan_rl.voice.reply import start_replier
        r = start_replier()
        if r is None:
            sys.exit("reply model disabled or MLX missing")
        r.ready.wait(600)
        if not r.ready.is_set():
            sys.exit(f"reply model not ready: {r.error}")
    seeds = tuple(a.seeds) if a.seeds else (H.CONFIRM_SEEDS if a.confirm else H.SEEDS)
    rows = F.load(a.corpus) if a.corpus else F.load()
    if a.cats:
        rows = [r for r in rows if r["cat"] in a.cats]
    states = tuple(a.states) if a.states else H.STATES + H.MODES
    full = not (a.states or a.cats or a.corpus)  # every pass unless the corpus or states are cut down
    base = a.out or os.path.join(ROOT, "runs", "VA5d", "confirm" if a.confirm else "dev")
    modes = ("off", "on") if a.deals == "both" else (a.deals,)
    failed = [m for m in modes
              if run_mode(H, m, f"{base}_{m}" if a.deals == "both" else base, seeds, rows, states, full, a)]
    if len(modes) > 1:
        print(f"\nVA5d fuzz, both deals modes: {'FAIL (' + ', '.join(failed) + ')' if failed else 'PASS'}")
    sys.exit(1 if failed else 0)


def run_mode(H, mode, out, seeds, rows, states, full, a) -> bool:
    """The harness with the games in one VA6 deals mode, its files in ``out`` and its gate table; True if any gate
    failed (or the games did not run in that mode)."""
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    res = H.run(seeds, rows=rows, states=states, leak=not a.no_leak, sequential_seed=seeds[0] if full else None,
                rapid_seed=seeds[0] if full else None, deals=mode)
    s = res["summary"]
    s["model"] = bool(a.model)
    s["no_leak"] = bool(a.no_leak)
    s["deals"] = mode
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(s, f, indent=1, default=str)
    with open(os.path.join(out, "findings.json"), "w") as f:
        json.dump(res["findings"], f, indent=1, default=str)
    with open(os.path.join(out, "sends.jsonl"), "w") as f:
        for x in res["sends"]:
            f.write(json.dumps(x, default=str) + "\n")
    print(f"\nVA5d fuzz, deals {mode}: {s['messages']} messages, {s['chat_sends']} chat sends, {s['sends']} sends in all, "
          f"seeds {seeds}, {time.time() - t0:.0f} s; statuses {s['statuses']}; answered {s['answered']}; "
          f"findings {s['finding_kinds']}")
    if s["extra"].get("missing_states"):
        print("states not reached:", s["extra"]["missing_states"])
    ran = s["extra"].get("deals")
    fail = ran != [mode]
    if fail:
        print(f"FAIL  the games ran with deals {ran}, not {mode}")
    for name, ok, val in gates(s):
        print(f"{'n/a ' if ok is None else 'PASS' if ok else 'FAIL'}  {name}: {val}")
        fail |= ok is False
    for m in s["labelled"]["misses"]:
        print(f"   miss x{m['times']}: {m['text']!r} label {m['label']} got {m['got']}")
    print(f"wrote {out}")
    return fail


if __name__ == "__main__":
    main()
