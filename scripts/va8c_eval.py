"""Spec VA8c gate runs (docs/voice.md, "VA8c gate definitions"). Run from the checkout root:

  .venv-rl/bin/python scripts/va8c_eval.py voices    # 10,000 games of accent set v2: shares, rules, voices, genders
  .venv-rl/bin/python scripts/va8c_eval.py text      # 50 L2 games of set v2 (301710-301759): regional words
  .venv-rl/bin/python scripts/va8c_eval.py latency   # Piper and MeloTTS (sidecar) on VA8's 200 latency lines

Outputs in runs/VA8c/.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from catan_rl.voice import tts  # noqa: E402
from catan_rl.voice.profile import ACCENTS_V2, FAMILY, SHARES_V2, SINGLE_V2, draw_game_profiles, voice_rng  # noqa: E402

OUT = ROOT / "runs" / "VA8c"
TEXT_SEEDS = range(301710, 301760)
BLOCK = 20


def p(xs, q):
    return round(float(np.percentile(xs, q)), 4) if len(xs) else None


def load() -> List[float]:
    return [round(x, 2) for x in os.getloadavg()]


def cmd_voices(a) -> None:
    bots, genders, games_ok, mapping_ok, used = [], [], 0, 0, {}
    for g in range(10_000):
        ps = draw_game_profiles(lambda k, g=g: voice_rng(93, g, k), [0, 1, 3], "v2")
        prof = {f"C{s}": q for s, q in ps.items()}
        vs = tts.assign_voices(voice_rng(94, g), prof, "v2")
        acc = [q.accent_label for q in prof.values()]
        kokoro = [n for v in vs.values() for n in (v.fallback or v).names]
        games_ok += ({FAMILY[x] for x in acc} == {"US", "UK"} and all(acc.count(x) <= 1 for x in SINGLE_V2)
                     and len({v.key for v in vs.values()}) == 3 and len(kokoro) == len(set(kokoro)))
        for c, q in prof.items():
            v, want = vs[c], tts.ACCENT_VOICES.get((q.accent_label, q.gender))
            kv = v if want is None else v.fallback
            ok = (kv is not None and kv.engine == "kokoro" and (kv.family, kv.gender) == (q.family, q.gender)
                  and set(kv.names) <= set(tts.VOICE_POOL[(q.family, q.gender)])
                  and (want is None and v.engine == "kokoro" or want is not None and (v.engine, v.names) == (want[0], (want[1],))))
            mapping_ok += ok
            bots.append(q.accent_label)
            genders.append(q.gender)
            used[f"{v.engine}:{v.names[0]}" if v.engine != "kokoro" else "kokoro"] = used.get(
                f"{v.engine}:{v.names[0]}" if v.engine != "kokoro" else "kokoro", 0) + 1
    shares = {x: round(bots.count(x) / len(bots), 4) for x in ACCENTS_V2}
    res = {"games": 10_000, "bots": len(bots), "shares": shares, "targets": dict(zip(ACCENTS_V2, SHARES_V2)),
           "max_share_error": round(max(abs(shares[x] - t) for x, t in zip(ACCENTS_V2, SHARES_V2)), 4),
           "games_rules_and_3_voices": games_ok / 10_000, "mapping_ok": mapping_ok / len(bots),
           "women": round(genders.count("female") / len(genders), 4), "voices_used": used}
    res["gate"] = "PASS" if (res["max_share_error"] <= 0.02 and games_ok == 10_000 and mapping_ok == len(bots)
                             and abs(res["women"] - 0.5) <= 0.02) else "FAIL"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "voices.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def cmd_text(a) -> None:
    from catan_rl.deals import talk as deal_talk
    from catan_rl.tests.test_voice import va2_stats
    from catan_rl.tests.test_voice import play
    from catan_rl.voice import templates
    from catan_rl.voice.backends import TemplateBackend
    from catan_rl.voice.template_pools import MARKER_WORDS
    games = [play(seed, ["L2"] * 3, backend=TemplateBackend(), accents="v2") for seed in TEXT_SEEDS]
    rows, st = va2_stats(games)
    au = [x for s in games for x in s.voice.chat
          if x["kind"] == "bot" and s.voice.profiles[x["color"]].accent_label == "Australian"]
    words = lambda t: re.findall(r"[a-z']+", t.lower())  # noqa: E731
    au_marked = [x for x in au if any(w in MARKER_WORDS for w in words(x["text"]))]
    au_bots = sum(q.accent_label == "Australian" for s in games for q in s.voice.profiles.values())
    # the regional words the template code added (clarified 21:07): a line's minus its template's own; a line whose
    # template is not known keeps them all (stricter)
    entry = {**templates.ENTRY_BY_TID, **{templates.tid(t, e.text): e for t, pool in deal_talk.POOLS.items() for e in pool}}

    def added(x: Dict[str, Any]) -> set:
        c = collections.Counter(w for w in words(x["text"]) if w in MARKER_WORDS)
        e = entry.get(x.get("tid") or "")
        if e is not None:
            c.subtract(w for w in words(e.text) if w in MARKER_WORDS)
        return {w for w, k in c.items() if k > 0}
    res = {"games": len(games), "seeds": f"{TEXT_SEEDS.start}-{TEXT_SEEDS.stop - 1}", "bot_lines": st["lines"],
           "regional_share": round(st["marker"], 4), "two_regional_words": st["two_markers"],
           "australian_bots": au_bots, "australian_lines": len(au),
           "australian_regional_share": round(len(au_marked) / len(au), 4) if au else None,
           "australian_regional_words": sorted({w for x in au_marked for w in words(x["text"]) if w in MARKER_WORDS}),
           "australian_added_words": sorted({w for x in au for w in added(x)}),
           "australian_lines_without_template": sum(entry.get(x.get("tid") or "") is None for x in au),
           "australian_marked_lines": [x["text"] for x in au_marked]}
    res["gate"] = "PASS" if (res["regional_share"] <= 0.12 and res["two_regional_words"] == 0 and au
                             and res["australian_regional_share"] <= 0.12
                             and set(res["australian_added_words"]) <= {"mate"}) else "FAIL"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "text.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "australian_marked_lines"}, indent=1))


def _voice(r: Dict[str, Any], k: int, engine: str) -> tts.Voice:
    fb = tts.Voice(r["family"], r["gender"], ((r["parts"][0][0], 1.0),), float(r["speed"]))
    if engine == "melo":
        name = "EN-AU"
    else:
        name = "en_GB-vctk-medium:" + ("p297" if r["gender"] == "female" else ("p302", "p326")[k % 2])
    return tts.Voice(r["family"], r["gender"], ((name, 1.0),), float(r["speed"]), engine=engine, fallback=fb)


def cmd_latency(a) -> None:
    from catan_rl.voice.tts_engines import PiperEngine
    rows = json.loads((ROOT / "runs" / "VA8" / "lines200.json").read_text())
    run = OUT / f"latency_{time.strftime('%H%M%S')}"
    piper = PiperEngine(preload=tuple(v for e, v in tts.ACCENT_VOICES.values() if e == "piper"))
    melo = tts.SidecarEngine(backend="melo")
    eng = tts.MixedEngine(tts.FakeEngine(), {"piper": piper, "melo": melo})
    svc = tts.TTSService(eng, run / "cache").start()
    t0 = time.monotonic()
    while not svc.ready.is_set() and svc.error is None and time.monotonic() - t0 < 600:
        time.sleep(0.2)
    if not svc.ready.is_set() or eng.down:
        raise SystemExit(f"engines failed to load: {svc.error or eng.down}")
    out: Dict[str, List[Dict[str, Any]]] = {"piper": [], "melo": []}
    loads = [load()]
    for b, start in enumerate(range(0, len(rows), BLOCK)):
        for engine in (("piper", "melo") if b % 2 == 0 else ("melo", "piper")):
            for k in range(start, min(start + BLOCK, len(rows))):
                r = rows[k]
                before = eng.fallbacks
                data = svc.audio(engine, k + 1, r["text"], _voice(r, k, engine), wait_s=60.0)
                with svc._cv:
                    row = next((x for x in reversed(svc.timeline) if x["gid"] == engine and x["id"] == k + 1), {})
                out[engine].append({"k": k + 1, "ok": data is not None, "fallback": eng.fallbacks > before, "block": b,
                                    **{f: row.get(f) for f in ("synth_s", "engine_s", "audio_s", "chars")}})
        loads.append(load())
        print(f"block {b}: load {loads[-1]}", flush=True)
    res: Dict[str, Any] = {"lines": len(rows), "block": BLOCK, "load_start": loads[0], "load_end": loads[-1],
                           "load_1min_by_block": [x[0] for x in loads], "engines": {}}
    for engine in ("piper", "melo"):
        synth = [x["synth_s"] for x in out[engine] if x["synth_s"] is not None and not x["fallback"]]
        fb = sum(x["fallback"] for x in out[engine])
        res["engines"][engine] = {"ok": sum(x["ok"] for x in out[engine]), "fallbacks": fb,
                                  "synth_p50": p(synth, 50), "synth_p95": p(synth, 95),
                                  "synth_max": max(synth) if synth else None, "over_0.8s": sum(s > 0.8 for s in synth),
                                  "gate": "PASS" if len(synth) == len(rows) and fb == 0 and p(synth, 95) <= 0.8 else "FAIL",
                                  "rows": out[engine]}
    res["load_s"] = svc.load_s
    eng.close()
    (run / "latency.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({**res, "engines": {n: {k: v for k, v in e.items() if k != "rows"} for n, e in res["engines"].items()}},
                     indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["voices", "text", "latency"])
    a = ap.parse_args()
    {"voices": cmd_voices, "text": cmd_text, "latency": cmd_latency}[a.cmd](a)


if __name__ == "__main__":
    main()
