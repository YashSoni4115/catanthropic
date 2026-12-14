"""Spec VA8 phase 2: the accent sample pack, runs/VA8/samples/index.html. The same 5 bot lines (as the game would say
them: tts.speakable) in each candidate voice, loudness-matched with tts.finish, with each engine's synthesis time and
objective audio checks. The game's accent distribution does not change: Yash picks from the pack.

  .venv-rl/bin/python scripts/va8_samples.py kokoro                  # Kokoro-82M: the game's voices, plus an experiment
  runs/VA8/venv-phase2/bin/python scripts/va8_samples.py piper        # Piper voices (needs the research venv)
  runs/VA8/venv-phase2/bin/python scripts/va8_samples.py melo         # MeloTTS English (needs the research venv)
  .venv-rl/bin/python scripts/va8_samples.py index                    # writes index.html from the three manifests
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from catan_rl.voice import tts  # noqa: E402

OUT = ROOT / "runs" / "VA8" / "samples"
LINES = [  # bot lines in Yash's style (his own anchors and pool lines), the same 5 for every voice
    "BRO LOOK AT RED HES AT 9",
    "you better not put that fucken robber on me",
    "whyd you block me... that was my spot",
    "ngl this board looks cursed",
    "gg everyone, rematch?",
]
KOKORO = "Kokoro-82M (Apache-2.0)"
PIPER_CODE = "Piper 1.9 (GPL-3.0)"
VCTK = "VCTK 0.92 corpus, CC-BY 4.0 (Piper en_GB-vctk-medium)"
# (label, accent, gender, voice name in the engine's terms, Kokoro language for the experiment, licence)
CANDIDATES = {
    "kokoro": [
        ("af_heart (in the game)", "General American", "female", "af_heart", None, KOKORO),
        ("am_michael (in the game)", "General American", "male", "am_michael", None, KOKORO),
        ("bf_emma (in the game)", "British (London)", "female", "bf_emma", None, KOKORO),
        ("bm_george (in the game)", "British (London)", "male", "bm_george", None, KOKORO),
        ("hf_alpha, English G2P (experiment)", "Indian (Kokoro Hindi voice)", "female", "hf_alpha", "b", KOKORO),
        ("hm_omega, English G2P (experiment)", "Indian (Kokoro Hindi voice)", "male", "hm_omega", "b", KOKORO),
    ],
    "piper": [
        ("alba", "Scottish", "female", "en_GB-alba-medium", None, "CC-BY 4.0 (Piper voice)"),
        ("northern_english_male", "Northern English", "male", "en_GB-northern_english_male-medium", None,
         "CC-BY-SA 4.0 (Piper voice)"),
        ("cori (high)", "Southern English", "female", "en_GB-cori-high", None, "public domain (Piper voice)"),
        ("VCTK p237 (Fife)", "Scottish", "male", "en_GB-vctk-medium:p237", None, VCTK),
        ("VCTK p234 (West Dumfries)", "Scottish", "female", "en_GB-vctk-medium:p234", None, VCTK),
        ("VCTK p245 (Dublin)", "Irish", "male", "en_GB-vctk-medium:p245", None, VCTK),
        ("VCTK p288 (Dublin)", "Irish", "female", "en_GB-vctk-medium:p288", None, VCTK),
        ("VCTK p292 (Belfast)", "Northern Irish", "male", "en_GB-vctk-medium:p292", None, VCTK),
        ("VCTK p238 (Belfast)", "Northern Irish", "female", "en_GB-vctk-medium:p238", None, VCTK),
        ("VCTK p253 (Cardiff)", "Welsh", "female", "en_GB-vctk-medium:p253", None, VCTK),
        ("VCTK p251", "Indian", "male", "en_GB-vctk-medium:p251", None, VCTK),
        ("VCTK p248", "Indian", "female", "en_GB-vctk-medium:p248", None, VCTK),
        ("VCTK p347 (Johannesburg)", "South African", "male", "en_GB-vctk-medium:p347", None, VCTK),
        ("VCTK p314 (Cape Town)", "South African", "female", "en_GB-vctk-medium:p314", None, VCTK),
        ("VCTK p326 (Sydney)", "Australian", "male", "en_GB-vctk-medium:p326", None, VCTK),
        ("VCTK p374", "Australian", "male", "en_GB-vctk-medium:p374", None, VCTK),
        ("VCTK p335", "New Zealand", "female", "en_GB-vctk-medium:p335", None, VCTK),
        ("VCTK p302 (Montreal)", "Canadian", "male", "en_GB-vctk-medium:p302", None, VCTK),
        ("VCTK p303 (Toronto)", "Canadian", "female", "en_GB-vctk-medium:p303", None, VCTK),
        ("VCTK p297 (New York)", "New York", "female", "en_GB-vctk-medium:p297", None, VCTK),
        ("VCTK p306 (New York)", "New York", "female", "en_GB-vctk-medium:p306", None, VCTK),
    ],
    "melo": [
        ("EN-US", "General American", "female", "EN-US", None, "MeloTTS English, MIT"),
        ("EN-BR", "British", "female", "EN-BR", None, "MeloTTS English, MIT"),
        ("EN_INDIA", "Indian", "female", "EN_INDIA", None, "MeloTTS English, MIT"),
        ("EN-AU", "Australian", "female", "EN-AU", None, "MeloTTS English, MIT"),
        ("EN-Default", "American (default)", "female", "EN-Default", None, "MeloTTS English, MIT"),
    ],
}


def engine_for(group: str) -> tts.Engine:
    if group == "kokoro":
        return tts.KokoroEngine()
    from catan_rl.voice import tts_engines
    return tts_engines.PiperEngine() if group == "piper" else tts_engines.MeloEngine()


def run_group(group: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    eng = engine_for(group)
    t0 = time.monotonic()
    eng.load()
    load_s = time.monotonic() - t0
    rows = []
    for label, accent, gender, name, lang, lic in CANDIDATES[group]:
        fam = "UK" if lang == "b" or name.startswith(("bf_", "bm_")) else "US"
        v = tts.Voice(fam, gender, ((name, 1.0),), 1.0)
        files, times, reps = [], [], []
        for k, line in enumerate(LINES):
            spoken = tts.speakable(line)
            if k == 0:
                eng.synth(spoken, v)  # the first call of a voice loads it: the times are for warm calls
            t = time.perf_counter()
            x = eng.synth(spoken, v)
            times.append(round(time.perf_counter() - t, 4))
            x = tts.finish(x, eng.sample_rate)
            slug = "".join(ch if ch.isalnum() else "_" for ch in f"{group}_{name}")
            f = OUT / f"{slug}_{k + 1}.wav"
            f.write_bytes(tts.wav_bytes(x, eng.sample_rate))
            files.append(f.name)
            reps.append(tts.audio_report(x, eng.sample_rate, spoken))
        rows.append({"label": label, "accent": accent, "gender": gender, "engine": group, "voice": name,
                     "license": lic, "files": files, "synth_s": times, "audio": reps})
        print(group, label, "synth", times, flush=True)
    res = {"group": group, "engine": eng.name, "load_s": round(load_s, 2), "loadavg": [round(x, 2) for x in os.getloadavg()],
           "lines": LINES, "spoken": [tts.speakable(x) for x in LINES], "voices": rows}
    (OUT / f"{group}.json").write_text(json.dumps(res, indent=1))


def index() -> None:
    groups = [json.loads((OUT / f"{g}.json").read_text()) for g in ("kokoro", "piper", "melo") if (OUT / f"{g}.json").exists()]
    rows = sorted((v for g in groups for v in g["voices"]), key=lambda v: (v["accent"], v["engine"], v["gender"], v["label"]))
    head = "".join(f"<th>{k + 1}. {html.escape(t)}</th>" for k, t in enumerate(LINES))
    body = []
    for v in rows:
        p50 = float(np.median(v["synth_s"]))
        sr = v["audio"][0]["sample_rate"]
        cells = "".join(f'<td><audio controls preload="none" src="{html.escape(f)}"></audio></td>' for f in v["files"])
        body.append(f"<tr><td><b>{html.escape(v['accent'])}</b><br>{html.escape(v['gender'])}</td>"
                    f"<td>{html.escape(v['engine'])}: {html.escape(v['label'])}<br><small>{html.escape(v['license'])}</small></td>"
                    f"<td>{p50:.2f} s<br><small>{sr // 1000} kHz</small></td>{cells}</tr>")
    loads = ", ".join(f"{g['group']}: load {g['loadavg'][0]}" for g in groups)
    page = f"""<!doctype html><meta charset="utf-8"><title>Catanthropic VA8 voice samples</title>
<style>body{{font:14px system-ui;margin:24px;background:#0b1220;color:#e6eefc}}table{{border-collapse:collapse}}
td,th{{border:1px solid #2a3a55;padding:6px;vertical-align:top}}th{{font-weight:600;text-align:left;max-width:220px}}
small{{color:#9fb3d1}}audio{{width:190px}}</style>
<h1>Bot voice samples (Spec VA8, phase 2)</h1>
<p>The same 5 lines in each candidate voice, all at the same loudness. The rows marked "in the game" are the Kokoro voices
the game uses now (American and British). Everything else is a candidate for new accents; nothing is in the game yet.
Which ones sound good to you?</p>
<p><small>What each voice is given (the speech text the game makes from the chat line): {html.escape(" | ".join(groups[0]["spoken"]) if groups else "")}.
Synthesis time is the median per line on the M4, with the load average when each engine ran ({html.escape(loads)}); the
Kokoro sample run hit a busy spell, and its latency gate run measured p50 0.48 s and p95 0.79 s. The VCTK and Piper voices are
22 kHz, MeloTTS 44 kHz, Kokoro 24 kHz. Voice licences are in the second column.</small></p>
<table><tr><th>Accent</th><th>Engine and voice</th><th>Time</th>{head}</tr>
{"".join(body)}</table>"""
    (OUT / "index.html").write_text(page)
    print(f"{len(rows)} voices -> {OUT / 'index.html'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["kokoro", "piper", "melo", "index"])
    a = ap.parse_args()
    index() if a.cmd == "index" else run_group(a.cmd)


if __name__ == "__main__":
    main()
