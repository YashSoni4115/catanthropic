"""Spec VA8 phase 2: the accent sample pack, runs/VA8/samples/index.html. The same 5 bot lines (as the game would say
them: tts.speakable) in each candidate voice, loudness-matched with tts.finish, with each engine's synthesis time and
objective audio checks. The game's accent distribution does not change: Yash picks from the pack.

  .venv-rl/bin/python scripts/va8_samples.py kokoro                  # Kokoro-82M: the game's voices, plus an experiment
  runs/VA8/venv-phase2/bin/python scripts/va8_samples.py piper        # Piper voices (needs the research venv)
  runs/VA8/venv-phase2/bin/python scripts/va8_samples.py melo         # MeloTTS English (needs the research venv)
  .venv-rl/bin/python scripts/va8_samples.py index                    # writes index.html from the three manifests
  .venv-rl/bin/python scripts/va8_samples.py tour                     # accent_tour.mp3 and .txt (after the pack)
"""
from __future__ import annotations

import argparse
import html
import json
import os
import sys
import time
from pathlib import Path
from typing import List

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


TOUR_LINE = 3  # LINES[3], "ngl this board looks cursed": r in "board" and "cursed", the vowels of "lie" and "not"
TOUR_ANNOUNCER = "af_bella"  # says "number N" before each clip (a Kokoro voice that is not one of the clips)
TOUR_GAP_S, TOUR_PAUSE_S, TOUR_SR = 0.35, 1.0, 24_000  # after the number, after the line; one rate for the file
# The PM's tour (2026-12-13 19:15): accent, gender, pack group, voice in the pack, short licence (VCTK: a man where
# the corpus has one; it has no New York man, and one Welsh and one New Zealand speaker, both women)
TOUR = [
    ("American", "woman", "kokoro", "af_heart", "Kokoro, in the game, Apache-2.0"),
    ("American", "man", "kokoro", "am_michael", "Kokoro, in the game, Apache-2.0"),
    ("British", "woman", "kokoro", "bf_emma", "Kokoro, in the game, Apache-2.0"),
    ("British", "man", "kokoro", "bm_george", "Kokoro, in the game, Apache-2.0"),
    ("Scottish", "man", "piper", "en_GB-vctk-medium:p237", "Piper VCTK, CC-BY 4.0"),
    ("Irish", "man", "piper", "en_GB-vctk-medium:p245", "Piper VCTK, CC-BY 4.0"),
    ("Northern Irish", "man", "piper", "en_GB-vctk-medium:p292", "Piper VCTK, CC-BY 4.0"),
    ("Canadian", "man", "piper", "en_GB-vctk-medium:p302", "Piper VCTK, CC-BY 4.0"),
    ("New York", "woman", "piper", "en_GB-vctk-medium:p297", "Piper VCTK, CC-BY 4.0"),
    ("South African", "man", "piper", "en_GB-vctk-medium:p347", "Piper VCTK, CC-BY 4.0"),
    ("Indian", "man", "piper", "en_GB-vctk-medium:p251", "Piper VCTK, CC-BY 4.0"),
    ("Australian", "man", "piper", "en_GB-vctk-medium:p326", "Piper VCTK, CC-BY 4.0"),
    ("Welsh", "woman", "piper", "en_GB-vctk-medium:p253", "Piper VCTK, CC-BY 4.0"),
    ("New Zealand", "woman", "piper", "en_GB-vctk-medium:p335", "Piper VCTK, CC-BY 4.0"),
    ("Scottish", "woman", "piper", "en_GB-alba-medium", "Piper, CC-BY 4.0"),
    ("Northern English", "man", "piper", "en_GB-northern_english_male-medium", "Piper, CC-BY-SA 4.0"),
    ("Southern English", "woman", "piper", "en_GB-cori-high", "Piper, public domain"),
    ("Indian", "woman", "melo", "EN_INDIA", "MeloTTS, MIT"),
    ("Australian", "woman", "melo", "EN-AU", "MeloTTS, MIT"),
    ("Indian? (a Hindi voice reading English)", "woman", "kokoro", "hf_alpha", "Kokoro, Apache-2.0"),
]


def _resample(x: np.ndarray, sr: int) -> np.ndarray:
    from math import gcd

    from scipy.signal import resample_poly
    g = gcd(sr, TOUR_SR)
    return x if sr == TOUR_SR else resample_poly(x, TOUR_SR // g, sr // g).astype(np.float32)


def tour() -> None:
    """runs/VA8/samples/accent_tour.mp3 and accent_tour.txt: each candidate's clip of line 4 from the pack (run the
    pack first), introduced by a spoken number, all at one loudness (tts.finish) and one sample rate."""
    import shutil
    import subprocess
    meta = {g: json.loads((OUT / f"{g}.json").read_text()) for g in ("kokoro", "piper", "melo")}
    packs = {g: {v["voice"]: v for v in m["voices"]} for g, m in meta.items()}
    eng = tts.KokoroEngine()
    eng.load()
    announcer = tts.Voice("US", "female", ((TOUR_ANNOUNCER, 1.0),), 1.0)
    parts: List[np.ndarray] = [np.zeros(int(0.3 * TOUR_SR), np.float32)]
    legend, clips = [], []
    for k, (accent, gender, group, name, lic) in enumerate(TOUR, start=1):
        v = packs[group][name]
        y, sr = tts.read_wav((OUT / v["files"][TOUR_LINE]).read_bytes())
        line = tts.finish(_resample(y, sr), TOUR_SR)
        number = tts.finish(eng.synth(f"number {k}", announcer), TOUR_SR)
        start = sum(len(q) for q in parts) / TOUR_SR
        parts += [number, np.zeros(int(TOUR_GAP_S * TOUR_SR), np.float32), line,
                  np.zeros(int(TOUR_PAUSE_S * TOUR_SR), np.float32)]
        rep = tts.audio_report(line, TOUR_SR, meta[group]["spoken"][TOUR_LINE])
        clips.append({"n": k, "accent": accent, "gender": gender, "engine": group, "voice": name, "license": lic,
                      "starts_s": round(start, 2), "line_s": rep["duration_s"], "line_rms_dbfs": rep["rms_dbfs"],
                      "native_sample_rate": sr})
        short = name.split(":")[-1].replace("en_GB-", "").replace("-medium", "").replace("-high", "")
        legend.append(f"{k} {accent}, {gender}: {short} ({lic})")
    x = np.concatenate(parts)
    wav = OUT / "accent_tour.wav"
    wav.write_bytes(tts.wav_bytes(x, TOUR_SR))
    mp3 = OUT / "accent_tour.mp3"
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("needs ffmpeg for the MP3 (Homebrew: brew install ffmpeg)")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(wav), "-ar", "44100", "-ac", "1", "-codec:a",
                    "libmp3lame", "-b:a", "96k", str(mp3)], check=True)
    wav.unlink()
    head = (f'Catanthropic accent tour (VA8): each number, then one bot line, "{LINES[TOUR_LINE]}". '
            f"{len(TOUR)} voices, {len(x) / TOUR_SR:.0f} s.")
    (OUT / "accent_tour.txt").write_text("\n".join([head] + legend) + "\n")
    (OUT / "accent_tour.json").write_text(json.dumps({"line": LINES[TOUR_LINE], "announcer": TOUR_ANNOUNCER,
                                                      "duration_s": round(len(x) / TOUR_SR, 2), "clips": clips}, indent=1))
    print(f"{len(TOUR)} clips, {len(x) / TOUR_SR:.1f} s -> {mp3}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["kokoro", "piper", "melo", "index", "tour"])
    a = ap.parse_args()
    index() if a.cmd == "index" else tour() if a.cmd == "tour" else run_group(a.cmd)


if __name__ == "__main__":
    main()
