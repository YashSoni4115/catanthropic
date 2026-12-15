"""Spec VA8d's "tricky words" clip for Yash's phone: the 30 riskiest fixed words, each in a short bot line, said by
the voice whose engine got it wrong before the fixes (one American and one British Kokoro voice, a Piper voice, the
MeloTTS voice), each introduced by a spoken number; under 2 minutes, with a legend. Run from the checkout root:

  .venv-rl/bin/python scripts/va8d_clip.py all     # each engine in its own process (main thread), then the MP3

Each engine synthesizes through its own ``synth`` (so with VA8d's overrides, under SYNTH_LOCK), from the line's spoken
text (``tts.speakable``); all lines at one loudness (``tts.finish``) and one rate. Out: runs/VA8d/tricky_words.mp3,
.txt (the legend) and .json (audio checks per line).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from catan_rl.voice import tts  # noqa: E402

OUT = ROOT / "runs" / "VA8d"
CLIP = OUT / "clip"
SR, GAP_S, PAUSE_S = 24_000, 0.3, 0.8  # one rate; after the number; after the line
ANNOUNCER = ("kokoro", "af_bella")  # says "number N" (a Kokoro voice that says none of the lines)
VOICES = {  # the 4 voices: (engine, voice, family, gender, label)
    "kokoro-us": ("kokoro", "af_heart", "US", "female", "Kokoro American woman (af_heart)"),
    "kokoro-gb": ("kokoro", "bf_emma", "UK", "female", "Kokoro British woman (bf_emma)"),
    "piper": ("piper", "en_GB-vctk-medium:p302", "US", "male", "Piper Canadian man (VCTK p302)"),
    "melo": ("melo", "EN-AU", "UK", "female", "MeloTTS Australian woman (EN-AU)"),
}
# (word, served line, voice, what was wrong before VA8d)
LINES = [
    ("cursed", "ngl this board looks cursed", "kokoro-us", "two syllables (curs-ed)"),
    ("ugh", "lost 2 cards ugh", "kokoro-us", "uh with a breath, now ug"),
    ("again", "dude aGAIN? you robbed me twice in a row bro", "kokoro-us", "spelled out letter by letter"),
    ("minute", "a minute chance", "kokoro-us", "said like the time (MIN-it), now my-NEWT"),
    ("ya", "ya this is getting scary", "kokoro-us", "said ya (you), now yeah"),
    ("2:1", "2:1 port", "kokoro-us", "two one (Piper: two colon one), now two to one"),
    ("close", "deadass close, but not worth it", "kokoro-gb", "said like the verb (cloze)"),
    ("re", "good game no re", "kokoro-gb", "said ray (the note), now ree"),
    ("cursed", "he cursed at the dice", "kokoro-gb", "two syllables (curs-id)"),
    ("wound", "my road wound around", "kokoro-gb", "said woond (an injury), now wownd"),
    ("bow", "take a bow", "kokoro-gb", "said bo (the weapon), now bow (bend)"),
    ("urs", "fine, a wood is urs", "kokoro-gb", "said erz, now yours"),
    ("one", "rob red not me, he's the one winning", "piper", "said won (British dialect), now wun"),
    ("yeah", "yeah we're targeting you now", "piper", "said yeh with a breath"),
    ("use", "maybe, use the trade button", "piper", "said like the noun (yoos), now yooz"),
    ("close", "close the trade", "piper", "said like near (close), now cloze"),
    ("read", "I read that coming", "piper", "said reed, now red"),
    ("tear", "tear it down", "piper", "said like crying (teer), now tare"),
    ("content", "I'm content", "piper", "said like the noun (CON-tent), now con-TENT"),
    ("vs", "ok its everyone vs u now", "piper", "said V S, now versus"),
    ("you", "you better keep your word", "melo", "the y was dropped (oo, or)"),
    ("don't", "don't listen to red", "melo", "said don tee"),
    ("y'all", "y'all are unbelievable", "melo", "said why all"),
    ("haha", "we're letting red win haha", "melo", "said hah-huh"),
    ("kinda", "ok your roads are kinda long", "melo", "said kin-da, now kind-a"),
    ("read", "read the room", "melo", "said red, now reed"),
    ("live", "red will live", "melo", "said like a live show (lyve), now liv"),
    ("blessed", "blessed roll", "melo", "two syllables (bless-id)"),
    ("shoulda", "shoulda took the deal", "melo", "said shold-a, now should-a"),
    ("8vp", "red is at 8vp", "melo", "said eight-vup as one word, now eight V P"),
]


def _engine(name: str) -> tts.Engine:
    if name == "kokoro":
        return tts.KokoroEngine()
    from catan_rl.voice import tts_engines
    return tts_engines.PiperEngine() if name == "piper" else tts_engines.MeloEngine()


def _voice(key: str) -> tts.Voice:
    eng, name, fam, gender, _ = VOICES[key]
    return tts.Voice(fam, gender, ((name, 1.0),), 1.0, eng)


def synth(engine: str) -> None:
    """One engine's lines (and, for Kokoro, the numbers), on this process's main thread."""
    CLIP.mkdir(parents=True, exist_ok=True)
    eng = _engine(engine)
    eng.load()
    rows = []
    jobs = [(k, line, key) for k, (_, line, key, _) in enumerate(LINES, start=1) if VOICES[key][0] == engine]
    if engine == "kokoro":
        ann = tts.Voice("US", "female", ((ANNOUNCER[1], 1.0),), 1.0)
        for k in range(1, len(LINES) + 1):
            x = tts.finish(eng.synth(f"number {k}", ann), eng.sample_rate)
            (CLIP / f"n{k:02d}.wav").write_bytes(tts.wav_bytes(x, eng.sample_rate))
    for k, line, key in jobs:
        spoken = tts.speakable(line)
        t0 = time.perf_counter()
        x = tts.finish(eng.synth(spoken, _voice(key)), eng.sample_rate)
        rows.append({"n": k, "spoken": spoken, "synth_s": round(time.perf_counter() - t0, 3),
                     "audio": tts.audio_report(x, eng.sample_rate, spoken)})
        (CLIP / f"l{k:02d}.wav").write_bytes(tts.wav_bytes(x, eng.sample_rate))
    (CLIP / f"{engine}.json").write_text(json.dumps({"engine": engine, "loadavg": os.getloadavg(), "lines": rows},
                                                    indent=1, ensure_ascii=False))
    print(engine, len(rows), "lines", flush=True)


def _resample(x: np.ndarray, sr: int) -> np.ndarray:
    from math import gcd

    from scipy.signal import resample_poly
    g = gcd(sr, SR)
    return x if sr == SR else resample_poly(x, SR // g, sr // g).astype(np.float32)


def build() -> None:
    meta: Dict[int, Dict] = {}
    for engine in ("kokoro", "piper", "melo"):
        for r in json.loads((CLIP / f"{engine}.json").read_text())["lines"]:
            meta[r["n"]] = r
    parts: List[np.ndarray] = [np.zeros(int(0.3 * SR), np.float32)]
    legend, rows = [], []
    for k, (word, line, key, before) in enumerate(LINES, start=1):
        num = tts.finish(_resample(*tts.read_wav((CLIP / f"n{k:02d}.wav").read_bytes())), SR)
        y, sr = tts.read_wav((CLIP / f"l{k:02d}.wav").read_bytes())
        said = tts.finish(_resample(y, sr), SR)
        start = sum(len(q) for q in parts) / SR
        parts += [num, np.zeros(int(GAP_S * SR), np.float32), said, np.zeros(int(PAUSE_S * SR), np.float32)]
        keep = ("duration_s", "rms_dbfs", "peak", "clipped", "words_per_min", "longest_silence_s", "sample_rate")
        rows.append({"n": k, "word": word, "line": line, "voice": VOICES[key][4], "before": before,
                     "starts_s": round(start, 2),
                     **{f"line_{a}": b for a, b in meta[k]["audio"].items() if a in keep}})
        legend.append(f'{k} "{word}" ({VOICES[key][4].split(" (")[0]}): "{line}". Before: {before}.')
    x = np.concatenate(parts)
    wav = OUT / "tricky_words.wav"
    wav.write_bytes(tts.wav_bytes(x, SR))
    mp3 = OUT / "tricky_words.mp3"
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("needs ffmpeg for the MP3 (Homebrew: brew install ffmpeg)")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(wav), "-ar", "44100", "-ac", "1", "-codec:a",
                    "libmp3lame", "-b:a", "96k", str(mp3)], check=True)
    wav.unlink()
    head = (f"Catanthropic tricky words (VA8d), {len(x) / SR:.0f} s: each number, then one bot line in the voice "
            "that used to get its word wrong. Does each word sound right?")
    (OUT / "tricky_words.txt").write_text("\n".join([head] + legend) + "\n")
    (OUT / "tricky_words.json").write_text(json.dumps({"duration_s": round(len(x) / SR, 2), "announcer": ANNOUNCER,
                                                       "voices": VOICES, "lines": rows}, indent=1, ensure_ascii=False))
    print(f"{len(LINES)} lines, {len(x) / SR:.1f} s -> {mp3}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["all", "synth", "build"])
    ap.add_argument("engine", nargs="?", choices=["kokoro", "piper", "melo"])
    a = ap.parse_args()
    if a.cmd == "synth":
        synth(a.engine)
    elif a.cmd == "build":
        build()
    else:
        env = {**os.environ, "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "CATAN_REPLY_MODEL": "off"}
        for engine in ("kokoro", "piper", "melo"):
            r = subprocess.run([sys.executable, __file__, "synth", engine], cwd=ROOT, env=env)
            if r.returncode != 0:
                raise SystemExit(f"{engine}: exit {r.returncode}")
        build()


if __name__ == "__main__":
    main()
