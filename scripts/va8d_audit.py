"""Spec VA8d pronunciation audit (docs/voice.md, Spec VA8d and "VA8d gate definitions"). G2P only: no audio. Run
from the checkout root:

  .venv-rl/bin/python scripts/va8d_audit.py g2p [--out runs/VA8d/g2p_<tag>] [--extra FILE]  # every engine's phonemes
  .venv-rl/bin/python scripts/va8d_audit.py compare --g2p runs/VA8d/g2p_<tag>    # against the references: the report
  .venv-rl/bin/python scripts/va8d_audit.py timing       # gate 6: the time the overrides add per line
  .venv-rl/bin/python scripts/va8d_audit.py lexicon      # writes catan_rl/voice/pronounce_lexicon.py (after a 100% run)

Each engine runs in its own process, on its main thread only (Spec VA8d's crash rule), and phonemizes every spoken line
of the inventory (``catan_rl.voice.speech_inventory``, plus ``--extra`` lines) the way the engine does at synthesis
time, overrides included (``catan_rl.voice.pronounce``): Kokoro's misaki (American and British, with its espeak
fallback as KPipeline builds it), Piper's espeak (en-gb-x-rp, the phonemizer of the VCTK model all three picked
speakers share, set up from the voice's config without loading the model; espeak joins unstressed words into one
chunk, so ``compare`` aligns chunks to words) and MeloTTS's
English front end (the one the sidecar installs). ``compare`` grades every word occurrence in its line
(``pronounce_audit``) and writes compare.json: per engine the counts, every failure, the guessed words, the tour line;
and every heteronym context with its decided sense.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs" / "VA8d"
ENGINES = ("kokoro-us", "kokoro-gb", "piper", "melo")


# ---------------------------------------------------------------------------------------------- per engine (child)
def _kokoro(lang: str, texts: List[str]) -> List[Dict[str, Any]]:
    from kokoro import KPipeline
    from catan_rl.voice import pronounce
    pipe = KPipeline(lang_code=lang, repo_id="hexgrad/Kokoro-82M", model=False)
    pronounce.ensure_fallback(pipe.g2p, british=lang == "b")
    out = []
    for t in texts:
        _, toks = pipe.g2p(pronounce.for_kokoro(t, british=lang == "b"))
        # misaki keeps a word's rating on the token (4 gold, 3 silver, 2 its espeak fallback; 5 an inline override)
        out.append({"tokens": [(tk.text, tk.phonemes, getattr(tk, "rating", None) or tk._.rating) for tk in toks]})
    return out


def _piper(texts: List[str]) -> List[Dict[str, Any]]:
    """espeak's phonemes for the line as Piper makes them (its respellings in place), as chunks (espeak joins
    unstressed words to a neighbour, so the parent aligns chunks to words: pronounce_audit.align_chunks). The
    phonemes come from the voice's own phonemizer setup (``pronounce_audit.vctk_phonemizer``): no voice model loads."""
    from catan_rl.voice import pronounce
    from catan_rl.voice.pronounce_audit import vctk_phonemizer
    phonemize = vctk_phonemizer()
    out = []
    for t in texts:
        marked = pronounce.for_piper(t)
        ps = " ".join("".join(s) for s in phonemize(marked))
        chunks = [re.sub(r"[.,!?;:…\"'()\-—]", "", c) for c in ps.split()]
        out.append({"marked": marked, "chunks": [c for c in chunks if c]})
    return out


def _melo(texts: List[str]) -> List[Dict[str, Any]]:
    from catan_rl.voice import pronounce
    out = []
    for t in texts:
        _, words = pronounce.melo_parts(pronounce.melo_normalize(t))
        out.append({"tokens": [(w.word, " ".join(w.phones), w.tones, w.source) for w in words]})
    return out


def _melo_timing(texts: List[str]) -> Dict[str, Any]:
    """MeloTTS's front end against mlx-audio's own (``text.g2p`` after its ``text_normalize``), line by line."""
    import numpy as np
    from catan_rl.voice import pronounce
    from mlx_audio.tts.models.melotts import text as T
    orig_norm, orig_g2p = T.text_normalize, T.g2p
    for t in texts[:50]:  # warm both up (tokenizer, CMUdict, g2p-en's model)
        orig_g2p(orig_norm(t))
        pronounce.melo_g2p(pronounce.melo_normalize(t))
    ours, theirs = [], []
    for t in texts:
        t0 = time.perf_counter()
        orig_g2p(orig_norm(t))
        t1 = time.perf_counter()
        pronounce.melo_g2p(pronounce.melo_normalize(t))
        t2 = time.perf_counter()
        theirs.append(t1 - t0)
        ours.append(t2 - t1)
    d = np.array(ours) - np.array(theirs)
    q = lambda x, p: round(float(np.percentile(x, p)) * 1000, 3)  # noqa: E731
    return {"lines": len(texts), "ours_ms": {"p50": q(ours, 50), "p99": q(ours, 99)},
            "mlx_audio_ms": {"p50": q(theirs, 50), "p99": q(theirs, 99)},
            "added_ms": {"p50": q(d, 50), "p99": q(d, 99), "max": round(float(d.max()) * 1000, 3)}}


def cmd_timing(a) -> None:
    """Spec VA8d gate 6: the time the overrides add per line over every inventory line (Kokoro's and Piper's here;
    MeloTTS's front end minus mlx-audio's own, in a child process), with the load."""
    import numpy as np
    from catan_rl.voice import pronounce
    from catan_rl.voice import speech_inventory as I
    texts = [x.spoken for x in I.spoken_lines()]
    out: Dict[str, Any] = {"load_before": os.getloadavg()}
    for name, f in (("kokoro-us", lambda t: pronounce.for_kokoro(t, british=False)),
                    ("kokoro-gb", lambda t: pronounce.for_kokoro(t, british=True)), ("piper", pronounce.for_piper)):
        ts = []
        for t in texts:
            t0 = time.perf_counter()
            f(t)
            ts.append(time.perf_counter() - t0)
        out[name] = {"p50_ms": round(float(np.percentile(ts, 50)) * 1000, 4),
                     "p99_ms": round(float(np.percentile(ts, 99)) * 1000, 4), "max_ms": round(max(ts) * 1000, 3)}
    tmp = OUT / "timing_texts.json"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(texts, ensure_ascii=False))
    env = {**os.environ, "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1"}
    r = subprocess.run([sys.executable, __file__, "child", "melo-timing", str(tmp), str(OUT / "timing_melo.json")],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-3000:])
        raise SystemExit(1)
    out["melo"] = json.loads((OUT / "timing_melo.json").read_text())
    out["load_after"] = os.getloadavg()
    (OUT / "timing.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def child(engine: str, lines_path: str, out_path: str) -> None:
    warnings.filterwarnings("ignore")
    import logging
    logging.disable(logging.WARNING)
    texts = json.loads(Path(lines_path).read_text())
    t0 = time.monotonic()
    if engine in ("kokoro-us", "kokoro-gb"):
        res = _kokoro("a" if engine == "kokoro-us" else "b", texts)
    elif engine == "piper":
        res = _piper(texts)
    elif engine == "melo":
        res = _melo(texts)
    elif engine == "melo-timing":
        Path(out_path).write_text(json.dumps(_melo_timing(texts)))
        return
    else:
        raise SystemExit(f"unknown engine {engine}")
    Path(out_path).write_text(json.dumps({"engine": engine, "seconds": round(time.monotonic() - t0, 1),
                                          "lines": [{"spoken": t, **r} for t, r in zip(texts, res)]},
                                         ensure_ascii=False))


# ---------------------------------------------------------------------------------------------- parent
def cmd_g2p(a) -> None:
    from catan_rl.voice import speech_inventory as I
    out = Path(a.out or OUT / f"g2p_{time.strftime('%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    sp = I.spoken_lines()
    texts = [x.spoken for x in sp]
    if a.extra:  # more lines (VA6b's pools, VA9's word list in short lines): one per row, through speakable
        from catan_rl.voice.tts import speakable
        extra = [speakable(x) for x in Path(a.extra).read_text().splitlines() if x.strip()]
        texts += [x for x in dict.fromkeys(extra) if x and x not in set(texts)]
    (out / "inventory.json").write_text(json.dumps({"counts": I.counts(), "extra": a.extra,
                                                    "lines": [x._asdict() for x in sp]}, ensure_ascii=False))
    (out / "texts.json").write_text(json.dumps(texts, ensure_ascii=False))
    env = {**os.environ, "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    for eng in (a.engines.split(",") if a.engines else ENGINES):
        t0 = time.monotonic()
        r = subprocess.run([sys.executable, __file__, "child", eng, str(out / "texts.json"), str(out / f"{eng}.json")],
                           cwd=ROOT, env=env, capture_output=True, text=True)
        print(f"{eng}: exit {r.returncode} in {time.monotonic() - t0:.0f} s", flush=True)
        if r.returncode != 0:
            print(r.stderr[-3000:])
            raise SystemExit(1)
    print(f"-> {out}")


def cmd_lexicon(a) -> None:
    """Write catan_rl/voice/pronounce_lexicon.py: every word of the audited inventory (the server logs words outside
    it, per game, for the next audit; a test checks it's current)."""
    from catan_rl.voice import speech_inventory as I
    words = I.lexicon()
    body = "\n".join(f"    {line}" for line in _wrap(words))
    path = ROOT / "catan_rl" / "voice" / "pronounce_lexicon.py"
    path.write_text('"""Every word the VA8d pronunciation audit checked (``speech_inventory.lexicon()``; written by '
                    '``scripts/va8d_audit.py\nlexicon``, and a test checks it is current). The TTS service logs spoken '
                    'words outside it, per game."""\n\nWORDS = frozenset((\n' + body + "\n))\n")
    print(f"{len(words)} words -> {path}")


def _wrap(words: List[str], width: int = 112) -> List[str]:
    lines, cur = [], ""
    for w in words:
        item = repr(w) + ","
        if cur and len(cur) + 1 + len(item) > width:
            lines.append(cur)
            cur = item
        else:
            cur = f"{cur} {item}" if cur else item
    return lines + ([cur] if cur else [])


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        child(*sys.argv[2:5])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["g2p", "compare", "lexicon", "timing"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--engines", default=None, help="g2p: engines, comma-separated (default all)")
    ap.add_argument("--g2p", default=None, help="compare: the g2p run's folder")
    ap.add_argument("--extra", default=None, help="g2p: a file of more lines to audit, one per row")
    a = ap.parse_args()
    if a.cmd == "g2p":
        cmd_g2p(a)
    elif a.cmd == "lexicon":
        cmd_lexicon(a)
    elif a.cmd == "timing":
        cmd_timing(a)
    else:
        from catan_rl.voice import pronounce_audit
        pronounce_audit.compare(Path(a.g2p), a)


if __name__ == "__main__":
    main()
