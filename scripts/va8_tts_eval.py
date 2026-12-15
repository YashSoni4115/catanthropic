"""Spec VA8 gate runs (docs/voice.md, "VA8 gate definitions"). Run from the checkout root:

  .venv-rl/bin/python scripts/va8_tts_eval.py lines              # the 200 test lines (first bot lines of 301640+)
  .venv-rl/bin/python scripts/va8_tts_eval.py latency [--engine kokoro]   # p95 synthesis <= 0.8 s, app running
  .venv-rl/bin/python scripts/va8_tts_eval.py prefetch [--engine kokoro]  # games 301660-301662 at the UI's pacing
  (lines, latency and prefetch take ``--accents``: v2 by default, the mix as shipped since VA8c, with Kokoro, Piper and
  MeloTTS, as the PM's VA8 decision run measures it; ``--accents v1`` is VA8's runs, Kokoro only, lines200.json)
  .venv-rl/bin/python scripts/va8_tts_eval.py voices             # 10,000 games: gender, family, 3 voices
  .venv-rl/bin/python scripts/va8_tts_eval.py audio --latency runs/VA8/latency_.../latency.json  # audio checks
  .venv-rl/bin/python scripts/va8_tts_eval.py noregress          # moves and chat with the real engine on and off
  .venv-rl/bin/python scripts/va8_tts_eval.py score --prefetch runs/VA8/prefetch_.../prefetch.json  # amendment 2
  .venv-rl/bin/python scripts/va8_tts_eval.py bench [--engines kokoro-mps,kokoro-sidecar,kokoro]  # phase 1b engines

"The app running" is the web app in this process as Yash runs it: ``create_app`` with the TTS service and the local
reply model loaded (``--no-reply-model`` leaves it out), while a scripted human plays an L2 game at the browser's own
pacing (AI steps 1.2 s apart, 0.7 s in a trade, 0.5 s for your forced moves, at least the dice and steal effects; your
decisions after ``THINK_S``; a chat message every 80 actions) and, like the browser, asks for each new bot line's
audio as soon as it sees it. Outputs in runs/VA8/.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from catan_rl.tests.test_voice import play  # noqa: E402
from catan_rl.voice import tts  # noqa: E402
from catan_rl.voice.backends import TemplateBackend  # noqa: E402
from catan_rl.voice.profile import FAMILY, draw_game_profiles, voice_rng  # noqa: E402
from catan_rl.web.app import create_app  # noqa: E402

OUT = ROOT / "runs" / "VA8"
LINE_SEEDS = range(301640, 301650)
BACKGROUND_SEED = 301659
PREFETCH_SEEDS = (301660, 301661, 301662)
AI_DELAY, TRADE_DELAY, FORCED_DELAY, FX_ROLL, FX_STEAL = 1.2, 0.7, 0.5, 1.5, 1.7  # web/src/main.ts
THINK_S = 1.0  # a quick human (Yash takes longer, which only gives the voices more time)
START_DELAY, GAP, HOLD, MAX_QUEUE = 2.5, 0.35, 0.15, 8  # web/src/voice.ts and voice_audio.ts
CPS, TICK, TEXT_HOLD = 30, 90, 1.4  # TextSpeechOutput (voice.ts)
RETRY_S, REFETCH_S = 1.0, 0.05  # voice_audio.ts RETRY_MS; a fetch of audio the server already has
NOREGRESS_SEEDS = (301670, 301671)
REPLY_NOT_READY = 3  # exit code when a requested reply model isn't ready: the run has no result
PRIORITY = ["city", "settlement", "road", "buy_dev", "play_dev", "robber", "discard", "trade", "roll", "end"]
MESSAGES = ["gg all", "who's winning?", "red ur cooked", "anyone got wood?", "nice roll", "bro chill",
            "im not winning", "get this guy orange"]


def p(xs, q):
    return round(float(np.percentile(xs, q)), 4) if len(xs) else None


def load() -> List[float]:
    return [round(x, 2) for x in os.getloadavg()]


def lines_path(accents: str) -> Path:
    """VA8's 200 lines (v1) are kept as recorded; set v2's lines (VA8c: the same games, v2's voices) have their own."""
    return OUT / ("lines200.json" if accents == "v1" else f"lines200_{accents}.json")


def voice_row(v: tts.Voice) -> Dict[str, Any]:
    return {"family": v.family, "gender": v.gender, "parts": [list(q) for q in v.parts], "speed": v.speed,
            "voice": v.key, "engine": v.engine, "fallback": None if v.fallback is None else [list(q) for q in v.fallback.parts]}


def row_voice(r: Dict[str, Any]) -> tts.Voice:
    """The voice of a line row (``voice_row``; VA8's rows have no engine: Kokoro). A fallback has the voice's family,
    gender and speed (``tts.assign_voices``)."""
    parts = lambda xs: tuple((str(n), float(w)) for n, w in xs)  # noqa: E731
    fb = None if not r.get("fallback") else tts.Voice(r["family"], r["gender"], parts(r["fallback"]), float(r["speed"]))
    return tts.Voice(r["family"], r["gender"], parts(r["parts"]), float(r["speed"]), engine=r.get("engine", "kokoro"),
                     fallback=fb)


def engine_of(key: str) -> str:
    head = key.split("@")[0]
    return head.split(":")[0] if head.startswith(("piper:", "melo:")) else "kokoro"


def by_engine(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Synthesis times per engine (rows with a voice key and synth_s). A line spoken in its fallback voice counts under
    its accent engine; the run reports how many there were (``fallbacks``)."""
    out: Dict[str, List[float]] = {}
    for r in rows:
        if r.get("synth_s") is not None:
            out.setdefault(engine_of(r["voice"]), []).append(r["synth_s"])
    return {e: {"lines": len(xs), "synth_p50": p(xs, 50), "synth_p95": p(xs, 95), "synth_max": max(xs),
                "over_0.8s": sum(x > 0.8 for x in xs)} for e, xs in sorted(out.items())}


# ---------------------------------------------------------------------------------------------- the app
def start_app(engine: str, reply_model: bool, tag: str, accents: str = "v2"):
    if reply_model and getattr(tts.ENGINES[engine], "uses_mlx", False):  # as start_tts refuses it: one MLX owner a process
        raise SystemExit(f"{engine} can't run beside the reply model (start_tts refuses it too); use kokoro-sidecar")
    run = OUT / f"{tag}_{engine}_{accents}_{time.strftime('%H%M%S')}"
    replier = None
    if reply_model:
        from catan_rl.voice.reply import start_replier
        replier = start_replier()
    eng = tts.ENGINES[engine]()
    if accents == "v2":  # as start_tts does for the server's set v2: the accent voices' engines too (VA8c)
        eng = tts.MixedEngine(eng, tts.accent_engines(engine))
    svc = tts.TTSService(eng, run / "cache", after=replier).start()  # as the server's main does
    t0 = time.monotonic()
    while not svc.ready.is_set() and svc.error is None and time.monotonic() - t0 < 300:
        time.sleep(0.2)
    if svc.error:
        raise SystemExit(f"TTS failed to load: {svc.error}")
    if not svc.ready.is_set():
        raise SystemExit("TTS did not get ready in 300 s")
    down = {k: v for k, v in (svc.stats().get("accents") or {}).items() if v != "ready"}
    if down:  # the run would measure fallbacks, not the mix as shipped
        raise SystemExit(f"an accent engine is not ready: {down}")
    while replier is not None and not replier.ready.is_set() and replier.error is None and time.monotonic() - t0 < 300:
        time.sleep(0.2)
    if reply_model and (replier is None or not replier.ready.is_set()):  # else it would measure the app without it
        why = "not started" if replier is None else replier.error or "not loaded in 300 s"
        print(f"the reply model is not ready: {why}", file=sys.stderr, flush=True)
        raise SystemExit(REPLY_NOT_READY)  # no result: the decision driver stops instead of failing the engine
    app = create_app(run / "store", ROOT / "web" / "dist", tts=svc, accents=accents)
    return run, svc, app, replier


class PacedClient:
    """A scripted human in the browser's rhythm, asking for each new bot line's audio as the browser does."""

    def __init__(self, app, seed: int, stop: Optional[threading.Event] = None,
                 on_line: Optional[Callable[[Dict[str, Any], float], None]] = None):
        self.app, self.c, self.seed, self.stop = app, app.test_client(), seed, stop or threading.Event()
        self.on_line, self.seen, self.rng, self.fetches = on_line, set(), random.Random(seed), []
        self.lines: List[Dict[str, Any]] = []
        self.fetched: Dict[int, Dict[str, Any]] = {}  # line id -> the browser's first fetch: sent, answered, status
        self.steps: List[float] = []  # AI step request times (s)
        self.voices: Dict[str, Any] = {}

    def _got(self, g: Dict[str, Any]) -> Dict[str, Any]:
        now = time.monotonic()
        self.voices = g.get("voices") or self.voices
        for x in g.get("chat", []):
            if x["kind"] == "bot" and x["id"] not in self.seen:
                self.seen.add(x["id"])
                row = dict(x, arrival=now, version=g["version"])
                self.lines.append(row)
                if self.on_line:
                    self.on_line(row, now)
                t = threading.Thread(target=self._fetch, args=(g["id"], x["id"]), daemon=True)
                t.start()
                self.fetches.append(t)
        return g

    def _fetch(self, gid: str, line_id: int) -> None:
        t0 = time.monotonic()
        r = self.app.test_client().get(f"/api/games/{gid}/tts/{line_id}")
        self.fetched[line_id] = {"sent": t0, "answered": time.monotonic(), "status": r.status_code,
                                 "audio_s": tts.read_wav(r.data)[0].size / tts.SAMPLE_RATE if r.status_code == 200 else None}

    def post(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        return self._got(self.c.post(path, json=body).get_json())

    def play(self) -> Dict[str, Any]:
        g = self.post("/api/games", {"seed": self.seed, "human_seat": self.seed % 4, "opponents": ["L2"] * 3})
        gid, k, said = g["id"], 0, 0
        while not g["done"] and not self.stop.is_set() and k < 5000:
            k += 1
            last = g.get("last") or {}
            fx = FX_ROLL if last.get("type") == "ROLL" else FX_STEAL if (last.get("trade") or last.get("steal")) else 0.0
            if g["awaiting"] == "ai":
                pace = TRADE_DELAY if g["trade"] else FORCED_DELAY if g["current"] == g["human"] else AI_DELAY
                time.sleep(max(pace, fx))
                t0 = time.monotonic()
                nxt = self.post(f"/api/games/{gid}/step", {"version": g["version"], "n": 1})
                self.steps.append(time.monotonic() - t0)
            else:
                time.sleep(max(THINK_S, fx))
                if g["version"] >= 80 * (said + 1):
                    said += 1
                    self.post(f"/api/games/{gid}/chat", {"text": MESSAGES[(said - 1) % len(MESSAGES)]})
                if g["legal"]:
                    grp = next(x for x in PRIORITY if any(a["group"] == x for a in g["legal"]))
                    idx = self.rng.choice([a for a in g["legal"] if a["group"] == grp])["index"]
                    nxt = self.post(f"/api/games/{gid}/action", {"version": g["version"], "index": idx})
                else:
                    kind = "reject" if g["trade"]["stage"] == "responding" else "cancel"
                    nxt = self.post(f"/api/games/{gid}/trade", {"version": g["version"], "kind": kind})
            if "error" in nxt:  # a stale version after a chat reply: read the game again
                nxt = self._got(self.c.get(f"/api/games/{gid}").get_json())
            g = nxt
        for t in self.fetches:
            t.join(timeout=5)
        return g


# ---------------------------------------------------------------------------------------------- gates
def cmd_lines(a) -> None:
    if lines_path(a.accents).exists():  # a recorded line set is never rewritten (VA8's v1 lines; a decision run's v2)
        raise SystemExit(f"{lines_path(a.accents)} exists: it stays as recorded")
    rows: List[Dict[str, Any]] = []
    for seed in LINE_SEEDS:
        s = play(seed, ["L2"] * 3, backend=TemplateBackend(), accents=a.accents)
        voices = tts.game_voices(seed, s.voice.profiles, a.accents)
        for x in s.voice.chat:
            if x["kind"] == "bot" and len(rows) < 200:
                rows.append({"seed": seed, "id": x["id"], "color": x["color"], "text": x["text"],
                             "spoken": tts.speakable(x["text"]), **voice_row(voices[x["color"]]),
                             "accent": s.voice.profiles[x["color"]].accent_label})
        if len(rows) >= 200:
            break
    OUT.mkdir(parents=True, exist_ok=True)
    lines_path(a.accents).write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} lines from seeds {rows[0]['seed']}-{rows[-1]['seed']} -> {lines_path(a.accents)}")


def cmd_latency(a) -> None:
    if not lines_path(a.accents).is_file():
        raise SystemExit(f"no {lines_path(a.accents).name}: run `lines --accents {a.accents}` first")
    rows = json.loads(lines_path(a.accents).read_text())
    run, svc, app, replier = start_app(a.engine, not a.no_reply_model, "latency", a.accents)
    stop = threading.Event()
    bg = PacedClient(app, BACKGROUND_SEED, stop)
    th = threading.Thread(target=bg.play, daemon=True)
    load0 = load()
    th.start()
    time.sleep(5.0)  # the background game is under way (greetings and first moves)
    out = []
    for k, r in enumerate(rows):
        data = svc.audio("latency", k + 1, r["text"], row_voice(r), wait_s=60.0)
        with svc._cv:
            row = next((x for x in reversed(svc.timeline) if x["gid"] == "latency" and x["id"] == k + 1), {})
        out.append({"k": k + 1, "text": r["text"], "spoken": r["spoken"], "voice": r["voice"], "ok": data is not None,
                    **{f: row.get(f) for f in ("synth_s", "engine_s", "audio_s", "chars")}})
    stop.set()
    th.join(timeout=30)
    synth = [x["synth_s"] for x in out if x["synth_s"] is not None]
    res = {"engine": a.engine, "accents": a.accents, "accent_engines": svc.stats().get("accents"),
           "fallbacks": getattr(svc.engine, "fallbacks", 0), "by_engine": by_engine(out),
           "reply_model": replier.stats() if replier is not None else None, "lines": len(out),
           "ok": sum(x["ok"] for x in out), "load_before": load0, "load_after": load(),
           "ready_after_s": svc.load_s, "synth_p50": p(synth, 50), "synth_p95": p(synth, 95), "synth_max": max(synth),
           "engine_p95": p([x["engine_s"] for x in out if x["engine_s"]], 95),
           "background_game": {"seed": BACKGROUND_SEED, "bot_lines": len(bg.lines), "ai_step_p95": p(bg.steps, 95),
                               "fetch_204": sum(1 for f in bg.fetched.values() if f["status"] != 200)},
           "gate": "PASS" if len(synth) == 200 and p(synth, 95) <= 0.8 else "FAIL", "rows": out, "cache": str(run / "cache")}
    (run / "latency.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))


def text_s(text: str, rate: float) -> float:
    """TextSpeechOutput's time for a line (voice.ts): typed at 30 characters a second times the rate, then held 1.4 s."""
    per = max(1, round(CPS * rate * TICK / 1000))
    return -(-len(text) // per) * TICK / 1000 + TEXT_HOLD


def browser_queue(lines: List[Dict[str, Any]], fetched: Dict[int, Dict[str, Any]], done: Dict[int, Dict[str, Any]],
                  rates: Dict[str, float]) -> Dict[str, Any]:
    """The browser's speech queue, replayed (voice.ts drain, voice_audio.ts prepare and speak) with the measured fetch
    timings. Each line's audio is fetched when it arrives (the server answers when the audio is ready, or 204 after
    2 s). The queue takes lines in order (a new game's first lines after START_DELAY, GAP between lines, at most
    MAX_QUEUE waiting: the oldest is skipped). At its turn a line waits for a fetch still pending; a line whose fetch got
    no audio is shown as text if that answer is under RETRY_S old, else fetched again (answered at once if the server's
    audio is done by then, else when it is done, at most 2 s later). Ready: the browser holds the line's audio at the
    moment the queue takes it."""
    rows: List[Dict[str, Any]] = []
    skipped: List[int] = []
    queue: List[Dict[str, Any]] = []
    i, n, now, first = 0, len(lines), -1e18, True
    hold = lines[0]["arrival"] + START_DELAY if lines and lines[0]["version"] == 0 else -1e18
    while i < n or queue:
        if not queue:
            now = max(now, lines[i]["arrival"], hold if first else -1e18)
        first = False
        while i < n and lines[i]["arrival"] <= now:
            queue.append(lines[i])
            i += 1
            while len(queue) > MAX_QUEUE:
                skipped.append(queue.pop(0)["id"])
        if not queue:
            continue
        x = queue.pop(0)
        planned = now
        f, d = fetched.get(x["id"]), done.get(x["id"])
        fin = d["finished"] if d and "audio_s" in d else None  # when the server had the audio
        audio_s = (d or {}).get("audio_s")
        if f is not None and f["status"] == 200:
            ready, start, audio = f["answered"] <= planned, max(planned, f["answered"]), True
        elif f is not None and f["answered"] > planned:  # a pending fetch that ends without audio: text when it does
            ready, start, audio = False, f["answered"], False
        elif f is not None and planned - f["answered"] < RETRY_S:
            ready, start, audio = False, planned, False
        elif fin is not None and fin <= planned + tts.WAIT_S:  # fetched again at its turn
            ready, start, audio = False, max(planned, fin) + REFETCH_S, True
        else:
            ready, start, audio = False, planned + tts.WAIT_S, False
        dur = audio_s + HOLD if audio and audio_s else text_s(x["text"], rates.get(x["color"], 1.0))
        now = start + dur + GAP
        rows.append({"id": x["id"], "color": x["color"], "text": x["text"], "arrival": round(x["arrival"], 3),
                     "planned": round(planned, 3), "fetch_status": f and f["status"],
                     "fetch_answered": f and round(f["answered"], 3), "server_done": None if fin is None else round(fin, 3),
                     "slack_s": round(planned - f["answered"], 3) if f and f["status"] == 200 else None,
                     "ready": ready, "audio": audio, "waited_s": round(start - planned, 3)})
    return {"rows": rows, "skipped": skipped}


def cmd_prefetch(a) -> None:
    run, svc, app, replier = start_app(a.engine, not a.no_reply_model, "prefetch", a.accents)
    games, load0 = [], load()
    for seed in PREFETCH_SEEDS:
        cl = PacedClient(app, seed)
        t0 = time.monotonic()
        g = cl.play()
        with svc._cv:
            done = {r["id"]: r for r in svc.timeline if r["gid"] == g["id"]}
        rates = {c: float(v["rate"]) for c, v in cl.voices.items()}
        q = browser_queue(cl.lines, cl.fetched, done, rates)
        rows = q["rows"]
        games.append({"seed": seed, "game": g["id"], "actions": g["version"], "minutes": round((time.monotonic() - t0) / 60, 1),
                      "lines": len(rows), "ready": sum(r["ready"] for r in rows), "with_audio": sum(r["audio"] for r in rows),
                      "skipped": q["skipped"], "fetch_204": sum(1 for f in cl.fetched.values() if f["status"] != 200),
                      "synth_p95": p([d["synth_s"] for d in done.values() if "synth_s" in d], 95),
                      "slack_p5": p([r["slack_s"] for r in rows if r["slack_s"] is not None], 5),
                      "ai_step_p95": p(cl.steps, 95), "rows": rows})
        print(seed, {k: v for k, v in games[-1].items() if k != "rows"}, flush=True)
    n, ok = sum(x["lines"] for x in games), sum(x["ready"] for x in games)
    with svc._cv:
        timeline = list(svc.timeline)
    res = {"engine": a.engine, "accents": a.accents, "accent_engines": svc.stats().get("accents"),
           "fallbacks": getattr(svc.engine, "fallbacks", 0), "by_engine": by_engine(timeline),
           "reply_model": replier.stats() if replier is not None else None, "load_before": load0,
           "load_after": load(), "tts": svc.stats(), "lines": n, "ready": ok, "ready_share": round(ok / n, 4) if n else None,
           "gate": "PASS" if n and ok / n >= 0.95 else "FAIL", "games": games}
    (run / "prefetch.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("games", "tts")}, indent=1))


def cmd_score(a) -> None:
    """Amendment 2 (docs/voice.md, 15:29): queued lines (found the queue busy) ready >= 95%; lone lines' wait for audio
    p95 <= 0.8 s; the strict share of all lines for information; and the load check: every prefetch line's synthesis
    time p95 <= 0.8 s."""
    d = json.loads(Path(a.prefetch).read_text())
    rows = [r for g in d["games"] for r in g["rows"]]
    queued = [r for r in rows if r["planned"] > r["arrival"] + 1e-6]
    lone = [r for r in rows if r["planned"] <= r["arrival"] + 1e-6]
    synth = d["tts"]["synth_s"]
    q_share = sum(r["ready"] for r in queued) / len(queued) if queued else None
    lone_p95 = p([r["waited_s"] for r in lone], 95)
    res = {"lines": len(rows), "queued": len(queued), "queued_ready": sum(r["ready"] for r in queued),
           "queued_ready_share": None if q_share is None else round(q_share, 4), "lone": len(lone),
           "lone_wait_p50": p([r["waited_s"] for r in lone], 50), "lone_wait_p95": lone_p95,
           "lone_wait_max": max((r["waited_s"] for r in lone), default=None),
           "strict_share_all_lines": round(sum(r["ready"] for r in rows) / len(rows), 4) if rows else None,
           "lines_with_audio": sum(r["audio"] for r in rows), "skipped": sum(len(g["skipped"]) for g in d["games"]),
           "load_before": d["load_before"], "load_after": d["load_after"],
           "synth_lines": len(synth), "synth_p50": p(synth, 50), "synth_p95": p(synth, 95),
           "synth_max": max(synth) if synth else None,
           "reply_model": {k: d["reply_model"].get(k) for k in ("ready", "error", "counts", "mlx_caps", "mlx_mb")}
           if d.get("reply_model") else None,
           "reply_latency_p95": p(d["reply_model"]["latency_s"], 95) if d.get("reply_model") and d["reply_model"]["latency_s"] else None}
    lone_ok = not lone or (lone_p95 is not None and lone_p95 <= 0.8)  # (b) holds trivially with no lone lines
    res["prefetch_gate"] = "PASS" if (q_share is not None and q_share >= 0.95 and lone_ok) else "FAIL"
    res["latency_load_check"] = "PASS" if synth and p(synth, 95) <= 0.8 else "FAIL"
    out = Path(a.prefetch).with_name("prefetch_score.json")
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def cmd_noregress(a) -> None:
    """Moves and chat with the real engine attached (its synthesis running beside the game) and with TTS off."""
    svc = tts.TTSService(tts.ENGINES[a.engine](), OUT / f"noregress_{a.engine}" / "cache").start()
    while not svc.ready.is_set() and svc.error is None:
        time.sleep(0.2)
    res = []
    for seed in NOREGRESS_SEEDS:
        off = play(seed, ["L2"] * 3, backend=TemplateBackend())
        on = play(seed, ["L2"] * 3, backend=TemplateBackend(), hook=lambda s: svc.attach(s, new=True))
        while svc.stats()["pending"]:
            time.sleep(0.2)
        res.append({"seed": seed, "actions": len(on.actions), "same_actions": on.actions == off.actions,
                    "same_chat": on.voice.chat == off.voice.chat,
                    "synthesized": sum(1 for r in svc.timeline if "synth_s" in r)})
        print(res[-1], flush=True)
    out = {"engine": a.engine, "games": res, "gate": "PASS" if all(r["same_actions"] and r["same_chat"] for r in res) else "FAIL"}
    (OUT / f"noregress_{a.engine}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def cmd_voices(a) -> None:
    female = bots = family_ok = distinct = disjoint = blends = 0
    use: Dict[str, int] = {}
    for g in range(10_000):
        profs = {str(s): q for s, q in draw_game_profiles(lambda k, g=g: voice_rng(95, g, k), [0, 1, 3]).items()}
        v = tts.assign_voices(voice_rng(96, g), profs)
        distinct += len({x.mix for x in v.values()}) == 3
        names = [n for x in v.values() for n in x.names]
        disjoint += len(names) == len(set(names))
        for c, x in v.items():
            q = profs[c]
            bots += 1
            female += q.gender == "female"
            family_ok += (x.family == FAMILY[q.accent_label] and x.gender == q.gender
                          and all(n[0] == x.lang and n[1] == q.gender[0] for n in x.names))
            blends += len(x.parts) == 2
            for n in x.names:
                use[n] = use.get(n, 0) + 1
    res = {"games": 10_000, "bots": bots, "female_share": round(female / bots, 4), "family_match": round(family_ok / bots, 4),
           "games_3_voices": round(distinct / 10_000, 4), "games_no_shared_component": round(disjoint / 10_000, 4),
           "blend_share": round(blends / bots, 4), "voice_use": dict(sorted(use.items(), key=lambda kv: -kv[1])),
           "gate": "PASS" if abs(female / bots - 0.5) <= 0.02 and family_ok == bots and distinct == 10_000 else "FAIL"}
    (OUT / "voices.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def cmd_audio(a) -> None:
    lat = json.loads(Path(a.latency).read_text())
    cache = Path(lat["cache"]) / "latency"
    reps, by_voice = [], {}
    for x in lat["rows"]:
        f = next(cache.glob(f"{x['k']}-*.wav"), None)
        if f is None:
            continue
        y, sr = tts.read_wav(f.read_bytes())
        r = dict(tts.audio_report(y, sr, x["spoken"]), voice=x["voice"], speed=float(x["voice"].split("@")[1]))
        reps.append(r)
        by_voice.setdefault(x["voice"].split("@")[0], []).append(r["rms_dbfs"])
    wpm = [r["words_per_min"] / r["speed"] for r in reps if r["words"] >= 4]
    means = {v: round(float(np.mean(xs)), 2) for v, xs in by_voice.items()}
    res = {"lines": len(reps), "sample_rates": sorted({r["sample_rate"] for r in reps}),
           "clipped_samples": sum(r["clipped"] for r in reps), "max_peak": max(r["peak"] for r in reps),
           "longest_silence_s": max(r["longest_silence_s"] for r in reps),
           "lines_with_silence_over_0.5s": sum(r["longest_silence_s"] > 0.5 for r in reps),
           "duration_s": [p([r["duration_s"] for r in reps], q) for q in (5, 50, 95)],
           "words_per_min_at_speed_1 (lines of 4+ words)": [p(wpm, q) for q in (5, 50, 95)],
           "loudness_dbfs_by_voice": means, "loudness_spread_db": round(max(means.values()) - min(means.values()), 2),
           "loudness_std_db_all_lines": round(float(np.std([r["rms_dbfs"] for r in reps])), 3)}
    (OUT / "audio_checks.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def bench_engine(name: str) -> tts.Engine:
    return tts.KokoroEngine(device="mps") if name == "kokoro-mps" else tts.ENGINES[name]()


def cmd_bench(a) -> None:
    """Phase 1b: the 200 latency lines through each engine's TTS service, one line at a time, no app and no reply
    model. Engines take turns in blocks of ``--block`` lines (the order rotating each block), so all see the same
    machine load. Synthesis time as in the latency gate: from the worker taking the line to its WAV being ready."""
    rows = json.loads((OUT / "lines200.json").read_text())
    names = a.engines.split(",")
    run = OUT / f"bench_{time.strftime('%H%M%S')}"
    svcs = {}
    for n in names:
        svcs[n] = tts.TTSService(bench_engine(n), run / n).start()
        t0 = time.monotonic()
        while not svcs[n].ready.is_set() and svcs[n].error is None and time.monotonic() - t0 < 300:
            time.sleep(0.2)
        if not svcs[n].ready.is_set():
            raise SystemExit(f"{n} failed to load: {svcs[n].error}")
    out: Dict[str, List[Dict[str, Any]]] = {n: [] for n in names}
    loads = [load()]
    for b, start in enumerate(range(0, len(rows), a.block)):
        for n in names[b % len(names):] + names[:b % len(names)]:
            svc = svcs[n]
            for k in range(start, min(start + a.block, len(rows))):
                r = rows[k]
                v = tts.Voice(r["family"], r["gender"], tuple((m, float(w)) for m, w in r["parts"]), float(r["speed"]))
                data = svc.audio(f"bench-{n}", k + 1, r["text"], v, wait_s=60.0)
                with svc._cv:
                    row = next((x for x in reversed(svc.timeline) if x["gid"] == f"bench-{n}" and x["id"] == k + 1), {})
                out[n].append({"k": k + 1, "ok": data is not None, "block": b,
                               **{f: row.get(f) for f in ("synth_s", "engine_s", "audio_s", "chars")}})
        loads.append(load())
        print(f"block {b}: load {loads[-1]}", flush=True)
    res: Dict[str, Any] = {"lines": len(rows), "block": a.block, "load_start": loads[0], "load_end": loads[-1],
                           "load_1min_by_block": [x[0] for x in loads], "engines": {}}
    for n in names:
        synth = [x["synth_s"] for x in out[n] if x["synth_s"] is not None]
        res["engines"][n] = {"ok": sum(x["ok"] for x in out[n]), "synth_p50": p(synth, 50), "synth_p95": p(synth, 95),
                             "synth_max": max(synth) if synth else None, "over_0.8s": sum(s > 0.8 for s in synth),
                             "engine_p95": p([x["engine_s"] for x in out[n] if x["engine_s"]], 95),
                             "load_s": svcs[n].load_s, "rows": out[n]}
        close = getattr(svcs[n].engine, "close", None)
        if close is not None:
            close()
    (run / "bench.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({**res, "engines": {n: {k: v for k, v in e.items() if k != "rows"} for n, e in res["engines"].items()}},
                     indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lines", "latency", "prefetch", "voices", "audio", "noregress", "score", "bench"])
    ap.add_argument("--engine", default="kokoro", choices=sorted(tts.ENGINES))
    ap.add_argument("--engines", default="kokoro-mps,kokoro-sidecar,kokoro", help="bench: engines, comma-separated")
    ap.add_argument("--block", type=int, default=20, help="bench: lines per engine turn")
    ap.add_argument("--no-reply-model", action="store_true")
    ap.add_argument("--accents", default="v2", choices=["v2", "v1"],
                    help="lines, latency, prefetch: the accent set (v2, the mix as shipped, by default; v1: VA8's runs)")
    ap.add_argument("--latency", default=None, help="the latency.json whose audio the audio checks read")
    ap.add_argument("--prefetch", default=None, help="the prefetch.json that score reads (amendment 2)")
    a = ap.parse_args()
    {"lines": cmd_lines, "latency": cmd_latency, "prefetch": cmd_prefetch, "voices": cmd_voices, "audio": cmd_audio,
     "noregress": cmd_noregress, "score": cmd_score, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    main()
