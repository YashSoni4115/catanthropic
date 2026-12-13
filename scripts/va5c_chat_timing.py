"""Spec VA5c: where the time of a chat send goes on the server, with the local reply model loaded (the cause of
Yash's pause before his message showed up).

Plays web games in process through the Flask app (three L2 bots, you as white with a scripted hand that places, rolls,
discards, moves the robber and ends turns) and sends chat messages (one piece of trade talk the rules can't read, then
VA5b's scripted messages), every other one on your own turn and the rest while a bot's step holds the game's lock.
Each POST /chat is split into phases with timers wrapped around the served code (nothing is changed): waiting for the
game's lock, the offer parse (rules, then the model for trade talk the rules miss), the bots' signals (the value head,
computed on first use for a state), the reply (reading, plan, lines, rephrasing), saving the game and building the
payload. AI steps are timed too, and so is the first chat after a server restart (the game is replayed from its file
and the value head loaded). Test seeds 301405-301406 (VA5c, test-only).

Writes runs/VA5c/server_timing.json. Usage (worktree root):
  .venv-rl/bin/python scripts/va5c_chat_timing.py [--seeds 301405 301406] [--model off]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from catan_rl.tests.test_va5b import script  # noqa: E402
from catan_rl.voice import reply as R  # noqa: E402
from catan_rl.voice import signals as SG  # noqa: E402
from catan_rl.voice.director import VoiceDirector  # noqa: E402
from catan_rl.web import app as A  # noqa: E402
from catan_rl.web import session as S  # noqa: E402

SEEDS = (301405, 301406)
# trade talk the rules can't read (the model's offer reading), then VA5b's scripted messages (you are white, as in its
# labelled set), so the bots' no-repeat memory does not run dry the way a short cycled list does
FUZZY_OFFER = "ill swap some wood for brick"
REC = threading.local()


def timed(cls, name: str, key: str) -> None:
    """Add the wrapped call's wall time to the current request's record under ``key``."""
    orig = getattr(cls, name)

    def w(*a, **k):
        t0 = time.perf_counter()
        try:
            return orig(*a, **k)
        finally:
            r = getattr(REC, "cur", None)
            if r is not None:
                r[key] = r.get(key, 0.0) + time.perf_counter() - t0

    setattr(cls, name, w)


class TimedLock:
    """The game's lock, timing how long each request waits for it."""

    def __init__(self, lock):
        self.lock = lock

    def __enter__(self):
        t0 = time.perf_counter()
        self.lock.acquire()
        r = getattr(REC, "cur", None)
        if r is not None:
            r["lock_wait"] = r.get("lock_wait", 0.0) + time.perf_counter() - t0
        return self

    def __exit__(self, *exc):
        self.lock.release()


def instrument() -> None:
    timed(S.GameSession, "chat_human", "chat_human")
    timed(S.GameSession, "parse_offer", "parse_offer")
    timed(S.GameSession, "_signal_source", "signal_source")  # loads the value head on a session's first use
    timed(SG.SignalSource, "freeze", "signals")  # the value head over every bot, once per state
    timed(VoiceDirector, "human", "reply")
    timed(S.Store, "save", "save")
    timed(S.GameSession, "payload", "payload")
    timed(S.GameSession, "step_ai", "step_ai")
    for name, key in (("message_json", "model_read"), ("rephrase", "model_rephrase"), ("offer_json", "model_offer")):
        timed(R.ReplyModel, name, key)


def post(client, path: str, body: dict, kind: str, out: list):
    REC.cur = {"kind": kind, "path": path.rsplit("/", 1)[-1]}
    t0 = time.perf_counter()
    r = client.post(path, json=body)
    REC.cur["request"] = time.perf_counter() - t0
    REC.cur["status"] = r.status_code
    j = r.get_json()
    if kind.startswith("chat") and r.status_code == 200:  # the bot lines after your stored line are its replies
        chat = j["chat"]
        last = max(k for k, x in enumerate(chat) if x["kind"] == "human")
        REC.cur.update(text=body["text"], replies=sum(1 for x in chat[last + 1:] if x["kind"] == "bot"),
                       draft=j.get("offer_draft") is not None)
    out.append(REC.cur)
    REC.cur = None
    return j


def human_move(s: dict) -> int:
    groups = ["settlement", "road"] if s["initial_phase"] else ["discard", "robber", "roll", "end"]
    g = next((x for x in groups if any(a["group"] == x for a in s["legal"])), None)
    return next(a for a in s["legal"] if a["group"] == g)["index"] if g else s["legal"][0]["index"]


def chat_during_step(app, s: dict, gid: str, text: str, out: list) -> None:
    """A chat sent while a bot's step runs: it waits for the step's lock."""
    res = {}

    def step():
        res["s"] = post(app.test_client(), f"/api/games/{gid}/step", {"version": s["version"], "n": 1}, "step", out)

    t = threading.Thread(target=step)
    t.start()
    post(app.test_client(), f"/api/games/{gid}/chat", {"text": text}, "chat_during_step", out)
    t.join()
    return res["s"]


def play(seed: int, store: str, out: list, msgs: list) -> str:
    app = A.create_app(store, store)
    c = app.test_client()
    seat = S.seat_order(seed).index("WHITE")
    s = post(c, "/api/games", {"seed": seed, "human_seat": seat, "opponents": ["L2", "L2", "L2"]}, "new", out)
    gid, k, last_chat = s["id"], 0, 0.0
    app.config["store"].games[gid].lock = TimedLock(app.config["store"].games[gid].lock)
    sent, budget = 0, len(msgs)
    for _ in range(3000):
        if s["done"] or sent >= budget:
            break
        msg = msgs[sent]
        talk = not s["initial_phase"] and k % 2 == (1 if s["awaiting"] == "ai" else 0)
        if talk:  # the server takes one message a second
            time.sleep(max(0.0, 1.05 - (time.monotonic() - last_chat)))
        if s["awaiting"] == "ai":
            if talk:
                s = chat_during_step(app, s, gid, msg, out)
                k, sent, last_chat = k + 1, sent + 1, time.monotonic()
            else:
                s = post(c, f"/api/games/{gid}/step", {"version": s["version"], "n": 1}, "step", out)
        elif s["legal"]:
            if talk:
                post(c, f"/api/games/{gid}/chat", {"text": msg}, "chat_own_turn", out)
                k, sent, last_chat = k + 1, sent + 1, time.monotonic()
                s = c.get(f"/api/games/{gid}").get_json()
            s = post(c, f"/api/games/{gid}/action", {"version": s["version"], "index": human_move(s)}, "action", out)
        else:
            kind = "reject" if s["trade"]["stage"] == "responding" else "cancel"
            s = post(c, f"/api/games/{gid}/trade", {"version": s["version"], "kind": kind}, "trade", out)
    # a server restart: a new app on the same store replays the game from its file on the first request
    app2 = A.create_app(store, store)
    c2 = app2.test_client()
    REC.cur = {"kind": "resume_get", "path": "get"}
    t0 = time.perf_counter()
    c2.get(f"/api/games/{gid}")
    REC.cur["request"] = time.perf_counter() - t0
    out.append(REC.cur)
    REC.cur = None
    time.sleep(1.1)
    post(c2, f"/api/games/{gid}/chat", {"text": "ok im back, who is winning"}, "chat_after_resume", out)
    return gid


def pct(xs, q):
    v = sorted(xs)
    return v[max(0, math.ceil(q * len(v)) - 1)] if v else None


def summary(recs: list) -> dict:
    out = {}
    kinds = sorted({r["kind"] for r in recs})
    keys = ["request", "lock_wait", "chat_human", "parse_offer", "model_offer", "signal_source", "signals", "reply",
            "model_read", "model_rephrase", "save", "payload", "step_ai"]
    for kd in kinds:
        rs = [r for r in recs if r["kind"] == kd]
        row = {"n": len(rs)}
        for key in keys:
            xs = [r.get(key, 0.0) for r in rs]
            if any(xs):
                row[key] = {"p50": round(pct(xs, 0.5), 3), "p95": round(pct(xs, 0.95), 3), "max": round(max(xs), 3),
                            "mean": round(sum(xs) / len(xs), 3)}
        out[kd] = row
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--model", default=None, help="reply model (default: the served default; off: none)")
    ap.add_argument("--messages", type=int, default=24, help="chat messages per game")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "VA5c", "server_timing.json"))
    a = ap.parse_args()
    assert all(301400 <= x <= 301499 for x in a.seeds), "VA5c seeds only (301400-301499)"
    if a.model:
        os.environ["CATAN_REPLY_MODEL"] = a.model
    m = R.start_replier()
    if m is not None:
        m.ready.wait(300)
        print(f"reply model {m.name}: ready={m.ready.is_set()} error={m.error}", flush=True)
    instrument()
    recs: list = []
    pool = [r["text"] for r in script(200)]
    with tempfile.TemporaryDirectory(prefix="va5c_timing_") as store:
        for g, seed in enumerate(a.seeds):
            t0 = time.monotonic()
            play(seed, store, recs, [FUZZY_OFFER] + pool[g * a.messages:(g + 1) * a.messages - 1])
            print(f"seed {seed}: {time.monotonic() - t0:.0f} s", flush=True)
    res = {"model": m.name if m is not None else None, "model_ready": bool(m and m.ready.is_set()),
           "seeds": a.seeds, "summary": summary(recs),
           "chats": [r for r in recs if r["kind"].startswith("chat")],
           "model_stats": m.stats() if m is not None else None}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
