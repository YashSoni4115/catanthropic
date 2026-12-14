"""Spec VA8c crash-fix soak (docs/voice.md, "VA8c deviations"): one run of the web server with the real engines.

The server is the app's own ``main()`` on port 8914, with accent set v2 and ``CATAN_TTS=kokoro``: Kokoro and Piper run in
the process, MeloTTS in its sidecar. The reply model is at its default, and the store and audio cache are fresh, under
the output folder. Faulthandler is on, so a crash writes every thread's stack to ``server.log``. Passive exit checks
record the engine lock before the freeze, after it, and after the last atexit hook (``exit_check.json``).

This driver only talks HTTP and imports nothing from catan_rl:
- games on seeds 301700-301709, with a scripted human (seeded random moves, a chat line now and then, idle nudges),
  paced to the audio: a player waits while the server has 8 or more lines queued (as a browser waits for its bubbles);
- 4 threads that ask for every new bot line's audio, each line twice at once, a random 0-4 s after the line appears
  (when a browser would ask), while the server's worker prefetches: some lines are ready by then, some are not;
- it runs until the server has made 300 lines, or for 30 minutes.

Stop rule: before every request, the server must be alive and no new Python crash report may be in
~/Library/Logs/DiagnosticReports. Otherwise the driver stops at once, with no restart. A live server is then killed with
SIGKILL, which runs no exit hooks.

The end: new games queue their greetings, and once lines are pending, the driver sends SIGINT to the server's process
group, as a Ctrl-C in its terminal does (the server and MeloTTS's sidecar). A passive record of the TTS worker's stack
when the exit began says which engine the line in progress was in.

PASS needs all of:
- no stop during the run, and at least 300 lines made;
- exit code 0 within 60 s;
- the exiting thread holds the engine lock after the freeze and at the last atexit hook (blis loaded);
- no new crash report 15 s after the exit.

  caffeinate -dims .venv-rl/bin/python scripts/va8c_soak.py            # the run (runs/VA8c/soak/)
  .venv-rl/bin/python scripts/va8c_soak.py --fake --lines 40           # the driver's own check: fake engines, no model
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from queue import Empty, Queue
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
PORT = 8914
SEEDS = list(range(301700, 301710))
REPORTS = Path.home() / "Library" / "Logs" / "DiagnosticReports"
CHAT = ["gl everyone", "ok who has wheat", "red ur cooked ngl", "nice roll", "blue why would u do that", "lol",
        "anyone got ore", "im so close rn", "orange stop robbing me", "white u winning?", "gg soon", "wood anyone",
        "that was rude", "u guys are fast", "this board is wild"]

# The server, as a python -c script: passive exit checks around the app's own main(). threading runs its exit hooks
# last-registered first, so after_freeze (registered before tts is imported) runs after tts's freeze and before_freeze
# (registered after) runs before it; atexit also runs last-registered first, so last_hook (registered first) runs after
# every other atexit hook, blis's bli_finalize included.
SERVER = r'''
import atexit, faulthandler, json, sys, threading, time
faulthandler.enable(file=sys.stderr, all_threads=True)
out = sys.argv.pop(1)
rec = {}
def write():
    with open(out, "w") as f:
        json.dump(rec, f, indent=1)
def lock_state():
    from catan_rl.voice import tts
    return {"frozen": tts._FROZEN, "held_here": tts.SYNTH_LOCK._is_owned(), "lock": repr(tts.SYNTH_LOCK).split(" at ")[0]}
def hook(name, extra):
    def run():
        try:
            rec[name] = {"t": time.monotonic(), **lock_state(), **extra()}
        except Exception as e:
            rec[name] = {"error": repr(e)}
        write()
    return run
threading._register_atexit(hook("after_freeze", dict))
atexit.register(hook("last_atexit_hook", lambda: {"blis_loaded": "blis.cy" in sys.modules,
                                                  "threads": sorted(t.name for t in threading.enumerate())}))
from catan_rl.web import app
from catan_rl.voice import tts
def before():
    svc = tts.get_tts()
    worker = [t.ident for t in threading.enumerate() if t.name == "tts"]
    stack, f = [], sys._current_frames().get(worker[0]) if worker else None
    while f is not None and len(stack) < 60:
        stack.append(f.f_code.co_filename.rsplit("site-packages/", 1)[-1] + ":" + f.f_code.co_qualname)
        f = f.f_back
    return {"worker": worker, "pending": svc.stats()["pending"] if svc is not None else None, "worker_stack": stack}
threading._register_atexit(hook("before_freeze", before))
app.main()
'''


class Stop(Exception):
    pass


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def code_freeze() -> Dict[str, Any]:
    """The code under test: HEAD, ``git diff | shasum -a 256`` and every changed or new file's sha256."""
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, check=True).stdout
    files = sorted(set(git("diff", "--name-only").decode().split()) | set(git("ls-files", "--others",
                                                                             "--exclude-standard").decode().split()))
    return {"head": git("rev-parse", "HEAD").decode().strip(), "git_diff_sha256": sha(git("diff")),
            "files": {f: sha((ROOT / f).read_bytes()) for f in files if (ROOT / f).is_file()}}


def crash_reports() -> set:
    return set(glob.glob(str(REPORTS / "Python*.ips")))


def report_header(path: str) -> Dict[str, Any]:
    try:
        with open(path) as f:
            h = json.loads(f.readline())
        with open(path) as f:
            f.readline()
            body = json.loads(f.read())
        return {"file": os.path.basename(path), "pid": body.get("pid"), "parent": body.get("parentPid"),
                "proc": body.get("procPath"), "time": h.get("timestamp")}
    except Exception as e:  # noqa: BLE001 - reported as is
        return {"file": os.path.basename(path), "unreadable": repr(e)}


def pct(xs: List[float], q: float) -> Optional[float]:
    if not xs:
        return None
    s = sorted(xs)
    return round(s[min(len(s) - 1, int(q * len(s)))], 3)


class Soak:
    def __init__(self, a):
        self.a, self.out = a, Path(a.out)
        self.base = crash_reports()
        self.server: Optional[subprocess.Popen] = None
        self.stop_games, self.stop_audio, self.halt = threading.Event(), threading.Event(), threading.Event()
        self.why: Optional[str] = None
        self.lock = threading.Lock()
        self.audio_q: "Queue[Tuple[str, int, float]]" = Queue()
        self.ask_rng = random.Random(301709)  # when each line's audio is asked for (under self.lock)
        self.pending = 0  # the server's queued lines, from the main loop's polls
        self.n: Dict[str, int] = {}
        self.lines: set = set()
        self.games: List[Dict[str, Any]] = []
        self.loads: List[Tuple[float, float]] = []

    # ------------------------------------------------------------------ helpers
    def log(self, *msg) -> None:
        print(time.strftime("%H:%M:%S"), *msg, flush=True)

    def count(self, k: str, by: int = 1) -> None:
        with self.lock:
            self.n[k] = self.n.get(k, 0) + by

    def fail(self, why: str) -> None:
        with self.lock:
            if self.why is None:
                self.why = why
        self.halt.set()
        raise Stop(why)

    def guard(self) -> None:
        if self.halt.is_set():
            raise Stop(self.why)
        if self.server is not None and self.server.poll() is not None:
            self.fail(f"the server exited with {self.server.returncode} during the run")
        new = crash_reports() - self.base
        if new:
            self.fail(f"new crash report(s): {sorted(os.path.basename(p) for p in new)}")

    def call(self, method: str, path: str, body: Optional[dict] = None, timeout: float = 180.0) -> Tuple[int, bytes]:
        self.guard()
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data, method=method,
                                     headers={"Content-Type": "application/json"} if data is not None else {})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
        except (urllib.error.URLError, OSError) as e:
            self.guard()  # a dead server stops the run; anything else is counted
            self.count("request_errors")
            raise Stop(f"request failed: {e}") if self.halt.is_set() else e

    def meta(self) -> Dict[str, Any]:
        code, body = self.call("GET", "/api/meta", timeout=60)
        return json.loads(body) if code == 200 else {}

    # ------------------------------------------------------------------ the server
    def start_server(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith("CATAN_")}
        env.update(PYTHONPATH=str(ROOT), PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   CATAN_TTS="fake" if self.a.fake else "kokoro", CATAN_TTS_CACHE=str(self.out / "tts_cache"))
        if self.a.fake:
            env.update(CATAN_REPLY_MODEL="off", CATAN_TTS_FAKE_DELAY="0.4")
        args = [sys.executable, "-c", SERVER, str(self.out / "exit_check.json"), "--port", str(PORT), "--accents", "v2",
                "--store", str(self.out / "store"), "--dist", str(self.out / "no_frontend")]
        self.log("server env:", {k: env[k] for k in sorted(env) if k.startswith(("CATAN_", "OMP_", "MKL_"))})
        self.server = subprocess.Popen(args, cwd=ROOT, env=env, stdout=open(self.out / "server.log", "wb"),
                                       stderr=subprocess.STDOUT, start_new_session=True)  # its own process group
        self.log("server pid", self.server.pid)

    def wait_ready(self) -> Dict[str, Any]:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 900:
            self.guard()
            try:
                m = self.meta()
            except Exception:  # noqa: BLE001 - not listening yet
                time.sleep(1.0)
                continue
            t = m.get("tts") or {}
            if t.get("ready") or t.get("error"):
                with self.lock:
                    self.n.clear()  # connection errors while it started are not the run's
                return m
            time.sleep(1.0)
        self.fail("the server's TTS was not ready within 15 minutes")

    # ------------------------------------------------------------------ the players
    def collect(self, st: Dict[str, Any]) -> None:
        for line in st.get("chat") or []:
            if line.get("kind") == "bot":
                k = (st["id"], int(line["id"]))
                with self.lock:
                    new = k not in self.lines
                    self.lines.add(k)
                    at = time.monotonic() + self.ask_rng.uniform(0.0, 4.0)
                if new:
                    self.audio_q.put((*k, at))
                    self.audio_q.put((*k, at))  # twice: two threads ask for the same line at once

    def new_game(self, seed: int) -> Dict[str, Any]:
        code, body = self.call("POST", "/api/games", {"seed": seed, "human_seat": 0})
        if code != 200:
            raise RuntimeError(f"new game {seed}: {code} {body[:200]!r}")
        st = json.loads(body)
        self.collect(st)
        return st

    def play(self, k: int) -> None:
        rng = random.Random(301700 + k)
        seeds = SEEDS[k::self.a.players]
        try:
            for r in range(1000):
                for seed in seeds:
                    if self.stop_games.is_set():
                        return
                    self.one_game(seed, rng, r)
        except Stop:
            return
        except Exception as e:  # noqa: BLE001 - a driver bug stops the run (counted, then the stop rule decides)
            self.count("driver_errors")
            self.log("player", k, "error:", repr(e))
            with self.lock:
                self.why = self.why or f"driver error: {e!r}"
            self.halt.set()

    def pace(self) -> None:
        """Wait while the server has 8 or more lines queued (at most 60 s)."""
        t0 = time.monotonic()
        while self.pending >= 8 and not self.stop_games.is_set() and time.monotonic() - t0 < 60:
            self.guard()
            time.sleep(0.25)

    def one_game(self, seed: int, rng: random.Random, rnd: int) -> None:
        self.pace()
        st = self.new_game(seed)
        gid, moves, row, chatted = st["id"], 0, {"seed": seed, "round": rnd, "id": st["id"]}, 0.0
        self.count("games")
        while not self.stop_games.is_set() and st["awaiting"] != "over":
            self.pace()
            aw, v = st["awaiting"], st["version"]
            if aw == "ai":
                code, body = self.call("POST", f"/api/games/{gid}/step", {"version": v, "n": 8})
                self.count("steps")
            elif aw == "human":
                moves += 1
                if moves % 9 == 0 and time.monotonic() - chatted > 1.5:  # the server takes one a second
                    chatted = time.monotonic()
                    c, b = self.call("POST", f"/api/games/{gid}/chat", {"text": rng.choice(CHAT)})
                    self.count(f"chat_{c}")
                    if c == 200:
                        self.collect(json.loads(b))
                if rng.random() < 0.1:
                    for level in (1, 2):
                        c, b = self.call("POST", f"/api/games/{gid}/idle", {"version": v, "level": level})
                        self.count(f"idle_{c}")
                        if c == 200:
                            self.collect(json.loads(b))
                tr, legal = st.get("trade"), st.get("legal") or []
                if tr and tr.get("stage") == "confirming":
                    body = {"version": v, "kind": "cancel"}
                    code, body = self.call("POST", f"/api/games/{gid}/trade", body)
                elif tr and not legal:
                    yes = bool(tr.get("can_accept")) and rng.random() < 0.3
                    code, body = self.call("POST", f"/api/games/{gid}/trade",
                                           {"version": v, "kind": "accept" if yes else "reject"})
                elif legal:
                    code, body = self.call("POST", f"/api/games/{gid}/action",
                                           {"version": v, "index": rng.choice(legal)["index"]})
                else:
                    raise RuntimeError(f"game {gid}: the human is to move with nothing to do: {st.get('prompt')}")
                self.count("human_moves")
            else:
                raise RuntimeError(f"game {gid}: awaiting {aw!r}")
            if code == 409:  # stale (a nudge or a chat line moved the version): take the state again
                code, body = self.call("GET", f"/api/games/{gid}")
            if code != 200:
                raise RuntimeError(f"game {gid}: {code} {body[:300]!r}")
            st = json.loads(body)
            self.collect(st)
        row.update(over=st["awaiting"] == "over", winner=st.get("winner"), turn=st.get("turn"))
        with self.lock:
            self.games.append(row)

    def listen(self) -> None:
        while not self.stop_audio.is_set():
            try:
                gid, lid, at = self.audio_q.get(timeout=0.5)
            except Empty:
                continue
            while time.monotonic() < at and not self.stop_audio.is_set():
                time.sleep(min(0.05, max(0.0, at - time.monotonic())))
            try:
                code, body = self.call("GET", f"/api/games/{gid}/tts/{lid}", timeout=60)
            except Stop:
                return
            except Exception:  # noqa: BLE001 - counted in call()
                continue
            self.count(f"tts_{code}")
            if code == 200 and not (body[:4] == b"RIFF" and body[8:12] == b"WAVE" and len(body) > 44):
                self.count("tts_bad_wav")

    # ------------------------------------------------------------------ the run
    def run(self) -> Dict[str, Any]:
        res: Dict[str, Any] = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "fake": self.a.fake,
                               "code": code_freeze(), "load_start": os.getloadavg(),
                               "crash_reports_before": len(self.base)}
        self.log("code under test:", json.dumps(res["code"]))
        self.start_server()
        threads: List[threading.Thread] = []
        try:
            m = self.wait_ready()
            res["ready"] = {"tts": {k: m["tts"].get(k) for k in ("engine", "ready", "error", "load_s", "accents")},
                            "reply_model": {k: (m.get("reply_model") or {}).get(k) for k in ("name", "ready", "error")}}
            kids = subprocess.run(["pgrep", "-P", str(self.server.pid)], capture_output=True, text=True).stdout.split()
            res["server_children"] = kids
            self.log("ready:", json.dumps(res["ready"]), "children:", kids)
            if m["tts"].get("error"):
                self.fail(f"TTS failed to load: {m['tts']['error']}")
            if m["tts"].get("accents") != {"melo": "ready", "piper": "ready"}:
                self.fail(f"an accent engine is not ready: {m['tts'].get('accents')}")
            threads = [threading.Thread(target=self.play, args=(k,), name=f"player{k}") for k in range(self.a.players)]
            threads += [threading.Thread(target=self.listen, name=f"audio{k}") for k in range(4)]
            for t in threads:
                t.start()
            t0, last = time.monotonic(), 0.0
            while True:
                m = self.meta()
                t = m.get("tts") or {}
                made = (t.get("counts") or {}).get("synth", 0)
                self.pending = int(t.get("pending") or 0)
                if time.monotonic() - last >= 30:
                    last = time.monotonic()
                    self.loads.append((round(last - t0, 1), os.getloadavg()[0]))
                    with self.lock:
                        n = dict(self.n)
                    self.log(f"{time.monotonic() - t0:6.0f}s made {made} pending {t.get('pending')} counts "
                             f"{t.get('counts')} accents {t.get('accents')} driver {n} load {os.getloadavg()[0]:.1f}")
                if made >= self.a.lines or time.monotonic() - t0 > self.a.minutes * 60:
                    res["made_at_stop"], res["run_s"] = made, round(time.monotonic() - t0, 1)
                    break
                if t.get("error"):
                    self.fail(f"TTS error during the run: {t['error']}")
                time.sleep(1.0)
            self.stop_games.set()
            for t in threads[:self.a.players]:
                t.join(300)
            self.stop_audio.set()
            for t in threads[self.a.players:]:
                t.join(120)
            self.guard()
            m = self.meta()
            res["before_end"] = {"tts": m.get("tts"), "reply_model": m.get("reply_model")}
            # the end: greetings of new games queued, and once lines are pending (the worker mid-line), Ctrl-C
            for seed in SEEDS:
                self.new_game(seed)
                pending = (self.meta().get("tts") or {}).get("pending", 0)
                if pending >= 2:
                    break
            res["pending_at_sigint"] = pending
            self.guard()
            self.log("SIGINT with", pending, "lines pending")
            t_int = time.monotonic()
            os.killpg(self.server.pid, signal.SIGINT)  # as a Ctrl-C in the server's terminal
            try:
                res["exit_code"] = self.server.wait(timeout=60)
                res["exit_s"] = round(time.monotonic() - t_int, 2)
            except subprocess.TimeoutExpired:
                res["exit_code"], res["exit_s"] = None, None
                os.killpg(self.server.pid, signal.SIGKILL)
                self.server.wait()
        except Stop as e:
            res["stopped"] = str(e)
            self.log("STOP:", e)
        finally:
            self.halt.set()
            self.stop_games.set()
            self.stop_audio.set()
            if self.server is not None and self.server.poll() is None:  # stop rule: no exit hooks, no dialog
                os.killpg(self.server.pid, signal.SIGKILL)
                self.server.wait()
            for t in threads:
                t.join(30)
        time.sleep(15)
        new = sorted(crash_reports() - self.base)
        res["new_crash_reports"] = [report_header(p) for p in new]
        left = []
        for pid in res.get("server_children", []):
            cmd = subprocess.run(["ps", "-p", pid, "-o", "command="], capture_output=True, text=True).stdout
            if "tts_sidecar" in cmd:  # still the sidecar (not a reused pid)
                left.append(pid)
                os.kill(int(pid), signal.SIGKILL)
        res["children_left"] = left
        try:
            res["exit_check"] = json.loads((self.out / "exit_check.json").read_text())
        except (OSError, ValueError) as e:
            res["exit_check"] = {"missing": repr(e)}
        log_text = (self.out / "server.log").read_text(errors="replace")
        res["server_log"] = {k: log_text.count(k) for k in ("Traceback", "Fatal Python error", "EngineDown",
                                                            "failed to load", "TTS failed for line", "is down")}
        with self.lock:
            res["driver"] = dict(self.n)
            res["games"] = list(self.games)
            res["lines_seen"] = len(self.lines)
        res["loads"] = self.loads
        res["load_end"] = os.getloadavg()
        res["verdict"] = self.verdict(res)
        return res

    def verdict(self, res: Dict[str, Any]) -> Dict[str, Any]:
        ex = res.get("exit_check") or {}
        after, last, before = ex.get("after_freeze") or {}, ex.get("last_atexit_hook") or {}, ex.get("before_freeze") or {}
        owner = before.get("lock", "")
        worker = (before.get("worker") or [None])[0]
        checks = {
            "no stop during the run": "stopped" not in res and self.why is None,
            f"at least {self.a.lines} lines made": (res.get("made_at_stop") or 0) >= self.a.lines,
            "exit code 0 within 60 s": res.get("exit_code") == 0,
            "lock held after the freeze": after.get("held_here") is True and after.get("frozen") is True,
            "lock held at the last atexit hook": last.get("held_here") is True,
            "blis loaded (Kokoro in the process)": last.get("blis_loaded") is True or self.a.fake,
            "no new crash report 15 s after the exit": not res.get("new_crash_reports"),
        }
        stack = before.get("worker_stack") or []
        return {"PASS": all(checks.values()), "checks": checks,
                "engine in the line in progress": sorted({x.split(":")[-1].split(".")[0] for x in stack
                                                          if x.split(":")[-1].endswith("Engine.synth")}),
                "in spaCy / thinc (blis's callers) when the exit began": any(x.startswith(("spacy/", "thinc/"))
                                                                           for x in stack),
                "worker held the lock when the freeze began (exit mid-line)": owner.startswith("<locked")
                and worker is not None and f"owner={worker} " in owner + " ",
                "freeze waited_s": round(after["t"] - before["t"], 3) if "t" in after and "t" in before else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="fake engines and no reply model (the driver's own check)")
    ap.add_argument("--lines", type=int, default=300)
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--players", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.out = a.out or str(ROOT / "runs" / "VA8c" / ("soak_fake" if a.fake else "soak"))
    if Path(a.out, "soak.json").exists():
        sys.exit(f"{a.out} has a finished run already: one run only")
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/meta", timeout=2)
        sys.exit(f"port {PORT} is busy: not starting")
    except (urllib.error.URLError, OSError):
        pass
    res = Soak(a).run()
    Path(a.out, "soak.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["verdict"], indent=1))
    print("PASS" if res["verdict"]["PASS"] else "FAIL")


if __name__ == "__main__":
    main()
