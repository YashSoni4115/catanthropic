"""The TTS sidecar (Spec VA8 phase 1b): Kokoro-82M on MLX in its own process, so TTS brings no MLX into the web
server process (with the local reply model on, MLX there is the reply model's alone: its global RNG and its threads).
The server talks to it through ``tts.SidecarEngine``; this module is the child, run as
``python -m catan_rl.voice.tts_sidecar <backend> [<server pid>]`` with backend ``kokoro-mlx`` (the voices), ``melo``
(MeloTTS English, accent set v2's Australian women, Spec VA8c), ``fake`` (tests: a tone, no model) or ``fake-mlx``
(tests: the tone with MLX's memory capped as for the MLX backends). The MLX engines cap MLX's memory before loading
(Spec VA8d, the PM's memory-safety fix: ``tts.cap_mlx_memory``) and log this process's memory every 25 lines on
stderr; the ready message reports the caps.

Protocol on the child's stdin and stdout, frames of a 4-byte big-endian length and a payload (``tts.write_frame``):
- child -> server, once, after loading: JSON ``{"ready": true, "sample_rate": 24000, "load_s": ..., "mlx": ...}`` or
  ``{"ready": false, "error": "..."}`` (then it exits);
- server -> child, one per line: JSON ``{"text", "family", "gender", "parts": [[voice, weight], ...], "speed"}``;
- child -> server, one per line: JSON ``{"ok": true, "n": samples, "engine_s": ...}`` and a frame of float32
  little-endian samples, or JSON ``{"ok": false, "error": "..."}`` (only that line failed).
Anything a library prints goes to stderr, never into the protocol. The child exits when its stdin closes (the server
stopped) or when its parent changes (the server died, even by SIGKILL in the middle of a line: a watchdog thread looks
every 0.5 s), so it never outlives the server. It ignores SIGINT: a Ctrl-C in the server's terminal reaches this process
too (one process group), and the server ends it (closing its stdin, or SIGKILL from its exit hooks) after the line in
progress, so an MLX line is never cut by this interpreter's exit (Spec VA8c).
"""
from __future__ import annotations

import json
import logging
import os
import signal
import sys
import threading
import time
from typing import List, Optional


def _exit_with_parent(ppid: int, every_s: float = 0.5) -> None:
    while True:
        time.sleep(every_s)
        if os.getppid() != ppid:  # the server is gone (this process now belongs to launchd)
            os._exit(0)


def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    backend = argv[0] if argv else "kokoro-mlx"
    server = int(argv[1]) if len(argv) > 1 else os.getppid()
    if os.getppid() != server:  # the server died before this process got going
        return 0
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the server decides when this process ends (see above)
    threading.Thread(target=_exit_with_parent, args=(server,), name="parent-watch", daemon=True).start()
    out = os.fdopen(os.dup(1), "wb")  # the protocol's own copy of stdout
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    inp = sys.stdin.buffer

    import numpy as np

    from catan_rl.voice import tts

    # the engine's own log (the MLX footprint every 25 lines, the PM's memory-safety fix) on the server's stderr
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s: %(message)s"))
    tts.log.addHandler(handler)
    tts.log.setLevel(logging.INFO)
    tts.log.propagate = False
    t0 = time.monotonic()
    try:
        engines = {"kokoro-mlx": tts.KokoroMLXEngine, "fake": tts.FakeEngine, "fake-mlx": tts.FakeMLXEngine}
        if backend == "melo":  # VA8c: MeloTTS English (MLX), set v2's Australian women
            from catan_rl.voice.tts_engines import MeloEngine
            engines["melo"] = MeloEngine
        if backend not in engines:
            raise ValueError(f"unknown sidecar backend {backend!r}")
        eng = engines[backend]()
        eng.load()
    except Exception as e:  # noqa: BLE001 - reported to the server, which keeps the chat text-only
        tts.write_frame(out, json.dumps({"ready": False, "error": f"{type(e).__name__}: {e}"}).encode())
        return 1
    tts.write_frame(out, json.dumps({"ready": True, "engine": eng.name, "sample_rate": eng.sample_rate,
                                     "load_s": round(time.monotonic() - t0, 2), "pid": os.getpid(),
                                     "mlx": "mlx" in sys.modules, "mlx_caps": getattr(eng, "caps", None)}).encode())
    while True:
        try:
            req = json.loads(tts.read_frame(inp))
        except EOFError:
            return 0
        try:
            voice = tts.Voice(str(req["family"]), str(req["gender"]),
                              tuple((str(n), float(w)) for n, w in req["parts"]), float(req["speed"]))
            t = time.perf_counter()
            x = np.asarray(eng.synth(str(req["text"]), voice), dtype="<f4").reshape(-1)
            head = {"ok": True, "n": int(x.size), "engine_s": round(time.perf_counter() - t, 4)}
        except Exception as e:  # noqa: BLE001 - this line has no audio; the next one is tried as usual
            tts.write_frame(out, json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}).encode())
            continue
        tts.write_frame(out, json.dumps(head).encode())
        tts.write_frame(out, x.tobytes())


if __name__ == "__main__":
    sys.exit(main())
