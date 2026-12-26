#!/usr/bin/env python
"""Local LoRA training with a low-memory mode (default) and a full-speed mode you can switch while it runs.

    python scripts/train_local.py run --data DIR --out DIR --examples 8000   # start, or continue after Ctrl-C
    python scripts/train_local.py full                                       # from another terminal
    python scripts/train_local.py low

DIR for --data holds mlx_lm's train.jsonl and valid.jsonl. Training runs in chunks; the mode is read before each
chunk, so a switch takes effect when the current chunk ends. Each chunk resumes the adapter weights (the optimizer
starts fresh, so the learning rate is constant). Low mode: batch 1, lowest CPU priority. Full mode: batch 8.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODE_FILE = ROOT / "runs" / "train_mode"
MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"
MODES = {"low": {"batch": 1, "nice": 19, "extra": ["--clear-cache-threshold", "1"]},
         "full": {"batch": 8, "nice": 0, "extra": []}}


def read_mode(path: Path = MODE_FILE) -> str:
    try:
        mode = path.read_text().strip()
    except FileNotFoundError:
        return "low"
    return mode if mode in MODES else "low"


def chunk_command(a, mode: str, examples: int) -> list:
    """One chunk's command. The layers trained stay the same in both modes, so the adapter always fits."""
    m = MODES[mode]
    adapter = Path(a.out) / "adapter"
    weights = adapter / "adapters.safetensors"
    iters = math.ceil(examples / m["batch"])
    cmd = ["nice", "-n", str(m["nice"]), sys.executable, "-m", "mlx_lm", "lora", "--train", "--model", a.model,
           "--data", a.data, "--adapter-path", str(adapter), "--mask-prompt", "--grad-checkpoint",
           "--num-layers", str(a.layers), "--batch-size", str(m["batch"]), "--iters", str(iters),
           "--learning-rate", str(a.lr), "--val-batches", "4", "--steps-per-eval", str(iters),
           "--save-every", str(iters), "--max-seq-length", "1024", *m["extra"]]
    if weights.exists():
        cmd += ["--resume-adapter-file", str(weights)]
    return cmd


def run(a, call=subprocess.run, mode_file: Path = MODE_FILE) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    progress = out / "progress.json"
    done = json.loads(progress.read_text())["examples"] if progress.exists() else 0
    while done < a.examples:
        mode = read_mode(mode_file)
        n = min(a.chunk, a.examples - done)
        print(f"== {done}/{a.examples} examples, {mode} mode", flush=True)
        code = call(chunk_command(a, mode, n)).returncode
        if code:
            return code  # progress is unchanged: run again to retry this chunk
        done += n
        progress.write_text(json.dumps({"examples": done}))
    print(f"done: {out / 'adapter'}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for mode in MODES:
        sub.add_parser(mode, help=f"switch a running (or the next) training to {mode} mode")
    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--examples", type=int, default=8000)
    r.add_argument("--chunk", type=int, default=200)
    r.add_argument("--model", default=MODEL)
    r.add_argument("--layers", type=int, default=8)
    r.add_argument("--lr", type=float, default=1e-5)
    a = p.parse_args(argv)
    if a.cmd in MODES:
        MODE_FILE.parent.mkdir(parents=True, exist_ok=True)
        MODE_FILE.write_text(a.cmd)
        print(f"training mode: {a.cmd}")
        return 0
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
