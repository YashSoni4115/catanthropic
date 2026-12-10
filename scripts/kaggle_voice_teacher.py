#!/usr/bin/env python
"""OPTIONAL, UNTESTED (docs/voice.md, Spec VA1 "Kaggle path"): run the VA1 teacher step with vLLM on a GPU box
(for example Kaggle's free T4 x2), so the slow step can leave the Mac with no other code change.

Same input and output as ``python -m catan_rl.voice.teacher``: intents JSONL in, lines JSONL out (input row plus
raw, line, ok, reasons, refusal, blocklist, grounded, model). It imports only two pure-Python files of this repo
by path (catan_rl/voice/prompts.py and catan_rl/voice/validator.py): no engine, no MLX.

Never run by the worker chat. Yash runs it by hand, for example on Kaggle:
    !pip install vllm
    !python kaggle_voice_teacher.py --repo /kaggle/input/catanthropic --intents intents_data.jsonl \
        --out teacher_lines.jsonl --model Qwen/Qwen2.5-7B-Instruct --tp 2
then copies teacher_lines.jsonl back to the Mac and continues the overnight chain from step (c) (sft_data).
Note: the Mac teacher is the 4-bit MLX build of the same model; outputs are not bit-identical.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time


def load_by_path(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    p.add_argument("--intents", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--tp", type=int, default=1, help="tensor parallel GPUs")
    p.add_argument("--temp", type=float, default=0.9)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--system-file", default="")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args(argv)
    prompts = load_by_path("va_prompts", os.path.join(a.repo, "catan_rl", "voice", "prompts.py"))
    validator = load_by_path("va_validator", os.path.join(a.repo, "catan_rl", "voice", "validator.py"))
    system = open(a.system_file).read().strip() if a.system_file else prompts.TEACHER_SYSTEM
    rows = [json.loads(x) for x in open(a.intents) if x.strip()]
    if a.limit:
        rows = rows[:a.limit]

    from vllm import LLM, SamplingParams  # imported late: only needed on the GPU box
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, enable_prefix_caching=True, seed=a.seed)
    conversations = [prompts.teacher_messages(r["intent"], r["profile"], system) for r in rows]
    params = [SamplingParams(temperature=a.temp, top_p=a.top_p, max_tokens=a.max_tokens, seed=a.seed + i)
              for i in range(len(rows))]
    t0 = time.time()
    outs = llm.chat(conversations, params, use_tqdm=True)
    ok = 0
    with open(a.out, "w") as f:
        for r, o in zip(rows, outs):
            raw = o.outputs[0].text
            line = validator.clean_line(raw)
            v = validator.validate(line, r["intent"], r["profile"]["profanity"])
            ok += v.ok
            rec = {**r, "raw": raw, "line": line, "ok": v.ok, "reasons": v.reasons, "refusal": v.refusal,
                   "blocklist": v.blocklist, "grounded": v.grounded, "model": a.model}
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
    el = time.time() - t0
    print(json.dumps({"lines": len(rows), "ok": ok, "pass_rate": ok / max(len(rows), 1), "seconds": el,
                      "lines_per_s": len(rows) / max(el, 1e-9), "model": a.model}))


if __name__ == "__main__":
    main()
