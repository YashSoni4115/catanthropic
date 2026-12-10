"""VA1 teacher: a local 7B instruct model writes one line per intent (docs/voice.md).

mlx_lm ``batch_generate`` over batches of intents. The system prompt is identical for every intent, so its
KV cache is computed once and shared: only each intent's own tokens are prefilled. Every output is
cleaned (``clean_line``: trim, one pair of quotes) and scored by the validator; nothing is resampled.

    python -m catan_rl.voice.teacher --intents DIR/intents_data.jsonl --out DIR/teacher_lines.jsonl \
        [--model mlx-community/Qwen2.5-7B-Instruct-4bit] [--batch 16] [--max-seconds 10800] [--limit N] \
        [--system-file FILE] [--target-ok N]

Output rows: the input row plus {"raw", "line", "ok", "reasons", "refusal", "blocklist", "grounded", "model"}.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional

from catan_rl.voice.prompts import TEACHER_SYSTEM, teacher_messages
from catan_rl.voice.validator import clean_line, validate

TEACHER = "mlx-community/Qwen2.5-7B-Instruct-4bit"
MAX_TOKENS, TEMP, TOP_P = 64, 0.9, 0.95


def read_jsonl(path: str, limit: Optional[int] = None) -> List[Dict]:
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
                if limit and len(out) >= limit:
                    break
    return out


def score(row: Dict, raw: str) -> Dict:
    line = clean_line(raw)
    v = validate(line, row["intent"], row["profile"]["profanity"])
    return {"raw": raw, "line": line, "ok": v.ok, "reasons": v.reasons, "refusal": v.refusal, "blocklist": v.blocklist,
            "grounded": v.grounded}


class Teacher:
    def __init__(self, model_name: str = TEACHER, system: str = TEACHER_SYSTEM):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache
        self.mx, self.name, self.system = mx, model_name, system
        self.model, self.tok = load(model_name)
        a = self._enc({"type": "greeting", "speaker": "RED", "facts": {}}, _DUMMY)
        b = self._enc({"type": "reply", "speaker": "BLUE", "facts": {"x": 1}, "message": "hi"}, {**_DUMMY, "tone": "hype"})
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        self.prefix = a[:max(0, k - 1)]  # the shared system turn (keep a margin of one token)
        self.cache = make_prompt_cache(self.model)
        if self.prefix:
            self.model(mx.array(self.prefix)[None], cache=self.cache)
            mx.eval([c.state[0] for c in self.cache] + [c.state[1] for c in self.cache])

    def _enc(self, intent: Dict, profile: Dict) -> List[int]:
        return list(self.tok.apply_chat_template(teacher_messages(intent, profile, self.system), add_generation_prompt=True))

    def _clone(self):
        from mlx_lm.models.cache import KVCache
        out = []
        for c in self.cache:
            n = KVCache()
            n.state = c.state
            out.append(n)
        return out

    def generate(self, rows: List[Dict], seed: int, max_tokens: int = MAX_TOKENS, temp: float = TEMP, top_p: float = TOP_P,
                 use_cache: bool = True) -> List[str]:
        from mlx_lm import batch_generate
        from mlx_lm.sample_utils import make_sampler
        toks = [self._enc(r["intent"], r["profile"]) for r in rows]
        if use_cache and self.prefix and all(t[:len(self.prefix)] == self.prefix for t in toks):
            prompts, caches = [t[len(self.prefix):] for t in toks], [self._clone() for _ in toks]
        else:
            prompts, caches = toks, None
        self.mx.random.seed(seed)
        r = batch_generate(self.model, self.tok, prompts, prompt_caches=caches, max_tokens=max_tokens,
                           sampler=make_sampler(temp, top_p))
        return list(r.texts)


_DUMMY = {"accent_label": "General American", "family": "US", "dialect": 0.5, "tone": "cocky", "trash": "light",
          "profanity": "none"}


def run(rows: List[Dict], out: str, model_name: str = TEACHER, batch: int = 16, seed: int = 0, max_seconds: float = 0,
        target_ok: int = 0, system: str = TEACHER_SYSTEM, temp: float = TEMP) -> Dict:
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    t_load = time.time()
    teacher = Teacher(model_name, system)
    load_s = time.time() - t_load
    t0 = time.time()
    n = ok = gen_tokens = 0
    with open(out, "w") as f:
        for b in range(0, len(rows), batch):
            chunk = rows[b:b + batch]
            texts = teacher.generate(chunk, seed + b, temp=temp)
            for r, raw in zip(chunk, texts):
                rec = {**r, **score(r, raw), "model": model_name}
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                n += 1
                ok += rec["ok"]
                gen_tokens += len(teacher.tok.encode(raw))
            f.flush()
            el = time.time() - t0
            if (b // batch) % 10 == 0:
                print(f"teacher lines {n}/{len(rows)} ok {ok} ({ok / n:.3f}) {n / el:.2f} lines/s "
                      f"{gen_tokens / el:.1f} gen tok/s", flush=True)
            if (max_seconds and el > max_seconds) or (target_ok and ok >= target_ok):
                break
    el = time.time() - t0
    return {"model": model_name, "lines": n, "ok": ok, "pass_rate": ok / max(n, 1), "seconds": el, "load_s": load_s,
            "lines_per_s": n / max(el, 1e-9), "gen_tokens_per_s": gen_tokens / max(el, 1e-9), "batch": batch,
            "prefix_tokens": len(teacher.prefix)}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--intents", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=TEACHER)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--max-seconds", type=float, default=0)
    p.add_argument("--target-ok", type=int, default=0)
    p.add_argument("--temp", type=float, default=TEMP)
    p.add_argument("--system-file", default="")
    p.add_argument("--stats", default="")
    a = p.parse_args(argv)
    system = open(a.system_file).read().strip() if a.system_file else TEACHER_SYSTEM
    rows = read_jsonl(a.intents, a.limit or None)
    st = run(rows, a.out, a.model, a.batch, a.seed, a.max_seconds, a.target_ok, system, a.temp)
    print(json.dumps(st))
    if a.stats:
        with open(a.stats, "w") as f:
            json.dump(st, f, indent=2)


if __name__ == "__main__":
    main()
