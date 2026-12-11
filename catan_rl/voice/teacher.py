"""VA1 teacher: a local 7B instruct model writes one line per intent (docs/voice.md).

mlx_lm ``batch_generate`` over batches of intents. The system prompt is identical for every intent, so its
KV cache is computed once and shared: only each intent's own tokens are prefilled. Every output is
cleaned (``clean_line``: trim, one pair of quotes) and scored by the validator; nothing is resampled.
``--trim`` (pre-gates and training data only, PM decision 2026-12-10 02:45) keeps the longest prefix of
whole sentences within the format limits before the validator runs.

    python -m catan_rl.voice.teacher --intents DIR/intents_data.jsonl --out DIR/teacher_lines.jsonl \
        [--model mlx-community/Qwen2.5-7B-Instruct-4bit] [--prompt v1|v2] [--trim] [--batch 16] \
        [--max-seconds 10800] [--limit N] [--system-file FILE] [--target-ok N]

Output rows: the input row plus {"raw", "line", "ok", "reasons", "refusal", "blocklist", "grounded", "model"}
(and "untrimmed" when the trim shortened the line).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from typing import Dict, List, Optional

from catan_rl.voice.prompts import TEACHER_PROMPTS, TEACHER_SYSTEM, teacher_messages
from catan_rl.voice.validator import clean_line, trim_line, validate

TEACHER = "mlx-community/Qwen2.5-7B-Instruct-4bit"
MAX_TOKENS, TEMP, TOP_P = 48, 0.9, 0.95  # 3 short sentences fit in ~40 tokens


def add_stop_tokens(tok) -> None:
    """Stop on <|endoftext|> as well as the chat template's end token (one teacher line ran past it into a fake
    "Human:" turn). Tokenizers without it (e.g. Mistral) are left as they are."""
    try:
        vocab = getattr(tok, "_tokenizer", tok).get_vocab()
        if "<|endoftext|>" in vocab:  # (an unknown token would map to <unk>)
            tok.add_eos_token("<|endoftext|>")
    except Exception:  # noqa: BLE001 - tokenizer without a vocabulary API: leave its stop tokens alone
        pass


def read_jsonl(path: str, limit: Optional[int] = None) -> List[Dict]:
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
                if limit and len(out) >= limit:
                    break
    return out


def score(row: Dict, raw: str, trim: bool = False) -> Dict:
    """Clean, optionally trim (data only), then validate. A line whose first sentence alone is too long stays
    untrimmed, so it fails the validator's length check. A trimmed row keeps the untrimmed line and its verdict
    (whatever the trim cut off, an insult or a refusal included, stays visible)."""
    line = clean_line(raw)
    extra = {}
    if trim:
        t = trim_line(line)
        if t is not None and t != line:
            u = validate(line, row["intent"], row["profile"]["profanity"])
            extra = {"untrimmed": line, "untrimmed_ok": u.ok, "untrimmed_reasons": u.reasons,
                     "untrimmed_refusal": u.refusal, "untrimmed_blocklist": u.blocklist}
            line = t
    v = validate(line, row["intent"], row["profile"]["profanity"])
    return {"raw": raw, "line": line, "ok": v.ok, "reasons": v.reasons, "refusal": v.refusal, "blocklist": v.blocklist,
            "grounded": v.grounded, **extra}


def prefix_for(cache, a: List[int], b: List[int]) -> List[int]:
    """The shared system-turn prefix of two encodings (one token of margin), or [] when a layer's cache is not a plain
    KVCache: sliding-window (gemma 3) and linear-attention (Qwen3.5) layers cannot be cloned as a shared prefix."""
    from mlx_lm.models.cache import KVCache
    if not all(type(c) is KVCache for c in cache):
        return []
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    return a[:max(0, k - 1)]


class Teacher:
    template_kwargs: Dict = {}  # extra chat-template options (VA3: Qwen3.5 with thinking off)

    def __init__(self, model_name: str = TEACHER, system: str = TEACHER_SYSTEM):
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.models.cache import make_prompt_cache
        self.mx, self.name, self.system = mx, model_name, system
        self.model, self.tok = load(model_name)
        add_stop_tokens(self.tok)
        a = self._enc({"type": "greeting", "speaker": "RED", "facts": {}}, _DUMMY)
        b = self._enc({"type": "reply", "speaker": "BLUE", "facts": {"x": 1}, "message": "hi"}, {**_DUMMY, "tone": "hype"})
        self.cache = make_prompt_cache(self.model)
        self.prefix = prefix_for(self.cache, a, b)  # the shared system turn
        if self.prefix:
            self.model(mx.array(self.prefix)[None], cache=self.cache)
            mx.eval([c.keys for c in self.cache] + [c.values for c in self.cache])

    def _enc(self, intent: Dict, profile: Dict) -> List[int]:
        return self._template(teacher_messages(intent, profile, self.system))

    def _row_ids(self, row: Dict) -> List[int]:
        return self._enc(row["intent"], row["profile"])

    def _template(self, msgs: List[Dict]) -> List[int]:
        if not getattr(self, "_fold_system", False):
            try:
                return list(self.tok.apply_chat_template(msgs, add_generation_prompt=True, **self.template_kwargs))
            except Exception as e:  # noqa: BLE001 - jinja's TemplateError when a template has no system role
                if "role" not in str(e).lower():  # (Mistral v0.3: "Conversation roles must alternate ...")
                    raise
                self._fold_system = True
        # the system text first in the user turn: still a shared prefix for the cache
        return list(self.tok.apply_chat_template([{"role": "user", "content": msgs[0]["content"] + "\n\n" + msgs[1]["content"]}],
                                                 add_generation_prompt=True, **self.template_kwargs))

    def _clone(self):
        from catan_rl.voice.reply import clone_prefix
        return clone_prefix(self.cache)

    def generate(self, rows: List[Dict], seed: int, max_tokens: int = MAX_TOKENS, temp: float = TEMP, top_p: float = TOP_P,
                 use_cache: bool = True, prefill_batch: int = 8) -> List[str]:
        from mlx_lm import batch_generate
        from mlx_lm.sample_utils import make_sampler
        toks = [self._row_ids(r) for r in rows]
        if use_cache and self.prefix and all(t[:len(self.prefix)] == self.prefix for t in toks):
            prompts, caches = [t[len(self.prefix):] for t in toks], [self._clone() for _ in toks]
        else:
            prompts, caches = toks, None
        self.mx.random.seed(seed)
        r = batch_generate(self.model, self.tok, prompts, prompt_caches=caches, max_tokens=max_tokens,
                           sampler=make_sampler(temp, top_p), prefill_batch_size=prefill_batch,
                           completion_batch_size=max(prefill_batch, len(prompts)))
        return list(r.texts)


_DUMMY = {"accent_label": "General American", "family": "US", "dialect": 0.5, "tone": "cocky", "trash": "light",
          "profanity": "none"}


def run(rows: List[Dict], out: str, model_name: str = TEACHER, batch: int = 16, seed: int = 0, max_seconds: float = 0,
        target_ok: int = 0, system: str = TEACHER_SYSTEM, temp: float = TEMP, trim: bool = False) -> Dict:
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    t_load = time.time()
    teacher = Teacher(model_name, system)
    load_s = time.time() - t_load
    t0 = time.time()
    n = ok = gen_tokens = trimmed = raw_ok = tail_policy = 0
    with open(out, "w") as f:
        for b in range(0, len(rows), batch):
            chunk = rows[b:b + batch]
            texts = teacher.generate(chunk, seed + b, temp=temp)
            for r, raw in zip(chunk, texts):
                rec = {**r, **score(r, raw, trim), "model": model_name}
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                n += 1
                ok += rec["ok"]
                trimmed += "untrimmed" in rec
                raw_ok += rec["untrimmed_ok"] if "untrimmed" in rec else rec["ok"]
                tail_policy += "untrimmed" in rec and any(x.startswith("policy:") for x in rec["untrimmed_reasons"]) and not any(
                    x.startswith("policy:") for x in rec["reasons"])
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
            "prefix_tokens": len(teacher.prefix), "system_sha256_16": hashlib.sha256(system.encode()).hexdigest()[:16],
            "fold_system": bool(getattr(teacher, "_fold_system", False)), "trim": trim, "trimmed_lines": trimmed,
            "ok_without_trim": raw_ok, "policy_only_in_trimmed_tail": tail_policy}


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
    p.add_argument("--prompt", choices=sorted(TEACHER_PROMPTS), help="teacher system prompt revision (required)")
    p.add_argument("--system-file", default="", help="overrides --prompt")
    p.add_argument("--trim", action="store_true", help="data-only trim before the validator (never for student evals)")
    p.add_argument("--stats", default="")
    a = p.parse_args(argv)
    if not (a.prompt or a.system_file):
        p.error("--prompt v1|v2 (or --system-file) is required: no silent default revision")
    system = open(a.system_file).read().strip() if a.system_file else TEACHER_PROMPTS[a.prompt]
    rows = read_jsonl(a.intents, a.limit or None)
    st = run(rows, a.out, a.model, a.batch, a.seed, a.max_seconds, a.target_ok, system, a.temp, a.trim)
    st["prompt"] = "file:" + a.system_file if a.system_file else a.prompt
    print(json.dumps(st))
    if a.stats:
        with open(a.stats, "w") as f:
            json.dump(st, f, indent=2)


if __name__ == "__main__":
    main()
