"""MLX LLM seat agent (Spec E1): ``llm:<adapter_dir>`` in the eval registry.

Base model: Qwen/Qwen2.5-0.5B-Instruct (override with env CATAN_LLM_BASE). The adapter dir
"none" runs the base model without LoRA. Greedy decode, at most 4 new tokens; the output
must be a bare integer in [0, n_legal), otherwise legal action 0 is played and counted as
invalid. Forced moves never reach the agent (CatanEnv auto-applies them).

Counters are per process; if env CATAN_LLM_STATS_DIR is set, each process rewrites
``<dir>/<pid>.json`` after every decision (eval.run aggregates them into llm_stats.json).
Recommended eval --workers: 2 (one MLX model per process; more processes contend for the GPU).
"""
from __future__ import annotations

import json
import os
import re
import time

from catan_rl.env.actions import to_index
from catan_rl.llm.prompt import build_prompt, messages
from catan_rl.policy.dataset import legal_actions

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 4
_INT = re.compile(r"^[0-9]+$")
_MODELS = {}
STATS = {"decisions": 0, "invalid": 0, "prompt_tokens": 0, "seconds": 0.0, "games": 0,
         "invalid_examples": []}


def load_model(adapter: str):
    base = os.environ.get("CATAN_LLM_BASE", BASE_MODEL)
    key = (base, adapter)
    if key not in _MODELS:
        from mlx_lm import load
        _MODELS[key] = load(base, adapter_path=None if adapter in ("", "none") else adapter)
    return _MODELS[key]


def parse_action(text: str, n: int):
    """Strict: a bare non-negative integer < n (surrounding whitespace allowed), else None."""
    s = text.strip()
    if not _INT.match(s):
        return None
    i = int(s)
    return i if i < n else None


def generate_text(model, tok, prompt: str) -> tuple:
    """(decoded greedy completion, prompt token count)."""
    from mlx_lm import generate
    ids = tok.apply_chat_template(messages(prompt), add_generation_prompt=True, return_dict=False)
    out = generate(model, tok, prompt=ids, max_tokens=MAX_NEW_TOKENS, verbose=False)
    return out, len(ids)


def _dump():
    d = os.environ.get("CATAN_LLM_STATS_DIR")
    if not d:
        return
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, f".{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(STATS, f, sort_keys=True)
    os.replace(tmp, os.path.join(d, f"{os.getpid()}.json"))


class LLMAgent:
    def __init__(self, color, adapter: str):
        self.viewer, self.adapter = getattr(color, "value", color), adapter
        self.model, self.tok = load_model(adapter)
        self._game = None

    def __call__(self, env, color) -> int:
        game = env.game
        if self._game is not game:
            self._game = game
            STATS["games"] += 1
        acts = legal_actions(game)
        t = time.perf_counter()
        prompt, _ = build_prompt(game, color, acts)
        out, ntok = generate_text(self.model, self.tok, prompt)
        i = parse_action(out, len(acts))
        STATS["decisions"] += 1
        STATS["prompt_tokens"] += ntok
        if i is None:
            STATS["invalid"] += 1
            if len(STATS["invalid_examples"]) < 20:
                STATS["invalid_examples"].append({"output": out, "n_legal": len(acts)})
            i = 0
        STATS["seconds"] += time.perf_counter() - t
        _dump()
        return to_index(acts[i])


def summarize(parts) -> dict:
    """Aggregate per-process STATS dicts."""
    tot = {k: sum(p[k] for p in parts) for k in ("decisions", "invalid", "prompt_tokens", "seconds", "games")}
    n = max(tot["decisions"], 1)
    tot.update(invalid_rate=tot["invalid"] / n, mean_prompt_tokens=tot["prompt_tokens"] / n,
               sec_per_decision=tot["seconds"] / n,
               decisions_per_game=tot["decisions"] / max(tot["games"], 1),
               invalid_examples=[e for p in parts for e in p["invalid_examples"]][:20])
    return tot


def collect(stats_dir: str) -> dict:
    parts = []
    for fn in sorted(os.listdir(stats_dir)):
        if fn.endswith(".json"):
            with open(os.path.join(stats_dir, fn)) as f:
                parts.append(json.load(f))
    return summarize(parts)
