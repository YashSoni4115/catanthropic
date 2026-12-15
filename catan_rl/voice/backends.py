"""Realizer backends (Specs VA0, VA2): ``template`` (default, offline fallback everywhere), ``llm`` (MLX student
plus LoRA adapter, VA1) and ``off``. Every backend takes ``accept(tid, text)``, the director's no-repeat
memory: a line it refuses is never served (VA2), and a template pool that is used up says nothing.

Selection: env ``CATAN_VOICE=template|llm|off`` and ``CATAN_VOICE_ADAPTER=<dir>``. ``llm`` falls back to
``template`` with a log notice when MLX or the adapter is missing. An ``llm`` line must pass the
validator within the latency budget (``CATAN_VOICE_BUDGET`` seconds, default 1.0), otherwise the
template line is served and the fallback reason is counted. One model per process, generation under
a lock. Because the budget is wall-clock, which line an ``llm`` backend serves can vary between runs;
exact-text determinism holds for ``template`` only. Served lines are persisted by the session and
never regenerated.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

Accept = Optional[Callable[[Optional[str], str], bool]]

from catan_rl.voice import templates
from catan_rl.voice.profile import LINE_STREAM, VoiceProfile, voice_rng
from catan_rl.voice.prompts import messages, student_prompt, student_prompt_v3
from catan_rl.voice.validator import clean_line, persona_leak, validate

log = logging.getLogger(__name__)
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 48
TEMP, TOP_P = 0.8, 0.95
Generator = Callable[[str, int, int, float], Optional[str]]  # (prompt, seed, max_tokens, deadline) -> text | None (timeout)


@dataclass(frozen=True)
class Realized:
    text: str
    source: str  # "template", "llm" or "reply_model"
    fallback: Optional[str] = None  # why a model line fell back: missing, error, timeout, invalid, repeat
    tid: Optional[str] = None  # the core template's id (template lines)


class ModelMissing(RuntimeError):
    pass


def line_seed(seed_ints: Tuple[int, ...]) -> int:
    """The fixed per-line sampling seed (voice RNG, integers only)."""
    return int(voice_rng(LINE_STREAM, *seed_ints).integers(2 ** 31))


class TemplateBackend:
    name = "template"

    def realize(self, intent, profile: VoiceProfile, seed_ints: Tuple[int, ...], accept: Accept = None,
                chat: Optional[List[Dict]] = None) -> Optional[Realized]:
        """The first template option (this line's random order) that is new and passes the validator (the
        content gate sweeps every template, so the validator is a safety net); None if the pool is used up."""
        for o in templates.options(intent, profile, voice_rng(LINE_STREAM, *seed_ints)):
            if (accept is None or accept(o.tid, o.text)) and validate(o.text, intent, profile.profanity).ok:
                return Realized(o.text, "template", tid=o.tid)
        return None


class OffBackend:
    name = "off"

    def realize(self, intent, profile, seed_ints, accept: Accept = None, chat=None) -> None:
        return None


class MLXGenerator:
    """Raw student generation with mlx_lm (fixed seed, temperature 0.8, top_p 0.95)."""

    _lock = threading.Lock()
    _cache: Dict[Tuple[str, str], tuple] = {}

    def __init__(self, base: str, adapter: Optional[str]):
        try:
            import mlx.core  # noqa: F401
            from mlx_lm import load
        except ImportError as e:
            raise ModelMissing(f"MLX not installed: {e}") from e
        if adapter and not os.path.exists(os.path.join(adapter, "adapters.safetensors")):
            raise ModelMissing(f"no adapter at {adapter}")
        key = (base, adapter or "")
        with MLXGenerator._lock:
            if key not in MLXGenerator._cache:
                from catan_rl.voice.teacher import add_stop_tokens
                model, tok = load(base, adapter_path=adapter or None)
                add_stop_tokens(tok)  # <|endoftext|> too, exactly as the student eval does
                MLXGenerator._cache[key] = (model, tok)
        self.model, self.tok = MLXGenerator._cache[key]

    def __call__(self, prompt: str, seed: int, max_tokens: int, deadline: float) -> Optional[str]:
        import mlx.core as mx
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        with MLXGenerator._lock:
            mx.random.seed(seed)
            ids = self.tok.apply_chat_template(messages(prompt), add_generation_prompt=True)
            out = []
            for r in stream_generate(self.model, self.tok, ids, max_tokens=max_tokens, sampler=make_sampler(TEMP, TOP_P)):
                out.append(r.text)
                if time.monotonic() > deadline:
                    return None
            return "".join(out)


PROMPTS = ("v1", "v3")
V3_TEMPLATE_TYPES = ("reply", "idle_nudge")  # a VA3 student never trained on these: templates (replies: reply model)


def prompt_version(adapter: Optional[str]) -> str:
    """The student prompt an adapter was trained on: its voice_prompt.json ({"prompt": "v3"}), else VA1's ("v1").
    Raises ValueError for a malformed file or an unknown prompt (get_backend then serves templates)."""
    path = os.path.join(adapter, "voice_prompt.json") if adapter else ""
    if not (path and os.path.exists(path)):
        return "v1"
    try:
        with open(path) as f:
            v = json.load(f)["prompt"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"unreadable {path}: {e}") from e
    if v not in PROMPTS:
        raise ValueError(f"{path}: unknown student prompt {v!r}")
    return v


class LLMBackend:
    name = "llm"

    def __init__(self, adapter: Optional[str], base: Optional[str] = None, budget_s: Optional[float] = None,
                 generator: Optional[Generator] = None):
        self.adapter, self.base = adapter, base or os.environ.get("CATAN_LLM_BASE", BASE_MODEL)
        self.budget_s = float(budget_s if budget_s is not None else os.environ.get("CATAN_VOICE_BUDGET", "1.0"))
        self._gen = generator
        self._missing: Optional[str] = None  # remembered, so a missing model is not reloaded for every line
        self.template = TemplateBackend()
        self.counts: Counter = Counter()
        self.prompt = prompt_version(adapter)  # "v3": VA3 student (sees the recent chat); else VA1's prompt

    def _generator(self) -> Generator:
        if self._missing is not None:
            raise ModelMissing(self._missing)
        if self._gen is None:
            try:
                self._gen = MLXGenerator(self.base, self.adapter)
            except ModelMissing as e:
                self._missing = str(e)
                raise
        return self._gen

    def realize(self, intent, profile: VoiceProfile, seed_ints: Tuple[int, ...], accept: Accept = None,
                chat: Optional[List[Dict]] = None) -> Optional[Realized]:
        if ((self.prompt == "v3" and intent.type in V3_TEMPLATE_TYPES) or intent.type == "answer_yours"
                or (intent.type == "reply" and intent.facts.get("plan"))):  # VA5b: a planned reply keeps its plan
            # VA5: answers to your offers are templates, so the line always matches the real decision and reason
            return self.template.realize(intent, profile, seed_ints, accept)
        try:
            gen = self._generator()
            deadline = time.monotonic() + self.budget_s
            prompt = (student_prompt_v3(intent.to_dict(), profile.to_dict(), chat) if self.prompt == "v3"
                      else student_prompt(intent.to_dict(), profile.to_dict()))
            out = gen(prompt, line_seed(seed_ints), MAX_NEW_TOKENS, deadline)
            if out is None or time.monotonic() > deadline:
                reason = "timeout"
            else:
                line = clean_line(out)
                leak = self.prompt == "v3" and persona_leak(line, profile.tone, profile.profanity)  # its own words
                if self.prompt == "v3":  # swearing and regional words come from the template code, as for templates
                    line = templates.with_marker(templates.with_swear(line, intent, profile, seed_ints), profile, seed_ints)
                if leak or not validate(line, intent, profile.profanity).ok:
                    reason = "invalid"
                elif accept is not None and not accept(None, line):
                    reason = "repeat"
                else:
                    self.counts["llm"] += 1
                    return Realized(line, "llm")
        except ModelMissing as e:
            if not self.counts["missing"]:
                log.warning("voice llm: %s; serving template lines", e)
            reason = "missing"
        except Exception:  # noqa: BLE001 - any model failure must fall back, never break the game
            log.exception("voice llm generation failed; serving the template line")
            reason = "error"
        self.counts[reason] += 1
        r = self.template.realize(intent, profile, seed_ints, accept)
        return None if r is None else Realized(r.text, "template", fallback=reason, tid=r.tid)


_LLM: Dict[Tuple[str, str], LLMBackend] = {}


def get_backend(name: Optional[str] = None):
    """The backend named by ``name`` or env CATAN_VOICE (default template)."""
    name = (name or os.environ.get("CATAN_VOICE", "template")).strip().lower()
    if name == "off":
        return OffBackend()
    if name == "llm":
        adapter = os.environ.get("CATAN_VOICE_ADAPTER", "")
        try:
            import mlx_lm  # noqa: F401
        except ImportError:
            log.warning("CATAN_VOICE=llm but MLX is not installed; using template lines")
            return TemplateBackend()
        if not adapter or not os.path.exists(os.path.join(adapter, "adapters.safetensors")):
            log.warning("CATAN_VOICE=llm but CATAN_VOICE_ADAPTER=%r has no adapters.safetensors; using template lines", adapter)
            return TemplateBackend()
        key = (os.environ.get("CATAN_LLM_BASE", BASE_MODEL), adapter)
        if key not in _LLM:
            try:
                be = LLMBackend(adapter)
            except ValueError as e:  # a bad voice_prompt.json: never break a game
                log.warning("CATAN_VOICE=llm: %s; using template lines", e)
                return TemplateBackend()
            try:  # the server's process, before the model loads on the first line (PM 2026-12-15 00:45; mlx_caps.py)
                from catan_rl.voice import mlx_caps
                mlx_caps.apply()
            except Exception as e:  # noqa: BLE001 - no caps, no model: template lines, never an uncapped one
                log.warning("CATAN_VOICE=llm: MLX caps failed (%s); using template lines", e)
                return TemplateBackend()
            _LLM[key] = be
        return _LLM[key]
    if name != "template":
        log.warning("unknown CATAN_VOICE=%r; using template lines", name)
    return TemplateBackend()
