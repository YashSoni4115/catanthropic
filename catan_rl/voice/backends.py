"""Realizer backends (Spec VA0): ``template`` (default, offline fallback everywhere), ``llm`` (MLX student
plus LoRA adapter, VA1) and ``off``.

Selection: env ``CATAN_VOICE=template|llm|off`` and ``CATAN_VOICE_ADAPTER=<dir>``. ``llm`` falls back to
``template`` with a log notice when MLX or the adapter is missing. An ``llm`` line must pass the
validator within the latency budget (``CATAN_VOICE_BUDGET`` seconds, default 1.0), otherwise the
template line is served and the fallback reason is counted. One model per process, generation under
a lock. Because the budget is wall-clock, which line an ``llm`` backend serves can vary between runs;
exact-text determinism holds for ``template`` only. Served lines are persisted by the session and
never regenerated.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

from catan_rl.voice import templates
from catan_rl.voice.profile import LINE_STREAM, VoiceProfile, voice_rng
from catan_rl.voice.prompts import messages, student_prompt
from catan_rl.voice.validator import clean_line, validate

log = logging.getLogger(__name__)
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 48
TEMP, TOP_P = 0.8, 0.95
SAFE = {"up": "Nice.", "down": "Ugh.", "taunt": "Interesting.", "neutral": "Okay.", "gg": "Good game."}
Generator = Callable[[str, int, int, float], Optional[str]]  # (prompt, seed, max_tokens, deadline) -> text | None (timeout)


@dataclass(frozen=True)
class Realized:
    text: str
    source: str  # "template" or "llm"
    fallback: Optional[str] = None  # why an llm line fell back: missing, error, timeout, invalid


class ModelMissing(RuntimeError):
    pass


def line_seed(seed_ints: Tuple[int, ...]) -> int:
    """The fixed per-line sampling seed (voice RNG, integers only)."""
    return int(voice_rng(LINE_STREAM, *seed_ints).integers(2 ** 31))


class TemplateBackend:
    name = "template"

    def realize(self, intent, profile: VoiceProfile, seed_ints: Tuple[int, ...]) -> Realized:
        text = templates.realize(intent, profile, voice_rng(LINE_STREAM, *seed_ints))
        if not validate(text, intent, profile.profanity).ok:  # never expected: the content gate sweeps every template
            text = SAFE[templates.SENTIMENT[intent.type]]
        return Realized(text, "template")


class OffBackend:
    name = "off"

    def realize(self, intent, profile, seed_ints) -> None:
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

    def realize(self, intent, profile: VoiceProfile, seed_ints: Tuple[int, ...]) -> Realized:
        try:
            gen = self._generator()
            deadline = time.monotonic() + self.budget_s
            out = gen(student_prompt(intent.to_dict(), profile.to_dict()), line_seed(seed_ints), MAX_NEW_TOKENS, deadline)
            if out is None or time.monotonic() > deadline:
                reason = "timeout"
            else:
                line = clean_line(out)
                if validate(line, intent, profile.profanity).ok:
                    self.counts["llm"] += 1
                    return Realized(line, "llm")
                reason = "invalid"
        except ModelMissing as e:
            if not self.counts["missing"]:
                log.warning("voice llm: %s; serving template lines", e)
            reason = "missing"
        except Exception:  # noqa: BLE001 - any model failure must fall back, never break the game
            log.exception("voice llm generation failed; serving the template line")
            reason = "error"
        self.counts[reason] += 1
        r = self.template.realize(intent, profile, seed_ints)
        return Realized(r.text, "template", fallback=reason)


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
            _LLM[key] = LLMBackend(adapter)
        return _LLM[key]
    if name != "template":
        log.warning("unknown CATAN_VOICE=%r; using template lines", name)
    return TemplateBackend()
