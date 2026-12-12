"""Replies to the human's chat from a local instruct model (Spec VA2; local and free, no API calls).

``start_replier()`` (called by the web server's ``main``, never by ``create_app``, so tests never load a model)
loads the model named by env ``CATAN_REPLY_MODEL`` (default ``DEFAULT_MODEL``; ``off`` disables it) in a
background thread. Until it is ready, and whenever it fails, times out (``CATAN_REPLY_BUDGET`` seconds), writes
an invalid line or repeats one, the director serves a template reply. The prompt holds only the shared view
(public scores and events, the chat, the human's message) and the bot's persona, so a reply cannot leak a hidden
card. The static system prompt's KV cache is computed once and cloned for every reply.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

from catan_rl.voice.backends import Accept, Realized
from catan_rl.voice.profile import VoiceProfile
from catan_rl.voice.prompts import REPLY_SYSTEM, reply_messages
from catan_rl.voice.validator import clean_line, validate

log = logging.getLogger(__name__)
DEFAULT_MODEL = "mlx-community/Qwen2.5-3B-Instruct-4bit"  # chosen by the VA2 benchmark (docs/voice.md)
MAX_TOKENS, TEMP, TOP_P = 32, 0.7, 0.95
OFFER_TOKENS = 64  # VA5: one line of JSON for a typed offer (greedy)


def texting(line: str) -> str:
    """Yash's texting style for model replies (2026-12-11): all lowercase, the "i" included, and no single final
    period (? and ! stay, and so does an ellipsis)."""
    t = line.lower()
    if t.endswith(".") and not t.endswith(".."):
        t = t[:-1].rstrip()
    return t


def clone_prefix(cache) -> list:
    """Per-reply KV caches over the shared prefix cache. Each holds the prefix as a slice to its length: a new array
    object, so a reply's writes never land in the shared buffers (mlx_lm 0.32's ``KVCache.state`` hands out the
    buffers themselves, spare room included, and ``update_and_fetch`` writes into that room in place)."""
    from mlx_lm.models.cache import KVCache
    out = []
    for c in cache:
        n = KVCache()
        n.keys, n.values, n.offset = c.keys[..., :c.offset, :], c.values[..., :c.offset, :], c.offset
        out.append(n)
    return out


class ReplyModel:
    def __init__(self, name: str, budget_s: Optional[float] = None):
        self.name = name
        self.budget_s = float(budget_s if budget_s is not None else os.environ.get("CATAN_REPLY_BUDGET", "2.5"))
        self.ready = threading.Event()
        self.error: Optional[str] = None
        self.lock = threading.Lock()  # one generation at a time
        self._stats_lock = threading.Lock()  # counts and latencies (read by /api/meta from other threads)
        self.counts: Dict[str, int] = {}
        self.latency: List[float] = []

    # ------------------------------------------------------------------ loading
    def load(self) -> None:
        try:
            import mlx.core as mx
            from mlx_lm import load
            from mlx_lm.models.cache import make_prompt_cache

            from catan_rl.voice.teacher import add_stop_tokens
            self.mx = mx
            self.model, self.tok = load(self.name)
            add_stop_tokens(self.tok)
            a = self._ids([{"role": "system", "content": REPLY_SYSTEM}, {"role": "user", "content": "a"}])
            b = self._ids([{"role": "system", "content": REPLY_SYSTEM}, {"role": "user", "content": "b c"}])
            k = 0
            while k < min(len(a), len(b)) and a[k] == b[k]:
                k += 1
            self.prefix = a[:max(0, k - 1)]
            self.cache = make_prompt_cache(self.model)
            if self.prefix:
                self.model(mx.array(self.prefix)[None], cache=self.cache)
                mx.eval([c.keys for c in self.cache] + [c.values for c in self.cache])
            self._generate([{"role": "system", "content": REPLY_SYSTEM}, {"role": "user", "content": "say hi"}], 0,
                           time.monotonic() + 60)  # warm-up
            self.ready.set()
            log.info("reply model %s ready", self.name)
        except Exception as e:  # noqa: BLE001 - no model means template replies, never a broken game
            self.error = f"{type(e).__name__}: {e}"
            log.warning("reply model %s unavailable (%s); template replies", self.name, self.error)

    def start(self) -> "ReplyModel":
        threading.Thread(target=self.load, name="reply-model", daemon=True).start()
        return self

    def _ids(self, msgs) -> List[int]:
        try:
            return list(self.tok.apply_chat_template(msgs, add_generation_prompt=True))
        except Exception as e:  # noqa: BLE001 - a template without a system role: fold it into the user turn
            if "role" not in str(e).lower():
                raise
            return list(self.tok.apply_chat_template(
                [{"role": "user", "content": msgs[0]["content"] + "\n\n" + msgs[1]["content"]}], add_generation_prompt=True))

    def _generate(self, msgs, seed: int, deadline: float, temp: float = TEMP, max_tokens: int = MAX_TOKENS) -> Optional[str]:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        ids = self._ids(msgs)
        cache = None
        if self.prefix and ids[:len(self.prefix)] == self.prefix:
            cache = clone_prefix(self.cache)
            ids = ids[len(self.prefix):]
        self.mx.random.seed(seed)
        out = []
        for r in stream_generate(self.model, self.tok, ids, max_tokens=max_tokens, sampler=make_sampler(temp, TOP_P),
                                 prompt_cache=cache):
            out.append(r.text)
            if time.monotonic() > deadline:
                return None
        return "".join(out)

    # ------------------------------------------------------------------ serving
    def __call__(self, intent, profile: VoiceProfile, events: List[Dict[str, Any]], chat: List[Dict[str, Any]],
                 accept: Accept = None, seed: int = 0) -> Optional[Realized]:
        """A validated, new reply line, or None (the director then serves a template reply)."""
        if not self.ready.is_set():
            self._count("not_ready")
            return None
        t0 = time.monotonic()
        try:
            with self.lock:
                msgs = reply_messages(intent.to_dict(), profile.to_dict(), events, chat)
                raw = self._generate(msgs, seed, t0 + self.budget_s)
        except Exception:  # noqa: BLE001
            log.exception("reply model failed; template reply")
            self._count("error")
            return None
        with self._stats_lock:
            self.latency.append(time.monotonic() - t0)
            del self.latency[:-1000]
        if raw is None:
            self._count("timeout")
            return None
        line = texting(clean_line(raw.split("\n")[0]))  # styled first: what is validated is what is served
        if not validate(line, intent, profile.profanity).ok:
            self._count("invalid")
            return None
        if accept is not None and not accept(None, line):
            self._count("repeat")
            return None
        self._count("ok")
        return Realized(line, "reply_model")

    def offer_json(self, text: str) -> Optional[str]:
        """Spec VA5: the model's JSON reading of a chat line as a trade offer (greedy), or None when it is not ready,
        fails or runs out of time. ``trade_parse.check`` decides whether the answer counts; nothing is ever sent."""
        if not self.ready.is_set():
            return None
        from catan_rl.voice.trade_parse import llm_messages
        t0 = time.monotonic()
        try:
            with self.lock:
                raw = self._generate(llm_messages(text), 0, t0 + self.budget_s, temp=0.0, max_tokens=OFFER_TOKENS)
        except Exception:  # noqa: BLE001 - a failed reading means rules only, never a broken chat
            log.exception("offer reading failed; rules only")
            self._count("offer_error")
            return None
        self._count("offer_timeout" if raw is None else "offer")
        return raw

    def _count(self, k: str) -> None:
        with self._stats_lock:
            self.counts[k] = self.counts.get(k, 0) + 1

    def stats(self) -> Dict[str, Any]:
        """A consistent snapshot for /api/meta."""
        with self._stats_lock:
            return {"name": self.name, "ready": self.ready.is_set(), "error": self.error, "counts": dict(self.counts),
                    "latency_s": [round(x, 3) for x in self.latency[-200:]]}


_REPLIER: Optional[ReplyModel] = None


def start_replier(name: Optional[str] = None) -> Optional[ReplyModel]:
    """Start loading the process's reply model in the background (web server start). None when disabled."""
    global _REPLIER
    name = name or os.environ.get("CATAN_REPLY_MODEL", DEFAULT_MODEL)
    if not name or name.strip().lower() == "off":
        return None
    try:
        import mlx_lm  # noqa: F401
    except ImportError:
        log.warning("MLX not installed: template replies")
        return None
    if _REPLIER is None or _REPLIER.name != name:
        _REPLIER = ReplyModel(name).start()
    return _REPLIER


def get_replier() -> Optional[ReplyModel]:
    return _REPLIER
