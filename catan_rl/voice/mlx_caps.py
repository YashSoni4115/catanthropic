"""MLX memory caps for our own server-side processes (PM, 2026-12-15 00:45; docs/voice.md, "VA8 status").

Left to its defaults, an MLX process keeps freed buffers in MLX's cache up to its memory limit (1.5 times the device's
recommended working set: about 16 GiB on this 16 GB Mac, whose working set is about 10.7 GiB), and mlx_lm raises the
wired limit to the recommended working set around every generation. With the reply model and the TTS sidecars each
doing that, wired memory outgrew the Mac with Yash's apps open (the VA8 decision run the PM stopped at 00:43).

``apply()`` caps the process that calls it, before its weights load: freed buffers kept for reuse at most
``CATAN_MLX_CACHE_MB`` (default 256 MB); a memory guideline of ``CATAN_MLX_MEMORY_MB`` (default 4096 MB), past which MLX
frees its cache and waits for work in flight before it allocates more; and the wired limit at 0, with the two names in
``mlx_lm.generate`` that raise it (``wired_limit``, which every ``stream_generate`` enters, and
``maybe_set_recommended_wired_limit``, which its batch generator calls) replaced in this process by versions that leave
it alone. The installed package is not edited, and other copies (``mlx_lm.utils``'s, used by mlx_lm's own server and
trainer, and mlx_audio's) are left: none of them runs in the web server. The web server's MLX loaders call it (the
reply model, the LLM voice backend); a cache or memory limit already lower in the process stays. Its log lines are warnings because the web server configures no logging, so only
warnings and above print.
"""
from __future__ import annotations

import contextlib
import importlib
import logging
import os
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)
CACHE_MB = 256
MEMORY_MB = 4096
MB = 1 << 20
STATE: Dict[str, Any] = {}  # what apply() set in this process (empty until it runs)


def limits() -> Dict[str, int]:
    """The caps in MB: ``CATAN_MLX_CACHE_MB`` and ``CATAN_MLX_MEMORY_MB``, else the defaults. A value that isn't a
    whole number of MB of at least 1 gets the default, with a warning (a memory limit of 0 would serialize every
    evaluation)."""
    out = {}
    for key, env, default in (("cache_mb", "CATAN_MLX_CACHE_MB", CACHE_MB), ("memory_mb", "CATAN_MLX_MEMORY_MB", MEMORY_MB)):
        raw = os.environ.get(env)
        try:
            v = default if raw is None else int(raw)
            if v < 1:
                raise ValueError(raw)
        except ValueError:
            log.warning("%s=%r is not a size in MB of at least 1; using %d", env, raw, default)
            v = default
        out[key] = v
    return out


@contextlib.contextmanager
def wired_limit_unchanged(model=None, streams=None):
    """mlx_lm's ``wired_limit`` without the wired limit: it still synchronizes the generation's streams at the end, as
    mlx_lm's does before it restores the limit, so nothing else about a generation changes."""
    import mlx.core as mx
    try:
        yield
    finally:
        if streams is not None:
            for s in streams:
                mx.synchronize(s)
        else:
            mx.synchronize()


def no_recommended_wired_limit() -> Optional[int]:
    """mlx_lm's ``maybe_set_recommended_wired_limit`` (used by its batch generator), leaving the limit alone."""
    return None


def apply(mx=None) -> Dict[str, Any]:
    """Caps MLX in this process (see the module docstring) and returns the limits in force. It never raises a cache or
    memory limit that is already lower (``tts.cap_mlx_memory``'s, if an MLX voice engine capped this process first)."""
    if mx is None:
        import mlx.core as mx
    lim = limits()
    before = mx.set_wired_limit(0)
    # A stricter cap already set in this process stays (tts.cap_mlx_memory's 2 GB, if an MLX voice engine loaded here
    # first): each limit ends at the lower of the two, whichever ran first.
    eff = {}
    for key, setter in (("cache_mb", mx.set_cache_limit), ("memory_mb", mx.set_memory_limit)):
        want = lim[key] * MB
        prev = setter(want)
        if isinstance(prev, int) and 0 < prev < want:
            setter(prev)
            want = prev
        eff[key] = want // MB
    # the module itself: ``import mlx_lm.generate as gen`` would bind the package's ``generate`` function instead
    gen = importlib.import_module("mlx_lm.generate")
    gen.wired_limit = wired_limit_unchanged
    gen.maybe_set_recommended_wired_limit = no_recommended_wired_limit
    STATE.update(eff, wired_mb=0, wired_before_mb=int(before or 0) // MB)
    log.warning("MLX caps in this process: cache %d MB, memory %d MB, wired limit 0 (was %d MB)", eff["cache_mb"],
                eff["memory_mb"], STATE["wired_before_mb"])
    return dict(STATE)


def footprint(mx=None) -> Dict[str, int]:
    """MLX's memory in this process, in MB: in arrays (active), freed and kept for reuse (cache), and the peak."""
    if mx is None:
        import mlx.core as mx
    return {"active_mb": int(mx.get_active_memory()) // MB, "cache_mb": int(mx.get_cache_memory()) // MB,
            "peak_mb": int(mx.get_peak_memory()) // MB}
