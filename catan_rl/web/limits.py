"""Guards for a public deployment: gzip responses, a new-game limit, and a cap on stored games.

The limits are off unless their env variable is set (the Dockerfile sets them), so local play and tests have none.
"""
from __future__ import annotations

import gzip
import os
import threading
import time
from collections import deque
from typing import Deque, Dict, Optional

COMPRESSIBLE = ("text/", "application/json", "application/javascript", "model/gltf", "application/octet-stream")
MIN_GZIP_BYTES = 1000


def env_int(name: str) -> int:
    """0 (no limit) when unset."""
    return int(os.environ.get(name) or 0)


class NewGameLimiter:
    """At most ``per_hour`` new games per visitor and ``per_day`` in total, over sliding windows (0: no limit).
    Counts live in memory: a restart resets them."""

    def __init__(self, per_hour: int = 0, per_day: int = 0, clock=time.monotonic):
        self.per_hour, self.per_day, self.clock = per_hour, per_day, clock
        self.visitors: Dict[str, Deque[float]] = {}
        self.all: Deque[float] = deque()
        self.lock = threading.Lock()

    def refuse(self, visitor: str) -> Optional[str]:
        """Counts a new game and returns None, or returns why it is refused (and counts nothing)."""
        with self.lock:
            now = self.clock()
            while self.all and now - self.all[0] >= 86400:
                self.all.popleft()
            for v, times in list(self.visitors.items()):
                while times and now - times[0] >= 3600:
                    times.popleft()
                if not times:
                    del self.visitors[v]
            if self.per_hour and len(self.visitors.get(visitor, ())) >= self.per_hour:
                return "Too many new games. Try again in an hour."
            if self.per_day and len(self.all) >= self.per_day:
                return "The server has hit today's game limit. Try again tomorrow."
            if self.per_hour:
                self.visitors.setdefault(visitor, deque()).append(now)
            if self.per_day:
                self.all.append(now)
            return None


def visitor_of(request) -> str:
    """The client's address. Behind a host's proxy it is the last X-Forwarded-For entry (the one the proxy added;
    earlier entries are whatever the client sent)."""
    forwarded = request.headers.get("X-Forwarded-For", "")
    return forwarded.split(",")[-1].strip() or request.remote_addr or "?"


def gzip_response(request, response):
    if (response.status_code != 200 or "Content-Encoding" in response.headers
            or not (response.mimetype or "").startswith(COMPRESSIBLE)):
        return response
    response.vary.add("Accept-Encoding")
    if not request.accept_encodings["gzip"]:
        return response
    response.direct_passthrough = False  # static files are streamed by default
    data = response.get_data()
    if len(data) < MIN_GZIP_BYTES:
        return response
    response.set_data(gzip.compress(data, compresslevel=6))
    response.headers["Content-Encoding"] = "gzip"
    etag, _ = response.get_etag()
    if etag:
        response.set_etag(etag, weak=True)  # same content, different bytes
    return response
