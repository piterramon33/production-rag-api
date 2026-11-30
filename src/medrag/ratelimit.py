"""Per-client rate limiting with a fixed one-minute window.

Counters live in the shared store, so the limit holds across instances when Redis is
configured. A fixed window is simple and cheap (one INCR per request); its known cost
is that a client can spend two windows' budget across a window boundary.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from .store import Store

REJECTED = "stats:rate_limited"


@dataclass(frozen=True)
class RateDecision:
    allowed: bool
    limit: int
    remaining: int
    retry_after: int  # seconds until the window resets

    def headers(self) -> dict[str, str]:
        headers = {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(self.remaining),
        }
        if not self.allowed:
            headers["Retry-After"] = str(self.retry_after)
        return headers


class RateLimiter:
    def __init__(
        self, store: Store, limit: int, window: int = 60,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._store = store
        self.limit = limit
        self.window = window
        self._clock = clock

    def check(self, client: str) -> RateDecision:
        if self.limit <= 0:
            return RateDecision(True, 0, 0, 0)
        now = self._clock()
        bucket = int(now // self.window)
        count = self._store.incr(f"ratelimit:{client}:{bucket}", ttl=self.window * 2)
        retry_after = max(1, math.ceil((bucket + 1) * self.window - now))
        if count > self.limit:
            self._store.incr(REJECTED)
            return RateDecision(False, self.limit, 0, retry_after)
        return RateDecision(True, self.limit, self.limit - count, retry_after)

    def rejected_total(self) -> int:
        return int(self._store.get(REJECTED) or 0)
