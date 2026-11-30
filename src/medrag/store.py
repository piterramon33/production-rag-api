"""One small key-value interface behind the cache, rate limiter, traces and counters.

``RedisStore`` is the production backend. ``MemoryStore`` is the same interface in
process, used when no Redis URL is configured and as the stand-in when Redis is down.
``ResilientStore`` puts the two together so a Redis outage costs cache hits, not answers.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any, Protocol

log = logging.getLogger("medrag.store")


class Store(Protocol):
    backend: str

    def get(self, key: str) -> bytes | None: ...

    def set(self, key: str, value: bytes, ttl: int | None = None) -> None: ...

    def incr(self, key: str, ttl: int | None = None) -> int:
        """Add one and return the new value. ``ttl`` applies when the key is created."""
        ...

    def push(self, key: str, value: bytes, maxlen: int) -> None:
        """Prepend to a list and keep only its ``maxlen`` newest items."""
        ...

    def range(self, key: str, start: int = 0, stop: int = -1) -> list[bytes]:
        """Items of a list, newest first. ``stop`` is inclusive; -1 means the end."""
        ...

    def ping(self) -> bool: ...


class MemoryStore:
    """An in-process store with expiry. State is lost on restart and not shared."""

    backend = "memory"

    def __init__(self, max_keys: int = 50_000, clock: Callable[[], float] = time.monotonic) -> None:
        self._values: dict[str, tuple[bytes | int, float | None]] = {}
        self._lists: dict[str, deque[bytes]] = {}
        self._max_keys = max_keys
        self._clock = clock
        self._lock = threading.RLock()

    def _live(self, key: str) -> bytes | int | None:
        entry = self._values.get(key)
        if entry is None:
            return None
        value, expires = entry
        if expires is not None and self._clock() >= expires:
            del self._values[key]
            return None
        return value

    def _make_room(self) -> None:
        if len(self._values) < self._max_keys:
            return
        now = self._clock()
        for key in [k for k, (_, exp) in self._values.items() if exp is not None and now >= exp]:
            del self._values[key]
        while len(self._values) >= self._max_keys:
            del self._values[next(iter(self._values))]  # oldest inserted

    def get(self, key: str) -> bytes | None:
        with self._lock:
            value = self._live(key)
            if value is None:
                return None
            return str(value).encode() if isinstance(value, int) else value

    def set(self, key: str, value: bytes, ttl: int | None = None) -> None:
        with self._lock:
            self._values.pop(key, None)
            self._make_room()
            self._values[key] = (value, self._clock() + ttl if ttl else None)

    def incr(self, key: str, ttl: int | None = None) -> int:
        with self._lock:
            current = self._live(key)
            if current is None:
                self._make_room()
                self._values[key] = (1, self._clock() + ttl if ttl else None)
                return 1
            number = int(current) + 1
            self._values[key] = (number, self._values[key][1])
            return number

    def push(self, key: str, value: bytes, maxlen: int) -> None:
        with self._lock:
            items = self._lists.get(key)
            if items is None or items.maxlen != maxlen:
                items = deque(items or (), maxlen=maxlen)
                self._lists[key] = items
            items.appendleft(value)

    def range(self, key: str, start: int = 0, stop: int = -1) -> list[bytes]:
        with self._lock:
            items = list(self._lists.get(key, ()))
        return items[start:] if stop == -1 else items[start:stop + 1]

    def ping(self) -> bool:
        return True


class RedisStore:
    """Redis backend. Every key is prefixed so the database can be shared."""

    backend = "redis"

    def __init__(self, url: str | None = None, *, client: Any = None, prefix: str = "medrag:") -> None:
        if client is None:
            import redis

            # Short timeouts: a slow cache must never be slower than no cache.
            client = redis.Redis.from_url(
                url, socket_timeout=1.0, socket_connect_timeout=1.0, health_check_interval=30
            )
        self._client = client
        self._prefix = prefix

    def _key(self, key: str) -> str:
        return self._prefix + key

    def get(self, key: str) -> bytes | None:
        return self._client.get(self._key(key))

    def set(self, key: str, value: bytes, ttl: int | None = None) -> None:
        self._client.set(self._key(key), value, ex=ttl or None)

    def incr(self, key: str, ttl: int | None = None) -> int:
        name = self._key(key)
        value = int(self._client.incr(name))
        if value == 1 and ttl:
            self._client.expire(name, ttl)
        return value

    def push(self, key: str, value: bytes, maxlen: int) -> None:
        name = self._key(key)
        pipe = self._client.pipeline()
        pipe.lpush(name, value)
        pipe.ltrim(name, 0, maxlen - 1)
        pipe.execute()

    def range(self, key: str, start: int = 0, stop: int = -1) -> list[bytes]:
        return list(self._client.lrange(self._key(key), start, stop))

    def ping(self) -> bool:
        return bool(self._client.ping())


class ResilientStore:
    """Use the primary store; on failure, serve from memory and retry the primary later."""

    def __init__(
        self,
        primary: Store,
        fallback: Store | None = None,
        retry_after: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._primary = primary
        self._fallback = fallback or MemoryStore()
        self._retry_after = retry_after
        self._clock = clock
        self._down_until = 0.0
        self._lock = threading.Lock()
        self.errors = 0
        self.last_error: str | None = None

    @property
    def degraded(self) -> bool:
        return self._clock() < self._down_until

    @property
    def backend(self) -> str:
        if self.degraded:
            return f"{self._fallback.backend} ({self._primary.backend} unavailable)"
        return self._primary.backend

    def _call(self, method: str, *args: Any) -> Any:
        if not self.degraded:
            try:
                return getattr(self._primary, method)(*args)
            except Exception as exc:  # any backend failure must degrade, not propagate
                with self._lock:
                    was_up = not self.degraded
                    self._down_until = self._clock() + self._retry_after
                    self.errors += 1
                    self.last_error = f"{type(exc).__name__}: {exc}"
                if was_up:
                    log.warning("store %s unavailable, using %s: %s",
                                self._primary.backend, self._fallback.backend, self.last_error)
        return getattr(self._fallback, method)(*args)

    def get(self, key: str) -> bytes | None:
        return self._call("get", key)

    def set(self, key: str, value: bytes, ttl: int | None = None) -> None:
        self._call("set", key, value, ttl)

    def incr(self, key: str, ttl: int | None = None) -> int:
        return self._call("incr", key, ttl)

    def push(self, key: str, value: bytes, maxlen: int) -> None:
        self._call("push", key, value, maxlen)

    def range(self, key: str, start: int = 0, stop: int = -1) -> list[bytes]:
        return self._call("range", key, start, stop)

    def ping(self) -> bool:
        try:
            ok = bool(self._primary.ping())
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False
        return ok


def build_store(redis_url: str | None) -> Store:
    """Redis (with an in-memory safety net) when a URL is configured, otherwise memory."""
    if not redis_url:
        return MemoryStore()
    return ResilientStore(RedisStore(redis_url))
