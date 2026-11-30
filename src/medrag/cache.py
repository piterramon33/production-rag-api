"""Two caches: whole answers for repeated questions, and embedding vectors.

The answer cache key covers everything that determines the answer: the normalized
question, the filters, and the pipeline's ``cache_namespace`` (index fingerprint,
generator, model). A stale answer after re-ingesting documents is therefore impossible;
the only staleness left is the TTL itself.
"""

from __future__ import annotations

import hashlib
import json
import string
from array import array
from collections.abc import Iterable, Sequence

from .embeddings import Embedder
from .models import Answer, DocType
from .store import Store

EMBED_HIT = "stats:embedding_hit"
EMBED_MISS = "stats:embedding_miss"


def normalize_question(question: str) -> str:
    """Case, spacing and trailing punctuation do not change a question."""
    return " ".join(question.casefold().split()).rstrip(string.punctuation + " ")


class AnswerCache:
    def __init__(self, store: Store, ttl: int = 3600, enabled: bool = True) -> None:
        self.store = store
        self.ttl = ttl
        self.enabled = enabled and ttl > 0

    @staticmethod
    def key(
        namespace: str,
        question: str,
        top_k: int | None,
        doc_types: Iterable[DocType] | None,
        min_year: int | None,
    ) -> str:
        payload = json.dumps(
            {
                "ns": namespace,
                "q": normalize_question(question),
                "k": top_k,
                "types": sorted(DocType(t).value for t in doc_types) if doc_types else None,
                "year": min_year,
            },
            sort_keys=True,
        )
        return "answer:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Answer | None:
        if not self.enabled:
            return None
        raw = self.store.get(key)
        if raw is None:
            return None
        try:
            return Answer.model_validate_json(raw)
        except ValueError:
            return None  # written by an incompatible version: treat as a miss

    def set(self, key: str, answer: Answer) -> None:
        if self.enabled:
            self.store.set(key, answer.model_dump_json().encode("utf-8"), self.ttl)


def _pack(vector: Sequence[float]) -> bytes:
    return array("f", vector).tobytes()


def _unpack(raw: bytes) -> list[float]:
    values = array("f")
    values.frombytes(raw)
    return list(values)


class CachedEmbedder:
    """Wrap an embedder so each distinct text is embedded once per TTL."""

    def __init__(self, embedder: Embedder, store: Store, ttl: int | None = None) -> None:
        self._embedder = embedder
        self._store = store
        self._ttl = ttl or 30 * 86400
        self.name = embedder.name

    def _key(self, kind: str, text: str) -> str:
        digest = hashlib.sha256(f"{self.name}\x00{text}".encode("utf-8")).hexdigest()
        return f"embedding:{kind}:{digest}"

    def embed_query(self, text: str) -> list[float]:
        key = self._key("q", text)
        raw = self._store.get(key)
        if raw is not None:
            self._store.incr(EMBED_HIT)
            return _unpack(raw)
        self._store.incr(EMBED_MISS)
        vector = self._embedder.embed_query(text)
        self._store.set(key, _pack(vector), self._ttl)
        return vector

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        keys = [self._key("p", text) for text in texts]
        vectors: list[list[float] | None] = []
        for key in keys:
            raw = self._store.get(key)
            vectors.append(_unpack(raw) if raw is not None else None)
        missing = [i for i, vector in enumerate(vectors) if vector is None]
        if missing:
            fresh = self._embedder.embed_passages([texts[i] for i in missing])
            for position, vector in zip(missing, fresh):
                vectors[position] = list(vector)
                self._store.set(keys[position], _pack(vector), self._ttl)
        return [vector for vector in vectors if vector is not None]


def embedding_cache_stats(store: Store) -> dict[str, float | int | None]:
    hits = int(store.get(EMBED_HIT) or 0)
    misses = int(store.get(EMBED_MISS) or 0)
    total = hits + misses
    return {"hits": hits, "misses": misses, "hit_rate": hits / total if total else None}
