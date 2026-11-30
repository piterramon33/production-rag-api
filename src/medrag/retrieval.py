"""Hybrid retrieval: BM25 always, dense embeddings when configured, fused by reciprocal rank."""

from __future__ import annotations

import hashlib
import json
import math
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterable
from operator import mul
from pathlib import Path

from .embeddings import Embedder
from .index import CorpusIndex
from .models import DocType, RetrievedChunk
from .text import abbreviations_in, query_terms, tokenize


class BM25Index:
    """Okapi BM25 over pre-tokenized passages, with an inverted index."""

    def __init__(self, token_lists: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.size = len(token_lists)
        self.lengths = [len(tokens) for tokens in token_lists]
        self.average_length = (sum(self.lengths) / self.size) if self.size else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for position, tokens in enumerate(token_lists):
            for term, frequency in Counter(tokens).items():
                self.postings[term].append((position, frequency))

    def idf(self, term: str) -> float:
        """Inverse document frequency. A term absent from the corpus gets the maximum."""
        df = len(self.postings.get(term, ()))
        return math.log(1.0 + (self.size - df + 0.5) / (df + 0.5))

    def scores(self, terms: Iterable[str]) -> dict[int, float]:
        scores: dict[int, float] = defaultdict(float)
        for term in terms:
            idf = self.idf(term)
            for position, frequency in self.postings.get(term, ()):
                norm = 1.0 - self.b + self.b * self.lengths[position] / (self.average_length or 1.0)
                scores[position] += idf * frequency * (self.k1 + 1.0) / (frequency + self.k1 * norm)
        return scores

    def max_score(self, terms: Iterable[str]) -> float:
        """Upper bound of ``scores`` for these terms (every term present, saturated)."""
        return sum(self.idf(term) * (self.k1 + 1.0) for term in terms)


def _unit(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm else vector


class DenseIndex:
    """Unit-normalized passage vectors with brute-force cosine search.

    Pure Python and exact, which is fine up to tens of thousands of chunks. Swap in a
    vector database behind the same interface for larger corpora.
    """

    def __init__(self, embedder: Embedder, texts: list[str], cache_path: Path | None = None) -> None:
        self.embedder = embedder
        self.vectors = self._load(cache_path, texts) or [
            _unit(v) for v in embedder.embed_passages(texts)
        ]
        if cache_path is not None and not self._loaded:
            self._save(cache_path, texts)

    _loaded = False

    def _fingerprint(self, texts: list[str]) -> str:
        digest = hashlib.sha256(self.embedder.name.encode())
        for text in texts:
            digest.update(b"\x00" + text.encode("utf-8"))
        return digest.hexdigest()

    def _load(self, cache_path: Path | None, texts: list[str]) -> list[list[float]] | None:
        if cache_path is None:
            return None
        meta_path = cache_path.with_suffix(".json")
        if not (cache_path.exists() and meta_path.exists()):
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprint") != self._fingerprint(texts) or not texts:
            return None
        flat = array("f")
        flat.frombytes(cache_path.read_bytes())
        dim = meta["dim"]
        if len(flat) != dim * len(texts):
            return None
        self._loaded = True
        return [list(flat[i * dim:(i + 1) * dim]) for i in range(len(texts))]

    def _save(self, cache_path: Path, texts: list[str]) -> None:
        if not self.vectors:
            return
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        flat = array("f")
        for vector in self.vectors:
            flat.extend(vector)
        cache_path.write_bytes(flat.tobytes())
        meta = {"fingerprint": self._fingerprint(texts), "dim": len(self.vectors[0])}
        cache_path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")

    def similarities(self, query: str) -> list[float]:
        q = _unit(self.embedder.embed_query(query))
        return [sum(map(mul, q, vector)) for vector in self.vectors]


class HybridRetriever:
    """Rank chunks for a clinical question.

    BM25 runs over each chunk's text plus its section heading and document title.
    When an embedder is supplied its cosine ranking is fused with BM25 by reciprocal
    rank fusion (RRF), which needs no score calibration between the two.
    """

    def __init__(
        self,
        index: CorpusIndex,
        embedder: Embedder | None = None,
        embedding_cache: Path | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.index = index
        self.rrf_k = rrf_k
        self._token_sets: list[frozenset[str]] = []
        token_lists: list[list[str]] = []
        document_terms: dict[str, set[str]] = defaultdict(set)
        for chunk in index.chunks:
            document = index.documents[chunk.doc_id]
            tokens = tokenize(chunk.text)
            tokens += tokenize(chunk.section or "") + tokenize(document.title)
            token_lists.append(tokens)
            self._token_sets.append(frozenset(tokens))
            document_terms[chunk.doc_id].update(tokens)
        self.bm25 = BM25Index(token_lists)
        # In how many source documents each term appears. Chunk-level frequency would
        # make a term look common just because one long document is about it.
        self._document_terms = document_terms
        self._document_count = len(document_terms)
        self._document_frequency: Counter[str] = Counter()
        for terms in document_terms.values():
            self._document_frequency.update(terms)
        self.dense = (
            DenseIndex(embedder, [c.text for c in index.chunks], embedding_cache)
            if embedder is not None and index.chunks
            else None
        )

    def term_weights(self, query: str) -> dict[str, float]:
        """How much each content term of the query matters when judging coverage.

        Weights are inverse document frequencies over source documents, so the term
        that names the condition outweighs words like "treatment". A term the corpus
        never uses is weighted like its rarest known term: enough to pull coverage
        down, not enough for one unusual word to outweigh every match. An abbreviation
        that was spelled out and is itself absent from the corpus is not counted.
        """
        spelled_out = abbreviations_in(query)
        weights: dict[str, float] = {}
        for term in query_terms(query):
            frequency = self._document_frequency.get(term, 0)
            if frequency == 0 and term in spelled_out:
                continue
            frequency = max(frequency, 1)
            weights[term] = math.log(
                1.0 + (self._document_count - frequency + 0.5) / (frequency + 0.5)
            )
        return weights

    def document_mentions(self, doc_id: str, term: str) -> bool:
        """Whether a (normalized) term appears anywhere in the given source document."""
        return term in self._document_terms.get(doc_id, ())

    def _allowed(self, doc_types: set[DocType] | None, min_year: int | None) -> list[bool]:
        allowed: list[bool] = []
        for chunk in self.index.chunks:
            document = self.index.documents[chunk.doc_id]
            ok = doc_types is None or document.doc_type in doc_types
            if ok and min_year is not None:
                ok = document.year is not None and document.year >= min_year
            allowed.append(ok)
        return allowed

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        *,
        doc_types: Iterable[DocType] | None = None,
        min_year: int | None = None,
        candidates: int = 30,
        max_per_document: int = 3,
    ) -> list[RetrievedChunk]:
        weights = self.term_weights(query)
        if not self.index.chunks or not weights:
            return []
        allowed = self._allowed(set(doc_types) if doc_types else None, min_year)
        total_weight = sum(weights.values()) or 1.0
        max_lexical = self.bm25.max_score(weights) or 1.0

        lexical = {i: s for i, s in self.bm25.scores(weights).items() if allowed[i] and s > 0}
        rankings = [sorted(lexical, key=lexical.__getitem__, reverse=True)[:candidates]]

        similarities: list[float] | None = None
        if self.dense is not None:
            similarities = self.dense.similarities(query)
            order = sorted(
                (i for i in range(len(similarities)) if allowed[i]),
                key=similarities.__getitem__,
                reverse=True,
            )
            rankings.append(order[:candidates])

        fused: dict[int, float] = defaultdict(float)
        for ranking in rankings:
            for rank, position in enumerate(ranking, start=1):
                fused[position] += 1.0 / (self.rrf_k + rank)

        results: list[RetrievedChunk] = []
        per_document: Counter[str] = Counter()
        for position in sorted(fused, key=fused.__getitem__, reverse=True):
            chunk = self.index.chunks[position]
            if per_document[chunk.doc_id] >= max_per_document:
                continue
            per_document[chunk.doc_id] += 1
            matched = [term for term in weights if term in self._token_sets[position]]
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    document=self.index.documents[chunk.doc_id],
                    score=fused[position],
                    lexical_relevance=min(1.0, lexical.get(position, 0.0) / max_lexical),
                    query_coverage=sum(weights[t] for t in matched) / total_weight,
                    matched_terms=matched,
                    dense_similarity=similarities[position] if similarities is not None else None,
                )
            )
            if len(results) >= top_k:
                break
        return results
