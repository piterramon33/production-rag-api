"""Hybrid retrieval: BM25 always, dense embeddings when configured, fused by reciprocal rank."""

from __future__ import annotations

import hashlib
import json
import math
import re
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterable
from operator import mul
from pathlib import Path

from .embeddings import Embedder
from .index import CorpusIndex
from .models import DocType, RetrievedChunk
from .text import abbreviations_in, passage_sentences, query_terms, split_sentences, tokenize


# Statements of scope: "It does not cover children or pregnancy", "This protocol does not
# apply to ...". Only that wording counts. Content statements such as "First-line treatment
# does not include beta blockers", "This drug is not intended for use in children" or a
# study's "patients over 80 were excluded" answer questions and must not hide the source.
_EXCLUSION_RE = re.compile(r"\b(?:does|do) not (?:cover|apply to)\b", re.IGNORECASE)
# The excluded list ends at the first clause boundary: "does not cover children, which ..."
_CLAUSE_END_RE = re.compile(r"[,;:(]|\b(?:which|who|because|unless|except|but|as)\b", re.IGNORECASE)


def _scope_exclusions(index: CorpusIndex) -> dict[str, frozenset[str]]:
    """Per document, the terms it says it does not cover and never discusses otherwise.

    A term counts only if it appears nowhere else in the document, title and headings
    included, so "does not cover type 1 diabetes" in a type 2 guideline excludes "1"
    at most, never "diabetes".
    """
    named: dict[str, set[str]] = defaultdict(set)
    elsewhere: dict[str, set[str]] = defaultdict(set)
    for doc_id, document in index.documents.items():
        elsewhere[doc_id].update(tokenize(document.title))
    for chunk in index.chunks:
        elsewhere[chunk.doc_id].update(tokenize(chunk.section or ""))
        for sentence in split_sentences(chunk.text):
            match = _EXCLUSION_RE.search(sentence)
            if match is None:
                elsewhere[chunk.doc_id].update(tokenize(sentence))
                continue
            clause = sentence[match.end():]
            end = _CLAUSE_END_RE.search(clause)
            elsewhere[chunk.doc_id].update(tokenize(sentence[: match.start()]))
            elsewhere[chunk.doc_id].update(tokenize(clause[end.start():] if end else ""))
            named[chunk.doc_id].update(tokenize(clause[: end.start()] if end else clause))
    return {
        doc_id: frozenset(terms - elsewhere[doc_id])
        for doc_id, terms in named.items()
        if terms - elsewhere[doc_id]
    }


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
        self._headings: list[frozenset[str]] = []
        self._title_terms: set[str] = set()
        self._topic_terms: set[str] = set()
        self._sentences: list[list[frozenset[str]]] = []
        token_lists: list[list[str]] = []
        document_terms: dict[str, set[str]] = defaultdict(set)
        for chunk in index.chunks:
            document = index.documents[chunk.doc_id]
            title = tokenize(document.title)
            self._title_terms.update(title)
            heading = tokenize(chunk.section or "") + title
            tokens = tokenize(chunk.text) + heading
            token_lists.append(tokens)
            self._headings.append(frozenset(heading))
            self._topic_terms.update(heading)
            self._sentences.append(
                [frozenset(tokenize(sentence)) for sentence in passage_sentences(chunk.text)]
            )
            self._token_sets.append(frozenset(tokens))
            document_terms[chunk.doc_id].update(tokens)
        self._excluded = _scope_exclusions(index)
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

    def stray_terms(self, weights: Iterable[str]) -> frozenset[str]:
        """Question terms the library only uses when talking about something else.

        "How is sepsis recognised?" shares "recognise" with one sentence, about treating
        hypoglycaemia. A rare word carries the most weight, so that single off-topic match
        would decide which passage answers. A term counts only if, somewhere in the
        library, it is used together with another term of the question: in the same or an
        adjacent sentence, the section heading or the document title. A term that titles a
        document always counts, because the library is about it. If no term passes, the
        question has no better reading and every term counts.
        """
        known = {term for term in weights if self._document_frequency.get(term)}
        stray = {
            term
            for term in known
            if len(known) > 1
            and term not in self._title_terms
            and not any(
                self._used_with(position, term, known - {term})
                for position, _ in self.bm25.postings.get(term, ())
            )
        }
        return frozenset() if stray == known else frozenset(stray)

    def only_incidental_overlap(self, weights: Iterable[str]) -> bool:
        """Whether the library shares only passing words with a question about something else.

        "How is malaria recognised?" shares "recognise" with one diabetes sentence, and the
        library never mentions malaria. Coverage alone did not catch it: that one shared word
        was enough to answer. The tell is that no shared word names a document or a section,
        so nothing in the library is about any part of the question, while part of it is
        unknown.
        """
        terms = list(weights)
        known = [term for term in terms if self._document_frequency.get(term)]
        unknown = len(known) < len(terms)
        return bool(known) and unknown and not any(self._names_a_topic(t) for t in known)

    def unknown_terms(self, weights: Iterable[str]) -> list[str]:
        """Question terms that no indexed document uses."""
        return [term for term in weights if not self._document_frequency.get(term)]

    def in_every_document(self, term: str) -> bool:
        """Whether every indexed document uses a term, so it tells none of them apart."""
        documents = len(self.index.documents)
        return documents >= 2 and self._document_frequency.get(term, 0) >= documents

    def _names_a_topic(self, term: str) -> bool:
        """Whether a term heads a section or titles a document, and so says what one is about.

        A word in every document says nothing about which one a question is for: every
        guideline here has a "treatment" section, so "How soon should cholesterol be checked
        after changing treatment?" is no more about this library than about any other. With
        a single document there is nothing to tell apart, and its headings still count.
        """
        if term not in self._topic_terms:
            return False
        documents = len(self.index.documents)
        return documents < 2 or self._document_frequency.get(term, 0) < documents

    def _used_with(self, position: int, term: str, others: set[str]) -> bool:
        heading = self._headings[position]
        if term in heading:
            return bool(others & self._token_sets[position])
        sentences = self._sentences[position]
        return any(
            others & heading.union(*sentences[max(0, n - 1) : n + 2])
            for n, sentence in enumerate(sentences)
            if term in sentence
        )

    def document_mentions(self, doc_id: str, term: str) -> bool:
        """Whether a document discusses a (normalized) term, beyond saying it excludes it."""
        return term in self._document_terms.get(doc_id, ()) and not self.excludes(doc_id, term)

    def excludes(self, doc_id: str, term: str) -> bool:
        """Whether the document states it does not cover this term ("does not cover children")."""
        return term in self._excluded.get(doc_id, ())

    def excluded_terms(self, doc_id: str, terms: Iterable[str]) -> list[str]:
        """The given terms that this document says are outside its scope."""
        excluded = self._excluded.get(doc_id, frozenset())
        return [term for term in terms if term in excluded]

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
        # Stray terms still count against coverage, like words the library never uses.
        stray = self.stray_terms(weights)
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
            matched = [
                term
                for term in weights
                if term in self._token_sets[position] and term not in stray
            ]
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
