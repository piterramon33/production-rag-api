"""The question-answering pipeline: retrieve, gate, generate, validate citations, score."""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

from . import confidence as scoring
from .embeddings import Embedder, FastEmbedEmbedder
from .events import PipelineObserver
from .generation import ClaudeGenerator, ExtractiveGenerator, GenerationError, Generator
from .index import CorpusIndex
from .models import Answer, Citation, DocType, GenerationResult, RetrievedChunk, Statement
from .retrieval import HybridRetriever
from .text import label_terms, tokenize

if TYPE_CHECKING:
    from .store import Store

NO_EVIDENCE = (
    "The indexed sources do not contain enough evidence to answer this question. "
    "The closest passages are listed for reference only."
)


# Bump when retrieval or answer selection changes, so answers cached by an older version
# are not served after a deploy. The index fingerprint only tracks the documents.
ANSWER_LOGIC_VERSION = "9"


def index_fingerprint(index: CorpusIndex) -> str:
    """A short hash of every indexed passage. It changes whenever the library changes."""
    digest = hashlib.sha256()
    for chunk in index.chunks:
        digest.update(chunk.chunk_id.encode("utf-8") + b"\x00" + chunk.text.encode("utf-8") + b"\x01")
    return digest.hexdigest()[:16]


class MedicalRAG:
    """Answer clinical questions from an indexed corpus, with citations and confidence.

    The pipeline abstains rather than guesses: if retrieval finds no passage that covers
    enough of the question, or the generator produces no cited statement, the answer is
    marked ``abstained`` and carries no clinical claims.
    """

    def __init__(
        self,
        index: CorpusIndex,
        generator: Generator | None = None,
        *,
        embedder: Embedder | None = None,
        embedding_cache: Path | None = None,
        top_k: int = 6,
        min_query_coverage: float = 0.35,
        min_dense_similarity: float | None = None,
        fallback_to_extractive: bool = True,
        current_year: int | None = None,
    ) -> None:
        self.index = index
        self.retriever = HybridRetriever(index, embedder, embedding_cache)
        self.generator: Generator = generator or ExtractiveGenerator()
        self.top_k = top_k
        self.min_query_coverage = min_query_coverage
        self.min_dense_similarity = min_dense_similarity
        self.fallback_to_extractive = fallback_to_extractive
        self.current_year = current_year
        self.fingerprint = index_fingerprint(index)
        self._embedder_name = getattr(embedder, "name", "none")

    @property
    def cache_namespace(self) -> str:
        """Everything that changes what a question's answer would be, as one string.

        An answer cached under one namespace is never served under another, so
        re-ingesting documents or switching model invalidates the cache by itself.
        """
        generator = self.generator
        parts = [
            f"v{ANSWER_LOGIC_VERSION}",
            self.fingerprint,
            generator.name,
            str(getattr(generator, "model", "")),
            str(getattr(generator, "effort", "")),
            ",".join(getattr(generator, "fallback_models", ())),
            self._embedder_name,
            f"{self.min_query_coverage}:{self.min_dense_similarity}",
        ]
        return "|".join(parts)

    def _has_evidence(self, retrieved: list[RetrievedChunk]) -> bool:
        """Whether any passage covers enough of the question's terms to answer from.

        Dense similarity ranks passages but does not vouch for them on its own: measured
        with bge-small on the bundled corpus, an unanswerable question ("septic shock in
        pregnant women", 0.74) scores as high as an answerable one (0.737), so no
        threshold separates them. Pass ``min_dense_similarity`` only for a model whose
        scores you have checked do separate them.
        """
        floor = self.min_dense_similarity
        return any(
            item.query_coverage >= self.min_query_coverage
            or (floor is not None and (item.dense_similarity or 0.0) >= floor)
            for item in retrieved
        )

    def _abstain(
        self, question: str, retrieved: list[RetrievedChunk], reason: str, generator: str,
        warnings: list[str] | None = None, explanation: str = NO_EVIDENCE,
    ) -> Answer:
        return Answer(
            question=question,
            statements=[Statement(text=explanation)],
            confidence=scoring.insufficient(reason),
            abstained=True,
            generator=generator,
            warnings=warnings or [],
            retrieved=retrieved,
        )

    def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        doc_types: Iterable[DocType] | None = None,
        min_year: int | None = None,
        observer: PipelineObserver | None = None,
    ) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("The question is empty.")

        started = time.perf_counter()
        retrieved = self.retriever.retrieve(
            question, top_k or self.top_k, doc_types=doc_types, min_year=min_year
        )
        weights = self.retriever.term_weights(question)
        # A source that says it does not cover part of the question ("does not cover
        # children") must not answer it, from any of its passages.
        excluded: dict[str, list[str]] = {}
        for item in retrieved:
            terms = self.retriever.excluded_terms(item.document.doc_id, weights)
            if terms:
                excluded[item.document.title] = terms
        considered = retrieved
        if excluded:
            retrieved = [
                item for item in retrieved
                if not self.retriever.excluded_terms(item.document.doc_id, weights)
            ]
        scope_notes = [
            f"{title} states that it does not cover {label_terms(terms, question).replace(', ', ' or ')}."
            for title, terms in excluded.items()
        ]
        incidental = self.retriever.only_incidental_overlap(weights)
        answerable = self._has_evidence(retrieved) and not incidental
        if observer is not None:
            # The trace and the stream show the same passages the answer will carry: the
            # usable ones, or on abstention every passage considered, excluded ones included.
            shown = retrieved if answerable else considered
            observer.retrieved(shown, (time.perf_counter() - started) * 1000.0)
        if not answerable:
            found = {term for item in retrieved for term in item.matched_terms}
            out_of_scope = {term for terms in excluded.values() for term in terms}
            missing = [term for term in weights if term not in found and term not in out_of_scope]
            reason = "No indexed passage covers enough of the question."
            if missing:
                reason += f" Not found in the library: {label_terms(missing, question)}."
            if incidental:
                shared = [term for term in weights if term not in missing]
                reason += (
                    f" The library uses {label_terms(shared, question)} only in passing,"
                    " never as the subject of a document or section."
                )
            explanation = NO_EVIDENCE
            if scope_notes:
                reason += " " + " ".join(scope_notes)
                explanation = " ".join(scope_notes) + " No other indexed source covers this question."
            # The closest passages, excluded ones included, stay listed for reference.
            return self._abstain(
                question, considered, reason, self.generator.name, explanation=explanation
            )

        warnings: list[str] = [f"{note} It was not used for this answer." for note in scope_notes]
        # Generators written before streaming existed take no ``sink``; only pass it on request.
        streaming = {"sink": observer} if observer is not None else {}
        fallback: str | None = None
        started = time.perf_counter()
        try:
            result = self.generator.generate(question, retrieved, weights, **streaming)
        except GenerationError as exc:
            if not self.fallback_to_extractive or isinstance(self.generator, ExtractiveGenerator):
                raise
            warnings.append(f"{exc} Showing verbatim excerpts instead of a synthesized answer.")
            if observer is not None:
                observer.reset(str(exc))
            result = ExtractiveGenerator().generate(question, retrieved, weights, **streaming)
            result.failed_attempts = list(getattr(exc, "failed_attempts", [])) or [str(exc)]
            fallback = "extractive"
        else:
            if result.failed_attempts:
                fallback = f"model:{result.model}"
                warnings.append(
                    f"The primary model was unavailable; this answer comes from the fallback "
                    f"model {result.model}."
                )
        if observer is not None:
            observer.generated(result, (time.perf_counter() - started) * 1000.0, fallback)
        warnings.extend(result.warnings)

        statements, citations, cited = self._resolve_citations(result, retrieved, warnings)
        if result.abstained or not cited:
            explanation = "".join(s.text for s in result.statements).strip() if result.abstained else ""
            reason = (
                "The generator judged the retrieved passages insufficient."
                if result.abstained
                else "The generated answer had no valid citations and was withheld."
            )
            return self._abstain(
                question, retrieved, reason, result.generator, warnings, explanation or NO_EVIDENCE
            )

        # A question about something the library never mentions can still pull sentences
        # that share its topic: "For most adults with type 2 diabetes, aim for an HbA1c below
        # 7%" for "When should cholesterol be checked in type 2 diabetes?". When every quoted
        # sentence shares only words its document's title already states, the answer restates
        # the topic and says nothing about the rest of the question. A section heading the
        # question names still counts ("What glycaemic target suits elderly adults…?" is
        # answered from "Glycaemic Targets"), and a word every document uses counts for nothing.
        unknown = self.retriever.unknown_terms(weights)
        if unknown and self._only_restates_title(result, retrieved, weights):
            reason = (
                f"Not found in the library: {label_terms(unknown, question)}. The passages found"
                " share only the words of their document's title."
            )
            if observer is not None:
                observer.reset(reason)  # the streamed draft is withdrawn
            return self._abstain(question, retrieved, reason, result.generator, warnings)

        # Warn only when a question term appears nowhere in the cited documents. A passage
        # need not repeat a term its own document establishes elsewhere (e.g. in its scope).
        cited_documents = {item.document.doc_id for item in cited}
        uncovered = [
            term
            for term in weights
            if not any(self.retriever.document_mentions(d, term) for d in cited_documents)
        ]
        if uncovered:
            warnings.append(
                f"The cited sources do not mention: {label_terms(uncovered, question)}. "
                "Check that the answer addresses your whole question."
            )
        if any(c.synthetic for c in citations):
            warnings.append(
                "At least one cited source is a synthetic demo document, not real clinical evidence."
            )
        return Answer(
            question=question,
            statements=statements,
            citations=citations,
            confidence=scoring.score_answer(
                statements,
                cited,
                weights,
                extractive=result.generator == ExtractiveGenerator.name,
                current_year=self.current_year,
                question=question,
            ),
            generator=result.generator,
            warnings=warnings,
            retrieved=retrieved,
        )

    def _only_restates_title(
        self, result: GenerationResult, retrieved: list[RetrievedChunk], weights: dict[str, float]
    ) -> bool:
        """Whether every quoted sentence shares with the question only its document's title."""
        by_id = {item.chunk.chunk_id: item for item in retrieved}
        quoted = False
        for statement in result.statements:
            for chunk_id, quotes in statement.quotes.items():
                item = by_id.get(chunk_id)
                if item is None:
                    continue
                title = set(tokenize(item.document.title))
                heading = set(tokenize(item.chunk.section or ""))
                for quote in quotes:
                    quoted = True
                    shared = ((set(tokenize(quote)) | heading) & weights.keys()) - title
                    if any(not self.retriever.in_every_document(term) for term in shared):
                        return False
        return quoted

    @staticmethod
    def _resolve_citations(
        result: GenerationResult, retrieved: list[RetrievedChunk], warnings: list[str]
    ) -> tuple[list[Statement], list[Citation], list[RetrievedChunk]]:
        """Number citations in order of first use, rejecting any chunk that was not retrieved."""
        by_id = {item.chunk.chunk_id: item for item in retrieved}
        citations: dict[str, Citation] = {}
        statements: list[Statement] = []
        for draft in result.statements:
            numbers: list[int] = []
            for chunk_id in draft.chunk_ids:
                item = by_id.get(chunk_id)
                if item is None:
                    warnings.append(f"Dropped a citation to an unknown passage ({chunk_id}).")
                    continue
                if chunk_id not in citations:
                    document = item.document
                    citations[chunk_id] = Citation(
                        number=len(citations) + 1,
                        chunk_id=chunk_id,
                        doc_id=document.doc_id,
                        title=document.title,
                        doc_type=document.doc_type,
                        organization=document.organization,
                        year=document.year,
                        section=item.chunk.section,
                        page=item.chunk.page,
                        url=document.url,
                        evidence_level=document.evidence_level,
                        synthetic=document.synthetic,
                    )
                citation = citations[chunk_id]
                for quote in draft.quotes.get(chunk_id, []):
                    if quote not in citation.quotes:
                        citation.quotes.append(quote)
                if citation.number not in numbers:
                    numbers.append(citation.number)
            statements.append(Statement(text=draft.text, citations=numbers))
        return statements, list(citations.values()), [by_id[c] for c in citations]


def build_embedder(kind: str | None = None) -> Embedder | None:
    """Choose the dense embedder from ``MEDRAG_EMBEDDER``: ``none`` (default) or ``fastembed``."""
    kind = (kind or os.environ.get("MEDRAG_EMBEDDER") or "none").lower()
    if kind in {"none", "off"}:
        return None
    if kind == "fastembed":
        return FastEmbedEmbedder(os.environ.get("MEDRAG_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
    raise ValueError(f"Unknown embedder '{kind}'. Use none or fastembed.")


def open_rag(
    index_path: Path,
    generator: str | None = None,
    *,
    store: "Store | None" = None,
    embedding_cache_ttl: int | None = None,
    **options: int,
) -> MedicalRAG:
    """Load an index from disk and wire up the generator and embedder from the environment.

    With a ``store``, query and passage embeddings are cached in it, so a repeated
    question never pays for the embedding model twice.
    """
    index_path = Path(index_path)
    embedder = build_embedder()
    if embedder is not None and store is not None:
        from .cache import CachedEmbedder

        embedder = CachedEmbedder(embedder, store, ttl=embedding_cache_ttl)
    return MedicalRAG(
        CorpusIndex.load(index_path),
        build_generator(generator),
        embedder=embedder,
        embedding_cache=index_path.with_name("embeddings.bin"),
        **options,
    )


def _fallback_models() -> tuple[str, ...]:
    raw = os.environ.get("MEDRAG_FALLBACK_MODELS", "claude-sonnet-5-5")
    if raw.strip().lower() in {"", "none", "off"}:
        return ()
    return tuple(model.strip() for model in raw.split(",") if model.strip())


def build_generator(kind: str | None = None) -> Generator:
    """Choose the generator: ``extractive``, ``claude``, or ``auto`` (the default).

    ``auto`` uses Claude when an API credential is present in the environment and the
    ``anthropic`` package is installed, and the offline extractive generator otherwise.
    Model, effort, refusal fallbacks, availability fallbacks and the per-model deadline
    are read from ``MEDRAG_MODEL``, ``MEDRAG_EFFORT``, ``MEDRAG_FALLBACKS``,
    ``MEDRAG_FALLBACK_MODELS``, ``MEDRAG_LLM_TIMEOUT`` and ``MEDRAG_LLM_RETRIES``.
    """
    kind = (kind or os.environ.get("MEDRAG_GENERATOR") or "auto").lower()
    if kind not in {"auto", "claude", "extractive"}:
        raise ValueError(f"Unknown generator '{kind}'. Use auto, claude or extractive.")
    has_credential = bool(
        os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
    )
    if kind == "extractive" or (kind == "auto" and not has_credential):
        return ExtractiveGenerator()
    try:
        return ClaudeGenerator(
            model=os.environ.get("MEDRAG_MODEL", "claude-opus-5-5"),
            effort=os.environ.get("MEDRAG_EFFORT", "high"),
            use_fallbacks=os.environ.get("MEDRAG_FALLBACKS", "on").lower() not in {"off", "0", "false"},
            fallback_models=_fallback_models(),
            timeout=float(os.environ.get("MEDRAG_LLM_TIMEOUT", "60")),
            max_retries=int(os.environ.get("MEDRAG_LLM_RETRIES", "1")),
        )
    except GenerationError:
        if kind == "claude":
            raise
        return ExtractiveGenerator()
