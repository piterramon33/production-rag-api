"""The serving path around the pipeline: cache, trace, cost, feedback.

``QueryService.answer`` is the one place a question is answered for the API. It looks
in the cache, runs the pipeline on a miss, prices the model call, and records a trace
either way. HTTP concerns (auth, rate limits, SSE framing) stay in ``api.py``.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from .cache import AnswerCache, embedding_cache_stats
from .events import PipelineObserver
from .generation import GenerationError
from .models import (
    Answer, DocType, GenerationResult, QueryResponse, ResponseMeta, RetrievedChunk, Usage,
)
from .pipeline import MedicalRAG
from .settings import Settings
from .store import Store
from .tracing import LangfuseExporter, Trace, TracePassage, TraceStore, cost_usd, question_hash

log = logging.getLogger("medrag.service")


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    doc_types: list[DocType] | None = None
    min_year: int | None = Field(default=None, ge=1900, le=2100)


class FeedbackRequest(BaseModel):
    trace_id: str = Field(min_length=8, max_length=64, pattern=r"^[0-9a-f]+$")
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=1000)


class _Recorder(PipelineObserver):
    """Collects what the pipeline did, and forwards live events to the caller's observer."""

    def __init__(self, started: float, downstream: PipelineObserver | None) -> None:
        self._started = started
        self._downstream = downstream
        self.passages: list[RetrievedChunk] = []
        self.retrieval_ms: float | None = None
        self.generation_ms: float | None = None
        self.first_text_ms: float | None = None
        self.result: GenerationResult | None = None
        self.fallback: str | None = None

    def retrieved(self, items: list[RetrievedChunk], elapsed_ms: float) -> None:
        self.passages = items
        self.retrieval_ms = elapsed_ms
        if self._downstream is not None:
            self._downstream.retrieved(items, elapsed_ms)

    def text(self, delta: str) -> None:
        if self.first_text_ms is None:
            self.first_text_ms = (time.perf_counter() - self._started) * 1000.0
        if self._downstream is not None:
            self._downstream.text(delta)

    def reset(self, reason: str) -> None:
        if self._downstream is not None:
            self._downstream.reset(reason)

    def generated(
        self, result: GenerationResult, elapsed_ms: float, fallback: str | None = None
    ) -> None:
        self.result = result
        self.generation_ms = elapsed_ms
        self.fallback = fallback
        if self._downstream is not None:
            self._downstream.generated(result, elapsed_ms, fallback)


class SingleFlight:
    """One computation per key at a time, so identical concurrent misses wait instead of
    each paying for a model call (a cache stampede). In-process: across instances, two
    replicas can still answer the same new question once each.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._keys: dict[str, tuple[threading.Lock, int]] = {}

    def acquire(self, key: str) -> threading.Lock:
        with self._lock:
            lock, users = self._keys.get(key, (threading.Lock(), 0))
            self._keys[key] = (lock, users + 1)
        lock.acquire()
        return lock

    def release(self, key: str, lock: threading.Lock) -> None:
        lock.release()
        with self._lock:
            _, users = self._keys[key]
            if users <= 1:
                del self._keys[key]
            else:
                self._keys[key] = (lock, users - 1)

    def __len__(self) -> int:
        with self._lock:
            return len(self._keys)


def client_fingerprint(identity: str) -> str:
    """A stable, non-reversible label for a client (never store the raw key or address)."""
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]


class QueryService:
    def __init__(
        self,
        rag: MedicalRAG,
        settings: Settings,
        store: Store,
        *,
        exporter: LangfuseExporter | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.rag = rag
        self.settings = settings
        self.store = store
        self.cache = AnswerCache(store, settings.answer_cache_ttl, settings.cache_enabled)
        self.traces = TraceStore(store, settings.trace_retention, settings.trace_max)
        self.exporter = exporter
        self._clock = clock
        self._flights = SingleFlight()

    def answer(
        self,
        request: QueryRequest,
        *,
        route: str = "query",
        client: str | None = None,
        observer: PipelineObserver | None = None,
        abandoned: threading.Event | None = None,
    ) -> QueryResponse:
        """Answer one question. ``abandoned`` is set by a caller that gave up waiting."""
        trace_id = uuid.uuid4().hex
        ts = self._clock()
        started = time.perf_counter()
        recorder = _Recorder(started, observer)
        stages: dict[str, float] = {}
        question = request.question.strip()
        key = self.cache.key(
            self.rag.cache_namespace, question, request.top_k, request.doc_types, request.min_year
        )

        try:
            cached = self.cache.get(key)
            if cached is None and self.cache.enabled:
                # Miss: wait for any identical request already being answered, then look
                # again. Only the first of a burst of identical questions calls the model.
                flight = self._flights.acquire(key)
                try:
                    cached = self.cache.get(key)
                    if cached is None:
                        answer = self._generate(question, request, recorder, key)
                finally:
                    self._flights.release(key, flight)
            elif cached is None:
                answer = self._generate(question, request, recorder, key)
            stages["cache_ms"] = (time.perf_counter() - started) * 1000.0 - (
                recorder.generation_ms or 0.0) - (recorder.retrieval_ms or 0.0)
            if cached is not None:
                # The stored answer carries the first asker's wording; return this one's.
                answer: Answer = cached.model_copy(update={"question": question})
        except ValueError:
            raise  # the caller's mistake, not a service failure: no trace
        except Exception as exc:
            if abandoned is None or not abandoned.is_set():
                self.record_failure(
                    trace_id, request, route=route, client=client, ts=ts,
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    error=f"{type(exc).__name__}: {exc}",
                    failed_attempts=list(getattr(exc, "failed_attempts", [])),
                    passages=recorder.passages,
                )
            raise

        latency_ms = (time.perf_counter() - started) * 1000.0
        if recorder.retrieval_ms is not None:
            stages["retrieval_ms"] = recorder.retrieval_ms
        if recorder.generation_ms is not None:
            stages["generation_ms"] = recorder.generation_ms
        result = recorder.result
        usage = (result.usage if result else None) or Usage()
        model = result.model if result else None
        cost = 0.0 if cached is not None else cost_usd(model, usage, self.settings.prices)
        meta = ResponseMeta(
            trace_id=trace_id, cached=cached is not None, latency_ms=round(latency_ms, 2),
            model=model, usage=usage, cost_usd=cost, fallback=recorder.fallback,
        )
        response = QueryResponse(**answer.model_dump(), meta=meta)

        if abandoned is None or not abandoned.is_set():
            content = self.settings.trace_content
            passages = recorder.passages if cached is None else answer.retrieved
            self._record(Trace(
                trace_id=trace_id, ts=ts, route=route, client=client,
                question=question if content else None,
                question_hash=question_hash(question),
                params=request.model_dump(mode="json", exclude={"question"}),
                cached=cached is not None, latency_ms=latency_ms,
                ttft_ms=recorder.first_text_ms, stages=stages,
                generator=answer.generator, model=model, fallback=recorder.fallback,
                failed_attempts=result.failed_attempts if result else [],
                usage=usage, cost_usd=cost, abstained=answer.abstained,
                confidence=answer.confidence.score, confidence_label=answer.confidence.label,
                citations=len(answer.citations),
                retrieved=[
                    TracePassage.from_retrieved(rank, item, content)
                    for rank, item in enumerate(passages, start=1)
                ],
                prompt=(result.prompt if result else None) if content else None,
                answer=answer.text() if content else None,
                warnings=answer.warnings,
            ))
        return response

    def _generate(
        self, question: str, request: QueryRequest, recorder: _Recorder, key: str
    ) -> Answer:
        answer = self.rag.ask(
            question, top_k=request.top_k, doc_types=request.doc_types,
            min_year=request.min_year, observer=recorder,
        )
        # A degraded answer (model down, excerpts returned) must not be pinned in the
        # cache for an hour: the next asker should get a fresh attempt.
        if recorder.fallback is None:
            self.cache.set(key, answer)
        return answer

    def record_failure(
        self,
        trace_id: str,
        request: QueryRequest,
        *,
        route: str,
        client: str | None,
        ts: float,
        latency_ms: float,
        error: str,
        failed_attempts: list[str] | None = None,
        passages: list[RetrievedChunk] | None = None,
    ) -> None:
        content = self.settings.trace_content
        question = request.question.strip()
        self._record(Trace(
            trace_id=trace_id, ts=ts, route=route, client=client, status="error", error=error,
            question=question if content else None, question_hash=question_hash(question),
            params=request.model_dump(mode="json", exclude={"question"}),
            latency_ms=latency_ms, failed_attempts=failed_attempts or [],
            retrieved=[
                TracePassage.from_retrieved(rank, item, content)
                for rank, item in enumerate(passages or [], start=1)
            ],
        ))

    def _record(self, trace: Trace) -> None:
        """Persist a trace. Observability must never fail the request it describes."""
        try:
            if self.exporter is not None:
                trace.langfuse_trace_id = self.exporter.export(trace)
            self.traces.record(trace)
        except Exception as exc:
            log.warning("could not record trace %s: %s: %s",
                        trace.trace_id, type(exc).__name__, exc)
        log.info(
            "answer", extra={"medrag": {
                "trace_id": trace.trace_id, "route": trace.route, "status": trace.status,
                "cached": trace.cached, "latency_ms": round(trace.latency_ms, 1),
                "generator": trace.generator, "model": trace.model, "fallback": trace.fallback,
                "input_tokens": trace.usage.input_tokens, "output_tokens": trace.usage.output_tokens,
                "cost_usd": trace.cost_usd, "abstained": trace.abstained, "error": trace.error,
            }},
        )

    def feedback(self, request: FeedbackRequest) -> bool:
        """Store a thumbs-up or thumbs-down for an answer. False if the trace is unknown."""
        trace = self.traces.add_feedback(
            request.trace_id, request.rating, request.comment, self._clock()
        )
        if trace is None:
            return False
        if self.exporter is not None and trace.langfuse_trace_id:
            self.exporter.score(trace.langfuse_trace_id, request.rating, request.comment)
        log.info("feedback", extra={"medrag": {
            "trace_id": request.trace_id, "rating": request.rating,
            "has_comment": bool(request.comment),
        }})
        return True

    def embedding_cache(self) -> dict[str, Any]:
        return embedding_cache_stats(self.store)


__all__ = [
    "FeedbackRequest", "GenerationError", "QueryRequest", "QueryService", "client_fingerprint",
]
