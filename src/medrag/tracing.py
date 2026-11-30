"""Per-answer traces: what was retrieved, what the model was sent, what it cost.

Every answer gets a ``Trace``. Traces are always kept locally (in the store) so the
dashboard and ``GET /traces/{id}`` work with no external account. When Langfuse
credentials are present each trace is also exported there.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any

from pydantic import BaseModel, Field

from .cache import normalize_question
from .models import RetrievedChunk, Usage
from .store import Store

log = logging.getLogger("medrag.tracing")

# USD per million tokens. Snapshot taken 2026-11 from Anthropic's published first-party
# rates; override per model with MEDRAG_PRICES when they change or for other platforms.
PRICE_TABLE: dict[str, dict[str, float]] = {
    "claude-fable-5-2": {"input": 8.00, "output": 40.00, "cache_read": 0.20},
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20},
    "claude-opus-5": {"input": 5.00, "output": 25.00},
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10},
    "claude-sonnet-5": {"input": 2.00, "output": 10.00},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50},
}


def cost_usd(
    model: str | None, usage: Usage | None, overrides: dict[str, Any] | None = None
) -> float | None:
    """Cost of one model call. ``None`` when the model has no known price (not zero)."""
    if usage is None or usage.total_tokens == 0:
        return 0.0
    price = {**PRICE_TABLE.get(model or "", {}), **((overrides or {}).get(model or "") or {})}
    if "input" not in price or "output" not in price:
        return None
    cache_read = price.get("cache_read", price["input"] * 0.1)
    cache_write = price.get("cache_write", price["input"] * 1.25)
    total = (
        usage.input_tokens * price["input"]
        + usage.output_tokens * price["output"]
        + usage.cache_read_input_tokens * cache_read
        + usage.cache_creation_input_tokens * cache_write
    )
    return total / 1_000_000


def question_hash(question: str) -> str:
    return hashlib.sha256(normalize_question(question).encode("utf-8")).hexdigest()[:16]


class TracePassage(BaseModel):
    rank: int
    chunk_id: str
    doc_id: str
    title: str
    section: str | None = None
    score: float
    query_coverage: float
    dense_similarity: float | None = None
    text: str | None = None

    @classmethod
    def from_retrieved(cls, rank: int, item: RetrievedChunk, with_text: bool) -> "TracePassage":
        return cls(
            rank=rank,
            chunk_id=item.chunk.chunk_id,
            doc_id=item.document.doc_id,
            title=item.document.title,
            section=item.chunk.section,
            score=item.score,
            query_coverage=item.query_coverage,
            dense_similarity=item.dense_similarity,
            text=item.chunk.text if with_text else None,
        )


class Trace(BaseModel):
    trace_id: str
    ts: float
    route: str
    status: str = "ok"                      # ok | error
    error: str | None = None
    question: str | None = None             # None when MEDRAG_TRACE_CONTENT is off
    question_hash: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    client: str | None = None               # hashed client identity, never the raw key or IP
    cached: bool = False
    latency_ms: float = 0.0
    ttft_ms: float | None = None            # time to first streamed text
    stages: dict[str, float] = Field(default_factory=dict)
    generator: str | None = None
    model: str | None = None
    fallback: str | None = None
    failed_attempts: list[str] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    cost_usd: float | None = 0.0
    abstained: bool | None = None
    confidence: float | None = None
    confidence_label: str | None = None
    citations: int = 0
    retrieved: list[TracePassage] = Field(default_factory=list)
    prompt: dict[str, Any] | None = None
    answer: str | None = None
    warnings: list[str] = Field(default_factory=list)
    langfuse_trace_id: str | None = None
    feedback: dict[str, Any] | None = None

    def summary(self) -> dict[str, Any]:
        """The small record the dashboard aggregates. No passages, prompt or answer."""
        question = self.question
        if question and len(question) > 140:
            question = question[:137] + "..."
        return {
            "trace_id": self.trace_id,
            "ts": self.ts,
            "route": self.route,
            "status": self.status,
            "error": self.error,
            "question": question,
            "cached": self.cached,
            "latency_ms": round(self.latency_ms, 2),
            "ttft_ms": None if self.ttft_ms is None else round(self.ttft_ms, 2),
            "generator": self.generator,
            "model": self.model,
            "fallback": self.fallback,
            "input_tokens": self.usage.input_tokens + self.usage.cache_read_input_tokens
            + self.usage.cache_creation_input_tokens,
            "output_tokens": self.usage.output_tokens,
            "cost_usd": self.cost_usd,
            "abstained": self.abstained,
            "confidence": self.confidence,
            "citations": self.citations,
        }


class TraceStore:
    """Traces and feedback, kept in the shared store with a retention period."""

    def __init__(self, store: Store, retention: int = 7 * 86400, max_items: int = 5000) -> None:
        self._store = store
        self._retention = retention
        self._max = max_items

    def record(self, trace: Trace) -> None:
        self._store.set(
            f"trace:{trace.trace_id}", trace.model_dump_json().encode("utf-8"), self._retention
        )
        self._store.push("traces", json.dumps(trace.summary()).encode("utf-8"), self._max)

    def get(self, trace_id: str) -> Trace | None:
        raw = self._store.get(f"trace:{trace_id}")
        if raw is None:
            return None
        trace = Trace.model_validate_json(raw)
        feedback = self._store.get(f"feedback:{trace_id}")
        if feedback is not None:
            trace.feedback = json.loads(feedback)
        return trace

    def summaries(self, since: float | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        """Trace summaries, newest first."""
        rows: list[dict[str, Any]] = []
        for raw in self._store.range("traces", 0, (limit - 1) if limit else -1):
            row = json.loads(raw)
            if since is not None and row["ts"] < since:
                break  # the list is newest first, so everything after is older still
            rows.append(row)
        return rows

    def add_feedback(self, trace_id: str, rating: str, comment: str | None, ts: float) -> Trace | None:
        """Attach a rating to a trace. Returns the trace, or None if it does not exist."""
        trace = self.get(trace_id)
        if trace is None:
            return None
        entry = {"trace_id": trace_id, "rating": rating, "comment": comment, "ts": ts}
        replaced = trace.feedback is not None
        self._store.set(f"feedback:{trace_id}", json.dumps(entry).encode("utf-8"), self._retention)
        # A changed rating appends a correcting entry; readers keep the newest per trace.
        entry["replaces"] = replaced
        self._store.push("feedback", json.dumps(entry).encode("utf-8"), self._max)
        trace.feedback = entry
        return trace

    def feedback(self, since: float | None = None) -> list[dict[str, Any]]:
        """The latest rating per trace, newest first."""
        seen: set[str] = set()
        rows: list[dict[str, Any]] = []
        for raw in self._store.range("feedback"):
            row = json.loads(raw)
            if row["trace_id"] in seen:
                continue
            seen.add(row["trace_id"])
            if since is None or row["ts"] >= since:
                rows.append(row)
        return rows


class LangfuseExporter:
    """Mirror traces and feedback to Langfuse. Never raises into a request."""

    def __init__(self, client: Any = None) -> None:
        if client is None:
            from langfuse import get_client

            client = get_client()
        self._client = client

    @classmethod
    def from_env(cls) -> "LangfuseExporter | None":
        if not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
            return None
        try:
            return cls()
        except Exception as exc:  # missing package or bad configuration
            log.warning("Langfuse export disabled: %s: %s", type(exc).__name__, exc)
            return None

    def export(self, trace: Trace) -> str | None:
        """Send one trace. Returns the Langfuse trace id, used later to attach feedback."""
        try:
            client = self._client
            metadata = {
                "medrag_trace_id": trace.trace_id,
                "route": trace.route,
                "cached": trace.cached,
                "status": trace.status,
                "latency_ms": trace.latency_ms,
                "ttft_ms": trace.ttft_ms,
                "stages_ms": trace.stages,
                "fallback": trace.fallback,
                "failed_attempts": trace.failed_attempts,
                "confidence": trace.confidence,
                "abstained": trace.abstained,
            }
            with client.start_as_current_observation(
                as_type="span", name="rag-query", input=trace.question, output=trace.answer,
                metadata=metadata, level="ERROR" if trace.status == "error" else "DEFAULT",
                status_message=trace.error,
            ):
                langfuse_id = client.get_current_trace_id()
                with client.start_as_current_observation(
                    as_type="span", name="retrieval", input=trace.question,
                    output=[p.model_dump() for p in trace.retrieved],
                    metadata={"ms": trace.stages.get("retrieval_ms")},
                ):
                    pass
                if trace.model and not trace.cached:
                    with client.start_as_current_observation(
                        as_type="generation", name="generation", model=trace.model,
                        input=trace.prompt, output=trace.answer,
                        usage_details={
                            "input": trace.usage.input_tokens,
                            "output": trace.usage.output_tokens,
                            "cache_read_input_tokens": trace.usage.cache_read_input_tokens,
                            "cache_creation_input_tokens": trace.usage.cache_creation_input_tokens,
                        },
                        cost_details=(
                            {"total": trace.cost_usd} if trace.cost_usd is not None else None
                        ),
                        metadata={"ms": trace.stages.get("generation_ms")},
                    ):
                        pass
            return langfuse_id
        except Exception as exc:
            log.warning("Langfuse export failed: %s: %s", type(exc).__name__, exc)
            return None

    def score(self, langfuse_trace_id: str, rating: str, comment: str | None) -> None:
        try:
            self._client.create_score(
                name="user_feedback", value=1.0 if rating == "up" else 0.0,
                data_type="NUMERIC", trace_id=langfuse_trace_id, comment=comment,
            )
        except Exception as exc:
            log.warning("Langfuse score failed: %s: %s", type(exc).__name__, exc)

    def flush(self) -> None:
        try:
            self._client.flush()
        except Exception:
            pass
