"""The serving path: cache, trace, cost and feedback around the pipeline."""

from types import SimpleNamespace

import pytest
from test_generation import FakeClient, api_error, text_block, text_delta

from medrag import ClaudeGenerator, CorpusIndex, GenerationError, MedicalRAG
from medrag.service import FeedbackRequest, QueryRequest, QueryService
from medrag.settings import Settings
from medrag.store import MemoryStore

QUESTION = "Which vasopressor is first-line in septic shock?"


def service_for(rag: MedicalRAG, **overrides) -> QueryService:
    return QueryService(rag, Settings(**overrides), MemoryStore())


def claude_rag(index: CorpusIndex, **client_options) -> tuple[MedicalRAG, FakeClient]:
    usage = SimpleNamespace(input_tokens=1200, output_tokens=80)
    options = {"content": [text_block("Norepinephrine is first-line.", 0)], "usage": usage,
               "events": [text_delta("Norepinephrine "), text_delta("is first-line.")]}
    client = FakeClient(**{**options, **client_options})
    generator = ClaudeGenerator(client=client, fallback_models=["claude-sonnet-5-5"])
    return MedicalRAG(index, generator, current_year=2026), client


def test_repeated_question_is_served_from_cache_without_calling_the_model(index: CorpusIndex):
    rag, client = claude_rag(index)
    service = service_for(rag)

    first = service.answer(QueryRequest(question=QUESTION))
    second = service.answer(QueryRequest(question="  which VASOPRESSOR is first-line in septic shock "))

    assert not first.meta.cached and second.meta.cached
    assert len(client.calls) == 1                       # the model was called once
    assert second.statements == first.statements and second.citations == first.citations
    assert second.question == "which VASOPRESSOR is first-line in septic shock"
    assert first.meta.cost_usd == pytest.approx((1200 * 4.0 + 80 * 20.0) / 1e6)
    assert second.meta.cost_usd == 0.0 and second.meta.usage.total_tokens == 0
    assert first.meta.trace_id != second.meta.trace_id

    # Different filters are a different question.
    third = service.answer(QueryRequest(question=QUESTION, min_year=2020))
    assert not third.meta.cached and len(client.calls) == 2


def test_cache_can_be_switched_off(rag: MedicalRAG):
    service = service_for(rag, cache_enabled=False)
    service.answer(QueryRequest(question=QUESTION))
    assert not service.answer(QueryRequest(question=QUESTION)).meta.cached


def test_trace_shows_passages_prompt_tokens_and_cost(index: CorpusIndex):
    rag, _ = claude_rag(index)
    service = service_for(rag)
    response = service.answer(QueryRequest(question=QUESTION, top_k=4), client="abc123")

    trace = service.traces.get(response.meta.trace_id)
    assert trace.status == "ok" and trace.question == QUESTION and trace.client == "abc123"
    assert trace.params == {"top_k": 4, "doc_types": None, "min_year": None}
    assert [p.chunk_id for p in trace.retrieved] == [r.chunk.chunk_id for r in response.retrieved]
    assert trace.retrieved[0].rank == 1 and "Norepinephrine" in trace.retrieved[0].text
    assert trace.prompt["user"] == f"Clinical question: {QUESTION}"
    assert "source passages" in trace.prompt["system"]
    assert (trace.usage.input_tokens, trace.usage.output_tokens) == (1200, 80)
    assert trace.model == "claude-opus-5-5" and trace.cost_usd == pytest.approx(0.0064)
    assert trace.answer == response.text() and trace.citations == 1
    assert trace.stages.keys() >= {"cache_ms", "retrieval_ms", "generation_ms"}
    assert trace.latency_ms >= trace.stages["generation_ms"]

    (summary,) = service.traces.summaries()
    assert summary["trace_id"] == trace.trace_id and summary["input_tokens"] == 1200
    assert "retrieved" not in summary and "prompt" not in summary


def test_trace_content_can_be_disabled_for_privacy(rag: MedicalRAG):
    service = service_for(rag, trace_content=False)
    response = service.answer(QueryRequest(question=QUESTION))
    trace = service.traces.get(response.meta.trace_id)
    assert trace.question is None and trace.answer is None and trace.prompt is None
    assert all(p.text is None for p in trace.retrieved) and trace.retrieved  # ids kept, text not
    assert len(trace.question_hash) == 16 and service.traces.summaries()[0]["question"] is None


def test_fallback_model_answer_is_flagged_and_not_cached(index: CorpusIndex):
    rag, client = claude_rag(index, errors={"claude-opus-5-5": api_error(500)})
    service = service_for(rag)

    first = service.answer(QueryRequest(question=QUESTION))
    assert first.meta.fallback == "model:claude-sonnet-5-5" and first.generator == "claude"
    assert first.meta.cost_usd == pytest.approx((1200 * 2.0 + 80 * 10.0) / 1e6)  # sonnet prices
    assert any("fallback model claude-sonnet-5-5" in w for w in first.warnings)
    trace = service.traces.get(first.meta.trace_id)
    assert trace.fallback == "model:claude-sonnet-5-5" and "HTTP 500" in trace.failed_attempts[0]

    second = service.answer(QueryRequest(question=QUESTION))
    assert not second.meta.cached  # a degraded answer is retried, not pinned for an hour


def test_total_model_failure_degrades_to_excerpts(index: CorpusIndex):
    rag, client = claude_rag(index, error=api_error(500))
    response = service_for(rag).answer(QueryRequest(question=QUESTION))
    assert response.generator == "extractive" and response.meta.fallback == "extractive"
    assert not response.abstained and "Norepinephrine" in response.text()
    assert response.meta.cost_usd == 0.0 and len(client.calls) == 2  # both models were tried


def test_unrecoverable_failure_is_traced_as_an_error(index: CorpusIndex):
    client = FakeClient(error=api_error(500))
    rag = MedicalRAG(index, ClaudeGenerator(client=client), fallback_to_extractive=False)
    service = service_for(rag)
    with pytest.raises(GenerationError):
        service.answer(QueryRequest(question=QUESTION))

    (summary,) = service.traces.summaries()
    assert summary["status"] == "error" and "HTTP 500" in summary["error"]
    trace = service.traces.get(summary["trace_id"])
    assert trace.retrieved and trace.failed_attempts  # what was retrieved before it failed


def test_feedback_is_stored_against_the_trace(rag: MedicalRAG):
    service = service_for(rag)
    trace_id = service.answer(QueryRequest(question=QUESTION)).meta.trace_id

    assert service.feedback(FeedbackRequest(trace_id=trace_id, rating="down", comment="Too terse"))
    assert service.traces.get(trace_id).feedback["rating"] == "down"
    assert service.feedback(FeedbackRequest(trace_id=trace_id, rating="up"))  # changed their mind
    (latest,) = service.traces.feedback()
    assert latest["rating"] == "up" and latest["trace_id"] == trace_id
    assert not service.feedback(FeedbackRequest(trace_id="0" * 32, rating="up"))


class RecordingExporter:
    def __init__(self):
        self.exported, self.scores = [], []

    def export(self, trace):
        self.exported.append(trace.trace_id)
        return f"lf-{trace.trace_id[:6]}"

    def score(self, langfuse_trace_id, rating, comment):
        self.scores.append((langfuse_trace_id, rating))

    def flush(self):
        pass


def test_traces_and_feedback_are_mirrored_to_the_exporter(rag: MedicalRAG):
    exporter = RecordingExporter()
    service = QueryService(rag, Settings(), MemoryStore(), exporter=exporter)
    trace_id = service.answer(QueryRequest(question=QUESTION)).meta.trace_id
    service.feedback(FeedbackRequest(trace_id=trace_id, rating="up"))
    assert exporter.exported == [trace_id]
    assert exporter.scores == [(f"lf-{trace_id[:6]}", "up")]


def test_a_broken_trace_store_never_fails_the_answer(rag: MedicalRAG):
    class Exploding(RecordingExporter):
        def export(self, trace):
            raise RuntimeError("observability backend is down")

    service = QueryService(rag, Settings(), MemoryStore(), exporter=Exploding())
    assert service.answer(QueryRequest(question=QUESTION)).citations


def test_identical_concurrent_questions_call_the_model_once(index: CorpusIndex):
    import threading

    rag, client = claude_rag(index, events=[text_delta("Norepinephrine ")] * 3, delay=0.1)
    service = service_for(rag)
    results = []

    def ask():
        results.append(service.answer(QueryRequest(question=QUESTION)))

    threads = [threading.Thread(target=ask) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(client.calls) == 1                     # one model call for six askers
    assert sorted(r.meta.cached for r in results) == [False] + [True] * 5
    assert len(service._flights) == 0                 # no per-question lock left behind
