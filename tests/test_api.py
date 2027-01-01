"""The HTTP surface: streaming, caching headers, limits, auth, timeouts, admin endpoints."""

import json
import time

import pytest
from fastapi.testclient import TestClient

from medrag import CorpusIndex, GenerationError, MedicalRAG
from medrag.api import create_app
from medrag.cli import main
from medrag.settings import Settings
from medrag.store import MemoryStore

QUESTION = "First-line vasopressor in septic shock?"


@pytest.fixture()
def make_client(rag: MedicalRAG, tmp_path):
    def build(rag_override: MedicalRAG | None = None, **settings) -> TestClient:
        # Never read a report a local `medrag eval` left in the working directory.
        options = {"alert_interval": 0, "eval_report_path": tmp_path / "eval_report.json", **settings}
        return TestClient(create_app(rag_override or rag, Settings(**options), MemoryStore()))
    return build


@pytest.fixture()
def client(make_client) -> TestClient:
    return make_client()


def sse_events(response) -> list[tuple[str, dict]]:
    events = []
    for block in response.text.split("\n\n"):
        lines = [line for line in block.splitlines() if not line.startswith(":")]
        if not lines:
            continue
        name = next(line[7:] for line in lines if line.startswith("event: "))
        data = next(line[6:] for line in lines if line.startswith("data: "))
        events.append((name, json.loads(data)))
    return events


class Scripted:
    """A model stand-in: sleeps, fails or answers, as the test asks."""

    name = "claude"

    def __init__(self, delay=0.0, error=None):
        self.delay, self.error = delay, error

    def generate(self, question, retrieved, term_weights=None, sink=None):
        from medrag.models import DraftStatement, GenerationResult

        time.sleep(self.delay)
        if self.error:
            raise self.error
        text = "Norepinephrine is first-line."
        if sink is not None:
            sink.text(text)
        return GenerationResult(
            statements=[DraftStatement(text=text, chunk_ids=[retrieved[0].chunk.chunk_id])],
            generator=self.name,
        )


def test_health_reports_index_store_and_cache(client: TestClient):
    assert client.get("/healthz").json() == {"status": "ok"}
    health = client.get("/health").json()
    assert health == {"status": "ok", "version": "0.2.1", "documents": 5,
                      "chunks": health["chunks"], "generator": "extractive", "model": None,
                      "store": "memory", "store_ok": True, "cache": True}
    documents = client.get("/documents").json()
    assert len(documents) == 5 and all(d["synthetic"] for d in documents)


def test_query_returns_a_cited_answer_with_serving_metadata(client: TestClient):
    response = client.post("/query", json={"question": QUESTION})
    assert response.status_code == 200
    body = response.json()
    assert not body["abstained"] and body["citations"][0]["doc_type"] == "protocol"
    assert body["confidence"]["label"] in {"moderate", "low", "very_low"} and body["disclaimer"]
    meta = body["meta"]
    assert meta["cached"] is False and meta["cost_usd"] == 0.0 and meta["latency_ms"] > 0
    assert response.headers["X-Trace-Id"] == meta["trace_id"]
    assert response.headers["X-Cache"] == "MISS"
    assert response.headers["X-RateLimit-Remaining"] == "29"
    assert response.headers["X-Content-Type-Options"] == "nosniff"

    again = client.post("/query", json={"question": QUESTION.lower()})
    assert again.headers["X-Cache"] == "HIT" and again.json()["meta"]["cached"] is True
    assert again.json()["statements"] == body["statements"]


def test_query_filters_and_validation(client: TestClient):
    body = client.post(
        "/query",
        json={"question": "antibiotics in septic shock", "doc_types": ["research_paper"]},
    ).json()
    assert {c["doc_type"] for c in body["citations"]} == {"research_paper"}

    assert client.post("/query", json={"question": "a"}).status_code == 422
    assert client.post("/query", json={"question": "sepsis", "top_k": 0}).status_code == 422
    assert client.post("/query", json={"question": "sepsis", "doc_types": ["blog"]}).status_code == 422
    assert client.post("/query", json={"question": "      "}).status_code == 422


def test_stream_sends_sources_then_draft_then_the_checked_answer(client: TestClient):
    response = client.post("/query/stream", json={"question": QUESTION})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    events = sse_events(response)
    names = [name for name, _ in events]

    assert names[0] == "sources" and names[-2:] == ["answer", "done"]
    assert "delta" in names and names.index("sources") < names.index("delta")
    assert events[0][1]["passages"][0]["title"].startswith("Adult Sepsis")
    answer = dict(events)["answer"]
    draft = "".join(data["text"] for name, data in events if name == "delta")
    assert draft == "".join(s["text"] for s in answer["statements"])
    assert answer["citations"] and answer["meta"]["trace_id"]

    # The same question again is served from cache: no drafting, just the answer.
    cached = sse_events(client.post("/query/stream", json={"question": QUESTION}))
    assert [name for name, _ in cached] == ["answer", "done"]
    assert cached[0][1]["meta"]["cached"] is True

    trace = client.get(f"/traces/{answer['meta']['trace_id']}").json()
    assert trace["route"] == "stream" and trace["ttft_ms"] is not None


def test_stream_reports_model_failure_as_an_error_event(index: CorpusIndex, make_client):
    failing = MedicalRAG(index, Scripted(error=GenerationError("Claude API error (HTTP 500).")),
                         fallback_to_extractive=False)
    events = sse_events(make_client(failing).post("/query/stream", json={"question": QUESTION}))
    assert events[-2] == ("error", {"status": 502, "detail": "Claude API error (HTTP 500)."})
    assert events[-1][0] == "done"


def test_stream_retracts_the_draft_when_the_model_fails_midway(index: CorpusIndex, make_client):
    class DiesMidAnswer(Scripted):
        def generate(self, question, retrieved, term_weights=None, sink=None):
            sink.text("Half an ans")
            raise GenerationError("Could not reach the Claude API.")

    events = sse_events(make_client(MedicalRAG(index, DiesMidAnswer())).post(
        "/query/stream", json={"question": QUESTION}))
    names = [name for name, _ in events]
    assert names.index("reset") > names.index("delta")          # the half answer is withdrawn
    answer = dict(events)["answer"]
    assert answer["generator"] == "extractive" and answer["meta"]["fallback"] == "extractive"
    assert "Half an ans" not in "".join(s["text"] for s in answer["statements"])


def test_stream_retracts_the_draft_when_the_answer_only_restates_the_title(client: TestClient):
    events = sse_events(client.post(
        "/query/stream", json={"question": "When should cholesterol be checked in type 2 diabetes?"}))
    names = [name for name, _ in events]
    assert "delta" in names and names.index("reset") > names.index("delta")
    assert dict(events)["answer"]["abstained"] is True


def test_model_failure_without_fallback_is_a_502(index: CorpusIndex, make_client):
    failing = MedicalRAG(index, Scripted(error=GenerationError("Claude API error (HTTP 500).")),
                         fallback_to_extractive=False)
    client = make_client(failing)
    response = client.post("/query", json={"question": QUESTION})
    assert response.status_code == 502 and "HTTP 500" in response.json()["detail"]
    assert client.get("/metrics/summary").json()["current"]["errors"] == 1


def test_slow_answer_times_out_with_504_and_is_counted_as_an_error(index: CorpusIndex, make_client):
    slow = make_client(MedicalRAG(index, Scripted(delay=1.0)), request_timeout=0.2)
    # Entering the client keeps one event loop for all requests, as a real server does.
    # (Without it the test client closes its loop per request and waits for worker threads.)
    with slow as client:
        started = time.perf_counter()
        response = client.post("/query", json={"question": QUESTION})
        assert response.status_code == 504 and time.perf_counter() - started < 0.9

        stream = sse_events(
            client.post("/query/stream", json={"question": "Target MAP in septic shock?"}))
        assert ("error", {"status": 504, "detail": "The answer took too long. Try again."}) in stream

        time.sleep(1.2)  # let the abandoned workers finish: they must not add a second trace
        traces = client.get("/traces").json()
        assert [t["status"] for t in traces] == ["error", "error"]
        assert all("Timeout" in t["error"] for t in traces)


def test_rate_limit_returns_429_with_retry_after(make_client):
    client = make_client(rate_limit_per_minute=2)
    assert client.post("/query", json={"question": QUESTION}).status_code == 200
    assert client.post("/query/stream", json={"question": QUESTION}).status_code == 200
    blocked = client.post("/query", json={"question": QUESTION})
    assert blocked.status_code == 429 and int(blocked.headers["Retry-After"]) >= 1
    assert "Rate limit of 2" in blocked.json()["detail"]
    assert client.post("/query/stream", json={"question": QUESTION}).status_code == 429
    assert client.get("/health").status_code == 200           # health checks are never limited
    assert client.get("/metrics/summary").json()["rate_limited_total"] == 2


def test_rate_limit_is_per_client_behind_a_proxy(make_client):
    client = make_client(rate_limit_per_minute=1, proxy_hops=1)
    ask = lambda forwarded: client.post(  # noqa: E731
        "/query", json={"question": QUESTION}, headers={"X-Forwarded-For": forwarded})
    assert ask("203.0.113.7").status_code == 200
    assert ask("203.0.113.8").status_code == 200              # a different client
    # The rightmost hop is the one the trusted proxy wrote; a forged prefix changes nothing.
    assert ask("10.9.9.9, 203.0.113.7").status_code == 429


def test_api_keys_protect_the_query_endpoints(make_client):
    client = make_client(api_keys=frozenset({"secret-key"}))
    assert client.post("/query", json={"question": QUESTION}).status_code == 401
    assert client.post("/query/stream", json={"question": QUESTION}).status_code == 401
    assert client.get("/documents").status_code == 401
    assert client.post("/query", json={"question": QUESTION},
                       headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/query", json={"question": QUESTION},
                       headers={"X-API-Key": "secret-key"}).status_code == 200
    assert client.post("/query", json={"question": QUESTION},
                       headers={"Authorization": "Bearer secret-key"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_admin_endpoints_need_the_token_and_are_closed_in_production_without_one(make_client):
    locked = make_client(env="production")
    for path in ("/traces", "/metrics/summary", "/metrics", "/alerts"):
        assert locked.get(path).status_code == 503, path
    assert locked.post("/query", json={"question": QUESTION}).status_code == 200

    client = make_client(env="production", admin_token="admin-secret")
    assert client.get("/traces").status_code == 401
    assert client.get("/traces", headers={"Authorization": "Bearer nope"}).status_code == 401
    auth = {"Authorization": "Bearer admin-secret"}
    assert client.get("/traces", headers=auth).status_code == 200
    assert client.get("/metrics", headers=auth).status_code == 200
    assert client.get("/dashboard").status_code == 200       # the page itself holds no data


def test_feedback_buttons_are_logged_and_counted(client: TestClient):
    trace_id = client.post("/query", json={"question": QUESTION}).json()["meta"]["trace_id"]

    assert client.post("/feedback", json={"trace_id": trace_id, "rating": "down",
                                          "comment": "Missing the dose."}).json() == {"status": "recorded"}
    assert client.get(f"/traces/{trace_id}").json()["feedback"]["comment"] == "Missing the dose."
    feedback = client.get("/metrics/summary").json()["current"]["feedback"]
    assert feedback == {"up": 0, "down": 1, "positive_rate": 0.0}

    assert client.post("/feedback", json={"trace_id": "f" * 32, "rating": "up"}).status_code == 404
    assert client.post("/feedback", json={"trace_id": trace_id, "rating": "meh"}).status_code == 422
    assert client.post("/feedback", json={"trace_id": "../etc", "rating": "up"}).status_code == 422


def test_trace_endpoint_shows_chunks_prompt_and_tokens(client: TestClient):
    trace_id = client.post("/query", json={"question": QUESTION}).json()["meta"]["trace_id"]
    trace = client.get(f"/traces/{trace_id}").json()
    assert trace["question"] == QUESTION and trace["status"] == "ok"
    assert trace["retrieved"][0]["text"] and trace["retrieved"][0]["rank"] == 1
    assert trace["usage"] == {"input_tokens": 0, "output_tokens": 0,
                              "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    assert trace["prompt"] is None                          # extractive mode sends no prompt
    assert set(trace["stages"]) >= {"cache_ms", "retrieval_ms", "generation_ms"}
    assert client.get("/traces/" + "0" * 32).status_code == 404
    assert client.get("/traces/not-a-trace").status_code == 404
    (listed,) = client.get("/traces").json()
    assert listed["trace_id"] == trace_id and "retrieved" not in listed


def test_metrics_summary_and_prometheus(client: TestClient):
    for question in (QUESTION, QUESTION, "How should malaria in pregnancy be treated?"):
        client.post("/query", json={"question": question})
    summary = client.get("/metrics/summary?window_minutes=5").json()
    current = summary["current"]
    assert current["requests"] == 3 and current["errors"] == 0 and current["cache_hits"] == 1
    assert current["cache_hit_rate"] == pytest.approx(1 / 3)
    assert current["abstention_rate"] == pytest.approx(1 / 3)
    assert current["latency_ms"]["p95"] >= current["latency_ms"]["p50"] > 0
    assert current["cost"]["per_query_usd"] == 0.0
    assert summary["window_seconds"] == 300 and len(summary["series"]) == 30
    assert summary["eval"] is None and summary["alerts"] == []
    assert summary["service"]["generator"] == "extractive" and summary["service"]["store"] == "memory"

    text = client.get("/metrics").text
    assert 'medrag_requests{window="900"} 3' in text and "medrag_alerts_firing 0" in text


def test_eval_report_can_be_published_and_drives_an_alert(client: TestClient):
    report = {"ran_at": "2026-11-29T10:00:00+00:00", "generator": "extractive", "cases": 25,
              "passed": 15, "pass_rate": 0.6, "metrics": {"groundedness": 1.0}}
    assert client.post("/admin/eval-report", json=report).json() == {"status": "stored", "pass_rate": 0.6}
    summary = client.get("/metrics/summary").json()
    assert summary["eval"]["pass_rate"] == 0.6
    assert [a["name"] for a in summary["alerts"]] == ["eval_pass_rate_low"]
    assert client.get("/alerts").json()[0]["severity"] == "critical"
    assert "medrag_eval_pass_rate 0.6" in client.get("/metrics").text


def test_pages_are_served_with_a_content_security_policy(client: TestClient):
    home = client.get("/")
    assert home.status_code == 200 and "Medical RAG Assistant" in home.text
    assert "frame-ancestors 'none'" in home.headers["Content-Security-Policy"]
    dashboard = client.get("/dashboard")
    assert dashboard.status_code == 200 and "p95 latency" in dashboard.text
    assert "Content-Security-Policy" not in client.get("/health").headers


def test_request_id_is_echoed_or_generated(client: TestClient):
    assert client.get("/health", headers={"X-Request-ID": "abc-123"}).headers["X-Request-ID"] == "abc-123"
    generated = client.get("/health", headers={"X-Request-ID": "bad id\twith spaces"}).headers["X-Request-ID"]
    assert generated != "bad id\twith spaces" and len(generated) == 16


def test_missing_index_reports_503(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDRAG_INDEX", str(tmp_path / "absent.json"))
    client = TestClient(create_app(settings=Settings(alert_interval=0), store=MemoryStore()))
    response = client.get("/health")
    assert response.status_code == 503 and "medrag ingest" in response.json()["detail"]
    assert client.get("/healthz").status_code == 200          # alive, just not ready


def test_cli_ingest_then_ask(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    index_path = tmp_path / "index.json"
    main(["--index", str(index_path), "ingest", "data/sample_corpus"])
    assert "Indexed 5 document(s)" in capsys.readouterr().out

    main(["--index", str(index_path), "ask", "First-line vasopressor in septic shock?", "--json"])
    answer = json.loads(capsys.readouterr().out)
    assert answer["citations"] and answer["generator"] == "extractive"

    main(["--index", str(index_path), "ask", "First-line vasopressor in septic shock?"])
    printed = capsys.readouterr().out
    assert "Confidence: MODERATE" in printed and "SYNTHETIC DEMO" in printed
