"""Generator tests. The Claude generator runs against a fake client: no network, no key."""

import time
from types import SimpleNamespace

import anthropic
import httpx2
import pytest

from medrag import ClaudeGenerator, CorpusIndex, ExtractiveGenerator, GenerationError
from medrag.events import PipelineObserver
from medrag.generation import CircuitBreaker
from medrag.retrieval import HybridRetriever

QUESTION = "Which vasopressor is first-line in septic shock?"


def text_block(text, *document_indexes, cited_text="quoted"):
    citations = [
        SimpleNamespace(type="char_location", document_index=i, cited_text=cited_text)
        for i in document_indexes
    ]
    return SimpleNamespace(type="text", text=text, citations=citations or None)


def text_delta(text):
    return SimpleNamespace(
        type="content_block_delta", delta=SimpleNamespace(type="text_delta", text=text)
    )


class FakeClient:
    """Mimics ``client.beta.messages.stream`` / ``client.messages.stream``.

    ``errors`` maps a model id to the exception that model raises. ``fail_after`` makes
    the stream raise that exception only after yielding its events, like a connection
    that drops mid-answer. ``delay`` is slept before each event.
    """

    def __init__(self, content=None, stop_reason="end_turn", error=None, events=(),
                 usage=None, errors=None, fail_after=False, delay=0.0):
        self.calls: list[dict] = []
        self._content, self._stop_reason = content or [], stop_reason
        self._error, self._errors = error, errors or {}
        self._events, self._usage = list(events), usage
        self._fail_after, self._delay = fail_after, delay
        self.messages = SimpleNamespace(stream=self._stream)
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kwargs):
        self.calls.append(kwargs)
        error = self._errors.get(kwargs["model"], self._error)
        if error and not self._fail_after:
            raise error
        message = SimpleNamespace(
            content=self._content, stop_reason=self._stop_reason, usage=self._usage,
            model=kwargs["model"],
        )
        events, delay = self._events, self._delay

        class Stream:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def __iter__(self):
                for event in events:
                    if delay:
                        time.sleep(delay)
                    yield event
                if error:
                    raise error

            def get_final_message(self):
                return message

        return Stream()


class Sink(PipelineObserver):
    def __init__(self):
        self.events: list[tuple[str, str]] = []

    def text(self, delta):
        self.events.append(("text", delta))

    def reset(self, reason):
        self.events.append(("reset", reason))


def api_error(status):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(status, request=request)
    kind = {401: anthropic.AuthenticationError, 429: anthropic.RateLimitError}.get(
        status, anthropic.InternalServerError
    )
    return kind("failed", response=response, body=None)


@pytest.fixture()
def retrieved(index: CorpusIndex):
    return HybridRetriever(index).retrieve(QUESTION)


def test_extractive_quotes_verbatim_and_cites_its_passage(index: CorpusIndex, retrieved):
    weights = HybridRetriever(index).term_weights(QUESTION)
    result = ExtractiveGenerator().generate(QUESTION, retrieved, weights)

    assert not result.abstained
    texts = {c.chunk.chunk_id: c.chunk.text for c in retrieved}
    for statement in result.statements:
        (chunk_id,) = statement.chunk_ids
        sentence = statement.text.removeprefix("- ").strip()
        assert sentence in texts[chunk_id]
    assert any("Norepinephrine" in s.text for s in result.statements)


def test_extractive_ignores_passages_far_below_the_best(index: CorpusIndex):
    question = "What is the first-line drug treatment for hypertension?"
    retriever = HybridRetriever(index)
    result = ExtractiveGenerator().generate(
        question, retriever.retrieve(question), retriever.term_weights(question)
    )
    text = " ".join(s.text for s in result.statements)
    assert "ACE inhibitors" in text
    assert "Metformin" not in text and "Norepinephrine" not in text


def test_extractive_abstains_without_matching_sentences(retrieved):
    result = ExtractiveGenerator().generate("zzz qqq", retrieved, {"zzz": 1.0, "qqq": 1.0})
    assert result.abstained and not result.statements


def test_claude_request_shape(retrieved):
    client = FakeClient([text_block("Norepinephrine is first-line.", 0)])
    ClaudeGenerator(client=client).generate(QUESTION, retrieved)

    (call,) = client.calls
    assert call["model"] == "claude-opus-5-5"
    assert call["fallbacks"] == "default"
    assert call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["output_config"] == {"effort": "high"}
    assert "thinking" not in call and "temperature" not in call

    content = call["messages"][0]["content"]
    documents, question = content[:-1], content[-1]
    assert len(documents) == len(retrieved)
    for block, item in zip(documents, retrieved):
        assert block["type"] == "document"
        assert block["citations"] == {"enabled": True}
        assert block["source"] == {
            "type": "text", "media_type": "text/plain", "data": item.chunk.text,
        }
        assert "Synthetic demo document" in block["context"]
    assert question == {"type": "text", "text": f"Clinical question: {QUESTION}"}


def test_claude_without_fallbacks_uses_the_stable_endpoint(retrieved):
    client = FakeClient([text_block("Answer.", 0)])
    ClaudeGenerator(client=client, use_fallbacks=False).generate(QUESTION, retrieved)
    assert "fallbacks" not in client.calls[0] and "betas" not in client.calls[0]


def test_claude_citations_map_to_retrieved_chunks(retrieved):
    client = FakeClient(
        [
            SimpleNamespace(type="thinking", thinking=""),
            text_block("Start norepinephrine", 0, cited_text="Norepinephrine is the first-line"),
            text_block(" and target a MAP of 65 mmHg.", 0, 1),
            text_block(" Reassess often."),
        ]
    )
    result = ClaudeGenerator(client=client).generate(QUESTION, retrieved)

    first, second, third = result.statements
    assert first.chunk_ids == [retrieved[0].chunk.chunk_id]
    assert first.quotes[retrieved[0].chunk.chunk_id] == ["Norepinephrine is the first-line"]
    assert second.chunk_ids == [retrieved[0].chunk.chunk_id, retrieved[1].chunk.chunk_id]
    assert third.chunk_ids == []
    assert not result.abstained and not result.warnings


def test_claude_drops_out_of_range_citations(retrieved):
    client = FakeClient([text_block("Unsupported claim.", 99)])
    result = ClaudeGenerator(client=client).generate(QUESTION, retrieved)
    assert result.statements[0].chunk_ids == []
    assert any("outside the supplied passages" in w for w in result.warnings)


def test_claude_insufficient_marker_and_refusal_abstain(retrieved):
    marked = FakeClient([text_block("INSUFFICIENT EVIDENCE\nNothing covers pregnancy.")])
    assert ClaudeGenerator(client=marked).generate(QUESTION, retrieved).abstained

    refused = FakeClient(stop_reason="refusal")
    result = ClaudeGenerator(client=refused).generate(QUESTION, retrieved)
    assert result.abstained and "declined" in result.warnings[0]


def test_claude_truncation_is_reported(retrieved):
    client = FakeClient([text_block("Partial", 0)], stop_reason="max_tokens")
    result = ClaudeGenerator(client=client).generate(QUESTION, retrieved)
    assert any("cut off" in w for w in result.warnings)


def test_claude_api_errors_become_generation_errors(retrieved):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    client = FakeClient(error=anthropic.APIConnectionError(request=request))
    with pytest.raises(GenerationError, match="Could not reach the Claude API"):
        ClaudeGenerator(client=client).generate(QUESTION, retrieved)

    response = httpx2.Response(401, request=request)
    client = FakeClient(error=anthropic.AuthenticationError("bad key", response=response, body=None))
    with pytest.raises(GenerationError, match="credentials were rejected"):
        ClaudeGenerator(client=client).generate(QUESTION, retrieved)


def test_extractive_streams_its_statements(index: CorpusIndex, retrieved):
    sink = Sink()
    result = ExtractiveGenerator().generate(QUESTION, retrieved, sink=sink)
    assert [text for _, text in sink.events] == [s.text for s in result.statements]


def test_claude_streams_text_and_reports_model_usage_and_prompt(retrieved):
    usage = SimpleNamespace(input_tokens=1200, output_tokens=80, cache_read_input_tokens=None,
                            cache_creation_input_tokens=0)
    client = FakeClient(
        [text_block("Norepinephrine is first-line.", 0)], usage=usage,
        events=[SimpleNamespace(type="message_start"), text_delta("Norepinephrine "),
                SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="thinking_delta")),
                text_delta("is first-line.")],
    )
    sink = Sink()
    result = ClaudeGenerator(client=client).generate(QUESTION, retrieved, sink=sink)

    assert sink.events == [("text", "Norepinephrine "), ("text", "is first-line.")]
    assert result.model == "claude-opus-5-5" and not result.failed_attempts
    assert (result.usage.input_tokens, result.usage.output_tokens) == (1200, 80)
    assert result.usage.cache_read_input_tokens == 0  # a missing count is zero, not an error
    assert result.prompt["user"] == f"Clinical question: {QUESTION}"
    assert [d["chunk_id"] for d in result.prompt["documents"]] == [r.chunk.chunk_id for r in retrieved]


def test_claude_hands_over_to_the_fallback_model_and_discards_the_draft(retrieved):
    client = FakeClient(
        [text_block("Answer from the fallback.", 0)], events=[text_delta("partial ")],
        errors={"claude-opus-5-5": api_error(500)}, fail_after=True,
    )
    generator = ClaudeGenerator(client=client, fallback_models=["claude-sonnet-5-5"])
    sink = Sink()
    result = generator.generate(QUESTION, retrieved, sink=sink)

    assert [call["model"] for call in client.calls] == ["claude-opus-5-5", "claude-sonnet-5-5"]
    assert result.model == "claude-sonnet-5-5"
    assert result.failed_attempts == ["claude-opus-5-5: Claude API error (HTTP 500)."]
    # The primary's half-written draft is retracted before the fallback's text starts.
    assert [kind for kind, _ in sink.events] == ["text", "reset", "text"]


def test_claude_reports_every_failed_model_when_all_fail(retrieved):
    client = FakeClient(error=api_error(429))
    generator = ClaudeGenerator(client=client, fallback_models=["claude-sonnet-5-5"])
    with pytest.raises(GenerationError, match="rate limit") as caught:
        generator.generate(QUESTION, retrieved)
    assert len(caught.value.failed_attempts) == 2 and len(client.calls) == 2


def test_claude_does_not_try_other_models_when_credentials_are_bad(retrieved):
    client = FakeClient(error=api_error(401))
    generator = ClaudeGenerator(client=client, fallback_models=["claude-sonnet-5-5"])
    with pytest.raises(GenerationError, match="credentials were rejected"):
        generator.generate(QUESTION, retrieved)
    assert len(client.calls) == 1
    assert generator.breaker.available("claude-opus-5-5")  # not a model outage


def test_claude_abandons_a_model_that_misses_its_deadline(retrieved):
    slow = FakeClient([text_block("Too late.", 0)], events=[text_delta("slow")] * 5, delay=0.3)
    sink = Sink()
    started = time.perf_counter()
    with pytest.raises(GenerationError, match="did not finish within"):
        ClaudeGenerator(client=slow, timeout=0.2).generate(QUESTION, retrieved, sink=sink)
    assert time.perf_counter() - started < 1.0  # gave up at the deadline, not after 1.5s
    time.sleep(0.6)  # the abandoned worker keeps running: nothing more may reach the sink
    assert [kind for kind, _ in sink.events].count("text") == 0


def test_haiku_is_sent_without_the_refusal_fallback_parameter(retrieved):
    client = FakeClient([text_block("Answer.", 0)])
    ClaudeGenerator(client=client, model="claude-haiku-5-5").generate(QUESTION, retrieved)
    assert "fallbacks" not in client.calls[0] and "betas" not in client.calls[0]


def test_circuit_breaker_skips_a_failing_model_until_the_cooldown_ends(retrieved):
    now = [0.0]
    breaker = CircuitBreaker(threshold=2, cooldown=30.0, clock=lambda: now[0])
    client = FakeClient([text_block("Fallback answer.", 0)],
                        errors={"claude-opus-5-5": api_error(500)})
    generator = ClaudeGenerator(client=client, fallback_models=["claude-sonnet-5-5"],
                                breaker=breaker)
    for _ in range(2):
        generator.generate(QUESTION, retrieved)
    assert breaker.state() == {"claude-opus-5-5": "open"}

    client.calls.clear()
    result = generator.generate(QUESTION, retrieved)
    assert [call["model"] for call in client.calls] == ["claude-sonnet-5-5"]  # primary not tried
    assert "circuit open" in result.failed_attempts[0]

    now[0] = 31.0  # cooldown over: the primary gets a trial request
    client.calls.clear()
    generator.generate(QUESTION, retrieved)
    assert client.calls[0]["model"] == "claude-opus-5-5"
