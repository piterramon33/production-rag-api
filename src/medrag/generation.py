"""Turn retrieved passages into a cited answer.

Two generators share one interface:

* ``ExtractiveGenerator`` quotes the most relevant sentences verbatim. No model, no
  network, nothing leaves the machine.
* ``ClaudeGenerator`` asks Claude to synthesize an answer. Each passage is sent as a
  document with citations enabled, so every cited span comes back tied to the exact
  passage and text that supports it rather than to a marker the model typed.

``ClaudeGenerator`` is built to fail predictably: each model gets a hard deadline, a
failed model hands over to the next one in ``fallback_models``, and a model that keeps
failing is skipped for a cooldown period instead of being retried on every request.
"""

from __future__ import annotations

import concurrent.futures
import threading
import time
from collections.abc import Callable, Sequence
from datetime import date
from typing import Any, Protocol

from .confidence import document_quality
from .events import PipelineObserver
from .models import DraftStatement, GenerationResult, RetrievedChunk, Usage
from .text import passage_sentences, query_terms, tokenize, word_count

try:  # Optional dependency: only the Claude generator needs it.
    import anthropic
except ImportError:  # pragma: no cover - exercised only without the 'llm' extra
    anthropic = None  # type: ignore[assignment]

DEFAULT_MODEL = "claude-opus-5-5"
INSUFFICIENT_MARKER = "INSUFFICIENT EVIDENCE"
REFUSAL_FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM_PROMPT = """\
You support clinicians (physicians, pharmacists, nurses) by synthesizing evidence from the \
source passages supplied with each request. The passages were retrieved from the \
organization's own library of clinical guidelines, research papers and treatment protocols. \
Each passage's title and context line give its type, issuing body and year.

Answer the clinical question using only what those passages say. Readers act on this, and any \
claim they cannot trace to a source is a risk, so support each clinical statement with a \
citation to the passage it comes from, and leave out anything the passages do not support even \
where you know it from elsewhere. Give doses, thresholds and time windows exactly as the \
source states them.

When sources disagree, or differ in strength (a guideline recommendation versus a single \
trial, a recent document versus an older one), say so plainly rather than merging them into \
one statement. Name material gaps: populations, settings or parts of the question the \
passages do not cover.

If the passages do not contain enough to answer the question, begin your reply with the exact \
line INSUFFICIENT EVIDENCE and then say in a sentence or two what is missing. A partial answer \
with the gap named is better than a guess.

Write for a busy clinician: lead with the direct answer, then the supporting detail, in a few \
short paragraphs or a brief list. Do not add a disclaimer or a reference list; the application \
adds both."""


class GenerationError(RuntimeError):
    """The generator could not produce an answer (missing dependency, API failure).

    ``retryable`` is False when another model would fail the same way (bad credentials).
    ``failed_attempts`` lists every model that was tried, for the trace.
    """

    def __init__(
        self, message: str, *, retryable: bool = True, failed_attempts: Sequence[str] = ()
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.failed_attempts = list(failed_attempts)


class Generator(Protocol):
    name: str

    def generate(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
        term_weights: dict[str, float] | None = None,
        sink: PipelineObserver | None = None,
    ) -> GenerationResult: ...


class ExtractiveGenerator:
    """Select the sentences that best match the question and quote them verbatim.

    With no model to judge relevance, selection is deliberately strict: sentences come
    only from passages that cover the question nearly as well as the best passage, and
    each sentence must itself carry a real share of the question's weighted terms.
    Returning one on-topic sentence beats padding the answer with near misses.
    """

    name = "extractive"

    def __init__(
        self,
        max_statements: int = 5,
        max_per_chunk: int = 3,
        passage_floor: float = 0.8,
        min_sentence_match: float = 0.25,
        sentence_floor: float = 0.75,
    ) -> None:
        self.max_statements = max_statements
        self.max_per_chunk = max_per_chunk
        self.passage_floor = passage_floor
        self.min_sentence_match = min_sentence_match
        self.sentence_floor = sentence_floor

    def generate(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
        term_weights: dict[str, float] | None = None,
        sink: PipelineObserver | None = None,
    ) -> GenerationResult:
        weights = term_weights or {term: 1.0 for term in query_terms(question)}
        total = sum(weights.values()) or 1.0
        best_coverage = max((item.query_coverage for item in retrieved), default=0.0)
        eligible = [
            (rank, item)
            for rank, item in enumerate(retrieved)
            if item.query_coverage >= self.passage_floor * best_coverage
        ]
        # The question's subject is its most specific term that the passages actually use
        # ("vasopressor", not "first"). A sentence without it is about something else.
        matched = {term for _, item in eligible for term in item.matched_terms if term in weights}
        top_weight = max((weights[term] for term in matched), default=0.0)
        subject = {term for term in matched if weights[term] >= 0.9 * top_weight}

        scored: list[tuple[float, bool, int, int, str, str]] = []
        # Sentences without the subject that state every other term the passages matched.
        off_subject: list[tuple[float, bool, int, int, str, str]] = []
        rest = matched - subject
        for rank, item in eligible:
            # Question terms the document's title already establishes. A sentence need not
            # repeat them: "Review treatment 3 months after any change" is about type 2
            # diabetes because the guideline is.
            context = set(tokenize(item.document.title)) & weights.keys()
            # What the question asks beyond this document's title. A sentence need not
            # restate the topic its guideline is named for, so the minimum it must carry
            # is also judged against this: "Review treatment 3 months after any change"
            # holds little of "When should treatment be checked after a change in type 2
            # diabetes?" but much of what the diabetes guideline's title leaves open.
            open_total = sum(w for term, w in weights.items() if term not in context)
            for position, sentence in enumerate(passage_sentences(item.chunk.text)):
                # Only terms the retriever counted for this passage: a word it found used
                # in another sense must not lift the sentence that happens to contain it.
                tokens = set(tokenize(sentence)) & set(item.matched_terms)
                score = sum(w for term, w in weights.items() if term in tokens) / total
                open_score = (
                    sum(w for term, w in weights.items() if term in tokens and term not in context)
                    / open_total
                    if open_total
                    else score
                )
                if max(score, open_score) < self.min_sentence_match or word_count(sentence) < 5:
                    continue
                # Complete: the sentence states everything the question asks beyond its
                # document's topic, and at least one of those things is not in the title.
                complete = bool((tokens & weights.keys()) - context) and all(
                    term in tokens or term in context for term in weights
                )
                candidate = (score, complete, rank, position, sentence, item.chunk.chunk_id)
                if subject and not subject & (tokens | context):
                    if rest and rest <= tokens | context:
                        off_subject.append(candidate)
                else:
                    scored.append(candidate)

        # The subject is a guess: the rarest matched term. A sentence that states everything
        # else the question asks, and carries more of it than any sentence with the subject,
        # shows the guess was wrong. "checked" matches only "Check serum creatinine...",
        # while "Reassess blood pressure within 4 weeks of ... changing drug treatment"
        # states the rest of "How soon should blood pressure be checked after changing
        # treatment?". A near miss that shares only the setting ("septic shock" without
        # "vasopressor") lacks the rest of the question, so it stays out.
        best_on_subject = max((c[0] for c in scored), default=0.0)
        scored += [c for c in off_subject if c[0] > best_on_subject]

        # Keep only sentences nearly as good as the best one. A sentence that shares the
        # setting ("septic shock") but not the subject ("vasopressor") is a near miss.
        # Complete sentences get a second chance, but compete among themselves on the same
        # terms, so "Once blood pressure is at target, review..." does not ride along with
        # the sentence that actually states the target.
        best_score = max((c[0] for c in scored), default=0.0)
        best_complete = max((c[0] for c in scored if c[1]), default=0.0)
        candidates = [
            (1.0 if complete else score, rank, position, sentence, chunk_id)
            for score, complete, rank, position, sentence, chunk_id in scored
            if score >= self.sentence_floor * best_score
            or (complete and score >= self.sentence_floor * best_complete)
        ]

        chosen: list[tuple[float, int, int, str, str]] = []
        per_chunk: dict[str, int] = {}
        seen: set[str] = set()
        for candidate in sorted(candidates, key=lambda c: (-c[0], c[1], c[2])):
            _, _, _, sentence, chunk_id = candidate
            key = " ".join(tokenize(sentence, keep_stopwords=True))
            if key in seen or per_chunk.get(chunk_id, 0) >= self.max_per_chunk:
                continue
            seen.add(key)
            per_chunk[chunk_id] = per_chunk.get(chunk_id, 0) + 1
            chosen.append(candidate)
            if len(chosen) >= self.max_statements:
                break

        if not chosen:
            return GenerationResult(generator=self.name, abstained=True)
        # Present the strongest evidence first: a current guideline before an old cohort.
        year = date.today().year
        quality = {
            item.chunk.chunk_id: document_quality(item.document, year) for item in retrieved
        }
        statements = [
            DraftStatement(text=f"- {sentence}\n", chunk_ids=[chunk_id], quotes={chunk_id: [sentence]})
            for _, _, _, sentence, chunk_id in sorted(
                chosen, key=lambda c: (-quality[c[4]], c[1], c[2])
            )
        ]
        if sink is not None:
            for statement in statements:
                sink.text(statement.text)
        return GenerationResult(statements=statements, generator=self.name)


def _passage_context(item: RetrievedChunk) -> str:
    document = item.document
    parts = [f"Type: {document.doc_type.value.replace('_', ' ')}"]
    if document.organization:
        parts.append(f"Issued by: {document.organization}")
    if document.year:
        parts.append(f"Year: {document.year}")
    if document.evidence_level:
        parts.append(f"Evidence level: {document.evidence_level.replace('_', ' ')}")
    if item.chunk.section:
        parts.append(f"Section: {item.chunk.section}")
    if item.chunk.page:
        parts.append(f"Page: {item.chunk.page}")
    if document.synthetic:
        parts.append("Synthetic demo document, not real evidence")
    return "; ".join(parts)


def _describe_api_error(exc: Exception) -> str:
    if isinstance(exc, anthropic.APITimeoutError):
        return "The Claude API request timed out."
    if isinstance(exc, anthropic.AuthenticationError):
        return "Claude API credentials were rejected. Check ANTHROPIC_API_KEY."
    if isinstance(exc, anthropic.PermissionDeniedError):
        return "The Claude API key lacks permission for this request."
    if isinstance(exc, anthropic.NotFoundError):
        return "Claude API returned 404. Check the configured model id."
    if isinstance(exc, anthropic.RateLimitError):
        return "Claude API rate limit reached. Retry shortly."
    if isinstance(exc, anthropic.APIStatusError):
        return f"Claude API error (HTTP {exc.status_code})."
    if isinstance(exc, anthropic.APIConnectionError):
        return "Could not reach the Claude API. Check the network connection."
    return f"Claude API error: {type(exc).__name__}."


def _usage_of(message: Any) -> Usage | None:
    usage = getattr(message, "usage", None)
    if usage is None:
        return None

    def count(name: str) -> int:
        value = getattr(usage, name, None)
        return int(value) if isinstance(value, (int, float)) else 0

    return Usage(
        input_tokens=count("input_tokens"),
        output_tokens=count("output_tokens"),
        cache_creation_input_tokens=count("cache_creation_input_tokens"),
        cache_read_input_tokens=count("cache_read_input_tokens"),
    )


class CircuitBreaker:
    """Skip a model that keeps failing instead of paying its timeout on every request.

    After ``threshold`` consecutive failures a key is unavailable for ``cooldown``
    seconds. The next call after the cooldown is a trial: one success closes the circuit.
    """

    def __init__(
        self, threshold: int = 3, cooldown: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.threshold = threshold
        self.cooldown = cooldown
        self._clock = clock
        self._lock = threading.Lock()
        self._failures: dict[str, int] = {}
        self._open_until: dict[str, float] = {}

    def available(self, key: str) -> bool:
        with self._lock:
            return self._clock() >= self._open_until.get(key, 0.0)

    def success(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)
            self._open_until.pop(key, None)

    def failure(self, key: str) -> None:
        with self._lock:
            self._failures[key] = self._failures.get(key, 0) + 1
            if self.threshold > 0 and self._failures[key] >= self.threshold:
                self._open_until[key] = self._clock() + self.cooldown

    def state(self) -> dict[str, str]:
        with self._lock:
            now = self._clock()
            return {
                key: "open" if now < self._open_until.get(key, 0.0) else "closed"
                for key in self._failures
            }


class _AttemptSink:
    """Forwards draft text for one model attempt, and stops the moment it is abandoned.

    The attempt runs in a worker thread that can outlive its deadline. Closing the gate
    under the same lock that guards ``text`` guarantees no fragment of an abandoned
    draft reaches the client after the ``reset`` that follows.
    """

    def __init__(self, sink: PipelineObserver) -> None:
        self._sink = sink
        self._lock = threading.Lock()
        self._open = True
        self.emitted = False

    def text(self, delta: str) -> None:
        with self._lock:
            if self._open and delta:
                self.emitted = True
                self._sink.text(delta)

    def close(self) -> None:
        with self._lock:
            self._open = False


class ClaudeGenerator:
    """Synthesize an answer with Claude, grounded by the API's native citations."""

    name = "claude"

    def __init__(
        self,
        client: Any | None = None,
        model: str = DEFAULT_MODEL,
        effort: str = "high",
        max_tokens: int = 16000,
        use_fallbacks: bool = True,
        fallback_models: Sequence[str] = (),
        timeout: float | None = 60.0,
        max_retries: int = 1,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        if client is None:
            if anthropic is None:
                raise GenerationError(
                    "Claude synthesis needs the 'llm' extra: pip install 'medrag[llm]'"
                )
            # The SDK timeout bounds each network read; ``timeout`` below also bounds the
            # whole attempt, because a slow stream can keep every single read fast.
            client = anthropic.Anthropic(timeout=timeout or 600.0, max_retries=max_retries)
        self.client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.use_fallbacks = use_fallbacks
        self.fallback_models = tuple(m for m in fallback_models if m and m != model)
        self.timeout = timeout
        self.breaker = breaker or CircuitBreaker()
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=32, thread_name_prefix="medrag-llm"
        )

    def _request(
        self, content: list[dict[str, Any]], model: str, sink: _AttemptSink | None,
        cancelled: threading.Event,
    ) -> Any:
        params: dict[str, Any] = {
            "model": model,
            "max_tokens": self.max_tokens,
            "system": SYSTEM_PROMPT,
            "output_config": {"effort": self.effort},
            "messages": [{"role": "user", "content": content}],
        }
        # If a safety classifier declines the request (clinical text can trip the biology
        # filter), the API retries it on the model's default fallback. Haiku has none.
        if self.use_fallbacks and not model.startswith("claude-haiku"):
            stream_cm = self.client.beta.messages.stream(
                **params, betas=[REFUSAL_FALLBACK_BETA], fallbacks="default"
            )
        else:
            stream_cm = self.client.messages.stream(**params)
        with stream_cm as stream:
            for event in stream:
                if cancelled.is_set():
                    raise GenerationError(f"Abandoned the {model} request after its deadline.")
                if sink is None or getattr(event, "type", None) != "content_block_delta":
                    continue
                delta = getattr(event, "delta", None)
                if getattr(delta, "type", None) == "text_delta":
                    sink.text(delta.text)
            return stream.get_final_message()

    def _attempt(
        self, content: list[dict[str, Any]], model: str, sink: _AttemptSink | None
    ) -> Any:
        """One model, with a hard deadline. API failures become ``GenerationError``."""
        cancelled = threading.Event()
        try:
            if not self.timeout:
                return self._request(content, model, sink, cancelled)
            future = self._pool.submit(self._request, content, model, sink, cancelled)
            try:
                return future.result(timeout=self.timeout)
            except concurrent.futures.TimeoutError:
                cancelled.set()
                raise GenerationError(
                    f"Claude ({model}) did not finish within {self.timeout:.0f}s."
                ) from None
        except GenerationError:
            raise
        except Exception as exc:
            if anthropic is not None and isinstance(exc, anthropic.APIError):
                fatal = isinstance(
                    exc, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)
                )
                raise GenerationError(_describe_api_error(exc), retryable=not fatal) from exc
            raise

    def generate(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
        term_weights: dict[str, float] | None = None,
        sink: PipelineObserver | None = None,
    ) -> GenerationResult:
        content: list[dict[str, Any]] = [
            {
                "type": "document",
                "source": {"type": "text", "media_type": "text/plain", "data": item.chunk.text},
                "title": item.document.title,
                "context": _passage_context(item),
                "citations": {"enabled": True},
            }
            for item in retrieved
        ]
        content.append({"type": "text", "text": f"Clinical question: {question}"})
        prompt = {
            "system": SYSTEM_PROMPT,
            "documents": [
                {
                    "chunk_id": item.chunk.chunk_id,
                    "title": item.document.title,
                    "context": _passage_context(item),
                }
                for item in retrieved
            ],
            "user": f"Clinical question: {question}",
            "effort": self.effort,
            "max_tokens": self.max_tokens,
        }

        failed: list[str] = []
        last_error: GenerationError | None = None
        for model in (self.model, *self.fallback_models):
            if not self.breaker.available(model):
                failed.append(f"{model}: skipped, circuit open after repeated failures")
                continue
            gate = _AttemptSink(sink) if sink is not None else None
            try:
                message = self._attempt(content, model, gate)
            except GenerationError as exc:
                if gate is not None:
                    gate.close()
                    if gate.emitted:
                        sink.reset(str(exc))
                failed.append(f"{model}: {exc}")
                last_error = exc
                if not exc.retryable:
                    break
                self.breaker.failure(model)
                continue
            self.breaker.success(model)
            return self._parse(message, retrieved, model, prompt, failed)

        reason = str(last_error) if last_error else (
            "Every configured Claude model is paused after repeated failures."
        )
        raise GenerationError(reason, failed_attempts=failed) from last_error

    def _parse(
        self, message: Any, retrieved: list[RetrievedChunk], model: str,
        prompt: dict[str, Any], failed: list[str],
    ) -> GenerationResult:
        served = {
            "model": getattr(message, "model", None) or model,
            "usage": _usage_of(message),
            "prompt": prompt,
            "failed_attempts": failed,
        }
        warnings: list[str] = []
        if message.stop_reason == "refusal":
            return GenerationResult(
                generator=self.name,
                abstained=True,
                warnings=["The model declined to answer this question."],
                **served,
            )
        if message.stop_reason == "max_tokens":
            warnings.append("The answer was cut off at the output limit and may be incomplete.")

        statements: list[DraftStatement] = []
        for block in message.content:
            if getattr(block, "type", None) != "text" or not block.text:
                continue
            chunk_ids: list[str] = []
            quotes: dict[str, list[str]] = {}
            for citation in getattr(block, "citations", None) or []:
                position = getattr(citation, "document_index", None)
                if position is None or not 0 <= position < len(retrieved):
                    warnings.append("Dropped a citation that pointed outside the supplied passages.")
                    continue
                chunk_id = retrieved[position].chunk.chunk_id
                if chunk_id not in chunk_ids:
                    chunk_ids.append(chunk_id)
                quote = (getattr(citation, "cited_text", "") or "").strip()
                if quote and quote not in quotes.setdefault(chunk_id, []):
                    quotes[chunk_id].append(quote)
            statements.append(DraftStatement(text=block.text, chunk_ids=chunk_ids, quotes=quotes))

        full_text = "".join(s.text for s in statements).lstrip()
        abstained = full_text.upper().startswith(INSUFFICIENT_MARKER)
        return GenerationResult(
            statements=statements, generator=self.name, abstained=abstained,
            warnings=warnings, **served,
        )
