"""Hooks the pipeline calls while it works, so callers can stream and trace an answer.

The pipeline itself stays synchronous and unaware of HTTP. A caller that wants live
progress (the SSE endpoint) or timings (the tracer) passes a ``PipelineObserver``.
"""

from __future__ import annotations

from .models import GenerationResult, RetrievedChunk


class PipelineObserver:
    """Base observer: every hook is a no-op. Override the ones you need."""

    def retrieved(self, items: list[RetrievedChunk], elapsed_ms: float) -> None:
        """Retrieval finished. Called once, before any text is generated."""

    def text(self, delta: str) -> None:
        """A fragment of draft answer text. Drafts are provisional: see ``reset``."""

    def reset(self, reason: str) -> None:
        """Discard the draft text streamed so far (a model failed and another takes over)."""

    def generated(
        self, result: GenerationResult, elapsed_ms: float, fallback: str | None = None
    ) -> None:
        """Generation finished. ``fallback`` is set when the answer is degraded."""
