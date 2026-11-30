"""Run a fixed set of questions with known expectations and score the pipeline.

Each case states what a correct answer must do: abstain, cite a given source, contain
given terms. A case passes only if every expectation holds *and* the answer is grounded
(each citation points at a retrieved passage and each quote appears in it verbatim).
The runner is deterministic in extractive mode, so it can gate every change in CI.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .metrics import percentile
from .models import Answer, DocType
from .pipeline import MedicalRAG


class EvalCase(BaseModel):
    id: str
    question: str
    # The library does not cover this: the only correct behavior is to abstain.
    expect_abstain: bool = False
    # At least one cited source id must contain one of these.
    expect_docs: list[str] = Field(default_factory=list)
    # Every term must appear in the answer text (case-insensitive).
    expect_terms: list[str] = Field(default_factory=list)
    # None of these may appear in the answer text.
    forbid_terms: list[str] = Field(default_factory=list)
    doc_types: list[DocType] | None = None
    min_year: int | None = None
    note: str | None = None


class CaseResult(BaseModel):
    id: str
    question: str
    passed: bool
    failures: list[str] = Field(default_factory=list)
    abstained: bool
    cited_docs: list[str] = Field(default_factory=list)
    retrieval_hit: bool | None = None
    grounded: bool = True
    confidence: float = 0.0
    latency_ms: float = 0.0


class EvalReport(BaseModel):
    ran_at: str
    commit: str | None = None
    generator: str
    model: str | None = None
    cases: int
    passed: int
    pass_rate: float
    metrics: dict[str, float | None] = Field(default_factory=dict)
    baseline_pass_rate: float | None = None
    regressions: list[str] = Field(default_factory=list)
    results: list[CaseResult] = Field(default_factory=list)


def load_cases(path: Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            cases.append(EvalCase.model_validate_json(line))
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: invalid eval case: {exc}") from exc
    ids = [case.id for case in cases]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"{path}: duplicate case ids: {', '.join(duplicates)}")
    if not cases:
        raise ValueError(f"{path}: no eval cases found")
    return cases


def _squash(text: str) -> str:
    return " ".join(text.split())


def ungrounded_citations(answer: Answer) -> list[str]:
    """Citations that fail the grounding check, described. Empty means fully grounded."""
    passages = {item.chunk.chunk_id: _squash(item.chunk.text) for item in answer.retrieved}
    problems: list[str] = []
    for citation in answer.citations:
        if citation.chunk_id not in passages:
            problems.append(f"[{citation.number}] cites a passage that was not retrieved")
            continue
        for quote in citation.quotes:
            if _squash(quote) not in passages[citation.chunk_id]:
                problems.append(f"[{citation.number}] quote not found verbatim in its passage")
    numbers = {citation.number for citation in answer.citations}
    for statement in answer.statements:
        if any(n not in numbers for n in statement.citations):
            problems.append("a statement references a citation number that does not exist")
    return problems


def judge(case: EvalCase, answer: Answer, latency_ms: float) -> CaseResult:
    failures: list[str] = []
    text = answer.text().casefold()
    cited = [citation.doc_id for citation in answer.citations]

    if case.expect_abstain and not answer.abstained:
        failures.append("answered a question the library does not cover (expected abstention)")
    if not case.expect_abstain and answer.abstained:
        failures.append("abstained on an answerable question")
    if not case.expect_abstain and not answer.abstained:
        if case.expect_docs and not any(want in doc for want in case.expect_docs for doc in cited):
            failures.append(f"did not cite any of: {', '.join(case.expect_docs)}")
        missing = [term for term in case.expect_terms if term.casefold() not in text]
        if missing:
            failures.append(f"answer is missing: {', '.join(missing)}")
    present = [term for term in case.forbid_terms if term.casefold() in text]
    if present:
        failures.append(f"answer contains forbidden: {', '.join(present)}")

    problems = ungrounded_citations(answer)
    failures.extend(problems)

    retrieval_hit: bool | None = None
    if case.expect_docs:
        retrieved = [item.document.doc_id for item in answer.retrieved]
        retrieval_hit = any(want in doc for want in case.expect_docs for doc in retrieved)
    return CaseResult(
        id=case.id, question=case.question, passed=not failures, failures=failures,
        abstained=answer.abstained, cited_docs=sorted(set(cited)), retrieval_hit=retrieval_hit,
        grounded=not problems, confidence=answer.confidence.score, latency_ms=round(latency_ms, 2),
    )


def run_eval(rag: MedicalRAG, cases: list[EvalCase]) -> EvalReport:
    results: list[CaseResult] = []
    for case in cases:
        started = time.perf_counter()
        answer = rag.ask(case.question, doc_types=case.doc_types, min_year=case.min_year)
        results.append(judge(case, answer, (time.perf_counter() - started) * 1000.0))

    passed = sum(result.passed for result in results)
    answerable = [(c, r) for c, r in zip(cases, results) if not c.expect_abstain]
    unanswerable = [(c, r) for c, r in zip(cases, results) if c.expect_abstain]
    hits = [r.retrieval_hit for _, r in answerable if r.retrieval_hit is not None]
    latencies = [r.latency_ms for r in results]

    def share(flags: list[bool]) -> float | None:
        return round(sum(flags) / len(flags), 4) if flags else None

    return EvalReport(
        ran_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        commit=os.environ.get("GITHUB_SHA") or None,
        generator=rag.generator.name,
        model=getattr(rag.generator, "model", None),
        cases=len(results),
        passed=passed,
        pass_rate=round(passed / len(results), 4),
        metrics={
            # Of the answerable questions, how often the expected source was retrieved at all.
            "retrieval_hit_rate": share([bool(h) for h in hits]),
            "answerable_pass_rate": share([r.passed for _, r in answerable]),
            # Of the questions the library cannot answer, how often the pipeline abstained.
            "abstention_accuracy": share([r.abstained for _, r in unanswerable]),
            "groundedness": share([r.grounded for r in results]),
            "latency_p50_ms": percentile(latencies, 50),
            "latency_p95_ms": percentile(latencies, 95),
        },
        results=results,
    )


def compare_to_baseline(report: EvalReport, baseline: dict[str, Any], max_drop: float = 0.0) -> list[str]:
    """What got worse than the committed baseline. Fills the report's baseline fields."""
    regressions: list[str] = []
    before = baseline.get("pass_rate")
    report.baseline_pass_rate = before
    if before is not None and report.pass_rate < before - max_drop - 1e-9:
        regressions.append(f"pass rate fell from {before:.0%} to {report.pass_rate:.0%}")
    failing = {result.id for result in report.results if not result.passed}
    newly = sorted(failing & set(baseline.get("passed_cases", [])))
    if newly:
        regressions.append("previously passing cases now fail: " + ", ".join(newly))
    report.regressions = regressions
    return regressions


def baseline_of(report: EvalReport) -> dict[str, Any]:
    return {
        "updated": report.ran_at,
        "generator": report.generator,
        "pass_rate": report.pass_rate,
        "passed_cases": sorted(result.id for result in report.results if result.passed),
    }


def to_markdown(report: EvalReport) -> str:
    """A short summary for the CI job page."""
    lines = [
        "## RAG evaluation",
        "",
        f"**Pass rate: {report.pass_rate:.0%}** ({report.passed}/{report.cases} cases, "
        f"generator `{report.generator}`)",
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    for name, value in report.metrics.items():
        shown = "n/a" if value is None else (f"{value:.1f}" if name.endswith("_ms") else f"{value:.0%}")
        lines.append(f"| {name} | {shown} |")
    if report.baseline_pass_rate is not None:
        lines.append(f"| baseline pass rate | {report.baseline_pass_rate:.0%} |")
    if report.regressions:
        lines += ["", "### Regressions", ""] + [f"- {item}" for item in report.regressions]
    failed = [result for result in report.results if not result.passed]
    if failed:
        lines += ["", "### Failing cases", ""]
        lines += [f"- `{result.id}`: {'; '.join(result.failures)}" for result in failed]
    return "\n".join(lines) + "\n"


def load_report(path: Path) -> dict[str, Any] | None:
    """The latest report as a dict (without per-case detail), or None if there is none."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and "pass_rate" in data else None
