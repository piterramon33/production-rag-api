import pytest

from medrag import CorpusIndex, DocType, GenerationError, MedicalRAG, build_generator
from medrag.confidence import document_quality, recency_factor, score_answer
from medrag.models import (
    Chunk, DraftStatement, GenerationResult, RetrievedChunk, SourceDocument, Statement,
)


class ScriptedGenerator:
    """Returns whatever statements the test supplies, citing chunks by retrieval rank."""

    name = "claude"

    def __init__(self, script, abstained=False, error=None):
        self.script, self.abstained, self.error = script, abstained, error

    def generate(self, question, retrieved, term_weights=None):
        if self.error:
            raise self.error
        statements = [
            DraftStatement(
                text=text,
                chunk_ids=[retrieved[r].chunk.chunk_id if isinstance(r, int) else r for r in ranks],
            )
            for text, ranks in self.script
        ]
        return GenerationResult(statements=statements, generator=self.name, abstained=self.abstained)


def retrieved_chunk(doc_id, doc_type, year, matched, evidence_level=None):
    document = SourceDocument(
        doc_id=doc_id, title=doc_id, doc_type=doc_type, year=year, evidence_level=evidence_level
    )
    chunk = Chunk(chunk_id=f"{doc_id}#0000", doc_id=doc_id, text="text")
    return RetrievedChunk(chunk=chunk, document=document, score=1.0, matched_terms=matched)


def test_answer_cites_only_retrieved_passages(rag: MedicalRAG):
    answer = rag.ask("Which vasopressor is first-line in septic shock?")

    assert not answer.abstained and answer.generator == "extractive"
    retrieved_ids = {r.chunk.chunk_id for r in answer.retrieved}
    assert answer.citations and {c.chunk_id for c in answer.citations} <= retrieved_ids
    assert [c.number for c in answer.citations] == list(range(1, len(answer.citations) + 1))
    assert "Norepinephrine is the first-line vasopressor. [1]" in answer.text()
    assert any("synthetic demo document" in w for w in answer.warnings)
    # "septic shock" is absent from the cited passage but present in its document: no warning.
    assert not any("do not mention" in w for w in answer.warnings)

    partial = rag.ask("What is the blood pressure target in hypertension with gout?")
    assert any("do not mention: gout" in w for w in partial.warnings)
    assert "Not a medical device" in answer.disclaimer


def test_out_of_scope_question_abstains_and_names_the_gap(rag: MedicalRAG):
    answer = rag.ask("How should malaria in pregnancy be treated?")

    assert answer.abstained and not answer.citations
    assert answer.confidence.score == 0.0
    assert answer.confidence.label == "insufficient_evidence"
    assert "malaria" in answer.confidence.rationale[0]


def test_question_with_filler_words_is_still_answered(rag: MedicalRAG):
    answer = rag.ask("How quickly should antibiotics be given in septic shock?")
    assert not answer.abstained
    assert "within 1 hour" in answer.text()


def test_extractive_answers_are_never_rated_high(rag: MedicalRAG):
    answer = rag.ask("What is the first-line drug treatment for hypertension?")
    assert answer.confidence.label == "moderate"
    assert answer.confidence.score <= 0.74
    assert "citation_coverage" not in answer.confidence.components


def test_unknown_citations_are_dropped_and_uncited_answers_withheld(index: CorpusIndex):
    question = "Which vasopressor is first-line in septic shock?"
    mixed = MedicalRAG(index, ScriptedGenerator([("Real claim.", [0]), (" Invented.", ["nope#1"])]))
    answer = mixed.ask(question)
    assert [s.citations for s in answer.statements] == [[1], []]
    assert any("unknown passage" in w for w in answer.warnings)

    uncited = MedicalRAG(index, ScriptedGenerator([("A claim with no source.", [])]))
    answer = uncited.ask(question)
    assert answer.abstained and "A claim with no source." not in answer.text()
    assert "no valid citations" in answer.confidence.rationale[0]


def test_generator_abstention_keeps_its_explanation(index: CorpusIndex):
    generator = ScriptedGenerator([("INSUFFICIENT EVIDENCE\nNo passage covers dosing.", [])], True)
    answer = MedicalRAG(index, generator).ask("Which vasopressor is first-line in septic shock?")
    assert answer.abstained and "No passage covers dosing." in answer.text()


def test_api_failure_falls_back_to_excerpts_with_a_warning(index: CorpusIndex):
    failing = ScriptedGenerator([], error=GenerationError("Claude API rate limit reached."))
    answer = MedicalRAG(index, failing).ask("Which vasopressor is first-line in septic shock?")
    assert answer.generator == "extractive" and not answer.abstained
    assert any("rate limit" in w and "verbatim excerpts" in w for w in answer.warnings)

    strict = MedicalRAG(index, failing, fallback_to_extractive=False)
    with pytest.raises(GenerationError):
        strict.ask("Which vasopressor is first-line in septic shock?")


def test_empty_question_is_rejected(rag: MedicalRAG):
    with pytest.raises(ValueError):
        rag.ask("   ")


def test_confidence_rewards_coverage_corroboration_and_quality():
    weights = {"sepsis": 1.0, "antibiotic": 1.0}
    cited = [Statement(text="Give antibiotics early.", citations=[1])]
    guideline = retrieved_chunk("g", DocType.GUIDELINE, 2025, ["sepsis", "antibiotic"])
    protocol = retrieved_chunk("p", DocType.PROTOCOL, 2024, ["sepsis"])
    old_cohort = retrieved_chunk("c", DocType.RESEARCH_PAPER, 2005, ["sepsis"], "cohort")

    one = score_answer(cited, [guideline], weights, current_year=2026)
    two = score_answer(cited, [guideline, protocol], weights, current_year=2026)
    assert two.score > one.score  # a second independent source raises confidence
    assert one.components["corroboration"] == 0.5 and two.components["corroboration"] == 0.8

    weak = score_answer(cited, [old_cohort], weights, current_year=2026)
    assert weak.components["retrieval_match"] == 0.5  # only one of two terms covered
    assert weak.components["evidence_quality"] < one.components["evidence_quality"]
    assert weak.score < one.score and "antibiotic" in weak.rationale[0]

    half_cited = cited + [Statement(text="Give antibiotics early.")]
    assert score_answer(half_cited, [guideline], weights, current_year=2026).components[
        "citation_coverage"
    ] == 0.5
    assert one.label == "high" and sum(one.weights.values()) == pytest.approx(1.0)
    assert score_answer(cited, [], weights).label == "insufficient_evidence"


def test_recency_and_study_design_weights():
    assert recency_factor(2024, 2026) == 1.0
    assert recency_factor(2016, 2026) == pytest.approx(0.8)
    assert recency_factor(1990, 2026) == 0.6
    assert recency_factor(None, 2026) == 0.75
    rct = SourceDocument(doc_id="r", title="r", doc_type=DocType.RESEARCH_PAPER, year=2025,
                         evidence_level="rct")
    paper = rct.model_copy(update={"evidence_level": None})
    assert document_quality(rct, 2026) > document_quality(paper, 2026)


def test_build_generator_selection(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("MEDRAG_GENERATOR", raising=False)
    assert build_generator().name == "extractive"  # auto, no credential

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setenv("MEDRAG_MODEL", "claude-sonnet-5-5")
    generator = build_generator()
    assert generator.name == "claude" and generator.model == "claude-sonnet-5-5"
    assert build_generator("extractive").name == "extractive"
    with pytest.raises(ValueError):
        build_generator("gpt")
