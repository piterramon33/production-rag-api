"""Confidence scoring from measurable signals.

The score is a transparent heuristic, not a calibrated probability and not the model's
opinion of itself. It combines four things you can inspect in the response:

* ``retrieval_match``    - how much of the question the cited passages cover
* ``citation_coverage``  - how much of the answer text is backed by a citation
* ``corroboration``      - how many independent source documents agree
* ``evidence_quality``   - what kind of sources they are and how recent

Validate the thresholds against your own question set before relying on the labels.
"""

from __future__ import annotations

from datetime import date

from .models import Confidence, DocType, RetrievedChunk, SourceDocument, Statement
from .text import label_terms

WEIGHTS: dict[str, float] = {
    "retrieval_match": 0.30,
    "citation_coverage": 0.25,
    "corroboration": 0.20,
    "evidence_quality": 0.25,
}

DOC_TYPE_WEIGHTS: dict[DocType, float] = {
    DocType.GUIDELINE: 1.0,
    DocType.PROTOCOL: 0.8,
    DocType.RESEARCH_PAPER: 0.75,
    DocType.OTHER: 0.5,
}

# Used instead of the document-type weight when a study design is declared.
EVIDENCE_LEVEL_WEIGHTS: dict[str, float] = {
    "systematic_review": 1.0,
    "meta_analysis": 1.0,
    "rct": 0.9,
    "randomized_controlled_trial": 0.9,
    "cohort": 0.7,
    "observational": 0.65,
    "case_control": 0.6,
    "case_series": 0.45,
    "case_report": 0.4,
    "expert_opinion": 0.4,
}

CORROBORATION = {0: 0.0, 1: 0.5, 2: 0.8}  # three or more sources -> 1.0
LABELS = ((0.75, "high"), (0.5, "moderate"), (0.3, "low"), (0.0, "very_low"))
# An extractive answer quotes passages without a model judging whether they answer the
# question, so it can never be rated "high".
EXTRACTIVE_CAP = 0.74
# Cosine similarities mapped linearly onto [0, 1]. Tuned for bge-small; adjust per model.
DENSE_FLOOR, DENSE_CEILING = 0.45, 0.85


def recency_factor(year: int | None, current_year: int) -> float:
    """1.0 for sources up to 5 years old, falling linearly to 0.6 at 15 years and beyond."""
    if year is None:
        return 0.75
    age = max(0, current_year - year)
    if age <= 5:
        return 1.0
    if age >= 15:
        return 0.6
    return 1.0 - 0.4 * (age - 5) / 10


def document_quality(document: SourceDocument, current_year: int) -> float:
    base = EVIDENCE_LEVEL_WEIGHTS.get(
        document.evidence_level or "", DOC_TYPE_WEIGHTS[document.doc_type]
    )
    return base * recency_factor(document.year, current_year)


def _label(score: float) -> str:
    return next(label for threshold, label in LABELS if score >= threshold)


def insufficient(reason: str) -> Confidence:
    return Confidence(score=0.0, label="insufficient_evidence", weights=WEIGHTS, rationale=[reason])


def score_answer(
    statements: list[Statement],
    cited: list[RetrievedChunk],
    term_weights: dict[str, float],
    *,
    extractive: bool = False,
    current_year: int | None = None,
    question: str | None = None,
) -> Confidence:
    """Score an answer given its statements and the retrieved chunks it cites."""
    if not cited:
        return insufficient("No statement in the answer is supported by a retrieved source.")
    current_year = current_year or date.today().year
    rationale: list[str] = []

    # 1. Retrieval match: IDF-weighted share of question terms found in the cited passages.
    matched = {term for item in cited for term in item.matched_terms}
    total = sum(term_weights.values())
    lexical_match = sum(w for t, w in term_weights.items() if t in matched) / total if total else 0.0
    retrieval_match = lexical_match
    missing = [t for t in term_weights if t not in matched]
    rationale.append(
        f"Cited passages contain {len(term_weights) - len(missing)} of {len(term_weights)} "
        "key question terms"
        + (f" (not found: {label_terms(missing, question or '')})." if missing else ".")
    )
    similarities = [i.dense_similarity for i in cited if i.dense_similarity is not None]
    if similarities:
        span = DENSE_CEILING - DENSE_FLOOR
        dense_match = min(1.0, max(0.0, (max(similarities) - DENSE_FLOOR) / span))
        if dense_match > retrieval_match:
            retrieval_match = dense_match
            rationale.append(f"Best semantic similarity to the question: {max(similarities):.2f}.")

    # 2. Citation coverage: share of answer text that carries a citation.
    def size(statement: Statement) -> int:
        return sum(ch.isalnum() for ch in statement.text)

    total_size = sum(size(s) for s in statements)
    cited_size = sum(size(s) for s in statements if s.citations)
    citation_coverage = cited_size / total_size if total_size else 0.0

    # 3. Corroboration: independent source documents behind the answer.
    documents = {item.document.doc_id: item.document for item in cited}
    corroboration = CORROBORATION.get(len(documents), 1.0)
    kinds: dict[str, int] = {}
    for document in documents.values():
        name = document.doc_type.value.replace("_", " ")
        kinds[name] = kinds.get(name, 0) + 1
    breakdown = ", ".join(f"{count} {name}" for name, count in sorted(kinds.items()))
    rationale.append(
        f"Supported by {len(documents)} source document{'s' if len(documents) != 1 else ''} "
        f"({breakdown})."
    )

    # 4. Evidence quality: source type or study design, discounted by age.
    evidence_quality = sum(document_quality(d, current_year) for d in documents.values()) / len(
        documents
    )
    years = sorted(d.year for d in documents.values() if d.year)
    if years:
        span_text = str(years[0]) if years[0] == years[-1] else f"{years[0]}-{years[-1]}"
        rationale.append(f"Source publication years: {span_text}.")
    if len(years) < len(documents):
        rationale.append("At least one source has no publication year, which lowers the score.")

    components = {
        "retrieval_match": retrieval_match,
        "citation_coverage": citation_coverage,
        "corroboration": corroboration,
        "evidence_quality": evidence_quality,
    }
    weights = dict(WEIGHTS)
    if extractive:
        # Verbatim excerpts are trivially "fully cited", so that signal says nothing here.
        weights.pop("citation_coverage")
        components.pop("citation_coverage")
    else:
        rationale.append(f"{citation_coverage:.0%} of the answer text carries a citation.")
    scale = sum(weights.values())
    weights = {name: weight / scale for name, weight in weights.items()}
    score = sum(weights[name] * components[name] for name in weights)
    if extractive and score > EXTRACTIVE_CAP:
        score = EXTRACTIVE_CAP
    if extractive:
        rationale.append(
            "Extractive mode: passages are quoted verbatim and no model has checked that they "
            "answer the question, so confidence is capped at moderate."
        )

    return Confidence(
        score=round(score, 3),
        label=_label(score),
        components={name: round(value, 3) for name, value in components.items()},
        weights={name: round(value, 3) for name, value in weights.items()},
        rationale=rationale,
    )
