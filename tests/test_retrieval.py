from pathlib import Path

import pytest

from medrag import CorpusIndex, DocType
from medrag.retrieval import BM25Index, HybridRetriever


class KeywordEmbedder:
    """A deterministic stand-in for an embedding model: one dimension per concept."""

    name = "keyword-test-embedder"
    concepts = [("hypertension", "blood pressure"), ("sepsis", "septic"), ("diabetes", "metformin")]

    def __init__(self) -> None:
        self.passage_calls = 0

    def _vector(self, text: str) -> list[float]:
        text = text.lower()
        return [float(sum(text.count(word) for word in group)) + 0.01 for group in self.concepts]

    def embed_passages(self, texts):
        self.passage_calls += 1
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


def test_bm25_prefers_passages_with_more_query_terms():
    bm25 = BM25Index([["sepsis", "antibiotic"], ["sepsis", "fluid"], ["diabetes", "metformin"]])
    scores = bm25.scores(["sepsis", "antibiotic"])
    assert scores[0] > scores[1] > 0
    assert 2 not in scores
    assert scores[0] <= bm25.max_score(["sepsis", "antibiotic"])


def test_top_result_is_on_topic(index: CorpusIndex):
    retriever = HybridRetriever(index)
    top = retriever.retrieve("Which vasopressor is first-line in septic shock?")[0]
    assert top.document.doc_type is DocType.PROTOCOL
    assert top.chunk.section == "Vasopressors"
    assert 0.0 < top.lexical_relevance <= 1.0
    # The passage says "first-line vasopressor" but not "septic shock": partial coverage.
    assert set(top.matched_terms) == {"vasopressor", "first", "lin"}  # normalized forms
    assert 0.5 < top.query_coverage < 1.0
    assert retriever.document_mentions(top.document.doc_id, "septic")


def test_abbreviation_matches_spelled_out_term(index: CorpusIndex):
    retriever = HybridRetriever(index)
    weights = retriever.term_weights("first-line drug for HTN")
    assert "hypertension" in weights and "htn" not in weights
    top = retriever.retrieve("first-line drug for HTN")[0]
    assert "hypertension" in top.document.title.lower()


def test_condition_outweighs_generic_words(index: CorpusIndex):
    weights = HybridRetriever(index).term_weights("treatment of sepsis with malaria")
    assert weights["sepsis"] > weights["treatment"]
    # A term the corpus never uses still counts against coverage.
    assert weights["malaria"] >= weights["sepsis"]


def test_filters_by_document_type_and_year(index: CorpusIndex):
    retriever = HybridRetriever(index)
    papers = retriever.retrieve("antibiotics in septic shock", doc_types=[DocType.RESEARCH_PAPER])
    assert papers and all(r.document.doc_type is DocType.RESEARCH_PAPER for r in papers)
    recent = retriever.retrieve("antibiotics in septic shock", min_year=2020)
    assert recent and all(r.document.year >= 2020 for r in recent)


def test_results_are_capped_per_document(index: CorpusIndex):
    results = HybridRetriever(index).retrieve("hypertension blood pressure", top_k=10)
    counts: dict[str, int] = {}
    for result in results:
        counts[result.document.doc_id] = counts.get(result.document.doc_id, 0) + 1
    assert max(counts.values()) <= 3


def test_empty_or_stopword_only_query_returns_nothing(index: CorpusIndex):
    assert HybridRetriever(index).retrieve("what is the") == []


def test_dense_ranking_is_fused_and_cached(index: CorpusIndex, tmp_path: Path):
    cache = tmp_path / "embeddings.bin"
    embedder = KeywordEmbedder()
    retriever = HybridRetriever(index, embedder, cache)

    # "urosepsis" is not a word in the corpus, so BM25 finds nothing; the embedder maps
    # it to the sepsis concept, so only the dense ranking can surface the sepsis sources.
    results = retriever.retrieve("urosepsis")
    assert results[0].query_coverage == 0.0
    assert results[0].dense_similarity > 0.9
    assert "sepsis" in results[0].document.doc_id
    assert cache.exists() and cache.with_suffix(".json").exists()

    again = KeywordEmbedder()
    HybridRetriever(index, again, cache)
    assert again.passage_calls == 0  # vectors came from the cache
