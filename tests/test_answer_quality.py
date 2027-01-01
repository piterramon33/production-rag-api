"""Inflection folding, curated synonyms and stated-scope exclusions."""

from pathlib import Path

from medrag import CorpusIndex, MedicalRAG
from medrag.retrieval import HybridRetriever
from medrag.text import expand_query, label_terms, tokenize


def _corpus(tmp_path: Path, **documents: str) -> CorpusIndex:
    for name, body in documents.items():
        (tmp_path / f"{name}.md").write_text(body, encoding="utf-8")
    index = CorpusIndex()
    index.ingest(tmp_path)
    return index


T2D = """---
title: Type 2 Diabetes in Adults
doc_type: guideline
year: 2024
---

## Scope

This guideline does not cover type 1 diabetes or children.

## Treatment

Metformin is the first-line drug for adults with type 2 diabetes. Review treatment 3 months
after any change. Type 1 diabetes requires insulin from diagnosis, which is managed elsewhere.
"""


def test_regular_inflections_meet_their_base_form():
    assert tokenize("reviewed review") == ["review", "review"]
    assert tokenize("started starting start") == ["start", "start", "start"]
    assert tokenize("dose dosed dosing") == ["dos", "dos", "dos"]
    assert tokenize("stopped stop") == ["stop", "stop"]


def test_folding_leaves_short_eed_and_numeric_words_alone():
    assert tokenize("need bleeding added falling 130/80 type 2") == [
        "need", "bleed", "add", "fall", "130", "80", "typ", "2",
    ]


def test_curated_synonyms_are_spelled_out_like_abbreviations():
    assert "vasopressor" in expand_query("Which pressor first?")
    assert "children" in expand_query("paediatric sepsis")


def test_messages_show_terms_as_the_user_wrote_them():
    assert label_terms(["diabet", "review"], "Was type 2 diabetes reviewed?") == "diabetes, reviewed"


def test_a_term_named_only_in_a_scope_exclusion_is_excluded(tmp_path: Path):
    retriever = HybridRetriever(_corpus(tmp_path, t2d=T2D))
    assert retriever.excludes("t2d", "children")
    assert not retriever.document_mentions("t2d", "children")


def test_an_exclusion_never_removes_the_documents_own_topic(tmp_path: Path):
    # "does not cover type 1 diabetes" must not exclude "diabetes" from a type 2 guideline,
    # and "1" is discussed elsewhere in the document, so it is not excluded either.
    retriever = HybridRetriever(_corpus(tmp_path, t2d=T2D))
    for term in tokenize("type 1 diabetes"):
        assert not retriever.excludes("t2d", term)
    answer = MedicalRAG(retriever.index).ask("How soon should type 2 diabetes treatment be reviewed?")
    assert not answer.abstained
    assert "3 months" in answer.text()


def test_content_statements_are_not_scope_exclusions(tmp_path: Path):
    htn = """---
title: Hypertension in Adults
doc_type: guideline
year: 2024
---

## Treatment

First-line treatment does not include beta blockers. This drug is not intended for use in
pregnancy. The guideline does not cover children, which are covered by a separate guideline.
"""
    retriever = HybridRetriever(_corpus(tmp_path, htn=htn))
    assert not retriever.excludes("htn", "beta")
    assert not retriever.excludes("htn", "pregnancy")
    assert retriever.excludes("htn", "children")
    assert not retriever.excludes("htn", "separate")  # after the clause boundary
    answer = MedicalRAG(retriever.index).ask("Are beta blockers first-line for hypertension?")
    assert not answer.abstained
    assert "does not include beta blockers" in answer.text()


class FlatEmbedder:
    """Every text gets the same vector, so every passage is a perfect semantic match."""

    name = "flat-test-embedder"

    def embed_passages(self, texts):
        return [[1.0, 1.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 1.0]


def test_dense_similarity_ranks_but_does_not_vouch_on_its_own(index: CorpusIndex):
    # The adult guideline shares "hypertension" and "treat", 28% of the question's weight.
    question = "How should hypertension be treated in children?"
    answer = MedicalRAG(index, embedder=FlatEmbedder()).ask(question)
    assert answer.retrieved and answer.retrieved[0].dense_similarity > 0.99
    assert answer.abstained and not answer.citations

    # Opting in to a similarity floor restores the old behaviour, which answers it.
    trusting = MedicalRAG(index, embedder=FlatEmbedder(), min_dense_similarity=0.6)
    assert not trusting.ask(question).abstained


def test_a_source_that_excludes_the_population_does_not_answer_for_it(tmp_path: Path):
    answer = MedicalRAG(_corpus(tmp_path, t2d=T2D)).ask(
        "Which drug is first-line for children with type 2 diabetes?"
    )
    assert answer.abstained and not answer.citations
    assert "does not cover children" in answer.text()
    assert "Type 2 Diabetes in Adults" in answer.text()
    assert answer.retrieved  # the closest passages stay listed for reference


def test_another_source_can_still_answer_what_one_excludes(tmp_path: Path):
    paediatric = """---
title: Diabetes in Children and Young People
doc_type: guideline
year: 2024
---

## Treatment

Metformin is the first-line drug for children with type 2 diabetes aged 10 years or older.
"""
    answer = MedicalRAG(_corpus(tmp_path, t2d=T2D, paeds=paediatric)).ask(
        "Which drug is first-line for children with type 2 diabetes?"
    )
    assert not answer.abstained
    assert {c.doc_id for c in answer.citations} == {"paeds"}
    assert any("does not cover children" in w for w in answer.warnings)


def _stray(index: CorpusIndex, question: str) -> set[str]:
    retriever = HybridRetriever(index)
    return set(retriever.stray_terms(retriever.term_weights(question)))


def test_a_word_used_only_about_something_else_does_not_pick_the_passage(index: CorpusIndex):
    # "recognise" appears once, about hypoglycaemia; "controlled" once, in "controlled trial".
    assert _stray(index, "How is sepsis recognised?") == {"recognis"}
    question = "How often should blood pressure be reviewed once it is controlled?"
    assert _stray(index, question) == {"controll"}
    answer = MedicalRAG(index).ask(question)
    assert "once a year" in answer.text() and "trial" not in answer.text()
    # The word is still reported, so the reader knows the source does not use it.
    assert any("controlled" in warning for warning in answer.warnings)


def test_a_rare_word_that_is_the_subject_keeps_its_weight(index: CorpusIndex):
    assert not _stray(index, "Which vasopressor is first-line in septic shock?")
    assert "metformin" not in _stray(index, "Is metformin used in type 2 diabetes?")
    assert "ambulatory" not in _stray(index, "When is ambulatory blood pressure used?")


def test_terms_never_used_together_all_count_when_none_titles_a_document(index: CorpusIndex):
    assert not _stray(index, "Do sulfonylureas change lactate?")


def _incidental(index: CorpusIndex, question: str) -> bool:
    retriever = HybridRetriever(index)
    return retriever.only_incidental_overlap(retriever.term_weights(question))


def test_a_question_sharing_only_passing_words_abstains(index: CorpusIndex):
    # The library never mentions malaria and uses "recognise" once, about hypoglycaemia.
    assert _incidental(index, "How is malaria recognised?")
    answer = MedicalRAG(index).ask("How is malaria recognised?")
    assert answer.abstained
    reason = " ".join(answer.confidence.rationale)
    assert "malaria" in reason and "recognised" in reason and "in passing" in reason


def test_an_unknown_word_next_to_a_topic_word_does_not_block_the_answer(index: CorpusIndex):
    question = "Which vasopressor is first-line for a hospitalised adult in septic shock?"
    assert not _incidental(index, question)
    assert not MedicalRAG(index).ask(question).abstained
    assert not _incidental(index, "How is septic shock recognised?")


def test_the_rule_needs_an_unknown_word(index: CorpusIndex):
    # Every word is in the library, so overlap is not the reason to abstain here.
    assert not _incidental(index, "Do sulfonylureas change lactate?")


def test_a_sentence_stating_the_rest_of_the_question_beats_a_wrong_subject(index: CorpusIndex):
    # "checked" is the rarest matched word, but only "Check serum creatinine..." uses it.
    question = "How soon should blood pressure be checked at routine follow-up after changing treatment?"
    answer = MedicalRAG(index).ask(question)
    assert not answer.abstained
    assert "within 4 weeks" in answer.text() and "creatinine" not in answer.text()


def test_a_sentence_sharing_only_the_setting_still_stays_out(index: CorpusIndex):
    text = MedicalRAG(index).ask("Which pressor should be started first for a patient in septic shock?").text()
    assert "Norepinephrine is the first-line vasopressor" in text
    assert "antibiotics" not in text and "cohort" not in text.lower()


def test_the_rare_word_still_leads_when_it_is_the_subject(index: CorpusIndex):
    text = MedicalRAG(index).ask("When should potassium be checked after starting an ACE inhibitor?").text()
    assert "1 to 2 weeks" in text


def test_a_heading_word_in_every_document_does_not_name_the_topic(index: CorpusIndex):
    # Every guideline has a "treatment" section, and the library never mentions cholesterol.
    question = "How soon should cholesterol be checked after changing treatment?"
    assert _incidental(index, question)
    answer = MedicalRAG(index).ask(question)
    assert answer.abstained
    assert "creatinine" not in answer.text().split("closest passages")[0]


def test_a_heading_word_some_documents_lack_still_names_the_topic(index: CorpusIndex):
    # "adult" and "treatment" are in every document, "hypertension" heads only some.
    question = "What is the first-line drug treatment for adults with hypertension?"
    assert not _incidental(index, question)
    answer = MedicalRAG(index).ask(question)
    assert not answer.abstained and "ACE inhibitors" in answer.text()
    assert not _incidental(index, "How quickly should antibiotics be given to a hospitalised adult with sepsis?")


def test_a_single_document_keeps_its_headings(tmp_path: Path):
    # With one document every word is in every document, so that cannot rule a heading out.
    retriever = HybridRetriever(_corpus(tmp_path, t2d=T2D))
    assert not retriever.only_incidental_overlap(
        retriever.term_weights("How soon should treatment be reviewed in pregnancy?")
    )


def test_a_sentence_need_not_restate_its_guidelines_title(index: CorpusIndex):
    # "type 2 diabetes" is only in the guideline's title, and the guideline says "Review",
    # not "checked", so the answer carries little of the question but most of what the
    # title leaves open.
    answer = MedicalRAG(index).ask(
        "When should treatment be checked after a change in type 2 diabetes?"
    )
    assert not answer.abstained
    assert "3 months" in answer.text() and "Metformin" not in answer.text()


def test_the_title_discount_does_not_let_weaker_sentences_ride_along(index: CorpusIndex):
    # The discount only lowers the minimum; sentences still compete on the whole question.
    answer = MedicalRAG(index).ask(
        "What HbA1c target is recommended for most adults with type 2 diabetes?"
    )
    assert "below 7%" in answer.text() and "second drug" not in answer.text()


def test_an_answer_that_only_restates_the_title_is_withheld(index: CorpusIndex):
    # "cholesterol" is nowhere in the library; the sentences found share only "type 2 diabetes".
    answer = MedicalRAG(index).ask("When should cholesterol be checked in type 2 diabetes?")
    assert answer.abstained
    assert "cholesterol" in " ".join(answer.confidence.rationale)


def test_a_section_heading_the_question_names_still_counts(index: CorpusIndex):
    # "elderly" is unknown, but "glycaemic target" names the section that answers it.
    answer = MedicalRAG(index).ask("What glycaemic target suits elderly adults with type 2 diabetes?")
    assert not answer.abstained and "below 7%" in answer.text()
