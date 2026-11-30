from pathlib import Path

from medrag import CorpusIndex, DocType
from medrag.ingest import infer_doc_type, load_document, parse_front_matter
from medrag.text import expand_query, query_terms, split_sentences

DOC = """---
title: "Asthma Care: A Test Guideline"
doc_type: guideline
organization: Test Body
year: 2021
synthetic: true
---

> [!CAUTION]
> This notice must not be indexed.

# Asthma Care

Intro sentence one. Intro sentence two, e.g. with an abbreviation. Intro sentence three.

## Treatment

### Relievers

- Offer a reliever inhaler.
- Review inhaler technique.

| Step | Drug |
|------|------|
| 1 | Reliever |
"""


def test_front_matter_keeps_colons_in_values():
    meta, body = parse_front_matter(DOC)
    assert meta["title"] == "Asthma Care: A Test Guideline"
    assert meta["year"] == "2021"
    assert body.lstrip().startswith("> [!CAUTION]")


def test_load_document_metadata_sections_and_alert_skipping(tmp_path: Path):
    path = tmp_path / "asthma.md"
    path.write_text(DOC, encoding="utf-8")
    document, chunks = load_document(path, root=tmp_path)

    assert document.doc_id == "asthma"
    assert document.doc_type is DocType.GUIDELINE
    assert document.year == 2021 and document.synthetic
    assert not any("must not be indexed" in c.text for c in chunks)
    assert {c.section for c in chunks} == {None, "Treatment > Relievers"}
    relievers = next(c for c in chunks if c.section == "Treatment > Relievers")
    assert "- Offer a reliever inhaler.\n- Review inhaler technique." in relievers.text
    assert "1 | Reliever" in relievers.text and "---" not in relievers.text


def test_chunks_respect_word_budget_and_overlap(tmp_path: Path):
    sentences = [f"Sentence number {i} has exactly seven words." for i in range(30)]
    path = tmp_path / "long.txt"
    path.write_text(" ".join(sentences), encoding="utf-8")
    _, chunks = load_document(path, max_words=40, overlap_units=1)

    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 40 for c in chunks)
    # The last sentence of each chunk opens the next one.
    assert chunks[1].text.startswith(split_sentences(chunks[0].text)[-1])


def _one_page_pdf(text: str) -> bytes:
    """A minimal valid single-page PDF containing one line of text."""
    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)


def test_pdf_ingestion_with_sidecar_metadata(tmp_path: Path):
    pdf = tmp_path / "oxygen.pdf"
    pdf.write_bytes(_one_page_pdf("Give oxygen to hypoxic adults. Reassess within one hour."))
    (tmp_path / "oxygen.pdf.meta").write_text(
        "title: Oxygen Therapy Protocol\ndoc_type: protocol\nyear: 2024\n", encoding="utf-8"
    )

    corpus = CorpusIndex()
    added = corpus.ingest(tmp_path)

    assert [d.doc_id for d in added] == ["oxygen"]  # the .meta sidecar is not a document
    (document,) = added
    assert document.title == "Oxygen Therapy Protocol"
    assert document.doc_type is DocType.PROTOCOL and document.year == 2024
    (chunk,) = corpus.chunks
    assert chunk.page == 1 and chunk.section is None
    assert chunk.text == "Give oxygen to hypoxic adults. Reassess within one hour."


def test_doc_type_inferred_from_folder_then_filename():
    assert infer_doc_type(None, Path("protocols/sepsis.md")) is DocType.PROTOCOL
    assert infer_doc_type(None, Path("misc/aspirin-trial.pdf")) is DocType.RESEARCH_PAPER
    assert infer_doc_type("Research Paper", Path("x.md")) is DocType.RESEARCH_PAPER
    assert infer_doc_type(None, Path("notes.md")) is DocType.OTHER


def test_index_round_trip_and_replace(tmp_path: Path, index: CorpusIndex):
    target = tmp_path / "index.json"
    index.save(target)
    loaded = CorpusIndex.load(target)
    assert loaded.documents == index.documents
    assert [c.chunk_id for c in loaded.chunks] == [c.chunk_id for c in index.chunks]

    before = len(loaded.chunks)
    document = next(iter(loaded.documents.values()))
    loaded.add(document, [c for c in loaded.chunks if c.doc_id == document.doc_id])
    assert len(loaded.chunks) == before  # re-adding a document replaces it


def test_sentence_splitting_and_query_terms():
    assert split_sentences("Give fluids, e.g. crystalloid. Then reassess.") == [
        "Give fluids, e.g. crystalloid.",
        "Then reassess.",
    ]
    assert "hypertension" in expand_query("first-line for HTN")
    # Stopwords and question filler are dropped; plurals are folded.
    assert query_terms("What antibiotics are recommended for the patient?") == ["antibiotic"]
