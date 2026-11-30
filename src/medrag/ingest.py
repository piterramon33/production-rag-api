"""Load source documents and split them into retrievable chunks.

Supported inputs: Markdown and plain text (optionally with ``key: value`` front matter)
and PDF (optionally with a ``<file>.pdf.meta`` sidecar in the same ``key: value`` format).
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from .models import Chunk, DocType, SourceDocument
from .text import split_sentences, word_count

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}

_FRONT_MATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*\r?\n", re.DOTALL)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_ALERT_START_RE = re.compile(r"^>\s*\[!\w+\]")
_BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_TABLE_RULE_RE = re.compile(r"^\s*\|?[\s:|-]+\|?\s*$")

_TYPE_ALIASES: dict[str, DocType] = {
    "guideline": DocType.GUIDELINE,
    "guidelines": DocType.GUIDELINE,
    "recommendation": DocType.GUIDELINE,
    "recommendations": DocType.GUIDELINE,
    "paper": DocType.RESEARCH_PAPER,
    "papers": DocType.RESEARCH_PAPER,
    "research": DocType.RESEARCH_PAPER,
    "research_paper": DocType.RESEARCH_PAPER,
    "study": DocType.RESEARCH_PAPER,
    "studies": DocType.RESEARCH_PAPER,
    "trial": DocType.RESEARCH_PAPER,
    "trials": DocType.RESEARCH_PAPER,
    "protocol": DocType.PROTOCOL,
    "protocols": DocType.PROTOCOL,
    "pathway": DocType.PROTOCOL,
    "pathways": DocType.PROTOCOL,
}


@dataclass
class _Section:
    heading: str | None = None
    page: int | None = None
    # (text, starts_new_block): bullets and paragraph starts begin a new block.
    units: list[tuple[str, bool]] = field(default_factory=list)


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Split leading ``---`` front matter (flat ``key: value`` lines) from the body."""
    match = _FRONT_MATTER_RE.match(text)
    if not match:
        return {}, text
    return _parse_key_values(match.group(1)), text[match.end():]


def _parse_key_values(block: str) -> dict[str, str]:
    meta: dict[str, str] = {}
    for line in block.splitlines():
        if not line.strip() or line.lstrip().startswith("#") or ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip().lower()] = value.strip().strip("\"'")
    return meta


def infer_doc_type(declared: str | None, path: Path) -> DocType:
    """Use the declared type, else a folder name, else a word in the file name."""
    if declared:
        key = declared.strip().lower().replace(" ", "_").replace("-", "_")
        if key in _TYPE_ALIASES:
            return _TYPE_ALIASES[key]
        try:
            return DocType(key)
        except ValueError:
            pass
    for part in reversed(path.parts[:-1]):
        if part.lower() in _TYPE_ALIASES:
            return _TYPE_ALIASES[part.lower()]
    for word in re.split(r"[^a-z]+", path.stem.lower()):
        if word in _TYPE_ALIASES:
            return _TYPE_ALIASES[word]
    return DocType.OTHER


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "document"


def _markdown_sections(body: str) -> tuple[str | None, list[_Section]]:
    """Walk Markdown line by line into heading-scoped sections.

    GitHub alert blocks (``> [!NOTE]`` and friends) are editorial notices about the
    file, not clinical content, so they are not indexed.
    """
    title: str | None = None
    stack: list[tuple[int, str]] = []
    sections: list[_Section] = [_Section()]
    paragraph: list[str] = []
    in_alert = False

    def flush_paragraph() -> None:
        if paragraph:
            for i, sentence in enumerate(split_sentences(" ".join(paragraph))):
                sections[-1].units.append((sentence, i == 0))
            paragraph.clear()

    for raw in body.splitlines():
        line = raw.rstrip()
        if in_alert:
            if line.lstrip().startswith(">"):
                continue
            in_alert = False
        if _ALERT_START_RE.match(line.lstrip()):
            flush_paragraph()
            in_alert = True
            continue
        heading = _HEADING_RE.match(line)
        if heading:
            flush_paragraph()
            level, text = len(heading.group(1)), heading.group(2).strip()
            if level == 1 and title is None:
                title = text
            stack = [(lvl, txt) for lvl, txt in stack if lvl < level] + [(level, text)]
            path = " > ".join(txt for lvl, txt in stack if lvl > 1)
            sections.append(_Section(heading=path or None))
            continue
        if not line.strip():
            flush_paragraph()
            continue
        if _BULLET_RE.match(line):
            flush_paragraph()
            sections[-1].units.append(("- " + _BULLET_RE.sub("", line).strip(), True))
            continue
        if line.lstrip().startswith("|"):
            flush_paragraph()
            if not _TABLE_RULE_RE.match(line):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                sections[-1].units.append((" | ".join(cells), True))
            continue
        paragraph.append(line.lstrip("> ").strip() if line.lstrip().startswith(">") else line.strip())
    flush_paragraph()
    return title, [s for s in sections if s.units]


def _pdf_sections(path: Path) -> tuple[str | None, list[_Section]]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    title = None
    if reader.metadata and reader.metadata.title:
        title = str(reader.metadata.title).strip() or None
    sections: list[_Section] = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").replace("-\n", "")
        units = [(s, i == 0) for i, s in enumerate(split_sentences(text))]
        if units:
            sections.append(_Section(page=number, units=units))
    return title, sections


def _split_long_unit(text: str, max_words: int) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]


def _pack_units(units: list[tuple[str, bool]], max_words: int, overlap_units: int) -> list[str]:
    """Greedily pack sentence units into chunks of about ``max_words`` words.

    The last ``overlap_units`` units of a chunk are repeated at the start of the next
    so a statement and its qualifier are less likely to be split apart.
    """
    normalized: list[tuple[str, bool]] = []
    for text, new_block in units:
        if word_count(text) > max_words:
            pieces = _split_long_unit(text, max_words)
            normalized.extend((p, new_block if i == 0 else False) for i, p in enumerate(pieces))
        else:
            normalized.append((text, new_block))

    chunks: list[str] = []
    current: list[tuple[str, bool]] = []
    count = 0

    def render(items: list[tuple[str, bool]]) -> str:
        out = ""
        for text, new_block in items:
            out += ("\n" if new_block and out else " " if out else "") + text
        return out

    for unit in normalized:
        words = word_count(unit[0])
        if current and count + words > max_words:
            chunks.append(render(current))
            current = current[-overlap_units:] if overlap_units else []
            count = sum(word_count(t) for t, _ in current)
        current.append(unit)
        count += words
    if current:
        chunks.append(render(current))
    return chunks


def load_document(
    path: Path,
    *,
    root: Path | None = None,
    max_words: int = 160,
    overlap_units: int = 1,
) -> tuple[SourceDocument, list[Chunk]]:
    """Read one file and return its metadata and chunks."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type: {path.name}")

    if suffix == ".pdf":
        sidecar = path.with_name(path.name + ".meta")
        meta = _parse_key_values(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
        found_title, sections = _pdf_sections(path)
    else:
        meta, body = parse_front_matter(path.read_text(encoding="utf-8-sig"))
        found_title, sections = _markdown_sections(body)

    relative = path.relative_to(root) if root and path.is_relative_to(root) else Path(path.name)
    doc_id = _slugify(str(relative.with_suffix("")))
    year = int(meta["year"]) if meta.get("year", "").isdigit() else None
    document = SourceDocument(
        doc_id=doc_id,
        title=meta.get("title") or found_title or path.stem.replace("-", " ").replace("_", " ").title(),
        doc_type=infer_doc_type(meta.get("doc_type") or meta.get("type"), relative),
        organization=meta.get("organization") or meta.get("source") or None,
        year=year,
        url=meta.get("url") or None,
        evidence_level=(meta.get("evidence_level") or "").lower().replace(" ", "_") or None,
        synthetic=meta.get("synthetic", "").lower() in {"true", "yes", "1"},
        path=relative.as_posix(),
    )

    chunks: list[Chunk] = []
    for section in sections:
        for text in _pack_units(section.units, max_words, overlap_units):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}#{len(chunks):04d}",
                    doc_id=doc_id,
                    text=text,
                    section=section.heading,
                    page=section.page,
                    position=len(chunks),
                )
            )
    return document, chunks


def iter_source_files(path: Path) -> Iterator[Path]:
    """Yield every supported file under ``path`` (or ``path`` itself), sorted."""
    path = Path(path)
    if path.is_file():
        if path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path
        return
    for candidate in sorted(path.rglob("*")):
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_SUFFIXES:
            yield candidate
