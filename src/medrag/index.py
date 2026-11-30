"""The corpus index: source documents and their chunks, persisted as one JSON file."""

from __future__ import annotations

import json
from pathlib import Path

from .ingest import iter_source_files, load_document
from .models import Chunk, SourceDocument

INDEX_VERSION = 1
DEFAULT_INDEX_PATH = Path(".medrag") / "index.json"


class CorpusIndex:
    def __init__(self) -> None:
        self.documents: dict[str, SourceDocument] = {}
        self.chunks: list[Chunk] = []

    def add(self, document: SourceDocument, chunks: list[Chunk]) -> None:
        """Add a document, replacing any earlier version with the same id."""
        self.remove(document.doc_id)
        self.documents[document.doc_id] = document
        self.chunks.extend(chunks)

    def remove(self, doc_id: str) -> None:
        if self.documents.pop(doc_id, None) is not None:
            self.chunks = [c for c in self.chunks if c.doc_id != doc_id]

    def ingest(self, path: Path, **chunking: int) -> list[SourceDocument]:
        """Ingest a file or every supported file under a directory."""
        path = Path(path)
        root = path if path.is_dir() else path.parent
        added: list[SourceDocument] = []
        for file in iter_source_files(path):
            document, chunks = load_document(file, root=root, **chunking)
            if chunks:
                self.add(document, chunks)
                added.append(document)
        return added

    def save(self, path: Path = DEFAULT_INDEX_PATH) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": INDEX_VERSION,
            "documents": [d.model_dump(mode="json") for d in self.documents.values()],
            "chunks": [c.model_dump(mode="json") for c in self.chunks],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = DEFAULT_INDEX_PATH) -> "CorpusIndex":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("version") != INDEX_VERSION:
            raise ValueError(
                f"Index at {path} has version {payload.get('version')}; expected {INDEX_VERSION}. "
                "Re-run `medrag ingest`."
            )
        index = cls()
        for raw in payload["documents"]:
            document = SourceDocument.model_validate(raw)
            index.documents[document.doc_id] = document
        index.chunks = [Chunk.model_validate(raw) for raw in payload["chunks"]]
        return index
