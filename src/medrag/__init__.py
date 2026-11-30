"""Medical RAG assistant: cited, confidence-scored answers from your clinical library."""

from .generation import ClaudeGenerator, ExtractiveGenerator, GenerationError
from .index import CorpusIndex
from .models import Answer, Citation, Confidence, DocType, SourceDocument
from .pipeline import MedicalRAG, build_generator

__version__ = "0.2.1"

__all__ = [
    "Answer",
    "Citation",
    "ClaudeGenerator",
    "Confidence",
    "CorpusIndex",
    "DocType",
    "ExtractiveGenerator",
    "GenerationError",
    "MedicalRAG",
    "SourceDocument",
    "build_generator",
]
