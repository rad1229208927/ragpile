"""Core modules for RAGPile."""

from ragpile.core.types import (
    Chunk,
    ChunkingStrategy,
    Document,
    DocumentMetadata,
    Element,
    ElementType,
    SearchResult,
    VectorStore,
)
from ragpile.core.config import Config, get_config
from ragpile.core.parser import DocumentParser, parse_document
from ragpile.core.pipeline import (
    DocumentPipeline,
    SearchPipeline,
    ask_question,
    ingest_document,
    search_documents,
)

__all__ = [
    "Chunk",
    "ChunkingStrategy",
    "Document",
    "DocumentMetadata",
    "Element",
    "ElementType",
    "SearchResult",
    "VectorStore",
    "Config",
    "get_config",
    "DocumentParser",
    "parse_document",
    "DocumentPipeline",
    "SearchPipeline",
    "ask_question",
    "ingest_document",
    "search_documents",
]
