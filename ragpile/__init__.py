"""RAGPile - Intelligent Document Pipeline for RAG"""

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
from ragpile.core.parser import DocumentParser, parse_document
from ragpile.core.config import get_config
from ragpile.chunkers.base import (
    Chunker,
    auto_select_chunker,
    get_chunker,
    HierarchicalChunker,
    ParentChildChunker,
    RecursiveChunker,
    SemanticChunker,
    TableAwareChunker,
)

__version__ = "0.1.0"

__all__ = [
    # Core types
    "Chunk",
    "ChunkingStrategy",
    "Document",
    "DocumentMetadata",
    "Element",
    "ElementType",
    "SearchResult",
    "VectorStore",
    # Parsing
    "DocumentParser",
    "parse_document",
    # Config
    "get_config",
    # Chunking
    "Chunker",
    "auto_select_chunker",
    "get_chunker",
    "HierarchicalChunker",
    "ParentChildChunker",
    "RecursiveChunker",
    "SemanticChunker",
    "TableAwareChunker",
]
