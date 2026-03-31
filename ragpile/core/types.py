"""
Core data types and schemas for RAGPile.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional


class ChunkingStrategy(str, Enum):
    """Available chunking strategies."""

    SEMANTIC = "semantic"
    HIERARCHICAL = "hierarchical"
    TABLE_AWARE = "table_aware"
    PARENT_CHILD = "parent_child"
    RECURSIVE = "recursive"
    AUTO = "auto"


class VectorStore(str, Enum):
    """Supported vector stores."""

    FAISS = "faiss"
    CHROMA = "chroma"
    MEMORY = "memory"


class ElementType(str, Enum):
    """Document element types."""

    TEXT = "text"
    TABLE = "table"
    IMAGE = "image"
    CODE = "code"
    HEADING = "heading"
    LIST = "list"
    TITLE = "title"
    FOOTNOTE = "footnote"
    PAGE_BREAK = "page_break"


@dataclass
class DocumentMetadata:
    """Metadata associated with a document."""

    source: str
    title: Optional[str] = None
    author: Optional[str] = None
    created_at: Optional[datetime] = None
    modified_at: Optional[datetime] = None
    page_count: Optional[int] = None
    file_size: Optional[int] = None
    file_hash: Optional[str] = None
    language: Optional[str] = None
    custom: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "title": self.title,
            "author": self.author,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "modified_at": self.modified_at.isoformat() if self.modified_at else None,
            "page_count": self.page_count,
            "file_size": self.file_size,
            "file_hash": self.file_hash,
            "language": self.language,
            **self.custom,
        }


@dataclass
class Element:
    """A document element extracted during parsing."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    type: ElementType = ElementType.TEXT
    content: str = ""
    markdown: Optional[str] = None
    html: Optional[str] = None
    table_html: Optional[str] = None  # preserved table structure
    dataframe: Optional[list[list[str]]] = None  # table as 2D array
    page_number: Optional[int] = None
    bbox: Optional[tuple[float, float, float, float]] = None  # x1, y1, x2, y2
    section_title: Optional[str] = None  # parent heading
    heading_level: Optional[int] = None  # H1=1, H2=2, etc.
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type.value,
            "content": self.content,
            "markdown": self.markdown,
            "page_number": self.page_number,
            "section_title": self.section_title,
            "heading_level": self.heading_level,
            "metadata": self.metadata,
        }

    def __len__(self) -> int:
        """Return character count of content."""
        return len(self.content)

    @property
    def is_table(self) -> bool:
        return self.type == ElementType.TABLE

    @property
    def is_text(self) -> bool:
        return self.type in {ElementType.TEXT, ElementType.HEADING, ElementType.TITLE}


@dataclass
class Chunk:
    """A chunk produced by a chunker."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    content: str = ""
    content_md: Optional[str] = None  # markdown formatted
    tokens: int = 0
    element_ids: list[str] = field(default_factory=list)  # source elements
    chunk_index: int = 0
    parent_id: Optional[str] = None  # for parent_child strategy
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "content": self.content,
            "content_md": self.content_md,
            "tokens": self.tokens,
            "element_ids": self.element_ids,
            "chunk_index": self.chunk_index,
            "parent_id": self.parent_id,
            "metadata": self.metadata,
        }

    def __len__(self) -> int:
        return len(self.content)


@dataclass
class Document:
    """A parsed document with its elements and chunks."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    metadata: DocumentMetadata = None  # type: ignore
    elements: list[Element] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    parsed_at: datetime = field(default_factory=datetime.utcnow)

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = DocumentMetadata(source="")

    def __len__(self) -> int:
        return len(self.elements)

    def get_text_elements(self) -> list[Element]:
        return [e for e in self.elements if e.is_text]

    def get_table_elements(self) -> list[Element]:
        return [e for e in self.elements if e.is_table]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "metadata": self.metadata.to_dict(),
            "elements": [e.to_dict() for e in self.elements],
            "chunks": [c.to_dict() for c in self.chunks],
            "parsed_at": self.parsed_at.isoformat(),
        }


@dataclass
class SearchResult:
    """A search result with relevance score."""

    chunk: Chunk
    score: float
    document_id: str
    document_metadata: dict[str, Any]
    rank: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk": self.chunk.to_dict(),
            "score": self.score,
            "document_id": self.document_id,
            "document_metadata": self.document_metadata,
            "rank": self.rank,
        }


@dataclass
class TableChunk(Chunk):
    """A specialized chunk for table content."""

    table_headers: list[str] = field(default_factory=list)
    table_rows: list[list[str]] = field(default_factory=list)
    table_row_count: int = 0
    has_facts: bool = False  # normalized for factual retrieval

    def __post_init__(self):
        super().__post_init__()
        if self.dataframe:
            self.table_row_count = len(self.dataframe) - 1  # exclude header
