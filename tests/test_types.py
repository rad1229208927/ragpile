"""
Tests for core types and configuration.
"""

import pytest

from ragpile.core.types import (
    Chunk,
    ChunkingStrategy,
    Document,
    DocumentMetadata,
    Element,
    ElementType,
    SearchResult,
    TableChunk,
)


class TestDocumentMetadata:
    """Tests for DocumentMetadata."""

    def test_create_metadata(self):
        """Test creating document metadata."""
        meta = DocumentMetadata(source="test.pdf", title="Test Doc")

        assert meta.source == "test.pdf"
        assert meta.title == "Test Doc"
        assert meta.author is None

    def test_to_dict(self):
        """Test converting metadata to dict."""
        meta = DocumentMetadata(source="test.pdf", title="Test")
        d = meta.to_dict()

        assert d["source"] == "test.pdf"
        assert d["title"] == "Test"
        assert "custom" in d


class TestElement:
    """Tests for Element."""

    def test_create_text_element(self):
        """Test creating a text element."""
        elem = Element(
            type=ElementType.TEXT,
            content="Hello, world!",
            page_number=1,
        )

        assert elem.type == ElementType.TEXT
        assert elem.content == "Hello, world!"
        assert elem.is_text

    def test_create_table_element(self):
        """Test creating a table element."""
        elem = Element(
            type=ElementType.TABLE,
            content="| A | B |\n|---|---|\n| 1 | 2 |",
        )

        assert elem.is_table
        assert not elem.is_text

    def test_len(self):
        """Test element length."""
        elem = Element(content="Hello")
        assert len(elem) == 5

    def test_to_dict(self):
        """Test converting element to dict."""
        elem = Element(
            id="elem-1",
            type=ElementType.TEXT,
            content="Test content",
            page_number=1,
        )
        d = elem.to_dict()

        assert d["id"] == "elem-1"
        assert d["type"] == "text"
        assert d["content"] == "Test content"
        assert d["page_number"] == 1


class TestChunk:
    """Tests for Chunk."""

    def test_create_chunk(self):
        """Test creating a chunk."""
        chunk = Chunk(
            content="This is a test chunk.",
            tokens=6,
            element_ids=["e1", "e2"],
            chunk_index=0,
        )

        assert chunk.content == "This is a test chunk."
        assert chunk.tokens == 6
        assert len(chunk.element_ids) == 2
        assert chunk.parent_id is None

    def test_chunk_with_parent(self):
        """Test creating a child chunk with parent reference."""
        chunk = Chunk(
            content="Child content",
            parent_id="parent-123",
        )

        assert chunk.parent_id == "parent-123"

    def test_to_dict(self):
        """Test converting chunk to dict."""
        chunk = Chunk(
            id="chunk-1",
            content="Test chunk",
            tokens=2,
            chunk_index=0,
        )
        d = chunk.to_dict()

        assert d["id"] == "chunk-1"
        assert d["content"] == "Test chunk"


class TestTableChunk:
    """Tests for TableChunk."""

    def test_create_table_chunk(self):
        """Test creating a table chunk."""
        chunk = TableChunk(
            content="| A | B |\n|---|---|\n| 1 | 2 |",
            table_headers=["A", "B"],
            table_rows=[["1", "2"]],
            table_row_count=1,
        )

        assert chunk.table_headers == ["A", "B"]
        assert chunk.table_row_count == 1
        assert chunk.has_facts is False


class TestDocument:
    """Tests for Document."""

    def test_create_document(self):
        """Test creating a document."""
        meta = DocumentMetadata(source="test.pdf")
        doc = Document(metadata=meta)

        assert doc.metadata.source == "test.pdf"
        assert len(doc.elements) == 0
        assert len(doc.chunks) == 0

    def test_get_text_elements(self):
        """Test filtering text elements."""
        elements = [
            Element(type=ElementType.TEXT, content="Text 1"),
            Element(type=ElementType.TABLE, content="Table"),
            Element(type=ElementType.TEXT, content="Text 2"),
        ]
        doc = Document(elements=elements)

        text_elements = doc.get_text_elements()
        assert len(text_elements) == 2

    def test_get_table_elements(self):
        """Test filtering table elements."""
        elements = [
            Element(type=ElementType.TEXT, content="Text"),
            Element(type=ElementType.TABLE, content="Table"),
        ]
        doc = Document(elements=elements)

        table_elements = doc.get_table_elements()
        assert len(table_elements) == 1

    def test_to_dict(self):
        """Test converting document to dict."""
        meta = DocumentMetadata(source="test.pdf")
        doc = Document(id="doc-1", metadata=meta)
        d = doc.to_dict()

        assert d["id"] == "doc-1"
        assert d["metadata"]["source"] == "test.pdf"


class TestSearchResult:
    """Tests for SearchResult."""

    def test_create_search_result(self):
        """Test creating a search result."""
        chunk = Chunk(content="Test content")
        result = SearchResult(
            chunk=chunk,
            score=0.95,
            document_id="doc-1",
            document_metadata={"title": "Test"},
            rank=1,
        )

        assert result.score == 0.95
        assert result.document_id == "doc-1"
        assert result.rank == 1


class TestEnums:
    """Tests for enum types."""

    def test_chunking_strategy_values(self):
        """Test ChunkingStrategy enum values."""
        assert ChunkingStrategy.SEMANTIC == "semantic"
        assert ChunkingStrategy.HIERARCHICAL == "hierarchical"
        assert ChunkingStrategy.TABLE_AWARE == "table_aware"
        assert ChunkingStrategy.PARENT_CHILD == "parent_child"
        assert ChunkingStrategy.RECURSIVE == "recursive"

    def test_element_type_values(self):
        """Test ElementType enum values."""
        assert ElementType.TEXT == "text"
        assert ElementType.TABLE == "table"
        assert ElementType.HEADING == "heading"
        assert ElementType.IMAGE == "image"
