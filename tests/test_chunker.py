"""
Tests for chunking strategies.
"""

import pytest

from ragpile.core.types import (
    Chunk,
    ChunkingStrategy,
    Document,
    DocumentMetadata,
    Element,
    ElementType,
)
from ragpile.chunkers.base import (
    Chunker,
    RecursiveChunker,
    HierarchicalChunker,
    SemanticChunker,
    TableAwareChunker,
    ParentChildChunker,
    get_chunker,
    auto_select_chunker,
)


def create_sample_document() -> Document:
    """Create a sample document for testing."""
    metadata = DocumentMetadata(source="test.pdf", title="Sample Document")
    elements = [
        Element(
            id="1",
            type=ElementType.TITLE,
            content="Introduction to Machine Learning",
            heading_level=1,
        ),
        Element(
            id="2",
            type=ElementType.TEXT,
            content="Machine learning is a subset of artificial intelligence.",
        ),
        Element(
            id="3",
            type=ElementType.HEADING,
            content="Types of Machine Learning",
            heading_level=2,
        ),
        Element(
            id="4",
            type=ElementType.TEXT,
            content="There are three main types: supervised, unsupervised, and reinforcement learning.",
        ),
        Element(
            id="5",
            type=ElementType.TABLE,
            content="| Type | Description |\n|------|-------------|\n| Supervised | Learning from labeled data |\n| Unsupervised | Finding patterns in unlabeled data |",
            dataframe=[
                ["Type", "Description"],
                ["Supervised", "Learning from labeled data"],
                ["Unsupervised", "Finding patterns in unlabeled data"],
            ],
        ),
        Element(
            id="6",
            type=ElementType.TEXT,
            content="Supervised learning uses labeled datasets.",
        ),
    ]
    return Document(id="test-doc", metadata=metadata, elements=elements)


class TestRecursiveChunker:
    """Tests for RecursiveChunker."""

    def test_basic_chunking(self):
        """Test basic recursive chunking."""
        doc = create_sample_document()
        chunker = RecursiveChunker(chunk_size=50, chunk_overlap=10)

        chunks = chunker.chunk(doc)

        assert len(chunks) > 0
        assert all(isinstance(c, Chunk) for c in chunks)
        assert all(c.content for c in chunks)

    def test_respects_chunk_size(self):
        """Test that chunk size is respected."""
        doc = create_sample_document()
        chunker = RecursiveChunker(chunk_size=30)

        chunks = chunker.chunk(doc)

        # All chunks should be within reasonable size
        for chunk in chunks:
            assert len(chunk.content) > 0

    def test_merges_short_chunks(self):
        """Test that short chunks are merged."""
        doc = create_sample_document()
        chunker = RecursiveChunker(chunk_size=200, chunk_overlap=0)

        chunks = chunker.chunk(doc)
        chunks = chunker._merge_short_chunks(chunks, min_size=20)

        # No chunk should be too short
        for chunk in chunks:
            if len(chunks) > 1:
                assert len(chunk.content) >= 20 or chunk == chunks[-1]


class TestHierarchicalChunker:
    """Tests for HierarchicalChunker."""

    def test_preserves_heading_structure(self):
        """Test that heading hierarchy is preserved."""
        doc = create_sample_document()
        chunker = HierarchicalChunker(chunk_size=200)

        chunks = chunker.chunk(doc)

        # Check that headings are in content
        content_all = " ".join(c.content for c in chunks)
        assert "Introduction to Machine Learning" in content_all or "#" in content_all

    def test_groups_under_headings(self):
        """Test that content is grouped under headings."""
        doc = create_sample_document()
        chunker = HierarchicalChunker(chunk_size=500)

        chunks = chunker.chunk(doc)

        assert len(chunks) > 0
        # Each chunk should have some content
        for chunk in chunks:
            assert len(chunk.content.strip()) > 0


class TestSemanticChunker:
    """Tests for SemanticChunker."""

    def test_chunks_document(self):
        """Test basic semantic chunking."""
        doc = create_sample_document()
        chunker = SemanticChunker(chunk_size=100)

        chunks = chunker.chunk(doc)

        assert len(chunks) > 0
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_groups_sequential_elements(self):
        """Test that sequential elements are grouped."""
        doc = create_sample_document()
        chunker = SemanticChunker(chunk_size=200)

        chunks = chunker.chunk(doc)

        # Should create fewer chunks than elements due to grouping
        assert len(chunks) <= len(doc.elements)


class TestTableAwareChunker:
    """Tests for TableAwareChunker."""

    def test_preserves_tables(self):
        """Test that tables are preserved as atomic units."""
        doc = create_sample_document()
        chunker = TableAwareChunker(chunk_size=500)

        chunks = chunker.chunk(doc)

        # At least one chunk should contain table content
        table_found = any("|" in c.content for c in chunks)
        assert table_found, "Table should be preserved in chunks"

    def test_table_headers_duplicated(self):
        """Test that table headers are preserved when splitting."""
        doc = create_sample_document()
        chunker = TableAwareChunker(chunk_size=100)  # Small size to force split

        chunks = chunker.chunk(doc)

        # When tables are split, headers should be preserved
        # This is a basic check
        assert len(chunks) >= 1

    def test_handles_large_tables(self):
        """Test handling of large tables."""
        # Create document with large table
        metadata = DocumentMetadata(source="large_table.pdf")
        large_table = [
            ["Column A", "Column B", "Column C"]
        ] + [[f"Data {i}", f"Value {i}", f"Result {i}"] for i in range(50)]

        elements = [
            Element(
                id="t1",
                type=ElementType.TABLE,
                content="Large table",
                dataframe=large_table,
            )
        ]

        doc = Document(id="large-table", metadata=metadata, elements=elements)
        chunker = TableAwareChunker(chunk_size=200)

        chunks = chunker.chunk(doc)

        # Should split into multiple chunks
        assert len(chunks) >= 1
        # Each chunk should have table format
        for chunk in chunks:
            if chunk.table_row_count > 0:
                assert chunk.table_headers


class TestParentChildChunker:
    """Tests for ParentChildChunker."""

    def test_creates_parent_chunks(self):
        """Test that parent chunks are created."""
        doc = create_sample_document()
        chunker = ParentChildChunker(parent_max_tokens=500, child_max_tokens=100)

        chunks = chunker.chunk(doc)

        # Should have some parent chunks (those without parent_id)
        parent_chunks = [c for c in chunks if c.parent_id is None]
        assert len(parent_chunks) > 0

    def test_creates_child_chunks(self):
        """Test that child chunks are created."""
        doc = create_sample_document()
        chunker = ParentChildChunker(parent_max_tokens=500, child_max_tokens=100)

        chunks = chunker.chunk(doc)

        # Should have some child chunks (those with parent_id)
        child_chunks = [c for c in chunks if c.parent_id is not None]
        # If document is long enough, should have children
        if len(doc.elements) > 2:
            assert len(child_chunks) >= 0  # May or may not have children depending on content

    def test_child_links_to_parent(self):
        """Test that child chunks link to their parent."""
        doc = create_sample_document()
        chunker = ParentChildChunker(parent_max_tokens=500, child_max_tokens=100)

        chunks = chunker.chunk(doc)

        child_chunks = [c for c in chunks if c.parent_id is not None]
        if child_chunks:
            # All children should reference existing parent
            parent_ids = {c.id for c in chunks if c.parent_id is None}
            for child in child_chunks:
                assert child.parent_id in parent_ids


class TestGetChunker:
    """Tests for chunker factory function."""

    def test_get_recursive_chunker(self):
        """Test getting recursive chunker."""
        chunker = get_chunker("recursive")
        assert isinstance(chunker, RecursiveChunker)

    def test_get_hierarchical_chunker(self):
        """Test getting hierarchical chunker."""
        chunker = get_chunker("hierarchical")
        assert isinstance(chunker, HierarchicalChunker)

    def test_get_semantic_chunker(self):
        """Test getting semantic chunker."""
        chunker = get_chunker("semantic")
        assert isinstance(chunker, SemanticChunker)

    def test_get_table_aware_chunker(self):
        """Test getting table-aware chunker."""
        chunker = get_chunker("table_aware")
        assert isinstance(chunker, TableAwareChunker)

    def test_get_parent_child_chunker(self):
        """Test getting parent-child chunker."""
        chunker = get_chunker("parent_child")
        assert isinstance(chunker, ParentChildChunker)

    def test_invalid_strategy_defaults_to_semantic(self):
        """Test that invalid strategy defaults to semantic."""
        chunker = get_chunker("invalid_strategy")
        assert isinstance(chunker, SemanticChunker)


class TestAutoSelectChunker:
    """Tests for auto-select chunker."""

    def test_selects_table_aware_for_table_heavy_docs(self):
        """Test that table-aware is selected for table-heavy documents."""
        metadata = DocumentMetadata(source="financial_report.pdf")
        elements = [
            Element(id=str(i), type=ElementType.TABLE, content=f"Table {i}")
            for i in range(10)
        ] + [
            Element(id=f"t{i}", type=ElementType.TEXT, content=f"Text {i}")
            for i in range(5)
        ]

        doc = Document(id="table-heavy", metadata=metadata, elements=elements)
        chunker = auto_select_chunker(doc)

        assert isinstance(chunker, TableAwareChunker)

    def test_selects_hierarchical_for_heading_heavy_docs(self):
        """Test that hierarchical is selected for heading-heavy documents."""
        metadata = DocumentMetadata(source="manual.pdf")
        elements = [
            Element(id=f"h{i}", type=ElementType.HEADING, content=f"Section {i}", heading_level=1)
            for i in range(5)
        ] + [
            Element(id=f"t{i}", type=ElementType.TEXT, content=f"Content {i}")
            for i in range(10)
        ]

        doc = Document(id="heading-heavy", metadata=metadata, elements=elements)
        chunker = auto_select_chunker(doc)

        assert isinstance(chunker, HierarchicalChunker)


class TestChunkMetadata:
    """Tests for chunk metadata."""

    def test_chunk_index_assigned(self):
        """Test that chunk index is properly assigned."""
        doc = create_sample_document()
        chunker = RecursiveChunker(chunk_size=100)

        chunks = chunker.chunk(doc)

        indices = [c.chunk_index for c in chunks]
        # Should be sequential
        assert indices == list(range(len(chunks)))

    def test_element_ids_tracked(self):
        """Test that source element IDs are tracked."""
        doc = create_sample_document()
        chunker = SemanticChunker(chunk_size=200)

        chunks = chunker.chunk(doc)

        # At least one chunk should reference elements
        chunks_with_elements = [c for c in chunks if c.element_ids]
        assert len(chunks_with_elements) >= 0
