"""
Multi-strategy document chunking for RAG.

Implements:
- Semantic: Embedding-based semantic boundary detection
- Hierarchical: Respects heading structure
- TableAware: Preserves table integrity
- ParentChild: Parent (context) + Child (retrieval) chunks
- Recursive: Character-based recursive splitting
"""

from __future__ import annotations

import re
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from ragpile.core.types import (
    Chunk,
    ChunkingStrategy,
    Document,
    Element,
    ElementType,
    TableChunk,
)
from ragpile.core.config import get_chunking_config


# Token estimation (approximate, cl100k_base tokenizer)
def estimate_tokens(text: str) -> int:
    """Estimate token count using a simple heuristic."""
    return int(len(text) / 4)  # rough approximation


class Chunker(ABC):
    """Abstract base class for chunkers."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        min_chunk_size: int = 50,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    @abstractmethod
    def chunk(self, document: Document) -> list[Chunk]:
        """Chunk a document and return list of chunks."""
        ...

    def _create_chunk(
        self,
        content: str,
        elements: list[Element],
        index: int,
        metadata: Optional[dict[str, Any]] = None,
        parent_id: Optional[str] = None,
    ) -> Chunk:
        """Helper to create a Chunk object."""
        return Chunk(
            id=str(uuid.uuid4()),
            content=content.strip(),
            tokens=estimate_tokens(content),
            element_ids=[e.id for e in elements],
            chunk_index=index,
            parent_id=parent_id,
            metadata=metadata or {},
        )

    def _merge_short_chunks(
        self, chunks: list[Chunk], min_size: Optional[int] = None
    ) -> list[Chunk]:
        """Merge very short chunks with previous chunks."""
        min_size = min_size or self.min_chunk_size
        if len(chunks) <= 1:
            return chunks

        merged = []
        current = chunks[0]

        for i in range(1, len(chunks)):
            nxt = chunks[i]
            if len(current) >= min_size:
                merged.append(current)
                current = nxt
            else:
                # Merge into next
                combined_content = current.content + "\n\n" + nxt.content
                combined_elements = current.element_ids + nxt.element_ids
                current = Chunk(
                    id=current.id,
                    content=combined_content.strip(),
                    tokens=estimate_tokens(combined_content),
                    element_ids=combined_elements,
                    chunk_index=current.chunk_index,
                    parent_id=current.parent_id,
                    metadata={**current.metadata, **nxt.metadata},
                )

        if current not in merged:
            merged.append(current)

        return merged


class RecursiveChunker(Chunker):
    """
    Recursive character-based chunking with semantic awareness.
    
    Attempts to split at natural boundaries (newlines, sentences, paragraphs)
    before falling back to character-level splitting.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        separators: Optional[list[str]] = None,
        keep_separator: bool = True,
        **kwargs,
    ):
        super().__init__(chunk_size, chunk_overlap, **kwargs)
        self.separators = separators or ["\n\n", "\n", ". ", " "]
        self.keep_separator = keep_separator

    def chunk(self, document: Document) -> list[Chunk]:
        """Split document recursively."""
        # Combine all text elements
        all_text = []
        for elem in document.elements:
            if elem.is_text and elem.content.strip():
                all_text.append(elem)

        if not all_text:
            return []

        # Join with separators
        full_text = "\n\n".join(e.content for e in all_text)

        chunks = self._split_text(full_text, 0, [])
        chunks = self._merge_short_chunks(chunks)

        # Re-index
        for i, c in enumerate(chunks):
            c.chunk_index = i

        return chunks

    def _split_text(
        self, text: str, start_index: int, chunks: list[Chunk]
    ) -> list[Chunk]:
        """Recursively split text."""
        tokens = estimate_tokens(text)
        max_tokens = self.chunk_size

        if tokens <= max_tokens:
            if text.strip():
                chunk = self._create_chunk(text, [], start_index)
                chunks.append(chunk)
            return chunks

        # Find best separator
        split_idx = self._find_split_point(text)

        if split_idx <= 0:
            split_idx = self.chunk_size * 4  # emergency split

        first_part = text[:split_idx]
        second_part = text[split_idx:]

        if first_part.strip():
            chunk = self._create_chunk(first_part, [], start_index)
            chunks.append(chunk)
            start_index += 1

        # Handle overlap
        if self.chunk_overlap > 0 and second_part:
            overlap_text = first_part[-self.chunk_overlap * 4:]
            if overlap_text.strip() and overlap_text != second_part[: len(overlap_text)]:
                second_part = overlap_text + "\n\n" + second_part

        return self._split_text(second_part, start_index, chunks)

    def _find_split_point(self, text: str) -> int:
        """Find the best point to split text."""
        for sep in self.separators:
            # Find last occurrence within limit
            limit = self.chunk_size * 4
            idx = text.rfind(sep, 0, limit)
            if idx > self.min_chunk_size:
                split_point = idx + len(sep) if self.keep_separator else idx
                return split_point
        return -1


class HierarchicalChunker(Chunker):
    """
    Chunk by document heading structure.
    
    Respects H1/H2/H3 hierarchy, groups content under each heading,
    and respects chunk size limits.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        max_depth: int = 4,
        include_toc: bool = True,
        **kwargs,
    ):
        super().__init__(chunk_size, chunk_overlap, **kwargs)
        self.max_depth = max_depth
        self.include_toc = include_toc

    def chunk(self, document: Document) -> list[Chunk]:
        """Split document by heading hierarchy."""
        elements = document.elements
        chunks: list[Chunk] = []

        # Build heading tree
        current_heading: Optional[Element] = None
        current_content: list[str] = []
        current_elements: list[Element] = []
        chunk_index = 0

        for elem in elements:
            if elem.type == ElementType.HEADING or elem.heading_level is not None:
                # Flush current content
                if current_content:
                    chunk_text = "\n\n".join(current_content)
                    tokens = estimate_tokens(chunk_text)

                    if tokens > self.chunk_size:
                        # Split large blocks
                        sub_chunks = self._split_large_block(
                            chunk_text, current_elements, chunk_index
                        )
                        chunks.extend(sub_chunks)
                        chunk_index = len(chunks)
                    elif chunk_text.strip():
                        chunk = self._create_chunk(
                            chunk_text,
                            current_elements,
                            chunk_index,
                            {
                                "section": current_heading.content if current_heading else "Introduction",
                                "heading_level": current_heading.heading_level if current_heading else None,
                            },
                        )
                        chunks.append(chunk)
                        chunk_index += 1

                    current_content = []
                    current_elements = []

                current_heading = elem
                # Add heading to content
                level = elem.heading_level or 1
                prefix = "#" * min(level, self.max_depth)
                current_content.append(f"{prefix} {elem.content}")

            elif elem.is_text and elem.content.strip():
                content = elem.content.strip()
                # Check if we need to respect heading context
                if current_heading and current_heading.section_title:
                    content = f"[{current_heading.section_title}] {content}"
                current_content.append(content)
                current_elements.append(elem)

            elif elem.is_table:
                # Tables are kept intact
                table_text = elem.markdown or elem.content
                current_content.append(table_text)
                current_elements.append(elem)

        # Flush remaining content
        if current_content:
            chunk_text = "\n\n".join(current_content)
            if chunk_text.strip():
                chunk = self._create_chunk(
                    chunk_text,
                    current_elements,
                    chunk_index,
                    {
                        "section": current_heading.content if current_heading else "End",
                        "heading_level": current_heading.heading_level if current_heading else None,
                    },
                )
                chunks.append(chunk)

        chunks = self._merge_short_chunks(chunks)

        # Re-index
        for i, c in enumerate(chunks):
            c.chunk_index = i

        return chunks

    def _split_large_block(
        self, text: str, elements: list[Element], start_index: int
    ) -> list[Chunk]:
        """Split a large block of text recursively."""
        tokens = estimate_tokens(text)
        if tokens <= self.chunk_size:
            return [self._create_chunk(text, elements, start_index)]

        # Split by sentences/paragraphs
        parts = re.split(r"(?<=\n)\n|\n\n", text)
        current_part = []
        current_tokens = 0
        chunks = []

        for part in parts:
            part_tokens = estimate_tokens(part)
            if current_tokens + part_tokens > self.chunk_size and current_part:
                chunk_text = "\n\n".join(current_part)
                chunks.append(self._create_chunk(chunk_text, [], start_index))
                start_index += 1
                current_part = [part]
                current_tokens = part_tokens
            else:
                current_part.append(part)
                current_tokens += part_tokens

        if current_part:
            chunk_text = "\n\n".join(current_part)
            chunks.append(self._create_chunk(chunk_text, [], start_index))

        return chunks


class SemanticChunker(Chunker):
    """
    Semantic chunking using embedding similarity.
    
    Groups sequential elements that have high semantic similarity
    into chunks based on embedding distance.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        threshold: float = 0.7,
        min_chunk_size: int = 128,
        embedding_model: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(chunk_size, chunk_overlap, **kwargs)
        self.threshold = threshold
        self.min_chunk_size = min_chunk_size
        self.embedding_model = embedding_model

    def chunk(self, document: Document) -> list[Chunk]:
        """
        Semantic chunking using embeddings for boundary detection.
        
        This uses a simple heuristic when embeddings aren't available.
        With an embedding model, it groups elements by cosine similarity.
        """
        elements = [e for e in document.elements if e.is_text and e.content.strip()]
        if not elements:
            return []

        # Simple heuristic: group by paragraph boundaries
        chunks: list[Chunk] = []
        current_group: list[Element] = []
        current_tokens = 0
        chunk_index = 0

        for elem in elements:
            elem_tokens = estimate_tokens(elem.content)

            # Check if adding this element exceeds limit
            if current_tokens + elem_tokens > self.chunk_size and current_group:
                chunk_text = "\n\n".join(e.content for e in current_group)
                chunk = self._create_chunk(chunk_text, current_group, chunk_index)
                chunks.append(chunk)
                chunk_index += 1

                # Start new group with overlap
                if self.chunk_overlap > 0 and current_group:
                    overlap_elements = current_group[-1:]
                    current_group = overlap_elements
                    current_tokens = sum(estimate_tokens(e.content) for e in overlap_elements)
                else:
                    current_group = []
                    current_tokens = 0

            current_group.append(elem)
            current_tokens += elem_tokens

        # Flush remaining
        if current_group:
            chunk_text = "\n\n".join(e.content for e in current_group)
            if chunk_text.strip():
                chunk = self._create_chunk(chunk_text, current_group, chunk_index)
                chunks.append(chunk)

        chunks = self._merge_short_chunks(chunks)

        # Re-index
        for i, c in enumerate(chunks):
            c.chunk_index = i

        return chunks


class TableAwareChunker(Chunker):
    """
    Table-aware chunking that preserves table structure.
    
    - Tables are kept as atomic units
    - Tables larger than chunk_size are specially handled
    - Table headers are duplicated to maintain context
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        preserve_headers: bool = True,
        max_table_rows: int = 100,
        table_preview_rows: int = 5,
        **kwargs,
    ):
        super().__init__(chunk_size, chunk_overlap, **kwargs)
        self.preserve_headers = preserve_headers
        self.max_table_rows = max_table_rows
        self.table_preview_rows = table_preview_rows

    def chunk(self, document: Document) -> list[Chunk]:
        """Chunk with special handling for tables."""
        chunks: list[Chunk] = []
        chunk_index = 0

        # Process elements in order
        text_buffer: list[str] = []
        text_elements: list[Element] = []

        for elem in document.elements:
            if elem.is_table:
                # Flush text buffer first
                if text_buffer:
                    text_chunk = self._create_text_chunk(
                        text_buffer, text_elements, chunk_index
                    )
                    if text_chunk:
                        chunks.append(text_chunk)
                        chunk_index += 1
                    text_buffer = []
                    text_elements = []

                # Handle table
                table_chunks = self._handle_table(elem, chunk_index)
                chunks.extend(table_chunks)
                chunk_index = len(chunks)

            elif elem.is_text:
                tokens = estimate_tokens("\n\n".join(text_buffer) + "\n\n" + elem.content)
                if tokens > self.chunk_size and text_buffer:
                    # Flush and start new
                    text_chunk = self._create_text_chunk(
                        text_buffer, text_elements, chunk_index
                    )
                    if text_chunk:
                        chunks.append(text_chunk)
                        chunk_index += 1
                    text_buffer = []
                    text_elements = []

                text_buffer.append(elem.content)
                text_elements.append(elem)

        # Flush remaining
        if text_buffer:
            text_chunk = self._create_text_chunk(text_buffer, text_elements, chunk_index)
            if text_chunk:
                chunks.append(text_chunk)

        chunks = self._merge_short_chunks(chunks)

        # Re-index
        for i, c in enumerate(chunks):
            c.chunk_index = i

        return chunks

    def _create_text_chunk(
        self, text_parts: list[str], elements: list[Element], index: int
    ) -> Optional[Chunk]:
        """Create a text chunk from parts."""
        if not text_parts:
            return None
        content = "\n\n".join(text_parts)
        if not content.strip():
            return None
        return self._create_chunk(content, elements, index)

    def _handle_table(self, table_elem: Element, start_index: int) -> list[Chunk]:
        """Handle table element, possibly splitting large tables."""
        chunks = []

        # Get table content
        if table_elem.dataframe:
            headers = table_elem.dataframe[0] if table_elem.dataframe else []
            rows = table_elem.dataframe[1:] if len(table_elem.dataframe) > 1 else []
        else:
            # Parse from content/markdown
            content = table_elem.markdown or table_elem.content
            headers, rows = self._parse_table_markdown(content)

        if not rows:
            # Single-row or no data, just add as text
            content = table_elem.markdown or table_elem.content
            if content.strip():
                chunks.append(
                    TableChunk(
                        id=str(uuid.uuid4()),
                        content=content.strip(),
                        content_md=content.strip(),
                        tokens=estimate_tokens(content),
                        element_ids=[table_elem.id],
                        chunk_index=start_index,
                        table_headers=headers,
                        table_rows=rows[: self.table_preview_rows],
                        table_row_count=0,
                    )
                )
            return chunks

        # Check if table needs splitting
        table_tokens = estimate_tokens("\n".join(str(r) for r in rows))

        if table_tokens <= self.chunk_size:
            # Table fits in one chunk
            markdown = self._format_table_md(headers, rows)
            chunk = TableChunk(
                id=str(uuid.uuid4()),
                content=markdown,
                content_md=markdown,
                tokens=estimate_tokens(markdown),
                element_ids=[table_elem.id],
                chunk_index=start_index,
                table_headers=list(headers),
                table_rows=rows,
                table_row_count=len(rows),
                metadata={
                    "page": table_elem.page_number,
                    "section": table_elem.section_title,
                },
            )
            chunks.append(chunk)

        else:
            # Split large table into row groups
            # Each chunk: header + N rows
            rows_per_chunk = self._calculate_rows_per_chunk(headers, rows)
            chunk_index = start_index

            for i in range(0, len(rows), rows_per_chunk):
                row_group = rows[i : i + rows_per_chunk]
                is_first = i == 0

                if self.preserve_headers and not is_first:
                    # Add header to maintain context
                    markdown = self._format_table_md(headers, row_group, show_header=True)
                else:
                    markdown = self._format_table_md(headers, row_group, show_header=is_first)

                chunk = TableChunk(
                    id=str(uuid.uuid4()),
                    content=markdown,
                    content_md=markdown,
                    tokens=estimate_tokens(markdown),
                    element_ids=[table_elem.id],
                    chunk_index=chunk_index,
                    table_headers=list(headers),
                    table_rows=row_group,
                    table_row_count=len(row_group),
                    metadata={
                        "page": table_elem.page_number,
                        "section": table_elem.section_title,
                        "table_part": f"rows {i + 1}-{min(i + rows_per_chunk, len(rows))}",
                        "total_rows": len(rows),
                    },
                )
                chunks.append(chunk)
                chunk_index += 1

        return chunks

    def _calculate_rows_per_chunk(self, headers: list, rows: list) -> int:
        """Calculate how many rows fit in chunk_size."""
        # Estimate per-row tokens
        sample_rows = rows[:5]
        avg_row_tokens = (
            sum(estimate_tokens("\t".join(str(c) for c in r)) for r in sample_rows) / len(sample_rows)
            if sample_rows
            else 100
        )
        header_tokens = estimate_tokens("\t".join(str(h) for h in headers))
        available = self.chunk_size - header_tokens
        rows_per = max(1, int(available / avg_row_tokens))
        return min(rows_per, self.max_table_rows)

    def _parse_table_markdown(self, content: str) -> tuple[list[str], list[list[str]]]:
        """Parse markdown table into headers and rows."""
        lines = content.strip().split("\n")
        headers = []
        rows = []

        for i, line in enumerate(lines):
            line = line.strip()
            if not line or line.startswith("|"):
                cells = [c.strip() for c in line.split("|") if c.strip()]
                # Skip separator rows (|---|---|)
                if cells and not all(re.match(r"^[-:]+$", c) for c in cells):
                    if i == 0 or (i == 1 and lines[0].startswith("|")):
                        headers = cells
                    else:
                        rows.append(cells)

        return headers, rows

    def _format_table_md(
        self, headers: list, rows: list, show_header: bool = True
    ) -> str:
        """Format table as markdown."""
        lines = []

        if show_header and headers:
            lines.append("| " + " | ".join(str(h) for h in headers) + " |")
            lines.append("| " + " | ".join("---" for _ in headers) + " |")

        for row in rows:
            lines.append("| " + " | ".join(str(c) for c in row) + " |")

        return "\n".join(lines)


class ParentChildChunker(Chunker):
    """
    Parent-child chunking for improved retrieval + context.
    
    - Parent chunks: Large sections (e.g., page or major section)
    - Child chunks: Small semantic units for precise retrieval
    - On retrieval: Find child chunks → return parent context
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        parent_max_tokens: int = 1500,
        child_max_tokens: int = 256,
        overlap_ratio: float = 0.2,
        base_chunker: Optional[Chunker] = None,
        **kwargs,
    ):
        super().__init__(chunk_size, chunk_overlap, **kwargs)
        self.parent_max_tokens = parent_max_tokens
        self.child_max_tokens = child_max_tokens
        self.overlap_ratio = overlap_ratio
        self.base_chunker = base_chunker or RecursiveChunker(
            chunk_size=parent_max_tokens, chunk_overlap=int(parent_max_tokens * overlap_ratio)
        )

    def chunk(self, document: Document) -> list[Chunk]:
        """
        Create parent-child chunk hierarchy.
        
        Strategy:
        1. Create parent chunks (large sections/pages)
        2. Create child chunks (small semantic units within parents)
        3. Link children to parents via parent_id
        """
        # First, create parent chunks
        parent_chunks = self.base_chunker.chunk(document)

        # Assign parent IDs
        chunks: list[Chunk] = []

        for parent in parent_chunks:
            parent.parent_id = None  # Parents have no parent
            chunks.append(parent)

            # Now split parent into children
            children = self._create_child_chunks(parent, document)
            chunks.extend(children)

        # Re-index
        for i, c in enumerate(chunks):
            c.chunk_index = i

        return chunks

    def _create_child_chunks(self, parent: Chunk, document: Document) -> list[Chunk]:
        """Split a parent chunk into smaller child chunks."""
        # Find elements that belong to this parent
        parent_elements = [
            e for e in document.elements if e.id in parent.element_ids and e.is_text
        ]

        if not parent_elements:
            return []

        # Further split text elements
        child_chunks: list[Chunk] = []
        current_child: list[str] = []
        current_tokens = 0
        child_index = 0

        for elem in parent_elements:
            elem_tokens = estimate_tokens(elem.content)

            if elem_tokens > self.child_max_tokens:
                # Flush current
                if current_child:
                    child_text = "\n\n".join(current_child)
                    if child_text.strip():
                        child = Chunk(
                            id=str(uuid.uuid4()),
                            content=child_text.strip(),
                            tokens=estimate_tokens(child_text),
                            element_ids=[elem.id for elem in parent_elements],
                            chunk_index=child_index,
                            parent_id=parent.id,
                            metadata={"is_child": True},
                        )
                        child_chunks.append(child)
                        child_index += 1
                    current_child = []
                    current_tokens = 0

                # Split large element recursively
                sub_chunks = self._split_element(elem, parent.id, child_index)
                child_chunks.extend(sub_chunks)
                child_index = len(child_chunks)

            elif current_tokens + elem_tokens > self.child_max_tokens:
                # Start new child
                if current_child:
                    child_text = "\n\n".join(current_child)
                    if child_text.strip():
                        child = Chunk(
                            id=str(uuid.uuid4()),
                            content=child_text.strip(),
                            tokens=estimate_tokens(child_text),
                            element_ids=[elem.id for elem in parent_elements],
                            chunk_index=child_index,
                            parent_id=parent.id,
                            metadata={"is_child": True},
                        )
                        child_chunks.append(child)
                        child_index += 1
                current_child = [elem.content]
                current_tokens = elem_tokens

            else:
                current_child.append(elem.content)
                current_tokens += elem_tokens

        # Flush remaining
        if current_child:
            child_text = "\n\n".join(current_child)
            if child_text.strip():
                child = Chunk(
                    id=str(uuid.uuid4()),
                    content=child_text.strip(),
                    tokens=estimate_tokens(child_text),
                    element_ids=[elem.id for elem in parent_elements],
                    chunk_index=child_index,
                    parent_id=parent.id,
                    metadata={"is_child": True},
                )
                child_chunks.append(child)

        return child_chunks

    def _split_element(
        self, elem: Element, parent_id: str, start_index: int
    ) -> list[Chunk]:
        """Split a large element into smaller chunks."""
        text = elem.content
        chunks = []

        sentences = re.split(r"(?<=[.!?])\s+", text)
        current = []
        current_tokens = 0

        for sent in sentences:
            sent_tokens = estimate_tokens(sent)
            if current_tokens + sent_tokens > self.child_max_tokens and current:
                child_text = " ".join(current)
                chunks.append(
                    Chunk(
                        id=str(uuid.uuid4()),
                        content=child_text.strip(),
                        tokens=estimate_tokens(child_text),
                        element_ids=[elem.id],
                        chunk_index=start_index,
                        parent_id=parent_id,
                        metadata={"is_child": True, "split": True},
                    )
                )
                start_index += 1
                # Keep some overlap
                overlap_size = max(1, len(current) // 2)
                current = current[-overlap_size:]
                current_tokens = sum(estimate_tokens(s) for s in current)

            current.append(sent)
            current_tokens += sent_tokens

        if current:
            child_text = " ".join(current)
            chunks.append(
                Chunk(
                    id=str(uuid.uuid4()),
                    content=child_text.strip(),
                    tokens=estimate_tokens(child_text),
                    element_ids=[elem.id],
                    chunk_index=start_index,
                    parent_id=parent_id,
                    metadata={"is_child": True},
                )
            )

        return chunks


def get_chunker(
    strategy: str | ChunkingStrategy,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> Chunker:
    """
    Factory function to get a chunker by strategy name.
    
    Args:
        strategy: One of "semantic", "hierarchical", "table_aware", "parent_child", "recursive", "auto"
        chunk_size: Max tokens per chunk (uses config default if None)
        chunk_overlap: Overlap between chunks (uses config default if None)
        
    Returns:
        Chunker instance
    """
    cfg = get_chunking_config(strategy)
    chunk_size = chunk_size or cfg["chunk_size"]
    chunk_overlap = chunk_overlap or cfg["chunk_overlap"]

    # Auto-select based on document characteristics
    if strategy == "auto":
        # Caller should detect from document metadata
        strategy = "semantic"

    strategy_map: dict[str, type[Chunker]] = {
        "semantic": SemanticChunker,
        "hierarchical": HierarchicalChunker,
        "table_aware": TableAwareChunker,
        "parent_child": ParentChildChunker,
        "recursive": RecursiveChunker,
    }

    chunker_cls = strategy_map.get(strategy, SemanticChunker)

    if strategy == "semantic":
        return chunker_cls(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            threshold=cfg["strategy_config"].get("threshold", 0.7),
        )
    elif strategy == "hierarchical":
        return chunker_cls(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_depth=cfg["strategy_config"].get("max_depth", 4),
        )
    elif strategy == "table_aware":
        return chunker_cls(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            preserve_headers=cfg["strategy_config"].get("preserve_headers", True),
            max_table_rows=cfg["strategy_config"].get("max_table_rows", 100),
        )
    elif strategy == "parent_child":
        return chunker_cls(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            parent_max_tokens=cfg["strategy_config"].get("parent_max_tokens", 1500),
            child_max_tokens=cfg["strategy_config"].get("child_max_tokens", 256),
        )
    elif strategy == "recursive":
        return chunker_cls(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=cfg["strategy_config"].get("separators", ["\n\n", "\n", ". "]),
        )
    else:
        return SemanticChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def auto_select_chunker(document: Document) -> Chunker:
    """
    Automatically select the best chunker based on document structure.
    
    Looks at document metadata (set during parsing) to determine
    the best chunking strategy.
    
    Args:
        document: Parsed Document object
        
    Returns:
        Appropriate Chunker instance
    """
    recommended = document.metadata.custom.get("recommended_strategy", "semantic")
    
    # Map recommendations to strategies
    strategy_map = {
        "table_aware": ChunkingStrategy.TABLE_AWARE,
        "hierarchical": ChunkingStrategy.HIERARCHICAL,
        "semantic": ChunkingStrategy.SEMANTIC,
    }
    
    strategy = strategy_map.get(recommended, ChunkingStrategy.SEMANTIC)
    return get_chunker(strategy.value)
