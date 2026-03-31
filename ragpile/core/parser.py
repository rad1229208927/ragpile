"""
Document parsing with Docling for high-fidelity PDF extraction.
Supports PDF, DOCX, PPTX, XLSX, HTML with layout-aware table extraction.
"""

from __future__ import annotations

import hashlib
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from ragpile.core.types import (
    Chunk,
    Document,
    DocumentMetadata,
    Element,
    ElementType,
)
from ragpile.core.config import get_config

try:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.document import InputDocument
    from docling.document_converter import DocumentConverter, FormatOption
    from docling.pipeline.simple_pipeline import SimplePipeline
    from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline
    from docling.chunking import HybridChunker
    from docling.backend.paddleocr_pdf_backend import PaddleOcrPdfBackend

    _HAS_DOCLING = True
except ImportError:
    _HAS_DOCLING = False

# Optional unstructured for additional formats
try:
    from unstructured.partition.pdf import partition_pdf
    from unstructured.partition.docx import partition_docx
    from unstructured.partition.pptx import partition_pptx
    from unstructured.partition.html import partition_html
    from unstructured.partition.common import metadata as unstruc_metadata

    _HAS_UNSTRUCTURED = True
except ImportError:
    _HAS_UNSTRUCTURED = False


def _compute_file_hash(path: Path) -> str:
    """Compute SHA256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


class DocumentParser:
    """
    High-fidelity document parser using Docling + unstructured.
    
    Supports:
    - PDF with layout analysis and table extraction
    - DOCX, PPTX, XLSX, HTML via unstructured
    
    Docling provides superior table extraction using TableFormer.
    Falls back to unstructured for unsupported formats.
    """

    def __init__(
        self,
        use_ocr: bool = True,
        table_mode: str = "ACCURATE",  # FAST | ACCURATE
        max_pages: Optional[int] = None,
        chunking_strategy: str = "hybrid",  # hybrid | page | do_persist_artifacts
    ):
        if not _HAS_DOCLING and not _HAS_UNSTRUCTURED:
            raise ImportError(
                "Neither docling nor unstructured is installed. "
                "Install with: pip install ragpile[all]"
            )

        self.use_ocr = use_ocr
        self.table_mode = table_mode
        self.max_pages = max_pages

        # Initialize Docling converter
        if _HAS_DOCLING:
            self._setup_docling()
        else:
            self.docling_converter = None

        # Determine which formats use which parser
        self._docling_formats = {".pdf"}
        self._unstruc_formats = {".docx", ".pptx", ".xlsx", ".html", ".htm"}

    def _setup_docling(self) -> None:
        """Set up Docling document converter."""
        if not _HAS_DOCLING:
            return

        cfg = get_config()

        # Build format options
        ocr = self.use_ocr
        table_strat = "fast" if self.table_mode == "FAST" else "accurate"

        pdf_format_option = FormatOption(
            pipeline=StandardPdfPipeline,
            options={"do_ocr": ocr, "table_structure_options": {"table_mode": table_strat}},
        )

        # Use PaddleOCR backend for better accuracy if available
        try:
            pdf_format_option = FormatOption(
                pipeline=StandardPdfPipeline,
                options={
                    "do_ocr": ocr,
                    "backend": PaddleOcrPdfBackend,
                    "table_structure_options": {"table_mode": table_strat},
                },
            )
        except Exception:
            pass  # Fall back to default backend

        self.docling_converter = DocumentConverter(
            format_options={
                InputFormat.PDF: pdf_format_option,
                InputFormat.DOCX: FormatOption(pipeline=SimplePipeline),
                InputFormat.HTML: FormatOption(pipeline=SimplePipeline),
            }
        )

    def parse(self, file_path: str) -> Document:
        """
        Parse a document and return a Document object with elements.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Document with extracted elements
        """
        path = Path(file_path)
        suffix = path.suffix.lower()

        if not path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")

        # Compute metadata
        stat = path.stat()
        file_hash = _compute_file_hash(path)

        metadata = DocumentMetadata(
            source=str(path.absolute()),
            title=path.stem,
            file_size=stat.st_size,
            file_hash=file_hash,
            created_at=datetime.fromtimestamp(stat.st_ctime),
            modified_at=datetime.fromtimestamp(stat.st_mtime),
        )

        # Parse based on file type
        if suffix in self._docling_formats and _HAS_DOCLING:
            return self._parse_with_docling(path, metadata)
        elif suffix in self._unstruc_formats and _HAS_UNSTRUCTURED:
            return self._parse_with_unstructured(path, metadata)
        else:
            raise ValueError(f"Unsupported file format: {suffix}")

    def _parse_with_docling(self, path: Path, metadata: DocumentMetadata) -> Document:
        """Parse PDF using Docling for high-fidelity extraction."""
        if not _HAS_DOCLING:
            raise ImportError("docling is not installed")

        # Convert document
        dl_doc = self.docling_converter.convert(str(path))

        # Extract metadata
        if dl_doc.metadata:
            meta = dl_doc.metadata
            if hasattr(meta, "title") and meta.title:
                metadata.title = meta.title
            if hasattr(meta, "authors") and meta.authors:
                metadata.author = ", ".join(meta.authors) if isinstance(meta.authors, list) else str(meta.authors)
            if hasattr(meta, "page_count"):
                metadata.page_count = meta.page_count
            if hasattr(meta, "language"):
                metadata.language = meta.language

        # Extract elements
        elements: list[Element] = []

        # Process docling document
        for element in self._iter_docling_elements(dl_doc):
            elements.append(element)

        # Build document
        doc = Document(
            metadata=metadata,
            elements=elements,
        )

        # Auto-detect best chunking strategy based on document structure
        doc = self._auto_detect_strategy(doc)

        return doc

    def _iter_docling_elements(self, dl_doc) -> list[Element]:
        """Iterate over Docling document elements."""
        elements = []

        # Docling provides elements through iterate
        def process_item(item, page_num: Optional[int] = None, section: str = None, level: int = None):
            """Recursively process docling items."""
            if item is None:
                return

            # Determine element type
            el_type = self._get_docling_element_type(item)
            
            # Extract content
            if hasattr(item, "text") and item.text:
                content = item.text
            elif hasattr(item, "export_to_text"):
                content = item.export_to_text()
            elif hasattr(item, "content"):
                content = str(item.content)
            else:
                content = str(item) if item else ""

            if not content or not content.strip():
                return

            # Get table data if it's a table
            table_html = None
            dataframe = None
            if el_type == ElementType.TABLE:
                if hasattr(item, "export_to_dataframe"):
                    try:
                        df = item.export_to_dataframe()
                        if df is not None:
                            dataframe = df.values.tolist() if hasattr(df, "values") else []
                            table_html = self._dataframe_to_html(df)
                    except Exception:
                        pass
                elif hasattr(item, "table"):
                    table_html = str(item.table)

            # Build element
            elem = Element(
                id=str(id(item)),
                type=el_type,
                content=content.strip(),
                markdown=getattr(item, "export_to_markdown", lambda: content.strip())() if hasattr(item, "export_to_markdown") else None,
                html=getattr(item, "export_to_html", lambda: None)() if hasattr(item, "export_to_html") else None,
                table_html=table_html,
                dataframe=dataframe,
                page_number=page_num,
                section_title=section,
                heading_level=level,
            )
            elements.append(elem)

        # Iterate over docling document structure
        try:
            # Docling v2 API
            for item in dl_doc.iterate_items():
                if item:
                    item_type = getattr(item, "type", None) or getattr(item, "category", None)
                    page = getattr(item, "page_number", None) or getattr(item, "page", None)
                    section = getattr(item, "section_title", None) or getattr(item, "heading", None)
                    level = getattr(item, "level", None) or getattr(item, "heading_level", None)
                    
                    item_el_type = self._map_docling_type(item_type)
                    content = getattr(item, "text", None) or getattr(item, "content", None) or str(item)
                    
                    if content and str(content).strip():
                        elem = Element(
                            id=str(id(item)),
                            type=item_el_type,
                            content=str(content).strip(),
                            markdown=content.strip() if item_el_type in (ElementType.TEXT, ElementType.HEADING) else None,
                            page_number=page,
                            section_title=section,
                            heading_level=level if level and isinstance(level, int) else None,
                        )
                        elements.append(elem)
        except Exception:
            # Fallback: try to extract from docling document text
            try:
                text = dl_doc.export_to_markdown()
                if text:
                    elements.append(Element(
                        type=ElementType.TEXT,
                        content=text,
                        markdown=text,
                    ))
            except Exception:
                pass

        return elements

    def _map_docling_type(self, docling_type) -> ElementType:
        """Map Docling element types to RAGPile ElementType."""
        if docling_type is None:
            return ElementType.TEXT

        type_str = str(docling_type).lower()

        if "table" in type_str:
            return ElementType.TABLE
        elif "heading" in type_str or "title" in type_str:
            return ElementType.HEADING
        elif "image" in type_str or "figure" in type_str:
            return ElementType.IMAGE
        elif "code" in type_str:
            return ElementType.CODE
        elif "list" in type_str or "bullet" in type_str:
            return ElementType.LIST
        elif "text" in type_str or "paragraph" in type_str or "body" in type_str:
            return ElementType.TEXT
        else:
            return ElementType.TEXT

    def _get_docling_element_type(self, item) -> ElementType:
        """Determine element type from docling item."""
        if hasattr(item, "type"):
            return self._map_docling_type(item.type)
        return ElementType.TEXT

    def _dataframe_to_html(self, df) -> str:
        """Convert a pandas DataFrame to HTML table."""
        try:
            return df.to_html(tableborder=False, header=True, escape=False)
        except Exception:
            return "<table><tr><td>Table</td></tr></table>"

    def _parse_with_unstructured(self, path: Path, metadata: DocumentMetadata) -> Document:
        """Parse DOCX/PPTX/HTML using unstructured library."""
        suffix = path.suffix.lower()

        if suffix == ".docx":
            elements = partition_docx(filename=str(path))
        elif suffix == ".pptx":
            elements = partition_pptx(filename=str(path))
        elif suffix in {".html", ".htm"}:
            elements = partition_html(filename=str(path))
        else:
            raise ValueError(f"Unsupported format: {suffix}")

        # Convert unstructured elements to RAGPile elements
        rag_elements = []
        for elem in elements:
            # Determine element type
            el_type = ElementType.TEXT
            if "Table" in type(elem).__name__:
                el_type = ElementType.TABLE
            elif "Header" in type(elem).__name__:
                el_type = ElementType.HEADING
            elif "Image" in type(elem).__name__:
                el_type = ElementType.IMAGE
            elif "Code" in type(elem).__name__:
                el_type = ElementType.CODE

            # Get page number
            page_num = None
            if hasattr(elem, "metadata") and elem.metadata:
                page_num = getattr(elem.metadata, "page_number", None)

            content = elem.text if hasattr(elem, "text") else str(elem)
            if content and content.strip():
                rag_elem = Element(
                    id=str(id(elem)),
                    type=el_type,
                    content=content.strip(),
                    page_number=page_num,
                )
                rag_elements.append(rag_elem)

        doc = Document(metadata=metadata, elements=rag_elements)
        doc = self._auto_detect_strategy(doc)
        return doc

    def _auto_detect_strategy(self, doc: Document) -> Document:
        """Auto-detect best chunking strategy based on document structure."""
        table_count = len(doc.get_table_elements())
        text_count = len(doc.get_text_elements())
        heading_count = sum(1 for e in doc.elements if e.type == ElementType.HEADING)

        # Store detection results in metadata
        doc.metadata.custom["detected_tables"] = table_count
        doc.metadata.custom["detected_text_blocks"] = text_count
        doc.metadata.custom["detected_headings"] = heading_count

        # Determine recommended strategy
        if table_count > 5:
            doc.metadata.custom["recommended_strategy"] = "table_aware"
        elif heading_count > 3:
            doc.metadata.custom["recommended_strategy"] = "hierarchical"
        else:
            doc.metadata.custom["recommended_strategy"] = "semantic"

        return doc


def parse_document(
    file_path: str,
    use_ocr: bool = True,
    table_mode: str = "ACCURATE",
) -> Document:
    """
    Convenience function to parse a document.
    
    Args:
        file_path: Path to the document
        use_ocr: Whether to use OCR for scanned PDFs
        table_mode: "FAST" or "ACCURATE" for table extraction
        
    Returns:
        Parsed Document object
    """
    parser = DocumentParser(use_ocr=use_ocr, table_mode=table_mode)
    return parser.parse(file_path)
