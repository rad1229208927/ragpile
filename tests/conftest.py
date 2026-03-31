"""
Pytest configuration and fixtures.
"""

import pytest

from ragpile.core.types import Document, DocumentMetadata, Element, ElementType


@pytest.fixture
def sample_document():
    """Create a sample document for testing."""
    metadata = DocumentMetadata(
        source="test.pdf",
        title="Test Document",
        author="Test Author",
    )

    elements = [
        Element(
            id="1",
            type=ElementType.TITLE,
            content="Introduction to Testing",
            heading_level=1,
        ),
        Element(
            id="2",
            type=ElementType.TEXT,
            content="This is the introduction paragraph. Testing is important.",
        ),
        Element(
            id="3",
            type=ElementType.HEADING,
            content="Section One",
            heading_level=2,
        ),
        Element(
            id="4",
            type=ElementType.TEXT,
            content="This is section one content with more detailed information.",
        ),
        Element(
            id="5",
            type=ElementType.TABLE,
            content="| Feature | Status |\n|---------|--------|\n| Testing | Active |",
            dataframe=[["Feature", "Status"], ["Testing", "Active"]],
        ),
        Element(
            id="6",
            type=ElementType.TEXT,
            content="More content after the table.",
        ),
    ]

    return Document(id="test-doc", metadata=metadata, elements=elements)


@pytest.fixture
def table_heavy_document():
    """Create a document with many tables."""
    metadata = DocumentMetadata(source="tables.pdf", title="Data Report")

    elements = [
        Element(
            id=f"t{i}",
            type=ElementType.TABLE,
            content=f"Table {i}",
            dataframe=[["Col A", "Col B"], [f"Data {i}a", f"Data {i}b"]],
        )
        for i in range(10)
    ]

    return Document(id="table-doc", metadata=metadata, elements=elements)


@pytest.fixture
def heading_heavy_document():
    """Create a document with many headings."""
    metadata = DocumentMetadata(source="manual.pdf", title="User Manual")

    elements = []
    for i in range(5):
        elements.append(
            Element(
                id=f"h{i}",
                type=ElementType.HEADING,
                content=f"Chapter {i + 1}",
                heading_level=1,
            )
        )
        for j in range(3):
            elements.append(
                Element(
                    id=f"s{i}-{j}",
                    type=ElementType.TEXT,
                    content=f"Section {i+1}.{j+1} content with some text.",
                )
            )

    return Document(id="manual-doc", metadata=metadata, elements=elements)
