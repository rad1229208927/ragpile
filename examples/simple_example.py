"""
Example usage of RAGPile.
"""

import asyncio
from ragpile import DocumentPipeline, SearchPipeline


async def main():
    """Example: Ingest a document and search it."""

    # Initialize pipeline
    pipeline = DocumentPipeline(
        vector_store="memory",
        chunking_strategy="auto",
        embedding_model="bge-m3",
    )

    # Ingest a document
    print("Ingesting document...")
    doc_id = await pipeline.ingest(
        "example.pdf",
        metadata={"author": "Example Author", "year": "2024"},
    )
    print(f"✓ Document ingested with ID: {doc_id}")

    await pipeline.close()

    # Search
    search = SearchPipeline(vector_store="memory")

    print("\nSearching...")
    results = await search.search("What is the main topic?", top_k=5)

    for i, result in enumerate(results, 1):
        print(f"\n--- Result #{i} (Score: {result.score:.4f}) ---")
        print(result.chunk.content[:200] + "...")

    await search.close()

    print("\n✓ Done!")


if __name__ == "__main__":
    asyncio.run(main())
