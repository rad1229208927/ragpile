"""
Command-line interface for RAGPile.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Optional

import click

from ragpile import __version__
from ragpile.core.pipeline import DocumentPipeline, SearchPipeline
from ragpile.core.types import VectorStore


@click.group()
@click.version_option(version=__version__)
def main():
    """RAGPile - Intelligent Document Pipeline for RAG"""
    pass


@main.command()
@click.argument("file_path", type=click.Path(exists=True))
@click.option(
    "--vector-store",
    "-v",
    default="faiss",
    help="Vector store backend (faiss, chroma, memory)",
)
@click.option(
    "--strategy",
    "-s",
    default="auto",
    help="Chunking strategy (auto, semantic, hierarchical, table_aware, parent_child, recursive)",
)
@click.option(
    "--embedding",
    "-e",
    default="bge-m3",
    help="Embedding model (bge-m3, openai, qwen-vl)",
)
@click.option(
    "--metadata",
    "-m",
    multiple=True,
    help="Metadata as key=value pairs",
)
def ingest(file_path: str, vector_store: str, strategy: str, embedding: str, metadata: tuple):
    """Ingest a document into the vector store."""
    # Parse metadata
    meta_dict = {}
    for m in metadata:
        if "=" in m:
            key, value = m.split("=", 1)
            meta_dict[key] = value

    async def _run():
        pipeline = DocumentPipeline(
            vector_store=vector_store,
            chunking_strategy=strategy,
            embedding_model=embedding,
        )
        try:
            doc_id = await pipeline.ingest(file_path, metadata=meta_dict)
            click.echo(f"✓ Ingested: {file_path}")
            click.echo(f"  Document ID: {doc_id}")
        finally:
            await pipeline.close()

    asyncio.run(_run())


@main.command()
@click.argument("query")
@click.option(
    "--vector-store",
    "-v",
    default="faiss",
    help="Vector store backend",
)
@click.option(
    "--top-k",
    "-k",
    default=5,
    help="Number of results",
)
@click.option(
    "--embedding",
    "-e",
    default="bge-m3",
    help="Embedding model",
)
@click.option(
    "--reranker",
    "-r",
    default=None,
    help="Reranker model (bge-reranker)",
)
@click.option(
    "--json/--no-json",
    default=False,
    help="Output as JSON",
)
def search(
    query: str,
    vector_store: str,
    top_k: int,
    embedding: str,
    reranker: Optional[str],
    json: bool,
):
    """Search for relevant chunks."""
    async def _run():
        pipeline = SearchPipeline(
            vector_store=vector_store,
            embedding_model=embedding,
            reranker=reranker,
        )
        try:
            results = await pipeline.search(query, top_k=top_k)

            if json:
                output = [
                    {
                        "content": r.chunk.content[:200] + "..." if len(r.chunk.content) > 200 else r.chunk.content,
                        "score": r.score,
                        "document_id": r.document_id,
                        "rank": r.rank,
                    }
                    for r in results
                ]
                click.echo(json.dumps(output, indent=2))
            else:
                for i, result in enumerate(results, 1):
                    click.echo(f"\n{'=' * 60}")
                    click.echo(f"Rank #{result.rank} | Score: {result.score:.4f}")
                    click.echo(f"Document: {result.document_id}")
                    click.echo("-" * 60)
                    content = result.chunk.content
                    if len(content) > 500:
                        content = content[:500] + "..."
                    click.echo(content)

        finally:
            await pipeline.close()

    asyncio.run(_run())


@main.command()
@click.argument("question")
@click.option(
    "--vector-store",
    "-v",
    default="faiss",
    help="Vector store backend",
)
@click.option(
    "--model",
    "-m",
    default="gpt-4o",
    help="LLM model",
)
@click.option(
    "--provider",
    "-p",
    default="openai",
    help="LLM provider (openai, anthropic)",
)
@click.option(
    "--embedding",
    "-e",
    default="bge-m3",
    help="Embedding model",
)
@click.option(
    "--top-k",
    "-k",
    default=5,
    help="Number of context chunks",
)
def ask(
    question: str,
    vector_store: str,
    model: str,
    provider: str,
    embedding: str,
    top_k: int,
):
    """Ask a question using RAG."""
    async def _run():
        pipeline = SearchPipeline(
            vector_store=vector_store,
            embedding_model=embedding,
        )
        try:
            result = await pipeline.ask(
                question,
                model=model,
                provider=provider,
                top_k=top_k,
            )

            click.echo("\n" + "=" * 60)
            click.echo("ANSWER:")
            click.echo("=" * 60)
            click.echo(result["answer"])

            click.echo("\n" + "-" * 60)
            click.echo(f"SOURCES ({len(result['sources'])} chunks used):")
            for i, src in enumerate(result["sources"], 1):
                score = src.get("score", 0)
                content = src["content"][:100]
                if len(src["content"]) > 100:
                    content += "..."
                click.echo(f"  [{i}] Score {score:.3f}: {content}")

        finally:
            await pipeline.close()

    asyncio.run(_run())


@main.command("list")
@click.option(
    "--vector-store",
    "-v",
    default="faiss",
    help="Vector store backend",
)
def list_docs(vector_store: str):
    """List all indexed documents."""
    async def _run():
        pipeline = DocumentPipeline(vector_store=vector_store)
        try:
            docs = await pipeline.list_documents()
            if not docs:
                click.echo("No documents indexed.")
            else:
                for doc in docs:
                    click.echo(f"\nID: {doc['id']}")
                    click.echo(f"  Chunks: {doc['chunk_count']}")
                    click.echo(f"  Elements: {doc['element_count']}")
                    meta = doc.get("metadata", {})
                    if meta.get("title"):
                        click.echo(f"  Title: {meta['title']}")
                    if meta.get("author"):
                        click.echo(f"  Author: {meta['author']}")
        finally:
            await pipeline.close()

    asyncio.run(_run())


@main.command()
@click.argument("doc_id")
@click.option(
    "--vector-store",
    "-v",
    default="faiss",
    help="Vector store backend",
)
@click.confirmation_option(prompt="Are you sure you want to delete this document?")
def delete(doc_id: str, vector_store: str):
    """Delete a document from the vector store."""
    async def _run():
        pipeline = DocumentPipeline(vector_store=vector_store)
        try:
            await pipeline.delete(doc_id)
            click.echo(f"✓ Deleted document: {doc_id}")
        finally:
            await pipeline.close()

    asyncio.run(_run())


if __name__ == "__main__":
    main()
