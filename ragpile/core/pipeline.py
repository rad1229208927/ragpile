"""
Main RAG Pipelines for document ingestion and search.
"""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ragpile.core.config import get_config
from ragpile.core.parser import DocumentParser
from ragpile.core.types import (
    Chunk,
    ChunkingStrategy,
    Document,
    SearchResult,
    VectorStore,
)
from ragpile.chunkers.base import auto_select_chunker, get_chunker, Chunker
from ragpile.embedders.base import Embedder, get_embedder
from ragpile.reranker.base import Reranker, get_reranker
from ragpile.storage.vector_store import VectorStoreBackend, get_vector_store


class DocumentPipeline:
    """
    Pipeline for ingesting documents into a vector store.
    
    Usage:
        pipeline = DocumentPipeline(vector_store="faiss")
        await pipeline.ingest("document.pdf")
        await pipeline.ingest("report.docx", metadata={"author": "Jane"})
    """

    def __init__(
        self,
        vector_store: str | VectorStore = VectorStore.MEMORY,
        chunking_strategy: str = "auto",
        embedding_model: str = "bge-m3",
        device: str = "cpu",
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        embedder: Optional[Embedder] = None,
        chunker: Optional[Chunker] = None,
        vector_store_backend: Optional[VectorStoreBackend] = None,
    ):
        self.vector_store_name = (
            vector_store.value if isinstance(vector_store, VectorStore) else vector_store
        )
        self.chunking_strategy = chunking_strategy
        self.embedding_model = embedding_model
        self.device = device

        # Initialize components
        self.parser = DocumentParser()
        self.embedder = embedder or get_embedder(embedding_model)
        self.vector_store = vector_store_backend or get_vector_store(
            vector_store, dimensions=self.embedder.dimensions
        )

        # Get chunker
        if chunker:
            self.chunker = chunker
        else:
            cfg = get_config()
            chunk_size = chunk_size or cfg.get("chunking.chunk_size", 512)
            chunk_overlap = chunk_overlap or cfg.get("chunking.chunk_overlap", 128)
            self.chunker = get_chunker(
                chunking_strategy,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

        # Track documents
        self._documents: dict[str, Document] = {}

    async def ingest(
        self,
        file_path: str,
        metadata: Optional[dict[str, Any]] = None,
        strategy: Optional[str] = None,
    ) -> str:
        """
        Ingest a document into the vector store.
        
        Args:
            file_path: Path to the document
            metadata: Additional metadata to attach
            strategy: Override chunking strategy for this document
            
        Returns:
            Document ID
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")

        # Parse document
        doc = self.parser.parse(str(path))

        # Merge metadata
        if metadata:
            doc.metadata.custom.update(metadata)

        # Determine chunking strategy
        if strategy is None or strategy == "auto":
            # Auto-select based on document
            chunker = auto_select_chunker(doc)
        else:
            chunker = get_chunker(strategy)

        # Chunk document
        chunks = chunker.chunk(doc)
        doc.chunks = chunks

        # Embed chunks
        texts = [c.content for c in chunks]
        embeddings = await self.embedder.embed(texts)

        # Add to vector store
        await self.vector_store.add(chunks, doc.id, embeddings)

        # Track document
        self._documents[doc.id] = doc

        return doc.id

    async def ingest_batch(
        self,
        file_paths: list[str],
        metadata_map: Optional[dict[str, dict[str, Any]]] = None,
        strategy: Optional[str] = None,
    ) -> list[str]:
        """
        Ingest multiple documents.
        
        Args:
            file_paths: List of document paths
            metadata_map: Optional dict mapping path -> metadata
            strategy: Chunking strategy override
            
        Returns:
            List of document IDs
        """
        metadata_map = metadata_map or {}

        doc_ids = []
        for path in file_paths:
            meta = metadata_map.get(path, {})
            try:
                doc_id = await self.ingest(path, metadata=meta, strategy=strategy)
                doc_ids.append(doc_id)
            except Exception as e:
                print(f"Error ingesting {path}: {e}")

        return doc_ids

    async def list_documents(self) -> list[dict[str, Any]]:
        """List all ingested documents."""
        doc_ids = await self.vector_store.list_documents()
        result = []

        for doc_id in doc_ids:
            doc = self._documents.get(doc_id)
            if doc:
                result.append({
                    "id": doc_id,
                    "metadata": doc.metadata.to_dict(),
                    "chunk_count": len(doc.chunks),
                    "element_count": len(doc.elements),
                })
            else:
                result.append({
                    "id": doc_id,
                    "metadata": {},
                    "chunk_count": None,
                })

        return result

    async def delete(self, doc_id: str) -> None:
        """Delete a document from the vector store."""
        await self.vector_store.delete(doc_id)
        self._documents.pop(doc_id, None)

    async def close(self) -> None:
        """Clean up resources."""
        await self.embedder.close()
        await self.vector_store.close()


class SearchPipeline:
    """
    Pipeline for searching documents and answering questions.
    
    Usage:
        search = SearchPipeline(vector_store="faiss")
        results = await search.search("What are the key findings?", top_k=5)
        answer = await search.ask("Summarize the document", model="gpt-4o")
    """

    def __init__(
        self,
        vector_store: str | VectorStore = VectorStore.MEMORY,
        embedding_model: str = "bge-m3",
        reranker: Optional[str] = None,
        rerank_top_k: int = 20,
        embedder: Optional[Embedder] = None,
        vector_store_backend: Optional[VectorStoreBackend] = None,
        reranker_model: Optional[Reranker] = None,
    ):
        self.vector_store_name = (
            vector_store.value if isinstance(vector_store, VectorStore) else vector_store
        )
        self.embedding_model = embedding_model
        self.reranker_name = reranker
        self.rerank_top_k = rerank_top_k

        # Initialize components
        self.embedder = embedder or get_embedder(embedding_model)
        self.vector_store = vector_store_backend or get_vector_store(
            vector_store, dimensions=self.embedder.dimensions
        )

        if reranker_model:
            self.reranker = reranker_model
        elif reranker:
            self.reranker = get_reranker(reranker)
        else:
            self.reranker = None

    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[SearchResult]:
        """
        Search for relevant chunks.
        
        Args:
            query: Search query
            top_k: Number of results to return
            filters: Optional metadata filters
            
        Returns:
            List of SearchResult objects
        """
        # Embed query
        query_embedding = await self.embedder.embed_single(query)

        # Initial retrieval
        initial_k = self.rerank_top_k if self.reranker else top_k
        results = await self.vector_store.search(
            query_embedding,
            top_k=initial_k,
            filters=filters,
        )

        # Rerank if enabled
        if self.reranker and results:
            results = await self.reranker.rerank(query, results, top_k)
        else:
            results = results[:top_k]

        # Build SearchResult objects
        search_results = []
        for i, (chunk, score, doc_id) in enumerate(results):
            search_results.append(
                SearchResult(
                    chunk=chunk,
                    score=score,
                    document_id=doc_id,
                    document_metadata={},  # TODO: fetch metadata
                    rank=i + 1,
                )
            )

        return search_results

    async def get_context(
        self,
        query: str,
        top_k: int = 5,
        include_parent: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Get context chunks with metadata for prompt construction.
        
        Args:
            query: Search query
            top_k: Number of chunks
            include_parent: If True and chunks have parent_id, fetch parent content
            
        Returns:
            List of context dicts with chunk content and metadata
        """
        results = await self.search(query, top_k=top_k)

        contexts = []
        for result in results:
            ctx = {
                "content": result.chunk.content,
                "score": result.score,
                "document_id": result.document_id,
                "chunk_index": result.chunk.chunk_index,
                "metadata": result.chunk.metadata,
            }

            # Include parent content if requested and available
            if include_parent and result.chunk.parent_id:
                # Would need access to parent chunk
                # For now, include metadata hint
                ctx["parent_id"] = result.chunk.parent_id

            contexts.append(ctx)

        return contexts

    async def ask(
        self,
        question: str,
        model: str = "gpt-4o",
        provider: str = "openai",
        system_prompt: Optional[str] = None,
        context: Optional[list[dict[str, Any]]] = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """
        Answer a question using RAG.
        
        Args:
            question: The question to answer
            model: LLM model to use
            provider: LLM provider ("openai" or "anthropic")
            system_prompt: Custom system prompt
            context: Pre-fetched context (optional)
            top_k: Number of chunks to use for context
            
        Returns:
            Dict with answer, sources, and metadata
        """
        # Get context if not provided
        if context is None:
            context = await self.get_context(question, top_k=top_k)

        # Build context string
        context_str = "\n\n---\n\n".join(
            f"[Source {i + 1} (Score: {c['score']:.3f})]\n{c['content']}"
            for i, c in enumerate(context)
        )

        # Default system prompt
        default_system = (
            "You are a helpful assistant that answers questions based on the provided context. "
            "If the context doesn't contain relevant information, say so. "
            "Always cite your sources using [Source N] notation."
        )

        # Build messages
        messages = [
            {"role": "system", "content": system_prompt or default_system},
            {
                "role": "user",
                "content": f"Context:\n{context_str}\n\nQuestion: {question}",
            },
        ]

        # Call LLM
        response = await self._call_llm(messages, model=model, provider=provider)

        return {
            "answer": response,
            "sources": context,
            "question": question,
        }

    async def _call_llm(
        self,
        messages: list[dict[str, str]],
        model: str,
        provider: str,
    ) -> str:
        """Call LLM API."""
        from ragpile.core.config import get_llm_config

        cfg = get_llm_config(provider)

        if provider == "openai":
            try:
                from openai import AsyncOpenAI
            except ImportError:
                raise ImportError("openai package required")

            client = AsyncOpenAI(
                api_key=cfg.get("api_key") or None,
                base_url=cfg.get("api_base"),
            )

            response = await client.chat.completions.create(
                model=model or cfg.get("model", "gpt-4o"),
                messages=messages,
                temperature=cfg.get("temperature", 0.0),
                max_tokens=cfg.get("max_tokens", 2048),
            )

            return response.choices[0].message.content

        elif provider == "anthropic":
            try:
                from anthropic import AsyncAnthropic
            except ImportError:
                raise ImportError("anthropic package required")

            client = AsyncAnthropic(
                api_key=cfg.get("api_key") or None,
            )

            # Convert messages format
            system = next(
                (m["content"] for m in messages if m["role"] == "system"), ""
            )
            user_messages = [m for m in messages if m["role"] != "system"]

            response = await client.messages.create(
                model=model or cfg.get("model", "claude-sonnet-4-20250514"),
                system=system,
                messages=user_messages,
                temperature=cfg.get("temperature", 0.0),
                max_tokens=cfg.get("max_tokens", 2048),
            )

            return response.content[0].text

        else:
            raise ValueError(f"Unknown provider: {provider}")

    async def close(self) -> None:
        """Clean up resources."""
        await self.embedder.close()
        await self.vector_store.close()
        if self.reranker:
            await self.reranker.close()


# Convenience functions
async def ingest_document(
    file_path: str,
    vector_store: str = "memory",
    strategy: str = "auto",
    **kwargs,
) -> str:
    """Quick ingest a document."""
    pipeline = DocumentPipeline(
        vector_store=vector_store,
        chunking_strategy=strategy,
        **kwargs,
    )
    try:
        doc_id = await pipeline.ingest(file_path)
        return doc_id
    finally:
        await pipeline.close()


async def search_documents(
    query: str,
    vector_store: str = "memory",
    top_k: int = 5,
    **kwargs,
) -> list[SearchResult]:
    """Quick search."""
    pipeline = SearchPipeline(vector_store=vector_store, **kwargs)
    try:
        return await pipeline.search(query, top_k=top_k)
    finally:
        await pipeline.close()


async def ask_question(
    question: str,
    vector_store: str = "memory",
    model: str = "gpt-4o",
    provider: str = "openai",
    **kwargs,
) -> dict[str, Any]:
    """Quick ask a question."""
    pipeline = SearchPipeline(vector_store=vector_store, **kwargs)
    try:
        return await pipeline.ask(question, model=model, provider=provider)
    finally:
        await pipeline.close()
