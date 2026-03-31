"""
Reranking module for improved retrieval precision.
Uses BGE-Reranker-v2-m3 for cross-encoder reranking.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class Reranker(ABC):
    """Abstract base class for rerankers."""

    @abstractmethod
    async def rerank(
        self, query: str, chunks: list[tuple], top_k: int
    ) -> list[tuple]:
        """
        Rerank chunks based on query relevance.
        
        Args:
            query: The search query
            chunks: List of (chunk, score, doc_id) tuples from initial retrieval
            top_k: Number of results to return
            
        Returns:
            Reranked list of tuples
        """
        ...


class BGE_Reranker(Reranker):
    """
    BGE Reranker v2-m3 for cross-encoder reranking.
    
    Higher accuracy than embedding-based retrieval but slower.
    Used to rerank top-k results from vector search.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cpu",
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None

    async def rerank(
        self, query: str, chunks: list[tuple], top_k: int
    ) -> list[tuple]:
        """Rerank chunks using cross-encoder."""
        if not chunks:
            return []

        if self._model is None:
            await self._load_model()

        # Extract texts
        texts = [chunk[0].content if hasattr(chunk[0], "content") else str(chunk[0]) for chunk in chunks]

        # Score pairs in batches
        scores = await self._score_pairs(query, texts)

        # Sort by score
        scored_chunks = list(zip(chunks, scores))
        scored_chunks.sort(key=lambda x: x[1], reverse=True)

        # Return top-k with updated scores
        return [
            (chunk, float(score), doc_id)
            for (chunk, _, doc_id), score in scored_chunks[:top_k]
        ]

    async def _load_model(self) -> None:
        """Lazy load the reranker model."""
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            raise ImportError(
                "sentence-transformers required for BGE reranker. "
                "Install with: pip install sentence-transformers"
            )

        loop = asyncio.get_event_loop()
        self._model = await loop.run_in_executor(
            None,
            CrossEncoder,
            self.model_name,
            {"max_length": 1024},
        )

    async def _score_pairs(self, query: str, texts: list[str]) -> list[float]:
        """Score query-text pairs."""
        loop = asyncio.get_event_loop()

        pairs = [[query, text] for text in texts]

        scores = await loop.run_in_executor(
            None,
            self._model.predict,
            pairs,
        )

        return scores.tolist() if hasattr(scores, "tolist") else list(scores)

    async def close(self) -> None:
        """Clean up."""
        self._model = None


class SimpleReranker(Reranker):
    """
    Simple heuristic reranker for when a full model isn't available.
    
    Uses keyword overlap and position-based scoring.
    """

    async def rerank(
        self, query: str, chunks: list[tuple], top_k: int
    ) -> list[tuple]:
        """Rerank using simple heuristics."""
        if not chunks:
            return []

        query_lower = query.lower()
        query_terms = set(query_lower.split())

        scored = []
        for chunk, score, doc_id in chunks:
            content = chunk.content.lower() if hasattr(chunk, "content") else str(chunk).lower()
            content_terms = set(content.split())

            # Keyword overlap
            overlap = len(query_terms & content_terms) / max(len(query_terms), 1)

            # Boost score
            boosted = score * (1.0 + overlap)

            scored.append((chunk, boosted, doc_id))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


def get_reranker(
    model: Optional[str] = None,
    **kwargs,
) -> Optional[Reranker]:
    """
    Factory to get a reranker.
    
    Args:
        model: "bge-reranker" or None for no reranking
        **kwargs: Additional arguments
        
    Returns:
        Reranker instance or None
    """
    from ragpile.core.config import get_reranker_config

    if model is None or model == "none":
        return None

    model = model or "bge-reranker"

    if "bge" in model.lower():
        cfg = get_reranker_config("bge_reranker")
        return BGE_Reranker(
            model_name=kwargs.get("model_name") or cfg.get("model_name"),
            device=kwargs.get("device") or cfg.get("device", "cpu"),
            batch_size=kwargs.get("batch_size") or cfg.get("batch_size", 32),
        )

    return SimpleReranker()
