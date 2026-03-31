"""
Embedding module for vectorizing document chunks.
Supports BGE-M3 (multilingual), OpenAI embeddings, and Qwen VL embeddings.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np

from ragpile.core.config import get_embedder_config, get_config


class Embedder(ABC):
    """Abstract base class for embedding models."""

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """Return embedding dimensions."""
        ...

    @abstractmethod
    async def embed(self, texts: list[str]) -> np.ndarray:
        """
        Embed a list of texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            numpy array of shape (len(texts), dimensions)
        """
        ...

    async def embed_single(self, text: str) -> np.ndarray:
        """Embed a single text."""
        return (await self.embed([text]))[0]

    @abstractmethod
    async def close(self) -> None:
        """Clean up resources."""
        ...


class BGE_M3_Embedder(Embedder):
    """
    BGE-M3 Embedder (BAAI) - Multilingual embedding model.
    
    Supports:
    - 100+ languages
    - Dense + sparse retrieval
    - 8192 token context
    """

    _MODEL_NAME = "BAAI/bge-m3"
    _DIMENSIONS = 1024

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: str = "cpu",
        batch_size: int = 32,
        normalize: bool = True,
    ):
        self.model_name = model_name or self._MODEL_NAME
        self.device = device
        self.batch_size = batch_size
        self.normalize = normalize
        self._model = None
        self._tokenizer = None

    @property
    def dimensions(self) -> int:
        return self._DIMENSIONS

    async def embed(self, texts: list[str]) -> np.ndarray:
        """Embed texts using BGE-M3."""
        if self._model is None:
            await self._load_model()

        # Process in batches
        all_embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            embeddings = await self._embed_batch(batch)
            all_embeddings.append(embeddings)

        result = np.vstack(all_embeddings)

        if self.normalize:
            norms = np.linalg.norm(result, axis=1, keepdims=True)
            result = result / (norms + 1e-8)

        return result.astype(np.float32)

    async def _load_model(self) -> None:
        """Load model and tokenizer (lazy loading)."""
        # Lazy import to avoid hard dependency
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers required for BGE-M3. "
                "Install with: pip install sentence-transformers"
            )

        loop = asyncio.get_event_loop()
        self._model = await loop.run_in_executor(
            None,
            SentenceTransformer,
            self.model_name,
            self.device,
        )
        self._tokenizer = self._model.tokenizer

    async def _embed_batch(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of texts."""
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None,
            self._model.encode,
            texts,
            {"batch_size": self.batch_size, "normalize_embeddings": self.normalize},
        )
        return np.array(embeddings)

    async def close(self) -> None:
        """Clean up model resources."""
        self._model = None
        self._tokenizer = None


class OpenAI_Embedder(Embedder):
    """
    OpenAI Embeddings API wrapper.
    
    Supports text-embedding-3-small, text-embedding-3-large, ada-002
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        dimensions: int = 1536,
        batch_size: int = 100,
    ):
        import os

        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.api_base = api_base or "https://api.openai.com/v1"
        self.dimensions = dimensions
        self.batch_size = batch_size

        # Set dimensions based on model
        if "3-large" in model:
            self._dimensions = 3072
        elif "3-small" in model:
            self._dimensions = 1536
        else:  # ada-002
            self._dimensions = 1536

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, texts: list[str]) -> np.ndarray:
        """Embed texts using OpenAI API."""
        try:
            from openai import AsyncOpenAI
        except ImportError:
            raise ImportError("openai package required. Install with: pip install openai")

        client = AsyncOpenAI(api_key=self.api_key, base_url=self.api_base)

        all_embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            embedding = await self._embed_batch(client, batch)
            all_embeddings.append(embedding)

        return np.vstack(all_embeddings).astype(np.float32)

    async def _embed_batch(self, client: Any, texts: list[str]) -> np.ndarray:
        """Embed a batch via OpenAI API."""
        response = await client.embeddings.create(
            model=self.model,
            input=texts,
            dimensions=self.dimensions,
        )

        return np.array([item.embedding for item in response.data])

    async def close(self) -> None:
        """No-op for API-based embedder."""
        pass


class Qwen_VL_Embedder(Embedder):
    """
    Qwen VL Embedder for multimodal document understanding.
    
    Supports text + image embeddings for visual document understanding.
    """

    _DIMENSIONS = 1024

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2-VL-2B-Instruct",
        device: str = "cuda",
        dtype: str = "float16",
        batch_size: int = 8,
    ):
        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        self.batch_size = batch_size
        self._model = None
        self._processor = None

    @property
    def dimensions(self) -> int:
        return self._DIMENSIONS

    async def embed(self, texts: list[str]) -> np.ndarray:
        """Embed texts using Qwen VL."""
        if self._model is None:
            await self._load_model()

        # Qwen VL supports text inputs
        all_embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            embeddings = await self._embed_batch(batch)
            all_embeddings.append(embeddings)

        return np.vstack(all_embeddings).astype(np.float32)

    async def _load_model(self) -> None:
        """Load Qwen VL model."""
        try:
            from transformers import AutoModelForCausalLM, AutoProcessor
            import torch
        except ImportError:
            raise ImportError(
                "transformers and torch required for Qwen VL. "
                "Install with: pip install transformers torch"
            )

        device_map = self.device
        torch_dtype = torch.float16 if self.dtype == "float16" else torch.float32

        loop = asyncio.get_event_loop()
        self._processor = await loop.run_in_executor(
            None,
            AutoProcessor.from_pretrained,
            self.model_name,
        )
        self._model = await loop.run_in_executor(
            None,
            AutoModelForCausalLM.from_pretrained,
            self.model_name,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )

    async def _embed_batch(self, texts: list[str]) -> np.ndarray:
        """Embed a batch."""
        loop = asyncio.get_event_loop()

        inputs = await loop.run_in_executor(
            None,
            self._processor,
            texts,
            {"return_tensors": "pt"},
        )

        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs, output_hidden_states=True)
            # Use mean pooled hidden states
            hidden = outputs.hidden_states[-1]
            embeddings = hidden.mean(dim=1).cpu().numpy()

        return embeddings

    async def close(self) -> None:
        """Clean up model resources."""
        self._model = None
        self._processor = None


def get_embedder(
    model: Optional[str] = None,
    **kwargs,
) -> Embedder:
    """
    Factory function to get an embedder by name.
    
    Args:
        model: One of "bge-m3", "openai", "qwen-vl", or None for default
        **kwargs: Additional arguments to embedder
        
    Returns:
        Embedder instance
    """
    cfg = get_config()
    model = model or cfg.get("embedding.default_model", "bge-m3")

    if model == "bge-m3":
        embed_cfg = get_embedder_config("bge_m3")
        return BGE_M3_Embedder(
            model_name=kwargs.get("model_name") or embed_cfg.get("model_name"),
            device=kwargs.get("device") or embed_cfg.get("device", "cpu"),
            batch_size=kwargs.get("batch_size") or embed_cfg.get("batch_size", 32),
            normalize=kwargs.get("normalize", True),
        )
    elif model == "openai":
        embed_cfg = get_embedder_config("openai")
        return OpenAI_Embedder(
            model=kwargs.get("model") or embed_cfg.get("model", "text-embedding-3-small"),
            api_base=kwargs.get("api_base") or embed_cfg.get("api_base"),
            dimensions=kwargs.get("dimensions") or embed_cfg.get("dimensions", 1536),
        )
    elif model == "qwen-vl":
        embed_cfg = get_embedder_config("qwen_vl")
        return Qwen_VL_Embedder(
            model_name=kwargs.get("model_name") or embed_cfg.get("model_name"),
            device=kwargs.get("device") or embed_cfg.get("device", "cuda"),
            dtype=kwargs.get("dtype") or embed_cfg.get("dtype", "float16"),
            batch_size=kwargs.get("batch_size") or embed_cfg.get("batch_size", 8),
        )
    else:
        # Default to BGE-M3
        return BGE_M3_Embedder()


# Simple interface for synchronous embedding
def embed_texts_sync(
    texts: list[str],
    model: str = "bge-m3",
    **kwargs,
) -> np.ndarray:
    """
    Synchronous wrapper for embedding texts.
    
    Creates an embedder, embeds texts, and cleans up.
    """
    embedder = get_embedder(model, **kwargs)
    try:
        import asyncio
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # We're in an async context, can't use run_in_executor easily
            # Fall back to create new loop
            loop = asyncio.new_event_loop()
            result = loop.run_until_complete(embedder.embed(texts))
        else:
            result = loop.run_until_complete(embedder.embed(texts))
        return result
    finally:
        import asyncio
        asyncio.get_event_loop().run_until_complete(embedder.close())
