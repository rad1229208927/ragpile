"""
Vector storage backends for RAGPile.
Supports FAISS (local), ChromaDB (persistent), and in-memory fallback.
"""

from __future__ import annotations

import json
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ragpile.core.types import Chunk, Document, SearchResult, VectorStore
from ragpile.core.config import get_config


class VectorStoreBackend(ABC):
    """Abstract base class for vector store backends."""

    @abstractmethod
    async def add(self, chunks: list[Chunk], document_id: str, embeddings: np.ndarray) -> None:
        """Add chunks with their embeddings."""
        ...

    @abstractmethod
    async def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[tuple[Chunk, float, str]]:
        """
        Search for similar chunks.
        
        Returns:
            List of (Chunk, score, document_id) tuples
        """
        ...

    @abstractmethod
    async def delete(self, document_id: str) -> None:
        """Delete all chunks for a document."""
        ...

    @abstractmethod
    async def list_documents(self) -> list[str]:
        """List all document IDs."""
        ...

    async def close(self) -> None:
        """Clean up resources."""
        pass


class InMemoryStore(VectorStoreBackend):
    """
    Simple in-memory vector store for testing/small datasets.
    
    Not suitable for production with large datasets.
    """

    def __init__(self, dimensions: int = 1024):
        self.dimensions = dimensions
        self._chunks: dict[str, Chunk] = {}
        self._embeddings: dict[str, np.ndarray] = {}
        self._doc_chunks: dict[str, list[str]] = {}  # doc_id -> [chunk_ids]
        self._doc_metadata: dict[str, dict[str, Any]] = {}

    async def add(
        self, chunks: list[Chunk], document_id: str, embeddings: np.ndarray
    ) -> None:
        """Add chunks with embeddings."""
        self._doc_chunks[document_id] = []

        for i, chunk in enumerate(chunks):
            chunk_id = chunk.id
            self._chunks[chunk_id] = chunk
            self._embeddings[chunk_id] = embeddings[i]
            self._doc_chunks[document_id].append(chunk_id)

    async def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[tuple[Chunk, float, str]]:
        """Search by cosine similarity."""
        if not self._chunks:
            return []

        # Compute similarities
        chunk_ids = list(self._chunks.keys())
        embeddings = np.vstack([self._embeddings[cid] for cid in chunk_ids])

        # Cosine similarity
        similarities = embeddings @ query_embedding.T

        # Sort by similarity
        sorted_indices = np.argsort(-similarities)

        results = []
        for idx in sorted_indices[:top_k]:
            chunk_id = chunk_ids[idx]
            chunk = self._chunks[chunk_id]
            score = float(similarities[idx])

            # Find document_id for this chunk
            doc_id = None
            for did, chunk_ids in self._doc_chunks.items():
                if chunk_id in chunk_ids:
                    doc_id = did
                    break

            if doc_id:
                results.append((chunk, score, doc_id))

        return results

    async def delete(self, document_id: str) -> None:
        """Delete document chunks."""
        if document_id in self._doc_chunks:
            for chunk_id in self._doc_chunks[document_id]:
                self._chunks.pop(chunk_id, None)
                self._embeddings.pop(chunk_id, None)
            del self._doc_chunks[document_id]

    async def list_documents(self) -> list[str]:
        """List document IDs."""
        return list(self._doc_chunks.keys())


class FAISSStore(VectorStoreBackend):
    """
    FAISS-based vector store for efficient similarity search.
    
    Supports FlatIP (inner product) and HNSW indexes.
    """

    def __init__(
        self,
        dimensions: int = 1024,
        index_type: str = "FlatIP",
        persist_path: Optional[str] = None,
    ):
        try:
            import faiss
        except ImportError:
            raise ImportError(
                "faiss-cpu required. Install with: pip install ragpile[faiss]"
            )

        self._faiss = faiss
        self.dimensions = dimensions
        self.index_type = index_type
        self.persist_path = Path(persist_path) if persist_path else None

        # Storage for chunks and metadata
        self._chunks: dict[str, Chunk] = {}
        self._chunk_to_doc: dict[str, str] = {}
        self._doc_chunks: dict[str, list[str]] = {}
        self._doc_metadata: dict[str, dict[str, Any]] = {}

        # FAISS index
        self._index = self._create_index()

        # Persistence
        if self.persist_path and self.persist_path.exists():
            self._load()

    def _create_index(self):
        """Create FAISS index based on type."""
        if self.index_type == "FlatIP":
            index = self._faiss.IndexFlatIP(self.dimensions)
        elif self.index_type == "HNSW":
            index = self._faiss.IndexHNSWFlat(self.dimensions, 32)
        elif self.index_type == "IVF":
            quantizer = self._faiss.IndexFlatIP(self.dimensions)
            index = self._faiss.IndexIVFFlat(quantizer, self.dimensions, 100)
        else:
            index = self._faiss.IndexFlatIP(self.dimensions)

        return index

    async def add(
        self, chunks: list[Chunk], document_id: str, embeddings: np.ndarray
    ) -> None:
        """Add chunks with embeddings to index."""
        if not chunks:
            return

        # Normalize for cosine similarity (inner product)
        if self.index_type == "FlatIP":
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / (norms + 1e-8)

        embeddings = embeddings.astype(np.float32)

        # Add to index with IDs
        start_idx = len(self._chunks)
        self._index.add(embeddings)

        # Store metadata
        self._doc_chunks[document_id] = []
        for i, chunk in enumerate(chunks):
            chunk_id = chunk.id
            self._chunks[chunk_id] = chunk
            self._chunk_to_doc[chunk_id] = document_id
            self._doc_chunks[document_id].append(chunk_id)

        # Store document metadata
        self._doc_metadata[document_id] = {
            "chunk_count": len(chunks),
            "added_at": str(uuid.uuid4()),
        }

        self._persist()

    async def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[tuple[Chunk, float, str]]:
        """Search for similar chunks."""
        if self._index.ntotal == 0:
            return []

        # Normalize query
        query = query_embedding.astype(np.float32).reshape(1, -1)
        if self.index_type == "FlatIP":
            norm = np.linalg.norm(query)
            query = query / (norm + 1e-8)

        # Search
        k = min(top_k * 2, self._index.ntotal)  # Get more for filtering
        distances, indices = self._index.search(query, k)

        results = []
        seen_chunks = set()

        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue

            # Map index back to chunk
            # FAISS index is sequential, but we need to track mapping
            chunk_id = self._find_chunk_by_index(idx, start_idx=0)
            if chunk_id and chunk_id not in seen_chunks:
                chunk = self._chunks.get(chunk_id)
                doc_id = self._chunk_to_doc.get(chunk_id)

                if chunk and doc_id:
                    # Apply filters if provided
                    if filters:
                        meta = self._doc_metadata.get(doc_id, {})
                        if not all(meta.get(k) == v for k, v in filters.items()):
                            continue

                    seen_chunks.add(chunk_id)
                    score = float(dist)
                    results.append((chunk, score, doc_id))

                    if len(results) >= top_k:
                        break

        return results

    def _find_chunk_by_index(self, faiss_idx: int, start_idx: int) -> Optional[str]:
        """Map FAISS index back to chunk ID."""
        # FAISS stores in insertion order
        # We need to track the mapping
        # Simple approach: iterate and count
        all_ids = list(self._chunks.keys())
        if faiss_idx < len(all_ids):
            return all_ids[faiss_idx]
        return None

    async def delete(self, document_id: str) -> None:
        """Delete document - requires rebuilding index."""
        if document_id not in self._doc_chunks:
            return

        chunk_ids = self._doc_chunks[document_id]
        for chunk_id in chunk_ids:
            self._chunks.pop(chunk_id, None)
            self._chunk_to_doc.pop(chunk_id, None)

        del self._doc_chunks[document_id]
        self._doc_metadata.pop(document_id, None)

        # Rebuild index
        self._rebuild_index()
        self._persist()

    def _rebuild_index(self) -> None:
        """Rebuild FAISS index after deletion."""
        if not self._chunks:
            self._index = self._create_index()
            return

        # Get all embeddings
        all_ids = list(self._chunks.keys())
        embeddings = np.vstack([self._embeddings[cid] for cid in all_ids]).astype(
            np.float32
        )

        # Recreate index
        self._index = self._create_index()
        self._index.add(embeddings)

    async def list_documents(self) -> list[str]:
        """List document IDs."""
        return list(self._doc_chunks.keys())

    def _persist(self) -> None:
        """Persist to disk."""
        if not self.persist_path:
            return

        self.persist_path.parent.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        self._faiss.write_index(self._index, str(self.persist_path / "index.faiss"))

        # Save metadata
        with open(self.persist_path / "metadata.json", "w") as f:
            json.dump(
                {
                    "chunks": {k: v.to_dict() for k, v in self._chunks.items()},
                    "doc_chunks": self._doc_chunks,
                    "doc_metadata": self._doc_metadata,
                },
                f,
            )

    def _load(self) -> None:
        """Load from disk."""
        if not self.persist_path or not self.persist_path.exists():
            return

        # Load FAISS index
        index_path = self.persist_path / "index.faiss"
        if index_path.exists():
            self._index = self._faiss.read_index(str(index_path))

        # Load metadata
        meta_path = self.persist_path / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                data = json.load(f)

            # Reconstruct chunks
            from ragpile.core.types import Chunk

            self._chunks = {k: Chunk(**v) for k, v in data.get("chunks", {}).items()}
            self._doc_chunks = data.get("doc_chunks", {})
            self._doc_metadata = data.get("doc_metadata", {})

            # Rebuild chunk_to_doc mapping
            for doc_id, chunk_ids in self._doc_chunks.items():
                for chunk_id in chunk_ids:
                    self._chunk_to_doc[chunk_id] = doc_id

    @property
    def persist_path(self) -> Optional[Path]:
        return self._persist_path

    @persist_path.setter
    def persist_path(self, path: Optional[Path]) -> None:
        self._persist_path = path

    def __init_subclass__(cls, **kwargs):
        # Handle persist_path property
        super().__init_subclass__(**kwargs)


class ChromaStore(VectorStoreBackend):
    """
    ChromaDB vector store for persistent storage.
    
    Provides persistent storage with automatic versioning.
    """

    def __init__(
        self,
        persist_directory: str = "~/.ragpile/chroma",
        collection_name: str = "ragpile",
        dimensions: int = 1024,
    ):
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError:
            raise ImportError(
                "chromadb required. Install with: pip install ragpile[chroma]"
            )

        self._chroma = chromadb
        persist_dir = Path(persist_directory).expanduser()
        persist_dir.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection_name = collection_name
        self.dimensions = dimensions

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"dimensions": dimensions},
        )

    async def add(
        self, chunks: list[Chunk], document_id: str, embeddings: np.ndarray
    ) -> None:
        """Add chunks to Chroma collection."""
        if not chunks:
            return

        # Prepare data
        ids = [c.id for c in chunks]
        documents = [c.content for c in chunks]
        embeddings = embeddings.astype(np.float32).tolist()
        metadatas = [
            {
                **c.metadata,
                "document_id": document_id,
                "chunk_index": c.chunk_index,
                "parent_id": c.parent_id,
            }
            for c in chunks
        ]

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    async def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[tuple[Chunk, float, str]]:
        """Search Chroma collection."""
        query_vec = query_embedding.astype(np.float32).reshape(1, -1).tolist()[0]

        # Build where clause for filters
        where = None
        if filters:
            where = {k: v for k, v in filters.items()}

        results = self.collection.query(
            query_embeddings=[query_vec],
            n_results=top_k,
            where=where,
        )

        chunks = []
        for i in range(len(results["ids"][0])):
            chunk_id = results["ids"][0][i]
            distance = results["distances"][0][i]
            metadata = results["metadatas"][0][i]

            # Reconstruct chunk
            from ragpile.core.types import Chunk

            chunk = Chunk(
                id=chunk_id,
                content=results["documents"][0][i],
                metadata=metadata,
                parent_id=metadata.get("parent_id"),
            )
            doc_id = metadata.get("document_id", "")

            # Convert distance to similarity (Chroma uses L2)
            score = 1.0 / (1.0 + distance)

            chunks.append((chunk, float(score), doc_id))

        return chunks

    async def delete(self, document_id: str) -> None:
        """Delete document chunks."""
        # Delete by document_id in metadata
        self.collection.delete(
            where={"document_id": document_id},
        )

    async def list_documents(self) -> list[str]:
        """List document IDs in collection."""
        # Get all unique document IDs
        all_metadata = self.collection.get(include=["metadatas"])

        doc_ids = set()
        for meta in all_metadata.get("metadatas", []):
            if meta and "document_id" in meta:
                doc_ids.add(meta["document_id"])

        return list(doc_ids)

    async def close(self) -> None:
        """Close Chroma client."""
        # Chroma persistent client doesn't need explicit close
        pass


def get_vector_store(
    store_type: str | VectorStore = VectorStore.MEMORY,
    dimensions: int = 1024,
    persist_path: Optional[str] = None,
    **kwargs,
) -> VectorStoreBackend:
    """
    Factory function to get a vector store backend.
    
    Args:
        store_type: "faiss", "chroma", or "memory"
        dimensions: Embedding dimensions
        persist_path: Path for persistence (FAISS/Chroma)
        **kwargs: Additional arguments
        
    Returns:
        VectorStoreBackend instance
    """
    if isinstance(store_type, VectorStore):
        store_type = store_type.value

    cfg = get_config()

    if store_type == "faiss":
        persist = persist_path or cfg.get("storage.faiss.persist_directory", "~/.ragpile/faiss")
        return FAISSStore(
            dimensions=dimensions,
            index_type=cfg.get("storage.faiss.index_type", "FlatIP"),
            persist_path=persist,
        )
    elif store_type == "chroma":
        persist = persist_path or cfg.get("storage.chroma.persist_directory", "~/.ragpile/chroma")
        return ChromaStore(
            persist_directory=persist,
            dimensions=dimensions,
        )
    else:
        return InMemoryStore(dimensions=dimensions)
