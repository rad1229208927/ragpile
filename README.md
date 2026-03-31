# RAGPile

**Intelligent Document Pipeline for RAG — Table-Aware Semantic Chunking**

> A production-grade Python library for processing PDF/DOCX documents with intelligent table extraction, multi-strategy semantic chunking, and flexible embedding storage. Supports parent-child retrieval, reranking, and a clean async-first API.

## Features

- **Multi-Format Ingestion**: PDF, DOCX, PPTX, XLSX, HTML, Images
- **Layout-Aware Table Extraction**: Uses Docling (IBM) with TableFormer for high-fidelity table structure preservation
- **Multi-Strategy Chunking**:
  - `semantic`: Embedding-based semantic boundary detection
  - `hierarchical`: Respects document headings and section structure
  - `table_aware`: Keeps tables intact, doesn't split mid-table
  - `parent_child`: Parent chunk (full context) + Child chunks (precise retrieval)
  - `recursive`: Recursive character splitting with overlap
- **Flexible Embeddings**: BGE-M3 (multilingual), OpenAI `text-embedding-3`, Qwen3-VL-Embedding
- **Vector Storage**: FAISS (local), ChromaDB (persistent), in-memory fallback
- **Reranking**: BGE-Reranker-v2-m3 for improved retrieval precision
- **Async-first API**: Full async/await support for high-throughput pipelines

## Installation

```bash
pip install ragpile
```

Or from source:

```bash
git clone https://github.com/YOUR_USERNAME/ragpile.git
cd ragpile
pip install -e ".[dev]"
```

## Quick Start

```python
from ragpile import DocumentPipeline, SearchPipeline

# Ingest documents
pipeline = DocumentPipeline(vector_store="faiss")
await pipeline.ingest("your_document.pdf")

# Search
search = SearchPipeline(vector_store="faiss")
results = await search.search("What are the key findings?", top_k=5)

# Ask with full RAG
answer = await search.ask("Summarize the main points", model="gpt-4o")
```

## Architecture

```
PDF/DOCX → Parser → Layout Analysis → Element Extraction
                                        ├── Text Blocks
                                        ├── Tables (TableFormer)
                                        ├── Images
                                        └── Code Blocks

Element → Chunker (strategy) → Chunk
                                  ├── semantic
                                  ├── hierarchical
                                  ├── table_aware
                                  ├── parent_child
                                  └── recursive

Chunk → Embedder → Vector Store
                          ├── FAISS
                          ├── ChromaDB
                          └── In-Memory

Query → Embedder → Vector Search → Reranker → LLM → Answer
```

## Chunking Strategies

### Semantic Chunking
Uses embeddings to detect natural semantic boundaries. Elements with similarity above threshold are grouped together.

### Hierarchical Chunking
Respects the document's heading structure (H1→H2→H3), creates chunks at heading boundaries while respecting max token limits.

### Table-Aware Chunking
Tables are preserved as atomic units. Headers are duplicated to child chunks. Long tables are marked and split only at row boundaries.

### Parent-Child Chunking
- **Parent chunks**: Large sections (e.g., full page or section) for full context
- **Child chunks**: Small semantic units for precise retrieval
- **Retrieval**: Match child chunks → fetch parent context → pass to LLM

### Recursive Chunking
Recursively splits by characters, attempting to break at natural boundaries (newlines, sentences, paragraphs) before hard-splitting.

## API Reference

### DocumentPipeline

```python
from ragpile import DocumentPipeline

pipeline = DocumentPipeline(
    vector_store="faiss",        # "faiss" | "chroma" | "memory"
    chunking_strategy="auto",    # "auto" | "semantic" | "hierarchical" | "table_aware" | "parent_child" | "recursive"
    embedding_model="bge-m3",    # "bge-m3" | "openai" | "qwen-vl"
    device="cpu",                # "cpu" | "cuda"
    chunk_size=512,               # max tokens per chunk
    chunk_overlap=128,           # overlap between chunks
)
```

### Methods

- `await pipeline.ingest(file_path, metadata={})` — Ingest a document
- `await pipeline.ingest_batch(paths)` — Batch ingest
- `await pipeline.list_documents()` — List indexed documents
- `await pipeline.delete(doc_id)` — Remove a document

### SearchPipeline

```python
from ragpile import SearchPipeline

search = SearchPipeline(
    vector_store="faiss",
    embedding_model="bge-m3",
    reranker="bge-reranker",     # None | "bge-reranker"
    rerank_top_k=20,             # initial retrieval before reranking
)
```

### Methods

- `await search.search(query, top_k=5)` — Vector similarity search
- `await search.ask(query, model="gpt-4o", provider="openai")` — Full RAG with LLM
- `await search.get_context(query, top_k=5)` — Get context chunks with metadata

## Configuration

RAGPile uses a config file at `~/.ragpile/config.yaml`:

```yaml
embedding:
  default_model: "bge-m3"
  bge_m3:
    model_name: "BAAI/bge-m3"
    device: "cpu"
    normalize: true
  openai:
    model: "text-embedding-3-small"
    api_base: "https://api.openai.com/v1"

reranker:
  default_model: "bge-reranker"
  bge_reranker:
    model_name: "BAAI/bge-reranker-v2-m3"
    device: "cpu"

chunking:
  default_strategy: "auto"
  strategies:
    semantic:
      threshold: 0.7
      min_chunk_size: 128
    hierarchical:
      max_depth: 4
    table_aware:
      preserve_headers: true
      max_table_rows: 100

storage:
  default_vector_store: "faiss"
  faiss:
    index_type: "FlatIP"  # FlatIP | HNSW | IVF
  chroma:
    persist_directory: "~/.ragpile/chroma"

llm:
  default_provider: "openai"
  providers:
    openai:
      model: "gpt-4o"
      api_base: "https://api.openai.com/v1"
    anthropic:
      model: "claude-sonnet-4-20250514"
```

## CLI

```bash
# Ingest a document
ragpile ingest ./document.pdf --metadata "author=John,year=2024"

# Search
ragpile search "What is the main topic?" --top-k 5

# Ask a question
ragpile ask "Summarize the key findings" --model gpt-4o

# List documents
ragpile list

# Delete a document
ragpile delete <doc_id>
```

## Supported Document Types

| Format | Text | Tables | Images | Layout |
|--------|------|--------|--------|--------|
| PDF    | ✅   | ✅     | ✅     | ✅     |
| DOCX   | ✅   | ✅     | ❌     | ✅     |
| PPTX   | ✅   | ✅     | ✅     | ✅     |
| XLSX   | ✅   | ✅     | ❌     | ❌     |
| HTML   | ✅   | ✅     | ✅     | ✅     |
| Images | OCR  | ❌     | ✅     | ❌     |

## Chunking Strategy Selection Guide

| Use Case | Recommended Strategy |
|----------|---------------------|
| Research papers, long-form content | `hierarchical` or `parent_child` |
| Financial reports, spreadsheets | `table_aware` |
| Short documents, Q&A | `semantic` |
| Code documentation | `recursive` |
| Mixed content with many tables | `parent_child` with `table_aware` |
| Unknown document structure | `auto` (adaptive) |

## Development

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/ragpile.git
cd ragpile

# Install dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/

# Run with specific test file
pytest tests/chunker_test.py -v
```

## License

MIT License
