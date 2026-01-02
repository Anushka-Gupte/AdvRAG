# AdvRAG — Advanced RAG Pipeline (using Llama 2)

An advanced Retrieval-Augmented Generation (RAG) pipeline that loads a PDF about biodiversity & conservation, builds a FAISS vector store for retrieval, and exposes a retrieval chain to answer questions grounded in the PDF. This version is configured to use Llama 2 as the LLM backend (local or hosted), while keeping the same FAISS-based retrieval pipeline.

Highlights
- Ingests a PDF (biodiversity & conservation)
- Splits and preprocesses documents with configurable chunk size & overlap
- Creates embeddings and a FAISS vector index (persistable)
- Uses a retrieval chain (RetrievalQA / RetrievalChain) to answer queries grounded in the PDF
- LLM backend: Llama 2 (local via Ollama)

---

## Screenshots / App Images

![](photo1.jpeg)

![](photo2.jpeg)

![](photo3.jpeg)

## Features
- Document ingestion for PDFs (single or multiple)
- Token-aware chunking with configurable size & overlap
- Embeddings via Sentence-Transformers / other providers
- FAISS vector store with local persistence
- Retrieval + LLM chain for grounded answers using Llama 2
- Optionally expose as CLI or HTTP service

---

## Prerequisites
- Python 3.10+
- pip
- FAISS: `faiss-cpu` (or `faiss-gpu` for GPU machines)
- PDF parsing: `pypdf`, `unstructured`, or similar
- Embeddings: `sentence-transformers` or another embeddings provider
- Llama 2 runtime:
  - Option A (recommended for local offline): Ollama running locally with a Llama 2 model pulled
  - Option B: a local runtime such as `llama.cpp`/GGML-backed server (if you have converted weights)
  - Option C: Hugging Face Inference / a hosted provider that serves a Llama 2 variant (requires an API token)
- python-dotenv (optional) for configuration

Note: Llama 2 models have licensing terms from Meta — ensure compliance with model license and hosting requirements when using or distributing weights.
