# Simplest RAG Program: Ask Questions About Any Document (PDF)

A single-file RAG pipeline that runs completely on your local machine — no cloud APIs, no keys, no costs. Point it at a PDF, ask questions, get answers from a local LLM grounded in your document.

## What is RAG?

Standard LLMs can only use knowledge from their training data. **RAG** fixes this by *retrieving* relevant content from your own documents at query time, then feeding it to the model alongside the question. The model generates an answer grounded in actual source material — not memory.

```
                            RAG Pipeline

  +-----------+      +----------+      +------------+      +-----------+
  |  Document |----->|  Chunks  |----->| Embeddings |----->|  Vector   |
  | (PDF/TXT) |      | (500     |      | (384-dim   |      |  Database |
  |           |      |  chars)  |      |  vectors)  |      | (Qdrant)  |
  +-----------+      +----------+      +------------+      +-----------+
                                                                 |
                                                                 | search
                                                                 v
  +-----------+      +----------+      +----------------------------+
  |   Answer  |<-----|  Ollama  |<-----|  Top-5 Relevant Chunks     |
  |           |      | (LLaMA)  |      |  (cosine similarity)       |
  +-----------+      +----------+      +----------------------------+
```

## What You'll Learn

This project implements the **6 core stages** of any RAG system:

| Stage | What Happens | Concept |
|-------|-------------|---------|
| **1. Load** | Read a PDF into structured `Document` objects | Document parsing |
| **2. Chunk** | Split into overlapping ~500-character pieces | Text segmentation |
| **3. Embed** | Convert each chunk into a 384-dim numerical vector | Sentence embeddings |
| **4. Store** | Index vectors in a searchable database | Vector databases |
| **5. Retrieve** | Find the most relevant chunks for a question | Cosine similarity search |
| **6. Generate** | Send context + question to a local LLM | Prompt engineering |

## Quick Start

**Prerequisites:** Python 3.10+ and [Ollama](https://ollama.com) installed.

```bash
# 1. Clone and enter the project
git clone <repo-url> && cd test-rag

# 2. Create venv, activate, and install dependencies
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

# 3. Pull a local LLM model (~2 GB download)
ollama pull llama3.2

# 4. Run it!
python main.py
# It will ask for the document path (press Enter to use Sample.pdf)
```

For detailed step-by-step instructions on Windows 11, see **[SETUP.md](SETUP.md)**.

## Project Structure

```
test-rag/
  main.py              # Complete RAG pipeline (single file, richly commented)
  requirements.txt     # Python dependencies
  Sample.pdf           # Example document to query
  SETUP.md             # Step-by-step Windows 11 setup guide
  README.md            # This file
  docs/
    TECHNICAL_DEEP_DIVE.md  # Deep technical reference (math, algorithms, trade-offs)
    BLOG.md                 # Tutorial blog post: building RAG from scratch
```

## Configuration

All settings are at the top of `main.py`:

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_MODEL` | `"llama3.2"` | LLM model for generating answers |
| `EMBEDDING_MODEL` | `"all-MiniLM-L6-v2"` | Model for converting text to vectors |
| `COLLECTION_NAME` | `"my_documents"` | Qdrant collection name |

The document path is entered interactively when you run the program. Press Enter to use the default (`Sample.pdf`).

## Tech Stack

| Component | Library | Role |
|-----------|---------|------|
| Document Loading | `langchain-community` | Parse PDF/TXT into text |
| Text Splitting | `langchain-text-splitters` | Chunk documents with overlap |
| Embeddings | `sentence-transformers` | Convert text to 384-dim vectors (local, free) |
| Vector Store | `qdrant-client` | Store and search vectors (in-memory) |
| LLM | Ollama + `requests` | Run open-source models locally |

## Learn More

- **[SETUP.md](SETUP.md)** — Detailed setup walkthrough for Windows 11
- **[docs/TECHNICAL_DEEP_DIVE.md](docs/TECHNICAL_DEEP_DIVE.md)** — Deep technical reference: embeddings math, HNSW indexing, cosine similarity, chunk tuning
- **[docs/BLOG.md](docs/BLOG.md)** — Tutorial blog post that teaches RAG by building this project step by step
