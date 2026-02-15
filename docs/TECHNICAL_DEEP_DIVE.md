# Technical Deep Dive: RAG Pipeline Concepts

This document provides detailed technical explanations for every concept used in the RAG pipeline. Each section builds on the [README overview](../README.md) with deeper theory, math, and practical trade-offs.

---

## Table of Contents

1. [Document Loading](#1-document-loading)
2. [Text Chunking](#2-text-chunking)
3. [Embeddings](#3-embeddings)
4. [Vector Database](#4-vector-database)
5. [Similarity Search](#5-similarity-search)
6. [LLM Generation](#6-llm-generation)
7. [End-to-End Data Flow](#7-end-to-end-data-flow)

---

## 1. Document Loading

### What Happens Under the Hood

When you call `PyPDFLoader("file.pdf").load()`, several things happen:

1. **Binary parsing** — PDF is a binary format, not plain text. The `pypdf` library decodes the PDF's internal object tree (fonts, pages, content streams) to extract raw text.
2. **Page segmentation** — Each PDF page becomes a separate `Document` object. This preserves page-level metadata (page numbers) which can be useful for citation.
3. **Metadata attachment** — Each `Document` carries a `metadata` dict (e.g., `{"source": "file.pdf", "page": 0}`).

### The Document Object

```python
from langchain_core.documents import Document

# This is what a loaded document looks like internally
doc = Document(
    page_content="The quarterly revenue increased by 15%...",
    metadata={"source": "report.pdf", "page": 3}
)
```

`page_content` is the raw extracted text. `metadata` is a dict you can filter on later during retrieval (e.g., "only search page 5-10").

### Loader Selection Logic

The pipeline selects a loader based on file extension:

```
PDF  -->  PyPDFLoader       (uses pypdf to parse PDF binary format)
TXT  -->  TextLoader        (reads plain text with encoding detection)
*    -->  UnstructuredFileLoader  (fallback: handles DOCX, HTML, MD, etc.)
```

### Limitations to Know

- **Scanned PDFs:** `PyPDFLoader` extracts *embedded* text only. If the PDF is a scanned image (no text layer), you get empty strings. You'd need OCR (e.g., Tesseract via `UnstructuredFileLoader` with OCR mode) for those.
- **Tables and structure:** PDF text extraction loses table structure. A table might come out as jumbled text. For table-heavy documents, consider specialized extractors.
- **Encoding:** Some PDFs use non-standard fonts or encodings that produce garbled text. Always inspect `page_content` after loading.

---

## 2. Text Chunking

### Why Chunking Matters

Chunking is arguably the most impactful decision in a RAG pipeline. Get it wrong and retrieval suffers — the right answer might be split across chunks, or buried inside an overly large chunk that dilutes its signal.

### How RecursiveCharacterTextSplitter Works

This splitter uses a priority-ordered list of separators:

```
Priority:  \n\n  >  \n  >  ". "  >  " "  >  ""
           para    line   sentence  word   char
```

**Algorithm:**

1. Try to split on `\n\n` (paragraph breaks). If all resulting pieces are <= `chunk_size`, done.
2. For any piece still too large, try splitting on `\n`.
3. Continue down the priority list until all pieces fit within `chunk_size`.
4. Merge small adjacent pieces back together up to `chunk_size`.

This means paragraphs stay intact when possible, sentences stay intact when paragraphs are too big, and so on.

### Chunk Size and Overlap — The Trade-offs

```
 chunk_size=500, chunk_overlap=50

 Chunk 1: |<------------- 500 chars ------------->|
 Chunk 2:                                   |<-50->|<-------- 500 chars -------->|
                                            overlap
```

**Chunk size:**

| Size | Pros | Cons |
|------|------|------|
| Small (200-300) | Precise retrieval, each chunk has focused meaning | More chunks to store/search, context may be too fragmented |
| Medium (400-600) | Good balance of precision and context | Default choice for most use cases |
| Large (800-1500) | More context per chunk, fewer total chunks | Diluted embeddings, retrieval less precise |

**Overlap:**

| Overlap | Effect |
|---------|--------|
| 0 | Boundary content lost — a sentence spanning two chunks matches neither well |
| 10-20% of chunk_size | Ensures boundary sentences appear in both adjacent chunks |
| >30% | Diminishing returns, wastes storage and creates near-duplicate embeddings |

The pipeline uses 500/50 (10% overlap) — a solid starting point. Tune based on your document type.

### Practical Example

Given this text and `chunk_size=100, chunk_overlap=20`:

```
"The company was founded in 2019. It specializes in AI solutions.

The product line includes three main offerings. Each targets enterprise customers."
```

Result:
```
Chunk 1: "The company was founded in 2019. It specializes in AI solutions."   (65 chars)
Chunk 2: "The product line includes three main offerings. Each targets enterprise customers."  (81 chars)
```

Here the paragraph break `\n\n` was a natural split point, so no overlap was needed — both chunks are under 100 chars.

---

## 3. Embeddings

### What is an Embedding?

An embedding is a function `f(text) -> vector` that maps a piece of text to a fixed-length list of floating-point numbers (a point in high-dimensional space).

```
f("The cat sat on the mat")  -->  [0.12, -0.34, 0.56, ..., 0.08]  (384 numbers)
f("A feline rested on a rug") --> [0.11, -0.33, 0.55, ..., 0.09]  (384 numbers)
                                   ^-- very similar vectors!
```

### How all-MiniLM-L6-v2 Produces Embeddings

This is a **transformer encoder** model (based on the BERT architecture) with 6 layers and 22 million parameters.

**Step-by-step process:**

```
Input text: "quarterly revenue increased"
     |
     v
[1. Tokenization]
     Tokens: ["quarter", "##ly", "revenue", "increased"]
     Token IDs: [2535, 2135, 6599, 3445]
     |
     v
[2. Token Embeddings]
     Each token ID -> 384-dim vector (learned lookup table)
     |
     v
[3. Transformer Layers (x6)]
     Self-attention lets each token "look at" every other token
     to build context-aware representations
     |
     v
[4. Mean Pooling]
     Average all token vectors into one 384-dim vector
     |
     v
Output: [0.12, -0.34, 0.56, ..., 0.08]  (384 floats)
```

**Why mean pooling?** You need one vector per chunk, not one per token. Averaging all token representations produces a single vector that captures the overall meaning.

### The Embedding Space

After training on millions of text pairs, the model learns to organize the 384-dimensional space so that:

- **Semantically similar** texts are **close together** (small angle between vectors)
- **Semantically different** texts are **far apart** (large angle between vectors)

```
        384-dimensional space (projected to 2D for visualization)

                     "annual income"
                    *
                   /
                  /   <-- small angle = high similarity
                 /
  origin ------*-------> "yearly revenue"
                \
                 \
                  \   <-- large angle = low similarity
                   \
                    *
                     "the weather today"
```

### Model Choice Trade-offs

| Model | Dimensions | Speed | Quality | Size |
|-------|-----------|-------|---------|------|
| `all-MiniLM-L6-v2` | 384 | Fast | Good | 22M params |
| `all-mpnet-base-v2` | 768 | Medium | Better | 110M params |
| `text-embedding-3-small` (OpenAI) | 1536 | API call | High | Cloud-hosted |

`all-MiniLM-L6-v2` is the go-to for local development: it runs on CPU in seconds and produces quality embeddings. For production with large corpora, benchmark against larger models.

### Critical Rule: Same Model for Documents and Queries

The embedding for documents and the embedding for the user's question **must** use the same model. Different models produce incompatible vector spaces — cosine similarity between vectors from two different models is meaningless.

```python
# This pipeline correctly uses the same embedder for both
embedder = SentenceTransformer("all-MiniLM-L6-v2")
doc_vectors = embedder.encode(texts)          # Document chunks
query_vector = embedder.encode(question)       # User question
```

---

## 4. Vector Database

### Why Not a Regular Database?

A traditional database (PostgreSQL, SQLite) indexes data for *exact match* and *range queries*:
- `WHERE name = 'Alice'` — exact match on discrete values
- `WHERE price BETWEEN 10 AND 50` — range scan on ordered values

But embedding vectors need *nearest neighbor* queries:
- "Find the 5 vectors closest to this query vector in 384-dimensional space"

This requires fundamentally different index structures.

### How Qdrant Stores Data

Each record in Qdrant is a **point**:

```json
{
    "id": "a1b2c3d4-...",
    "vector": [0.12, -0.34, 0.56, ...],     // 384 floats
    "payload": {                              // arbitrary metadata
        "text": "The quarterly revenue...",
        "page": 3
    }
}
```

- **id**: Unique identifier (UUID in our case)
- **vector**: The embedding — this is what gets searched
- **payload**: The original text (and any metadata) — this is what gets returned

### Collection Configuration

```python
client.create_collection(
    collection_name="my_documents",
    vectors_config=VectorParams(
        size=384,                # Must match embedding model output dimension
        distance=Distance.COSINE # Similarity metric
    ),
)
```

`size` must exactly match the embedding model's output dimension (384 for MiniLM). A mismatch will cause an error on insert.

### HNSW: How Vector Search Stays Fast

Qdrant uses **Hierarchical Navigable Small World (HNSW)** graphs internally. Here's the intuition:

**Brute force (naive):**
```
Query: compare against ALL vectors
Time:  O(n) — linear in dataset size
       1M vectors = 1M comparisons per query
```

**HNSW (what Qdrant uses):**
```
Build a multi-layer graph where:
- Top layer:    few nodes, long-range connections (coarse navigation)
- Middle layers: more nodes, medium connections
- Bottom layer:  all nodes, local connections (fine search)

Search: start at top, greedily move toward query vector, descend layers
Time:  O(log n) — logarithmic in dataset size
       1M vectors ~ 20 comparisons per query
```

This is *approximate* nearest neighbor (ANN) — it may miss the absolute closest vector but finds very good results orders of magnitude faster.

### In-Memory vs. Server Mode

```python
# In-memory: no server needed, data lost on exit
client = QdrantClient(":memory:")

# Server mode: persistent storage, requires Qdrant running on port 6333
client = QdrantClient(url="http://localhost:6333")
```

The pipeline uses in-memory mode for simplicity. For production, run Qdrant as a service (Docker: `docker run -p 6333:6333 qdrant/qdrant`).

---

## 5. Similarity Search

### Cosine Similarity — The Math

Given two vectors A and B, cosine similarity measures the cosine of the angle between them:

```
              n
             SUM (Ai * Bi)
             i=1
cos(A,B) = -------------------
            ||A|| * ||B||

where ||A|| = sqrt(A1^2 + A2^2 + ... + An^2)
```

**Worked example (3D for simplicity):**

```
A = [1, 2, 3]    (document chunk embedding)
B = [2, 4, 6]    (query embedding)

A . B = (1*2) + (2*4) + (3*6) = 2 + 8 + 18 = 28
||A|| = sqrt(1 + 4 + 9)   = sqrt(14) = 3.742
||B|| = sqrt(4 + 16 + 36) = sqrt(56) = 7.483

cos(A,B) = 28 / (3.742 * 7.483) = 28 / 28 = 1.0
```

Result: 1.0 means identical direction (B is just A scaled by 2). This makes cosine similarity **magnitude-invariant** — it only cares about direction, not length.

### Why Cosine Over Euclidean Distance?

| Metric | Measures | Sensitive to vector length? | Best for |
|--------|----------|---------------------------|----------|
| Cosine | Angle between vectors | No | Text embeddings (standard choice) |
| Euclidean (L2) | Straight-line distance | Yes | Image features, spatial data |
| Dot Product | Projection of one onto other | Yes | When magnitude carries meaning |

Cosine similarity is preferred for text because embedding models don't guarantee consistent vector magnitudes across different-length texts. A short sentence and a long paragraph may have different vector lengths but similar directions.

### The Retrieval Step

```python
# 1. Embed the question with the SAME model
query_vector = embedder.encode("What is the quarterly revenue?").tolist()

# 2. Find top-5 nearest vectors
results = client.query_points(
    collection_name="my_documents",
    query=query_vector,
    limit=5,
).points

# 3. Extract the original text from payloads
context = "\n\n---\n\n".join([r.payload["text"] for r in results])
```

Each result has a similarity score. The `limit=5` means "return the 5 chunks whose embeddings are most similar to the query embedding."

### Tuning Retrieval: The limit Parameter

| limit | Effect |
|-------|--------|
| 1-3 | Highly focused context, might miss relevant info spread across sections |
| 4-6 | Balanced — good for most questions |
| 7-15 | Broad context, but may include marginally relevant chunks that confuse the LLM |
| >15 | Risk exceeding LLM context window, diminishing returns |

The right value depends on your chunk size and LLM context window. With 500-char chunks and `limit=5`, you're sending ~2,500 characters of context — well within any model's limits.

---

## 6. LLM Generation

### The Prompt Template

```
Answer the question based on the following context only.
If the context doesn't contain enough info, say so.

Context:
{retrieved chunks joined by ---}

Question: {user's question}
```

This template has three important design decisions:

1. **"based on the following context only"** — Constrains the model to use only retrieved content, reducing hallucination.
2. **"If the context doesn't contain enough info, say so"** — Gives the model an explicit escape hatch. Without this, models tend to fabricate answers rather than admit ignorance.
3. **Context before question** — Placing context first ensures the model reads the source material before seeing what to answer. This mimics how humans approach open-book exams.

### Ollama: Local LLM Execution

Ollama wraps open-source models (LLaMA, Mistral, Phi, etc.) in a local REST API:

```
POST http://localhost:11434/api/generate

{
    "model": "llama3.2",       // 3.2B parameter model
    "prompt": "...",           // The full prompt with context
    "stream": false            // Wait for complete response
}

Response: { "response": "The document discusses..." }
```

**How it works internally:**
1. Ollama loads the model weights (quantized to ~2GB for llama3.2)
2. Tokenizes the prompt into token IDs
3. Runs autoregressive generation: predicts one token at a time, each conditioned on all previous tokens
4. Stops when it generates an end-of-sequence token or hits the max length
5. Decodes tokens back to text

**Advantages:** Free, private (data never leaves your machine), no API key needed.
**Trade-offs:** Requires sufficient RAM/VRAM, smaller models have lower quality than cloud APIs.

### Temperature and Determinism

The Ollama call in this pipeline does not set a `temperature` parameter, so the default applies:
- **Temperature = 0**: Deterministic — always picks the most likely next token. Best for factual Q&A.
- **Temperature = 1**: Creative — samples from the full probability distribution. Better for brainstorming.

For RAG, lower temperature (0-0.3) is generally better since you want factual answers grounded in context, not creative interpretation.

---

## 7. End-to-End Data Flow

Here's exactly what happens when you run `python main.py` with a 10-page PDF:

```
Step 1 - LOAD
  Input:  Sample.pdf (10 pages)
  Output: 10 Document objects
  Time:   ~1 second

Step 2 - CHUNK
  Input:  10 Documents, ~5000 chars each
  Output: ~100 chunks of ~500 chars each (with 50-char overlaps)
  Time:   <100ms

Step 3 - EMBED
  Input:  100 text chunks
  Output: 100 vectors, each 384 floats (100 x 384 matrix)
  Time:   ~2 seconds (CPU), ~200ms (GPU)

Step 4 - STORE
  Input:  100 vectors + payloads
  Output: Qdrant collection with HNSW index
  Time:   <100ms (in-memory)

Step 5 - RETRIEVE
  Input:  1 query string ("What is this document about?")
  Process: Embed query -> search Qdrant -> return top 5
  Output: 5 text chunks (~2500 chars total)
  Time:   <50ms

Step 6 - GENERATE
  Input:  Prompt with 2500 chars of context + question
  Output: Natural language answer
  Time:   2-10 seconds (varies by model and hardware)
```

### Where the Heavy Computation Is

```
Load   [==                        ]  ~2%
Chunk  [                          ]  <1%
Embed  [==============            ]  ~30%   <-- transformer inference on all chunks
Store  [                          ]  <1%
Search [                          ]  <1%
LLM    [========================= ]  ~65%   <-- autoregressive token generation
```

Embedding and LLM generation dominate runtime. For production pipelines:
- Embedding is a **one-time cost** (compute once, store forever)
- LLM generation happens **per query** (the recurring cost)

---

## Further Reading

- [Sentence Transformers Documentation](https://www.sbert.net/)
- [Qdrant Documentation](https://qdrant.tech/documentation/)
- [LangChain Text Splitters Guide](https://python.langchain.com/docs/concepts/text_splitters/)
- [Ollama Model Library](https://ollama.com/library)
- [HNSW Algorithm Paper](https://arxiv.org/abs/1603.09320)
- [Retrieval-Augmented Generation (original paper)](https://arxiv.org/abs/2005.11401)
