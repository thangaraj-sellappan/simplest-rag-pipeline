# Your First RAG Pipeline: A Hands-On Tutorial

*Build a working "chat with your PDF" app in ~200 lines of Python. Runs locally, no API keys.*

## What We're Building

A command-line app where you point it at a PDF, and then ask questions about it in a loop. The answer comes from a local LLM that has been given the relevant parts of your document as context.

```
You: What is this document about?

Answer: This document is a gift card redemption notice from Costco...
```

**You'll need:** Python 3.10+, [Ollama](https://ollama.com), ~4 GB disk space. Full setup in [SETUP.md](../SETUP.md).

---

## Step 1: Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
ollama pull llama3.2
python main.py
```

| Library | What it does |
|---------|-------------|
| `langchain-community` | Reads PDFs and text files |
| `langchain-text-splitters` | Splits documents into chunks |
| `sentence-transformers` | Converts text to vectors (runs locally) |
| `qdrant-client` | In-memory vector database |
| `pypdf` | PDF text extraction |
| `requests` | HTTP calls to Ollama |

---

## Step 2: Load the Document

LLMs work with text, but your data is in a PDF. We need to extract it.

```python
from langchain_community.document_loaders import PyPDFLoader

docs = PyPDFLoader("Sample.pdf").load()
# -> [Document(page_content="...", metadata={"page": 0}), ...]
```

Each page becomes a `Document` object with the extracted text in `page_content` and the page number in `metadata`.

Our pipeline picks the right loader by file extension:

```python
ext = file_path.rsplit(".", 1)[-1].lower()
if ext == "pdf":
    docs = PyPDFLoader(file_path).load()
elif ext == "txt":
    docs = TextLoader(file_path).load()
else:
    docs = UnstructuredFileLoader(file_path).load()
```

**Watch out:** Scanned PDFs (images of pages, not real text) will extract nothing. You'd need OCR for those.

---

## Step 3: Chunk the Text

A full document is too big to search meaningfully. We split it into small, overlapping pieces.

```python
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)
texts = [chunk.page_content for chunk in chunks]
```

**`chunk_size=500`** — Each piece is ~500 characters (a short paragraph).

**`chunk_overlap=50`** — Adjacent chunks share 50 characters at boundaries. This prevents a sentence at the edge from being cut in half and lost to search.

**Why "Recursive"?** It splits on natural boundaries in priority order: paragraphs (`\n\n`) > lines (`\n`) > sentences (`. `) > words (` `). So paragraphs stay intact when possible.

```
Chunk 1: |<------------- 500 chars ------------->|
Chunk 2:                                   |<-50->|<-------- 500 chars -------->|
                                           overlap
```

**Tuning tip:** Smaller chunks = more precise search but less context. Larger chunks = more context but fuzzier search. 500/50 is a solid default.

---

## Step 4: Generate Embeddings

This is the key idea. An **embedding** converts text into a list of 384 numbers (a vector) where **similar meanings produce similar vectors** — even if the words are completely different.

```python
embedder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embedder.encode(texts).tolist()
```

`"The company earned $5M"` and `"Revenue was five million dollars"` produce nearly identical vectors, even though they share almost no words. This is what makes semantic search work.

The model (`all-MiniLM-L6-v2`) is small (22M params), runs on CPU, and downloads automatically on first run (~90 MB).

**Critical rule:** Documents and queries must use the **same** embedding model. Different models produce incompatible vector spaces.

---

## Step 5: Store in a Vector Database

We need to search through these vectors efficiently. Qdrant is a vector database built for this.

```python
client = QdrantClient(":memory:")  # In-memory, no server needed

client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
)

points = [
    PointStruct(id=str(uuid.uuid4()), vector=emb, payload={"text": txt})
    for emb, txt in zip(embeddings, texts)
]
client.upsert(collection_name=COLLECTION_NAME, points=points)
```

Each **point** stores three things:
- **id** — A unique identifier
- **vector** — The 384-float embedding (searched against)
- **payload** — The original text (returned in results)

**`Distance.COSINE`** means similarity is measured by the angle between vectors, not their length. Two texts about the same topic point in the same direction regardless of how long they are.

**`":memory:"`** means data lives in RAM and disappears on exit. Fine for learning. For persistence, run Qdrant as a server instead.

---

## Step 6: Retrieve Relevant Chunks

When the user asks a question, embed it with the same model and search for the nearest vectors.

```python
query_embedding = embedder.encode(question).tolist()
results = client.query_points(
    collection_name=COLLECTION_NAME,
    query=query_embedding,
    limit=5,
).points
context = "\n\n---\n\n".join([r.payload["text"] for r in results])
```

`limit=5` returns the 5 chunks whose embeddings are most similar to the question. These become the context for the LLM.

**How similarity works (cosine similarity):**

```
              A . B
cos(A,B) = ---------      Range: -1 to +1
            |A| |B|       1.0 = identical meaning, 0 = unrelated
```

It measures the angle between vectors. Same direction = same meaning.

---

## Step 7: Generate an Answer

Send the retrieved chunks + the question to Ollama.

```python
prompt = f"""Answer the question based on the following context only.
If the context doesn't contain enough info, say so.

Context:
{context}

Question: {question}"""

resp = requests.post(f"{OLLAMA_URL}/api/generate", json={
    "model": OLLAMA_MODEL,
    "prompt": prompt,
    "stream": False,
})
answer = resp.json()["response"]
```

The prompt template matters:
- **"context only"** — Forces the model to use your document, not its training data. Reduces hallucination.
- **"say so"** — Gives the model permission to say "I don't know" instead of making things up.
- **Context before question** — The model reads the source material before seeing what to answer.

**`"stream": False`** waits for the full response. Set to `True` to see tokens appear one by one.

---

## Step 8: The Interactive Loop

Wrap steps 6-7 in a loop so the user can keep asking questions:

```python
while True:
    question = input("You: ").strip()
    if question.lower() in ("quit", "exit"):
        break

    # Retrieve (Step 6)
    query_embedding = embedder.encode(question).tolist()
    results = client.query_points(...).points
    context = "\n\n---\n\n".join([r.payload["text"] for r in results])

    # Generate (Step 7)
    resp = requests.post(OLLAMA_URL + "/api/generate", json={...})
    print(f"\nAnswer:\n{resp.json()['response']}")
```

Steps 1-5 (load, chunk, embed, store) run **once** at startup. Only retrieval and generation repeat per question.

---

## Run It

```bash
python main.py
```

The program will ask for your document path. Press Enter to use the default (`Sample.pdf`).

```
Enter path to your document (default: Sample.pdf):
[1/4] Loaded 5 page(s) from Sample.pdf
[2/4] Split into 42 chunks
[3/4] Generated 42 embeddings (dim=384)
[4/4] Stored 42 vectors in Qdrant collection 'my_documents'

============================================================
  Ready! Ask questions about: Sample.pdf
  Type 'quit' or 'exit' to stop.
============================================================

You: What is this document about?

Answer:
Based on the context provided, this document appears to be about...
```

---

## Try These Experiments

Now that it works, break things on purpose to build intuition:

| Experiment | What to change | What you'll learn |
|-----------|---------------|-------------------|
| Tiny chunks | `chunk_size=100` | Retrieval gets precise but answers lose surrounding context |
| Huge chunks | `chunk_size=2000` | More context per chunk but search becomes less accurate |
| No overlap | `chunk_overlap=0` | Boundary sentences get cut in half and may not match |
| Fewer results | `limit=1` | Answers are very focused but may miss relevant info |
| More results | `limit=20` | Irrelevant chunks dilute the context and confuse the model |
| Different model | `OLLAMA_MODEL = "phi3:mini"` | Smaller model, faster but lower quality answers |
| Wrong question | Ask about something not in the PDF | Tests the "say so" prompt — does it hallucinate? |

---

## What to Build Next

- **Persistent storage** — `QdrantClient(url="http://localhost:6333")` so you don't re-embed every time
- **Multiple documents** — Load a folder of PDFs, add filenames to payloads for source attribution
- **Streaming** — `"stream": True` in the Ollama call for token-by-token output
- **Web UI** — Wrap it in Streamlit or Flask with a file upload widget
- **Hybrid search** — Combine vector search with keyword search (Qdrant supports this)
- **Conversation memory** — Include previous Q&A pairs in the prompt for follow-up questions

For deep technical details on embeddings, HNSW indexing, cosine similarity math, and chunking trade-offs, see [TECHNICAL_DEEP_DIVE.md](TECHNICAL_DEEP_DIVE.md).
