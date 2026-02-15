# -*- coding: utf-8 -*-
"""
Simplest RAG Program: Ask Questions About Any Document (PDF) Run Completely on Local machine

RAG (Retrieval-Augmented Generation) lets an LLM answer questions about YOUR
documents -- not just its training data. Instead of hoping the model "knows"
the answer, RAG retrieves the relevant paragraphs first, then feeds them to
the model alongside the question. The result: grounded, accurate answers.

This single-file pipeline implements the 6 core stages of RAG:
  1. LOAD     - Read a PDF/text file into structured Document objects
  2. CHUNK    - Split the document into small, overlapping text pieces
  3. EMBED    - Convert each chunk into a numerical vector (embedding)
  4. STORE    - Index the vectors in a searchable vector database
  5. RETRIEVE - Find the chunks most relevant to a user's question
  6. GENERATE - Send those chunks + the question to an LLM for an answer

Prerequisites:
  - Python 3.10+
  - Ollama running locally (https://ollama.com)
  - A pulled model: ollama pull llama3.2

Run:
  pip install -r requirements.txt
  python main.py

For detailed setup instructions, see SETUP.md
"""

import os
import sys
import uuid

import requests
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredFileLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer


# =============================================================================
#  CONFIGURATION
#  Change these values to point to your own document and preferred model.
# =============================================================================

# Path to the document you want to ask questions about.
# Supports PDF, TXT, and other common formats.
FILE_PATH = "Sample.pdf"

# Name for the Qdrant vector collection. Think of it like a database table name.
COLLECTION_NAME = "my_documents"

# The embedding model converts text into 384-dimensional vectors.
# "all-MiniLM-L6-v2" is a small (22M params), fast, and free model that runs
# locally on CPU. It is downloaded automatically on first run (~90 MB).
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Ollama serves open-source LLMs as a local REST API.
# Default address after installing Ollama -- no configuration needed.
OLLAMA_URL = "http://localhost:11434"

# The model Ollama uses to generate answers. "llama3.2" is a 3.2-billion
# parameter model (~2 GB download). Pull it first:  ollama pull llama3.2
OLLAMA_MODEL = "llama3.2"


# =============================================================================
#  STARTUP VALIDATION
# =============================================================================

def check_prerequisites():
    """Verify that the document file exists and Ollama is reachable."""

    # Check that the document file exists before doing anything else.
    if not os.path.exists(FILE_PATH):
        print(f"ERROR: File not found: {FILE_PATH}")
        print("Place a PDF or text file at the path above, or change FILE_PATH in main.py.")
        sys.exit(1)

    # Check that Ollama is running. Without this, the user would get a confusing
    # ConnectionRefusedError deep inside the Q&A loop.
    try:
        resp = requests.get(OLLAMA_URL, timeout=5)
        resp.raise_for_status()
    except requests.ConnectionError:
        print(f"ERROR: Cannot connect to Ollama at {OLLAMA_URL}")
        print("Make sure Ollama is installed and running. See SETUP.md for help.")
        sys.exit(1)


# =============================================================================
#  MAIN PIPELINE
# =============================================================================

def main():
    check_prerequisites()

    # ── STAGE 1: LOAD DOCUMENT ──────────────────────────────────────────
    # LLMs work with text, but your knowledge lives in PDFs and other formats.
    # LangChain's document loaders extract text from files into a uniform
    # Document(page_content, metadata) structure. Each PDF page becomes one
    # Document object, preserving page-number metadata for later reference.
    ext = FILE_PATH.rsplit(".", 1)[-1].lower()
    if ext == "pdf":
        docs = PyPDFLoader(FILE_PATH).load()
    elif ext == "txt":
        docs = TextLoader(FILE_PATH).load()
    else:
        docs = UnstructuredFileLoader(FILE_PATH).load()
    print(f"[1/4] Loaded {len(docs)} page(s) from {FILE_PATH}")

    # ── STAGE 2: SPLIT INTO CHUNKS ─────────────────────────────────────
    # A full document is too large to embed as a single vector and too large
    # to stuff into an LLM's context window. We split it into overlapping pieces.
    #
    # chunk_size=500  : each piece is ~500 characters (roughly a short paragraph)
    # chunk_overlap=50: adjacent chunks share 50 characters at their boundaries,
    #                   so a sentence straddling two chunks appears in both.
    #
    # The "Recursive" splitter tries to break on natural boundaries in priority
    # order:  paragraphs (\n\n) > lines (\n) > sentences (. ) > words ( )
    # This keeps semantically related text together as much as possible.
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    texts = [chunk.page_content for chunk in chunks]
    print(f"[2/4] Split into {len(texts)} chunks")

    if not texts:
        print("ERROR: No text content found in the document.")
        print("If this is a scanned PDF (images only), it needs OCR first.")
        sys.exit(1)

    # ── STAGE 3: GENERATE EMBEDDINGS ────────────────────────────────────
    # An embedding model converts text into a dense numerical vector (a list of
    # 384 floats) where semantically similar texts produce similar vectors.
    #
    # After embedding, "The company earned $5M" and "Revenue was five million"
    # end up as vectors pointing in nearly the same direction -- even though
    # they share almost no words. This is what makes semantic search possible.
    #
    # IMPORTANT: The same model must be used for both documents and queries.
    # Different models produce incompatible vector spaces.
    print("[3/4] Generating embeddings (first run downloads ~90 MB model)...")
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = embedder.encode(texts).tolist()  # .tolist() converts numpy array to Python lists for Qdrant
    dim = len(embeddings[0])  # 384 for all-MiniLM-L6-v2
    print(f"[3/4] Generated {len(embeddings)} embeddings (dim={dim})")

    # ── STAGE 4: STORE IN VECTOR DATABASE ───────────────────────────────
    # Qdrant is a purpose-built vector database. Each record ("point") holds:
    #   - id:      a unique identifier (UUID)
    #   - vector:  the 384-float embedding
    #   - payload: the original text (so we can retrieve it later)
    #
    # We use in-memory mode (":memory:") so no separate server is needed.
    # Data is lost when the program exits. For persistent storage, run Qdrant
    # as a server and use QdrantClient(url="http://localhost:6333") instead.
    client = QdrantClient(":memory:")

    # Create a collection (like a database table) configured for our vector size.
    # Distance.COSINE means similarity is measured by the angle between vectors,
    # not their magnitude -- ideal for text embeddings.
    if client.collection_exists(collection_name=COLLECTION_NAME):
        client.delete_collection(collection_name=COLLECTION_NAME)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    # Build the points: each chunk gets a unique UUID, its embedding vector,
    # and the original text stored as a payload so we can show it to the LLM.
    points = [
        PointStruct(
            id=str(uuid.uuid4()),   # Qdrant needs a unique ID per point
            vector=emb,
            payload={"text": txt},
        )
        for emb, txt in zip(embeddings, texts)
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"[4/4] Stored {len(points)} vectors in Qdrant collection '{COLLECTION_NAME}'")

    # ── STAGE 5 & 6: INTERACTIVE Q&A LOOP ──────────────────────────────
    # The document is now indexed. For each user question, we:
    #   5. RETRIEVE: embed the question, find the top-5 most similar chunks
    #   6. GENERATE: send those chunks + the question to Ollama for an answer
    print("\n" + "=" * 60)
    print(f"  Ready! Ask questions about: {FILE_PATH}")
    print(f"  Using model: {OLLAMA_MODEL} via Ollama")
    print("  Type 'quit' or 'exit' to stop.")
    print("=" * 60)

    while True:
        print()
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        # ── RETRIEVE: find the most relevant chunks ────────────────────
        # We embed the question with the SAME model used for documents,
        # then ask Qdrant for the 5 nearest vectors (by cosine similarity).
        query_embedding = embedder.encode(question).tolist()
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_embedding,
            limit=5,  # Return top 5 most similar chunks
        ).points

        # Stitch the retrieved chunk texts together, separated by dividers.
        context = "\n\n---\n\n".join([r.payload["text"] for r in results])

        # ── GENERATE: ask the LLM with grounded context ────────────────
        # The prompt template is carefully designed:
        #   - "based on the following context only" constrains the model to
        #     use only retrieved content, reducing hallucination.
        #   - "If the context doesn't contain enough info, say so" gives the
        #     model an explicit escape hatch instead of fabricating an answer.
        #   - Context is placed BEFORE the question so the model reads the
        #     source material first, like an open-book exam.
        prompt = f"""Answer the question based on the following context only.
If the context doesn't contain enough info, say so.

Context:
{context}

Question: {question}"""

        resp = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,  # Wait for the complete response instead of streaming token-by-token
            },
        )
        resp.raise_for_status()
        answer = resp.json()["response"]

        print(f"\nAnswer:\n{answer}")


if __name__ == "__main__":
    main()
