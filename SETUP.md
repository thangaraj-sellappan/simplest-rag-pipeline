# Setup Guide: Running RAG on Windows 11

This guide walks you through every step to get the RAG pipeline running on a fresh Windows 11 machine. No prior AI or machine learning experience required.

**Time needed:** ~15 minutes (plus download time for models)

**What you'll install:**
- A Python virtual environment with 7 libraries
- Ollama (a local LLM runner)
- A language model (~2 GB download)

Everything runs locally on your machine. No cloud accounts, no API keys, no costs.

---

## Step 1: Verify Python

Open **PowerShell** or **Command Prompt** and run:

```
python --version
```

You should see `Python 3.10.x` or higher. If Python is not installed:

1. Go to https://www.python.org/downloads/
2. Download the latest Python 3.x installer for Windows
3. **Important:** Check the box that says **"Add Python to PATH"** during installation
4. After installation, close and reopen your terminal, then verify with `python --version`

---

## Step 2: Get the Project

**Option A — Clone with Git:**
```
git clone <repo-url>
cd test-rag
```

**Option B — Download ZIP:**
1. Download and extract the project ZIP
2. Open a terminal and navigate to the extracted folder:
   ```
   cd path\to\test-rag
   ```

---

## Step 3: Create a Virtual Environment

A virtual environment keeps this project's dependencies isolated from your system Python, preventing version conflicts with other projects.

```
python -m venv .venv
```

Activate it:

```
.venv\Scripts\activate
```

You'll see `(.venv)` appear at the start of your prompt — this confirms the virtual environment is active. **You must activate it every time you open a new terminal to work on this project.**

---

## Step 4: Install Python Dependencies

```
pip install -r requirements.txt
```

This installs the following libraries:

| Package | What it does |
|---------|-------------|
| `langchain` | Framework for building LLM pipelines |
| `langchain-community` | Document loaders (PDF, TXT, etc.) |
| `langchain-text-splitters` | Text chunking algorithms |
| `qdrant-client` | Vector database client (runs in-memory, no server needed) |
| `sentence-transformers` | Embedding models that run locally |
| `pypdf` | PDF text extraction |
| `requests` | HTTP client for talking to Ollama |

The install may take a few minutes as it downloads PyTorch and other large packages.

> **Note:** The embedding model (`all-MiniLM-L6-v2`, ~90 MB) is downloaded automatically the first time you run `main.py`, not during `pip install`.

---

## Step 5: Install Ollama

Ollama lets you run open-source language models locally on your machine.

1. Go to https://ollama.com/download
2. Click **"Download for Windows"**
3. Run the installer and follow the prompts
4. After installation, verify it's working:

```
ollama --version
```

Ollama runs as a background service. After installation, it should start automatically. If you need to start it manually:

```
ollama serve
```

---

## Step 6: Pull a Language Model

Download the LLaMA 3.2 model (3.2 billion parameters, ~2 GB):

```
ollama pull llama3.2
```

This is a one-time download. Verify the model is available:

```
ollama list
```

You should see `llama3.2:latest` in the list.

**Low on RAM/disk?** Use a smaller model instead:
```
ollama pull phi3:mini
```
Then change `OLLAMA_MODEL = "phi3:mini"` in `main.py`.

---

## Step 7: Run the Pipeline

Make sure your virtual environment is activated (`(.venv)` in your prompt), then:

```
python main.py
```

The program will prompt you to enter the path to your document. Press Enter to use the default (`Sample.pdf`).

**What you'll see:**

```
Enter path to your document (default: Sample.pdf):
[1/4] Loaded 5 page(s) from Sample.pdf
[2/4] Split into 42 chunks
[3/4] Generating embeddings (first run downloads ~90 MB model)...
[3/4] Generated 42 embeddings (dim=384)
[4/4] Stored 42 vectors in Qdrant collection 'my_documents'

============================================================
  Ready! Ask questions about: Sample.pdf
  Using model: llama3.2 via Ollama
  Type 'quit' or 'exit' to stop.
============================================================

You: What is this document about?

Answer:
Based on the context provided, this document appears to be about...
```

The first run will be slower because it downloads the embedding model. Subsequent runs start much faster.

---

## Using Your Own Documents

To ask questions about a different document, just type its path when prompted:

```
Enter path to your document (default: Sample.pdf): C:\Users\You\Documents\report.pdf
```

It works with PDF and TXT files. The file can be anywhere on your machine — use an absolute or relative path.

---

## Troubleshooting

### "Cannot connect to Ollama"
Ollama isn't running. Start it manually:
```
ollama serve
```
Then try `python main.py` again.

### "No module named 'langchain_community'"
Your virtual environment isn't activated. Run:
```
.venv\Scripts\activate
pip install -r requirements.txt
```

### "File not found: ..."
Check that the path you entered is correct. Make sure the file exists and the path is typed correctly. If you press Enter without typing anything, it defaults to `Sample.pdf` in the current directory.

### CUDA / GPU warnings in the terminal
Messages like `CUDA not available` or `Using CPU` are **safe to ignore**. The pipeline runs perfectly fine on CPU. GPU just makes embedding generation faster.

### Slow first run
This is normal. The first run downloads:
- The embedding model (~90 MB) — cached after first download
- Initializes PyTorch — faster on subsequent runs

### "No text content found in the document"
Your PDF might be a **scanned image** (photos of pages) rather than containing actual text. `PyPDFLoader` can only extract embedded text, not read images. You'd need an OCR tool for scanned documents.

### Ollama response is slow
Smaller machines may take 10-30 seconds per answer. This is normal for running LLMs locally. To speed things up:
- Close other memory-heavy applications
- Try a smaller model: `ollama pull phi3:mini`
- If you have an NVIDIA GPU, Ollama will use it automatically for faster inference

---

## What's Happening Under the Hood

For a deep technical explanation of every concept in this pipeline — embeddings, vector search, cosine similarity, HNSW indexing, and more — see [docs/TECHNICAL_DEEP_DIVE.md](docs/TECHNICAL_DEEP_DIVE.md).

For a narrative tutorial that walks through building this pipeline step by step, see [docs/BLOG.md](docs/BLOG.md).
