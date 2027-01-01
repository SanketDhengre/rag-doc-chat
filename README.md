# rag-doc-chat

A modular **Chat with Your Documents (RAG)** application built from scratch in **Python + FastAPI + Streamlit** — featuring isolated workspaces, document pinning, cached embeddings, pluggable LLM/vector providers, multi-turn query rewriting, grounded inline citations, and real-time SSE streaming.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingestion Pipeline"]
        A["PDF / MD / TXT / DOCX"] --> B["Loader & Cleaner"]
        B --> C["Token-Aware Recursive Chunker"]
        C --> D["Embedding Provider + SQLite Cache"]
        D --> E[("Vector Store (NumPy / LanceDB)")]
    end

    subgraph Query["Query Pipeline"]
        Q["User Question + Chat History"] --> R["Query Rewriter"]
        R --> S["Workspace Vector Search + Threshold"]
        E --> S
        P["Pinned Docs"] --> U
        S --> U["Prompt Builder (Query vs. Chat Mode)"]
        U --> V["LLM Provider (SSE Streaming)"]
        V --> W["Answer + Inline Citations"]
    end
```

## Key Features
- **Workspaces:** Isolated document libraries, chat histories, and retrieval settings (`top_k`, `similarity_threshold`, `temperature`, `mode`) backed by SQLite.
- **Query vs. Chat Mode:** Switch between strict document-grounded Q&A (`query` mode with retrieval short-circuiting and refusal) and hybrid conversational mode (`chat` mode).
- **Document Pinning:** Pin critical reference documents directly into the prompt context (within a token budget).
- **Multi-Turn Memory:** Automatically rewrites follow-up pronoun questions into standalone search queries before retrieval.
- **Embedding Cache:** SQLite disk cache keyed by `(model_name, content_hash)` to avoid redundant embedding calls.
- **Hybrid Search & Reranking:** Combines dense vector search with pure-Python BM25 keyword search via Reciprocal Rank Fusion (RRF), selectable live (`hybrid` vs `vector`) in the API/UI, plus optional Cross-Encoder reranking.
- **Pluggable Providers:** Clean interfaces for `EmbeddingProvider` (Gemini / OpenAI), `LLMProvider` (Gemini / OpenAI), and `VectorStore` (NumPy / LanceDB).
- **Grounded Citations & Prompt Safety:** Numbered `[Source N | file | p.X]` inline citations and `<documents>` delimiter boundaries treating document text as untrusted data.

## Project Structure

```text
doc-chat/
├── data/
│   └── raw/sample_policy.md      # Sample document for quick testing
├── src/
│   ├── config.py                 # Env vars & defaults
│   ├── db/store.py               # SQLite workspaces, docs, pinning & chat history
│   ├── ingestion/                # Loader, cleaner, models & token-aware chunkers
│   ├── retrieval/                # Embeddings (+ cache), vector stores, BM25, RRF & reranker
│   ├── generation/               # LLM providers, grounded prompts & query rewriting
│   ├── eval/                     # Hit@K, MRR & LLM-as-a-Judge evaluation metrics
│   └── api/main.py               # FastAPI REST + SSE streaming backend
├── ui/app.py                     # Streamlit web interface
├── data/
│   ├── raw/sample_policy.md      # Sample document for quick testing
│   └── eval/golden_qa.json       # Labeled golden evaluation dataset
├── phase0_explore.py             # Tokenization, embeddings & temperature demo
├── phase1_explore.py             # Fixed vs. recursive chunking comparison
├── phase2_explore.py             # Caching, similarity threshold & workspace isolation
├── phase3_chat.py                # End-to-end interactive CLI chat MVP
├── phase5_explore.py             # Vector vs. BM25 vs. Hybrid RRF (+ reranker) comparison
├── phase6_evaluate.py            # Retrieval ablation table & LLM-as-a-Judge runner
├── .env.example
└── requirements.txt
```

## Quick Start

### 1. Set up environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and add your API key:
```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_key_here
GEMINI_LLM_MODEL=gemini-2.5-flash
GEMINI_EMBED_MODEL=gemini-embedding-001
```
*(Or set `LLM_PROVIDER=openai` and configure `OPENAI_API_KEY`.)*

### 2. Run the Web App

**Terminal 1 — FastAPI backend:**
```powershell
uvicorn src.api.main:app --reload --port 8000
```

**Terminal 2 — Streamlit UI:**
```powershell
streamlit run ui/app.py
```

### 3. Run the Phase Explorer Scripts (Optional)
```powershell
python phase0_explore.py   # Tokenization, embeddings & cosine similarity
python phase1_explore.py   # Fixed vs. recursive chunking
python phase2_explore.py   # Disk cache & semantic search
python phase3_chat.py      # Interactive CLI chat
python phase5_explore.py   # Vector vs. BM25 vs. Hybrid RRF comparison
python phase6_evaluate.py  # Retrieval ablation table (add --judge for LLM-as-a-Judge)
```

## Roadmap
- [x] Ingestion, cleaning & token-aware recursive chunking
- [x] Pluggable embeddings with SQLite cache & vector stores
- [x] Grounded citations, Query vs. Chat mode & streaming CLI
- [x] Workspaces, pinning, multi-turn query rewriting, FastAPI SSE & Streamlit UI
- [x] Hybrid search (BM25 + Dense + Reciprocal Rank Fusion) & Cross-Encoder reranking
- [x] Automated RAG evaluation (`Hit@K`, `MRR`, faithfulness & refusal checks)
