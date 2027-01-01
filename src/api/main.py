"""
FastAPI Backend with SSE Streaming (Server Layer)
-------------------------------------------------
Workspace-centric REST architecture:
  - /workspaces                        (CRUD + retrieval settings)
  - /workspaces/{id}/upload            (Collector -> Embedder -> VectorStore -> SQLite)
  - /workspaces/{id}/documents/{d}/pin (Document Pinning toggle)
  - /workspaces/{id}/chat              (SSE streaming: meta -> token* -> done)

Run:
  uvicorn src.api.main:app --reload --port 8000
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src import config
from src.db import AppStore
from src.generation import (
    DEFAULT_REFUSAL_MESSAGE,
    ChatMode,
    PinnedDocument,
    build_prompts,
    get_llm_provider,
)
from src.generation.memory import rewrite_query
from src.ingestion import SUPPORTED_EXTENSIONS, chunk_pages, load_document
from typing import Literal

from src.retrieval import HybridRetriever, NumpyVectorStore, get_embedding_provider

RetrieverMode = Literal["vector", "hybrid"]

UPLOADS_DIR = config.DATA_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="doc-chat API", version="0.4.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared singletons for the local learning server
db = AppStore()
vector_store = NumpyVectorStore()
hybrid_retriever = HybridRetriever(vector_store=vector_store, rrf_k=60)


def _get_embedder():
    return get_embedding_provider(use_cache=True)


def _get_llm():
    return get_llm_provider()


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return slug or f"ws-{int(time.time())}"


def _require_workspace(workspace_id: str) -> dict:
    ws = db.get_workspace(workspace_id)
    if ws is None:
        raise HTTPException(status_code=404, detail=f"Workspace '{workspace_id}' not found.")
    return ws


def _load_pinned_docs(workspace_id: str) -> list[PinnedDocument]:
    pinned: list[PinnedDocument] = []
    for doc in db.list_documents(workspace_id):
        if not doc["pinned"]:
            continue
        p = Path(doc["file_path"])
        if not p.exists():
            continue
        pages = load_document(p)
        full_text = "\n\n".join(page.text for page in pages).strip()
        if full_text:
            pinned.append(PinnedDocument(filename=doc["filename"], text=full_text))
    return pinned


def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


# ---- Request Schemas ----


class WorkspaceCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    mode: ChatMode = "query"
    retriever_mode: RetrieverMode = "hybrid"
    top_k: int = Field(default=4, ge=1, le=20)
    similarity_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)


class WorkspaceUpdate(BaseModel):
    name: str | None = None
    mode: ChatMode | None = None
    retriever_mode: RetrieverMode | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    similarity_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    temperature: float | None = Field(default=None, ge=0.0, le=1.5)
    refusal_message: str | None = None


class PinRequest(BaseModel):
    pinned: bool


class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    mode: ChatMode | None = None  # optional override per message
    retriever_mode: RetrieverMode | None = None  # optional override per message


# ---- Endpoints ----


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "provider": config.LLM_PROVIDER}


@app.get("/workspaces")
def list_workspaces() -> list[dict]:
    return db.list_workspaces()


@app.post("/workspaces", status_code=201)
def create_workspace(body: WorkspaceCreate) -> dict:
    ws_id = _slugify(body.name)
    if db.get_workspace(ws_id) is not None:
        raise HTTPException(status_code=409, detail=f"Workspace '{ws_id}' already exists.")
    return db.create_workspace(
        workspace_id=ws_id,
        name=body.name.strip(),
        mode=body.mode,
        retriever_mode=body.retriever_mode,
        top_k=body.top_k,
        similarity_threshold=body.similarity_threshold,
        temperature=body.temperature,
    )


@app.get("/workspaces/{workspace_id}")
def get_workspace(workspace_id: str) -> dict:
    return _require_workspace(workspace_id)


@app.patch("/workspaces/{workspace_id}")
def update_workspace(workspace_id: str, body: WorkspaceUpdate) -> dict:
    _require_workspace(workspace_id)
    updated = db.update_workspace(workspace_id, **body.model_dump(exclude_none=True))
    return updated  # type: ignore[return-value]


@app.get("/workspaces/{workspace_id}/documents")
def list_documents(workspace_id: str) -> list[dict]:
    _require_workspace(workspace_id)
    return db.list_documents(workspace_id)


@app.post("/workspaces/{workspace_id}/upload")
async def upload_document(workspace_id: str, file: UploadFile = File(...)) -> dict:
    _require_workspace(workspace_id)
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    ws_dir = UPLOADS_DIR / workspace_id
    ws_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename).name
    dest = ws_dir / safe_name

    content = await file.read()
    dest.write_bytes(content)

    # Collector -> Embedder (cached) -> VectorStore -> SQLite
    pages = load_document(dest)
    if not pages:
        raise HTTPException(status_code=400, detail="No readable text extracted from file.")

    # Use smaller chunks for tiny docs, production-sized chunks for larger docs
    total_chars = sum(len(p.text) for p in pages)
    chunk_size = 100 if total_chars < 1500 else config.DEFAULT_CHUNK_SIZE
    chunk_overlap = 20 if total_chars < 1500 else config.DEFAULT_CHUNK_OVERLAP

    chunks = chunk_pages(
        pages,
        strategy="recursive",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    embedder = _get_embedder()
    vectors = embedder.embed_texts([c.text for c in chunks])
    added = vector_store.add_chunks(chunks, vectors, workspace_id=workspace_id)

    doc_id = pages[0].doc_id
    record = db.upsert_document(
        workspace_id=workspace_id,
        doc_id=doc_id,
        filename=safe_name,
        file_path=str(dest.resolve()),
        chunk_count=len(chunks),
    )
    return {
        "document": record,
        "pages": len(pages),
        "chunks_total": len(chunks),
        "chunks_added": added,
        "cache_hits": embedder.hits,
        "cache_misses": embedder.misses,
    }


@app.post("/workspaces/{workspace_id}/documents/{doc_id}/pin")
def pin_document(workspace_id: str, doc_id: str, body: PinRequest) -> dict:
    _require_workspace(workspace_id)
    updated = db.set_pinned(workspace_id, doc_id, body.pinned)
    if updated is None:
        raise HTTPException(status_code=404, detail="Document not found in workspace.")
    return updated


@app.delete("/workspaces/{workspace_id}/documents/{doc_id}")
def delete_document(workspace_id: str, doc_id: str) -> dict:
    _require_workspace(workspace_id)
    removed_vecs = vector_store.delete_document(doc_id, workspace_id=workspace_id)
    removed_meta = db.delete_document(workspace_id, doc_id)
    if not removed_meta and removed_vecs == 0:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": True, "vectors_removed": removed_vecs}


@app.get("/workspaces/{workspace_id}/history")
def get_history(workspace_id: str, limit: int = 40) -> list[dict]:
    _require_workspace(workspace_id)
    return db.get_history(workspace_id, limit=limit)


@app.delete("/workspaces/{workspace_id}/history")
def clear_history(workspace_id: str) -> dict:
    _require_workspace(workspace_id)
    db.clear_history(workspace_id)
    return {"cleared": True}


@app.post("/workspaces/{workspace_id}/chat")
def chat_stream(workspace_id: str, body: ChatRequest) -> StreamingResponse:
    ws = _require_workspace(workspace_id)
    mode: ChatMode = body.mode or ws["mode"]
    retriever_mode: RetrieverMode = body.retriever_mode or ws.get("retriever_mode", "hybrid")
    user_question = body.message.strip()
    history = db.get_history(workspace_id, limit=12)

    embedder = _get_embedder()
    llm = _get_llm()

    def event_generator():
        t0 = time.perf_counter()

        # 1. Multi-turn memory: rewrite follow-up questions into standalone search queries
        rewritten = rewrite_query(user_question, history, llm)

        # 2. Retrieve relevant chunks (using the rewritten standalone query!)
        q_vec = embedder.embed_query(rewritten)
        top_k = int(ws["top_k"])
        threshold = float(ws["similarity_threshold"])

        if retriever_mode == "hybrid":
            hits, _ = hybrid_retriever.search(
                query=rewritten,
                query_embedding=q_vec,
                workspace_id=workspace_id,
                top_k=top_k,
                candidate_k=max(top_k * 4, 16),
                vector_threshold=threshold,
            )
        else:
            hits = vector_store.search(
                q_vec,
                workspace_id=workspace_id,
                top_k=top_k,
                similarity_threshold=threshold,
            )
        pinned_docs = _load_pinned_docs(workspace_id)

        # Persist user message immediately
        db.add_message(
            workspace_id=workspace_id,
            role="user",
            content=user_question,
            rewritten_query=rewritten if rewritten != user_question else None,
            mode=mode,
        )

        # 3. Short-circuit in QUERY mode when there are no retrieved chunks AND no pinned docs
        if mode == "query" and not hits and not pinned_docs:
            refusal = ws["refusal_message"] or DEFAULT_REFUSAL_MESSAGE
            yield _sse_event(
                {
                    "type": "meta",
                    "mode": mode,
                    "retriever_mode": retriever_mode,
                    "rewritten_query": rewritten,
                    "sources": [],
                    "short_circuit": True,
                }
            )
            yield _sse_event({"type": "token", "text": refusal})
            db.add_message(
                workspace_id=workspace_id,
                role="assistant",
                content=refusal,
                rewritten_query=rewritten if rewritten != user_question else None,
                mode=mode,
                sources=[],
            )
            yield _sse_event(
                {"type": "done", "latency_ms": int((time.perf_counter() - t0) * 1000)}
            )
            return

        # 4. Build grounded prompts with pinned docs + retrieved chunks
        system_prompt, user_prompt, manifest = build_prompts(
            question=user_question,
            retrieved=hits,
            mode=mode,
            pinned_docs=pinned_docs,
            refusal_message=ws["refusal_message"] or DEFAULT_REFUSAL_MESSAGE,
        )

        yield _sse_event(
            {
                "type": "meta",
                "mode": mode,
                "retriever_mode": retriever_mode,
                "rewritten_query": rewritten,
                "sources": manifest,
                "short_circuit": False,
            }
        )

        # 5. Stream tokens to the client as they arrive
        temperature = float(ws["temperature"]) if mode == "query" else max(float(ws["temperature"]), 0.3)
        full_chunks: list[str] = []
        for token in llm.stream(system_prompt, user_prompt, temperature=temperature):
            full_chunks.append(token)
            yield _sse_event({"type": "token", "text": token})

        full_answer = "".join(full_chunks).strip()
        db.add_message(
            workspace_id=workspace_id,
            role="assistant",
            content=full_answer,
            rewritten_query=rewritten if rewritten != user_question else None,
            mode=mode,
            sources=manifest,
        )

        yield _sse_event(
            {"type": "done", "latency_ms": int((time.perf_counter() - t0) * 1000)}
        )

    return StreamingResponse(event_generator(), media_type="text/event-stream")
