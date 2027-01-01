"""
Streamlit Web UI (Frontend Layer)
---------------------------------
Talks to the FastAPI backend via REST + Server-Sent Events (SSE) streaming.

Start backend first (Terminal 1):
  uvicorn src.api.main:app --reload --port 8000

Start UI (Terminal 2):
  streamlit run ui/app.py
"""

from __future__ import annotations

import json

import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(page_title="doc-chat", page_icon="📄", layout="wide")
st.title("📄 doc-chat")
st.caption("Workspace RAG assistant — upload documents, ask grounded questions, inspect sources")


def _api_get(path: str):
    resp = requests.get(f"{API_BASE}{path}", timeout=30)
    resp.raise_for_status()
    return resp.json()


def _render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", expanded=False):
        for src in sources:
            badge = "📌 PINNED" if src.get("pinned") else f"score={src.get('score')}"
            st.markdown(f"**[Source {src['source_num']}] {src['label']}** · `{badge}`")
            st.caption(src["text"])


# ---- Check backend health ----
try:
    _api_get("/health")
except Exception:
    st.error(
        "Backend API is not running on `http://127.0.0.1:8000`.\n\n"
        "Start it in another terminal:\n"
        "```powershell\nuvicorn src.api.main:app --reload --port 8000\n```"
    )
    st.stop()


# ---- Sidebar: Workspaces, Settings & Documents ----
with st.sidebar:
    st.header("Workspaces")
    workspaces = _api_get("/workspaces")
    ws_ids = [w["id"] for w in workspaces]
    ws_names = {w["id"]: w["name"] for w in workspaces}

    selected_ws_id = st.selectbox(
        "Active Workspace",
        options=ws_ids,
        format_func=lambda wid: f"{ws_names[wid]} ({wid})",
    )
    active_ws = _api_get(f"/workspaces/{selected_ws_id}")

    with st.expander("New Workspace"):
        new_ws_name = st.text_input("Name", placeholder="e.g. Legal Docs")
        if st.button("Create Workspace", use_container_width=True) and new_ws_name.strip():
            r = requests.post(
                f"{API_BASE}/workspaces",
                json={"name": new_ws_name.strip()},
                timeout=15,
            )
            if r.status_code == 201:
                st.success(f"Created '{new_ws_name.strip()}'!")
                st.rerun()
            else:
                st.warning(r.json().get("detail", "Could not create workspace."))

    st.divider()
    st.header("Settings")
    mode = st.radio(
        "Chat Mode",
        options=["query", "chat"],
        index=0 if active_ws["mode"] == "query" else 1,
        help="**query**: strict RAG (refuses if missing). **chat**: docs + general knowledge.",
        horizontal=True,
    )
    current_retriever = active_ws.get("retriever_mode", "hybrid")
    retriever_mode = st.radio(
        "Retriever",
        options=["hybrid", "vector"],
        index=0 if current_retriever == "hybrid" else 1,
        help="**hybrid**: BM25 keyword + Vector cosine fused with RRF. **vector**: dense cosine only.",
        horizontal=True,
    )
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=10, value=int(active_ws["top_k"]))
    threshold = st.slider(
        "Similarity Threshold",
        min_value=0.0,
        max_value=0.95,
        value=float(active_ws["similarity_threshold"]),
        step=0.05,
    )
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=float(active_ws["temperature"]),
        step=0.1,
    )
    if st.button("Save Settings", use_container_width=True):
        requests.patch(
            f"{API_BASE}/workspaces/{selected_ws_id}",
            json={
                "mode": mode,
                "retriever_mode": retriever_mode,
                "top_k": top_k,
                "similarity_threshold": threshold,
                "temperature": temperature,
            },
            timeout=15,
        )
        st.success("Saved!")
        st.rerun()

    st.divider()
    st.header("Documents")
    uploaded = st.file_uploader(
        "Upload (.pdf, .md, .txt, .docx)",
        type=["pdf", "md", "txt", "docx"],
    )
    if uploaded is not None and st.button("Index Document", use_container_width=True):
        with st.spinner("Parsing, chunking & embedding..."):
            r = requests.post(
                f"{API_BASE}/workspaces/{selected_ws_id}/upload",
                files={"file": (uploaded.name, uploaded.getvalue())},
                timeout=120,
            )
        if r.status_code == 200:
            info = r.json()
            st.success(
                f"Indexed {info['chunks_total']} chunks "
                f"(cache hits={info['cache_hits']}, misses={info['cache_misses']})"
            )
            st.rerun()
        else:
            st.error(r.json().get("detail", "Upload failed."))

    docs = _api_get(f"/workspaces/{selected_ws_id}/documents")
    if not docs:
        st.caption("No documents uploaded yet.")
    for doc in docs:
        col1, col2, col3 = st.columns([5, 2, 2])
        with col1:
            pin_icon = "📌 " if doc["pinned"] else ""
            st.markdown(f"{pin_icon}**{doc['filename']}**  \n`{doc['chunk_count']} chunks`")
        with col2:
            label = "Unpin" if doc["pinned"] else "Pin"
            if st.button(label, key=f"pin_{doc['doc_id']}"):
                requests.post(
                    f"{API_BASE}/workspaces/{selected_ws_id}/documents/{doc['doc_id']}/pin",
                    json={"pinned": not doc["pinned"]},
                    timeout=15,
                )
                st.rerun()
        with col3:
            if st.button("🗑️", key=f"del_{doc['doc_id']}"):
                requests.delete(
                    f"{API_BASE}/workspaces/{selected_ws_id}/documents/{doc['doc_id']}",
                    timeout=15,
                )
                st.rerun()

    st.divider()
    if st.button("Clear Chat History", use_container_width=True):
        requests.delete(f"{API_BASE}/workspaces/{selected_ws_id}/history", timeout=15)
        st.rerun()


# ---- Main Pane: Chat History & Streaming Input ----
history = _api_get(f"/workspaces/{selected_ws_id}/history")
for msg in history:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user" and msg.get("rewritten_query"):
            st.caption(f"🔎 Rewritten search query: *{msg['rewritten_query']}*")
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            _render_sources(msg.get("sources", []))

prompt = st.chat_input(f"Ask a question in '{active_ws['name']}' ({mode} mode)...")
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        meta_placeholder = st.empty()
        answer_placeholder = st.empty()
        full_text = ""
        sources: list[dict] = []
        latency_ms = None

        with requests.post(
            f"{API_BASE}/workspaces/{selected_ws_id}/chat",
            json={"message": prompt, "mode": mode, "retriever_mode": retriever_mode},
            stream=True,
            timeout=120,
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line or not raw_line.startswith("data: "):
                    continue
                event = json.loads(raw_line[6:])
                etype = event.get("type")
                if etype == "meta":
                    sources = event.get("sources", [])
                    rq = event.get("rewritten_query", "")
                    if rq and rq != prompt:
                        meta_placeholder.caption(f"🔎 Rewritten search query: *{rq}*")
                elif etype == "token":
                    full_text += event.get("text", "")
                    answer_placeholder.markdown(full_text + "▌")
                elif etype == "done":
                    latency_ms = event.get("latency_ms")

        answer_placeholder.markdown(full_text)
        _render_sources(sources)
        if latency_ms is not None:
            st.caption(f"`mode={mode}` · `retriever={retriever_mode}` · `{latency_ms} ms`")
