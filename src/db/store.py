"""SQLite state store for workspaces, documents, pinning, and chat history."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from src import config
from src.generation.prompts import DEFAULT_REFUSAL_MESSAGE


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AppStore:
    """Lightweight SQLite store for workspaces, documents, pinning, and chat history."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or (config.DB_DIR / "doc_chat.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._ensure_default_workspace()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS workspaces (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'query',
                    retriever_mode TEXT NOT NULL DEFAULT 'hybrid',
                    top_k INTEGER NOT NULL DEFAULT 4,
                    similarity_threshold REAL NOT NULL DEFAULT 0.55,
                    temperature REAL NOT NULL DEFAULT 0.0,
                    refusal_message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    workspace_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (workspace_id, doc_id),
                    FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    rewritten_query TEXT,
                    mode TEXT,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (workspace_id) REFERENCES workspaces(id) ON DELETE CASCADE
                );
                """
            )

            # Lightweight migration for existing databases created before Phase 5 wiring
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(workspaces)").fetchall()
            }
            if "retriever_mode" not in cols:
                conn.execute(
                    "ALTER TABLE workspaces ADD COLUMN retriever_mode TEXT NOT NULL DEFAULT 'hybrid'"
                )

    def _ensure_default_workspace(self) -> None:
        if self.get_workspace("default") is None:
            self.create_workspace(workspace_id="default", name="Default Workspace")

    # ---- Workspaces ----

    def create_workspace(
        self,
        workspace_id: str,
        name: str,
        mode: str = "query",
        retriever_mode: str = "hybrid",
        top_k: int = 4,
        similarity_threshold: float = 0.55,
        temperature: float = 0.0,
        refusal_message: str = DEFAULT_REFUSAL_MESSAGE,
    ) -> dict:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO workspaces
                    (id, name, mode, retriever_mode, top_k, similarity_threshold, temperature, refusal_message, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    workspace_id,
                    name,
                    mode,
                    retriever_mode,
                    top_k,
                    similarity_threshold,
                    temperature,
                    refusal_message,
                    _now_iso(),
                ),
            )
        return self.get_workspace(workspace_id)  # type: ignore[return-value]

    def get_workspace(self, workspace_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM workspaces WHERE id = ?", (workspace_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_workspaces(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM workspaces ORDER BY created_at ASC").fetchall()
        return [dict(r) for r in rows]

    def update_workspace(self, workspace_id: str, **updates) -> dict | None:
        allowed = {
            "name",
            "mode",
            "retriever_mode",
            "top_k",
            "similarity_threshold",
            "temperature",
            "refusal_message",
        }
        filtered = {k: v for k, v in updates.items() if k in allowed and v is not None}
        if not filtered:
            return self.get_workspace(workspace_id)
        set_clause = ", ".join(f"{col} = ?" for col in filtered)
        values = [*filtered.values(), workspace_id]
        with self._connect() as conn:
            conn.execute(f"UPDATE workspaces SET {set_clause} WHERE id = ?", values)
        return self.get_workspace(workspace_id)

    # ---- Documents & Pinning ----

    def upsert_document(
        self,
        workspace_id: str,
        doc_id: str,
        filename: str,
        file_path: str,
        chunk_count: int,
    ) -> dict:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (workspace_id, doc_id, filename, file_path, chunk_count, pinned, created_at)
                VALUES (?, ?, ?, ?, ?, 0, ?)
                ON CONFLICT(workspace_id, doc_id) DO UPDATE SET
                    filename = excluded.filename,
                    file_path = excluded.file_path,
                    chunk_count = excluded.chunk_count
                """,
                (workspace_id, doc_id, filename, file_path, chunk_count, _now_iso()),
            )
        return self.get_document(workspace_id, doc_id)  # type: ignore[return-value]

    def get_document(self, workspace_id: str, doc_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE workspace_id = ? AND doc_id = ?",
                (workspace_id, doc_id),
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["pinned"] = bool(d["pinned"])
        return d

    def list_documents(self, workspace_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents WHERE workspace_id = ? ORDER BY created_at DESC",
                (workspace_id,),
            ).fetchall()
        result = []
        for r in rows:
            d = dict(r)
            d["pinned"] = bool(d["pinned"])
            result.append(d)
        return result

    def set_pinned(self, workspace_id: str, doc_id: str, pinned: bool) -> dict | None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE documents SET pinned = ? WHERE workspace_id = ? AND doc_id = ?",
                (1 if pinned else 0, workspace_id, doc_id),
            )
        return self.get_document(workspace_id, doc_id)

    def delete_document(self, workspace_id: str, doc_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM documents WHERE workspace_id = ? AND doc_id = ?",
                (workspace_id, doc_id),
            )
        return cur.rowcount > 0

    # ---- Chat History ----

    def add_message(
        self,
        workspace_id: str,
        role: str,
        content: str,
        rewritten_query: str | None = None,
        mode: str | None = None,
        sources: list[dict] | None = None,
    ) -> dict:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages (workspace_id, role, content, rewritten_query, mode, sources_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    workspace_id,
                    role,
                    content,
                    rewritten_query,
                    mode,
                    json.dumps(sources or []),
                    _now_iso(),
                ),
            )
            msg_id = cur.lastrowid
        return {
            "id": msg_id,
            "workspace_id": workspace_id,
            "role": role,
            "content": content,
            "rewritten_query": rewritten_query,
            "mode": mode,
            "sources": sources or [],
        }

    def get_history(self, workspace_id: str, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM messages WHERE workspace_id = ?
                    ORDER BY id DESC LIMIT ?
                ) ORDER BY id ASC
                """,
                (workspace_id, limit),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["sources"] = json.loads(d.pop("sources_json") or "[]")
            out.append(d)
        return out

    def clear_history(self, workspace_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE workspace_id = ?", (workspace_id,))
