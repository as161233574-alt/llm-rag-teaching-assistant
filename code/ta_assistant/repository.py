from __future__ import annotations

import hashlib
import json
import mimetypes
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _new_id() -> str:
    return uuid.uuid4().hex


@dataclass(frozen=True)
class Conversation:
    id: str
    title: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class Message:
    id: str
    conversation_id: str
    role: str
    content: str
    created_at: str


@dataclass(frozen=True)
class ImageBlob:
    id: str
    conversation_id: str
    message_id: str | None
    filename: str | None
    mime_type: str
    bytes: bytes
    sha256: str
    width: int | None
    height: int | None
    ocr_text: str
    ocr_status: str
    ocr_updated_at: str | None
    created_at: str


@dataclass(frozen=True)
class DocumentRecord:
    id: str
    title: str
    source_type: str
    source_uri: str | None
    mime_type: str | None
    content_text: str
    summary_text: str
    status: str
    metadata_json: str
    created_at: str
    updated_at: str

    @property
    def metadata(self) -> dict:
        return json.loads(self.metadata_json or "{}")


@dataclass(frozen=True)
class ChunkRecord:
    id: str
    document_id: str
    chunk_index: int
    content: str
    token_count: int | None
    embedding_model: str | None
    metadata_json: str
    created_at: str

    @property
    def metadata(self) -> dict:
        return json.loads(self.metadata_json or "{}")


@dataclass(frozen=True)
class SourceRecord:
    id: str
    conversation_id: str | None
    message_id: str
    citation_label: str
    source_type: str
    document_id: str | None
    chunk_id: str | None
    url: str | None
    title: str | None
    snippet: str
    score: float | None
    metadata_json: str
    created_at: str

    @property
    def metadata(self) -> dict:
        return json.loads(self.metadata_json or "{}")


@dataclass(frozen=True)
class RetrievalLogRecord:
    id: str
    conversation_id: str | None
    user_message_id: str | None
    assistant_message_id: str | None
    query_text: str
    response_mode: str
    local_hit_count: int
    web_hit_count: int
    used_web: bool
    log_json: str
    created_at: str

    @property
    def payload(self) -> dict:
        return json.loads(self.log_json or "{}")


class Repository:
    def __init__(self, conn: sqlite3.Connection):
        self._conn = conn
        self._lock = threading.RLock()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- Conversations ---
    def create_conversation(self, title: str = "新对话") -> Conversation:
        cid = _new_id()
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                "INSERT INTO conversations(id, title, created_at, updated_at) VALUES(?,?,?,?)",
                (cid, title, now, now),
            )
            self._conn.commit()
        return Conversation(id=cid, title=title, created_at=now, updated_at=now)

    def list_conversations(self, *, limit: int = 200, offset: int = 0) -> list[Conversation]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations ORDER BY updated_at DESC, rowid DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [Conversation(**dict(r)) for r in rows]

    def get_conversation(self, conversation_id: str) -> Conversation | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, title, created_at, updated_at FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()
        return Conversation(**dict(row)) if row else None

    def touch_conversation(self, conversation_id: str) -> None:
        now = _now_iso()
        with self._lock:
            self._conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
            self._conn.commit()

    def rename_conversation(self, conversation_id: str, title: str) -> None:
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (title, now, conversation_id),
            )
            self._conn.commit()

    def delete_conversation(self, conversation_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
            self._conn.commit()

    # --- Messages ---
    def add_message(self, conversation_id: str, role: str, content: str) -> Message:
        mid = _new_id()
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                "INSERT INTO messages(id, conversation_id, role, content, created_at) VALUES(?,?,?,?,?)",
                (mid, conversation_id, role, content, now),
            )
            self._conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
            self._conn.commit()
        return Message(id=mid, conversation_id=conversation_id, role=role, content=content, created_at=now)

    def count_messages(self, conversation_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM messages WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
        return row[0] if row else 0

    def count_all_messages(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM messages").fetchone()
        return row[0] if row else 0

    def list_messages(self, conversation_id: str) -> list[Message]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, conversation_id, role, content, created_at FROM messages WHERE conversation_id = ? ORDER BY created_at ASC, rowid ASC",
                (conversation_id,),
            ).fetchall()
        return [Message(**dict(r)) for r in rows]

    def list_recent_messages(self, conversation_id: str, *, limit: int = 30) -> list[Message]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, conversation_id, role, content, created_at FROM messages WHERE conversation_id = ? ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (conversation_id, limit),
            ).fetchall()
        msgs = [Message(**dict(r)) for r in rows]
        return list(reversed(msgs))

    # --- Images ---
    def add_image(
        self,
        *,
        conversation_id: str,
        message_id: str | None,
        filename: str | None,
        mime_type: str | None,
        data: bytes,
        width: int | None = None,
        height: int | None = None,
    ) -> ImageBlob:
        iid = _new_id()
        now = _now_iso()
        sha = hashlib.sha256(data).hexdigest()
        mt = mime_type or (mimetypes.guess_type(filename or "")[0] if filename else None) or "application/octet-stream"
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO images(id, conversation_id, message_id, filename, mime_type, bytes, sha256, width, height, ocr_text, ocr_status, ocr_updated_at, created_at)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    iid,
                    conversation_id,
                    message_id,
                    filename,
                    mt,
                    sqlite3.Binary(data),
                    sha,
                    width,
                    height,
                    "",
                    "pending",
                    None,
                    now,
                ),
            )
            self._conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
            self._conn.commit()
        return ImageBlob(
            id=iid,
            conversation_id=conversation_id,
            message_id=message_id,
            filename=filename,
            mime_type=mt,
            bytes=data,
            sha256=sha,
            width=width,
            height=height,
            ocr_text="",
            ocr_status="pending",
            ocr_updated_at=None,
            created_at=now,
        )

    def list_images_for_message(self, message_id: str) -> list[ImageBlob]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, conversation_id, message_id, filename, mime_type, bytes, sha256, width, height, ocr_text, ocr_status, ocr_updated_at, created_at
                FROM images
                WHERE message_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (message_id,),
            ).fetchall()
        return [ImageBlob(**{**dict(r), "bytes": bytes(r["bytes"])}) for r in rows]

    def attach_images_to_message(self, image_ids: Iterable[str], message_id: str) -> None:
        with self._lock:
            self._conn.executemany(
                "UPDATE images SET message_id = ? WHERE id = ?",
                [(message_id, iid) for iid in image_ids],
            )
            self._conn.commit()

    def update_image_ocr(self, image_id: str, ocr_text: str, status: str = "done") -> None:
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                "UPDATE images SET ocr_text = ?, ocr_status = ?, ocr_updated_at = ? WHERE id = ?",
                (ocr_text, status, now, image_id),
            )
            self._conn.commit()

    # --- Documents ---
    def create_document(
        self,
        *,
        title: str,
        source_type: str,
        source_uri: str | None,
        mime_type: str | None,
        content_text: str = "",
        summary_text: str = "",
        status: str = "ready",
        metadata: dict | None = None,
    ) -> DocumentRecord:
        did = _new_id()
        now = _now_iso()
        metadata_json = json.dumps(metadata or {}, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO documents(id, title, source_type, source_uri, mime_type, content_text, summary_text, status, metadata_json, created_at, updated_at)
                VALUES(?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    did,
                    title,
                    source_type,
                    source_uri,
                    mime_type,
                    content_text,
                    summary_text,
                    status,
                    metadata_json,
                    now,
                    now,
                ),
            )
            self._conn.commit()
        return DocumentRecord(
            id=did,
            title=title,
            source_type=source_type,
            source_uri=source_uri,
            mime_type=mime_type,
            content_text=content_text,
            summary_text=summary_text,
            status=status,
            metadata_json=metadata_json,
            created_at=now,
            updated_at=now,
        )

    def get_document(self, document_id: str) -> DocumentRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        return DocumentRecord(**dict(row)) if row else None

    def get_documents_by_ids(self, document_ids: Iterable[str]) -> dict[str, DocumentRecord]:
        ids = list(dict.fromkeys(document_ids))
        if not ids:
            return {}
        placeholders = ",".join(["?"] * len(ids))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM documents WHERE id IN ({placeholders})",
                ids,
            ).fetchall()
        return {r["id"]: DocumentRecord(**dict(r)) for r in rows}

    def get_document_by_source_uri(self, source_uri: str) -> DocumentRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE source_uri = ? ORDER BY updated_at DESC, rowid DESC LIMIT 1",
                (source_uri,),
            ).fetchone()
        return DocumentRecord(**dict(row)) if row else None

    def list_documents(self, *, limit: int = 500, offset: int = 0) -> list[DocumentRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM documents ORDER BY updated_at DESC, rowid DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [DocumentRecord(**dict(r)) for r in rows]

    def update_document(
        self,
        document_id: str,
        *,
        title: str | None = None,
        content_text: str | None = None,
        summary_text: str | None = None,
        status: str | None = None,
        metadata: dict | None = None,
    ) -> None:
        now = _now_iso()
        with self._lock:
            # 在同一锁块内查询+更新，避免 TOCTOU 竞态
            row = self._conn.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"document not found: {document_id}")
            current = DocumentRecord(**dict(row))
            metadata_json = (
                current.metadata_json if metadata is None
                else json.dumps(metadata, ensure_ascii=False)
            )
            self._conn.execute(
                """
                UPDATE documents
                SET title = ?, content_text = ?, summary_text = ?, status = ?, metadata_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    title if title is not None else current.title,
                    content_text if content_text is not None else current.content_text,
                    summary_text if summary_text is not None else current.summary_text,
                    status if status is not None else current.status,
                    metadata_json,
                    now,
                    document_id,
                ),
            )
            self._conn.commit()

    def delete_document(self, document_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            self._conn.commit()

    # --- Chunks ---
    def replace_document_chunks(self, document_id: str, chunks: list[dict]) -> list[ChunkRecord]:
        now = _now_iso()
        records: list[ChunkRecord] = []
        with self._lock:
            self._conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            for index, chunk in enumerate(chunks):
                cid = _new_id()
                metadata_json = json.dumps(chunk.get("metadata") or {}, ensure_ascii=False)
                token_count = chunk.get("token_count")
                embedding_model = chunk.get("embedding_model")
                content = chunk["content"]
                self._conn.execute(
                    """
                    INSERT INTO chunks(id, document_id, chunk_index, content, token_count, embedding_model, metadata_json, created_at)
                    VALUES(?,?,?,?,?,?,?,?)
                    """,
                    (cid, document_id, index, content, token_count, embedding_model, metadata_json, now),
                )
                records.append(
                    ChunkRecord(
                        id=cid,
                        document_id=document_id,
                        chunk_index=index,
                        content=content,
                        token_count=token_count,
                        embedding_model=embedding_model,
                        metadata_json=metadata_json,
                        created_at=now,
                    )
                )
            self._conn.commit()
        return records

    def list_chunks_for_document(self, document_id: str) -> list[ChunkRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM chunks WHERE document_id = ? ORDER BY chunk_index ASC",
                (document_id,),
            ).fetchall()
        return [ChunkRecord(**dict(r)) for r in rows]

    def list_all_chunks(self) -> list[ChunkRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM chunks ORDER BY rowid ASC").fetchall()
        return [ChunkRecord(**dict(r)) for r in rows]

    def get_chunks_by_ids(self, chunk_ids: Iterable[str]) -> list[ChunkRecord]:
        ids = list(chunk_ids)
        if not ids:
            return []
        placeholders = ",".join(["?"] * len(ids))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM chunks WHERE id IN ({placeholders})",
                ids,
            ).fetchall()
        by_id = {r["id"]: ChunkRecord(**dict(r)) for r in rows}
        return [by_id[i] for i in ids if i in by_id]

    # --- Sources ---
    def add_sources(self, *, conversation_id: str | None, message_id: str, items: list[dict]) -> list[SourceRecord]:
        now = _now_iso()
        rows: list[SourceRecord] = []
        with self._lock:
            for item in items:
                sid = _new_id()
                metadata_json = json.dumps(item.get("metadata") or {}, ensure_ascii=False)
                self._conn.execute(
                    """
                    INSERT INTO sources(id, conversation_id, message_id, citation_label, source_type, document_id, chunk_id, url, title, snippet, score, metadata_json, created_at)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        sid,
                        conversation_id,
                        message_id,
                        item["citation_label"],
                        item["source_type"],
                        item.get("document_id"),
                        item.get("chunk_id"),
                        item.get("url"),
                        item.get("title"),
                        item.get("snippet", ""),
                        item.get("score"),
                        metadata_json,
                        now,
                    ),
                )
                rows.append(
                    SourceRecord(
                        id=sid,
                        conversation_id=conversation_id,
                        message_id=message_id,
                        citation_label=item["citation_label"],
                        source_type=item["source_type"],
                        document_id=item.get("document_id"),
                        chunk_id=item.get("chunk_id"),
                        url=item.get("url"),
                        title=item.get("title"),
                        snippet=item.get("snippet", ""),
                        score=item.get("score"),
                        metadata_json=metadata_json,
                        created_at=now,
                    )
                )
            self._conn.commit()
        return rows

    def list_sources_for_message(self, message_id: str) -> list[SourceRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sources WHERE message_id = ? ORDER BY citation_label ASC, rowid ASC",
                (message_id,),
            ).fetchall()
        return [SourceRecord(**dict(r)) for r in rows]

    # --- Retrieval logs ---
    def add_retrieval_log(
        self,
        *,
        conversation_id: str | None,
        user_message_id: str | None,
        assistant_message_id: str | None,
        query_text: str,
        response_mode: str,
        local_hit_count: int,
        web_hit_count: int,
        used_web: bool,
        payload: dict | None = None,
    ) -> RetrievalLogRecord:
        rid = _new_id()
        now = _now_iso()
        log_json = json.dumps(payload or {}, ensure_ascii=False)
        used_web_int = 1 if used_web else 0
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO retrieval_logs(id, conversation_id, user_message_id, assistant_message_id, query_text, response_mode, local_hit_count, web_hit_count, used_web, log_json, created_at)
                VALUES(?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    rid,
                    conversation_id,
                    user_message_id,
                    assistant_message_id,
                    query_text,
                    response_mode,
                    local_hit_count,
                    web_hit_count,
                    used_web_int,
                    log_json,
                    now,
                ),
            )
            self._conn.commit()
        return RetrievalLogRecord(
            id=rid,
            conversation_id=conversation_id,
            user_message_id=user_message_id,
            assistant_message_id=assistant_message_id,
            query_text=query_text,
            response_mode=response_mode,
            local_hit_count=local_hit_count,
            web_hit_count=web_hit_count,
            used_web=bool(used_web_int),
            log_json=log_json,
            created_at=now,
        )

    def list_retrieval_logs(self, conversation_id: str | None = None, *, limit: int = 500) -> list[RetrievalLogRecord]:
        if conversation_id is None:
            sql = "SELECT * FROM retrieval_logs ORDER BY created_at DESC, rowid DESC LIMIT ?"
            params: tuple = (limit,)
        else:
            sql = "SELECT * FROM retrieval_logs WHERE conversation_id = ? ORDER BY created_at DESC, rowid DESC LIMIT ?"
            params = (conversation_id, limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [RetrievalLogRecord(**{**dict(r), "used_web": bool(r["used_web"])}) for r in rows]
