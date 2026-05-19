from __future__ import annotations

import hashlib
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .cache import CacheManager
from .document_processing import DocumentProcessor
from .embeddings import LocalTextEmbedder
from .retrieval import Bm25ChunkIndex, mmr_rerank, reciprocal_rank_fuse
from .repository import ChunkRecord, DocumentRecord, Repository
from .vector_store import FaissChunkIndex

_logger = logging.getLogger(__name__)

RetrievalStrategy = Literal["dense", "sparse", "hybrid", "mmr"]


@dataclass(frozen=True)
class RetrievedChunk:
    document: DocumentRecord
    chunk: ChunkRecord
    score: float


class KnowledgeBaseService:
    def __init__(
        self,
        repo: Repository,
        *,
        embedder: LocalTextEmbedder | None,
        vector_store: FaissChunkIndex,
        processor: DocumentProcessor,
        ocr_engine=None,
        lexical_index: Bm25ChunkIndex | None = None,
        cache: CacheManager | None = None,
    ):
        self._repo = repo
        self._embedder = embedder
        self._vector_store = vector_store
        self._processor = processor
        self._ocr_engine = ocr_engine
        self._lexical_index = lexical_index or Bm25ChunkIndex()
        self._cache = cache
        # 反馈权重（chunk_id -> 权重加成，初始 1.0）；仅存内存，重启后重置
        self._feedback_weights: dict[str, float] = {}
        # 保护 rebuild_index / search / record_feedback 的并发读写
        self._index_lock = threading.RLock()

    @property
    def embedder(self):
        return self._embedder

    def list_documents(self) -> list[DocumentRecord]:
        return self._repo.list_documents()

    def ingest_files(self, paths: list[Path]) -> list[DocumentRecord]:
        """批量导入文件到知识库。单个文件失败不中止整批，失败文件记录日志并跳过。"""
        documents: list[DocumentRecord] = []
        for path in paths:
            try:
                extracted = self._processor.extract_from_path(path, ocr_engine=self._ocr_engine)
                source_uri = str(path.resolve())
                metadata = dict(extracted.metadata)
                metadata["source_uri"] = source_uri
                metadata["source_path"] = path.name
                doc = self._upsert_document(
                    title=extracted.title,
                    source_type=extracted.source_type,
                    source_uri=source_uri,
                    mime_type=extracted.mime_type,
                    content_text=extracted.content_text,
                    summary_text="",
                    status="ready",
                    metadata=metadata,
                )
                chunk_rows = [
                    {
                        "content": chunk.content,
                        "token_count": chunk.token_count,
                        "embedding_model": getattr(self._embedder, "model_name", None),
                        "metadata": chunk.metadata,
                    }
                    for chunk in extracted.chunks
                ]
                self._repo.replace_document_chunks(doc.id, chunk_rows)
                refreshed = self._repo.get_document(doc.id)
                if refreshed is not None:
                    documents.append(refreshed)
            except Exception:
                _logger.error("导入文件失败: %s", path, exc_info=True)
        self.rebuild_index()
        return documents

    def ingest_generated_document(
        self,
        *,
        title: str,
        text: str,
        source_type: str,
        source_uri: str,
        metadata: dict | None = None,
        summary_text: str = "",
        rebuild: bool = True,
    ) -> DocumentRecord:
        chunks = self._processor.build_chunks(text, base_metadata=metadata or {})
        doc = self._upsert_document(
            title=title,
            source_type=source_type,
            source_uri=source_uri,
            mime_type="text/plain",
            content_text=text,
            summary_text=summary_text,
            status="ready",
            metadata=metadata or {},
        )
        self._repo.replace_document_chunks(
            doc.id,
            [
                {
                    "content": chunk.content,
                    "token_count": chunk.token_count,
                    "embedding_model": getattr(self._embedder, "model_name", None),
                    "metadata": chunk.metadata,
                }
                for chunk in chunks
            ],
        )
        if rebuild:
            self.rebuild_index()
        refreshed = self._repo.get_document(doc.id)
        if refreshed is None:
            raise RuntimeError("failed to load generated document after ingest")
        return refreshed

    def delete_document(self, document_id: str) -> None:
        self._repo.delete_document(document_id)
        # 后台重建索引，避免删除操作阻塞在 GPU embedding 上
        t = threading.Thread(target=self._rebuild_index_safe, daemon=True)
        t.start()

    def _rebuild_index_safe(self) -> None:
        """在后台线程中重建索引，捕获异常以防止线程崩溃。"""
        try:
            self.rebuild_index()
        except Exception:
            _logger.error("后台重建索引失败", exc_info=True)

    def rebuild_index(self) -> None:
        # 读取 chunks 和计算 embedding 在锁外完成（GPU 推理耗时长）
        # 只在最后替换索引数据时加锁，避免长时间阻塞 search()
        chunks = self._repo.list_all_chunks()

        if not chunks or self._embedder is None:
            with self._index_lock:
                self._lexical_index.rebuild(iter([]))
                self._vector_store.clear()
                if self._cache is not None:
                    self._cache.invalidate_all()
            return

        # GPU embedding 在锁外执行
        texts = [chunk.content for chunk in chunks]
        vectors = self._embedder.embed_texts(texts)
        chunk_ids = [chunk.id for chunk in chunks]

        with self._index_lock:
            self._lexical_index.rebuild((chunk.id, chunk.content) for chunk in chunks)
            self._vector_store.rebuild(vectors, chunk_ids)
            if self._cache is not None:
                self._cache.invalidate_all()

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        score_threshold: float = 0.25,
        strategy: RetrievalStrategy = "hybrid",
        diversity: float = 0.5,
    ) -> list[RetrievedChunk]:
        query = query.strip()
        if not query:
            return []
        strategy_str = (strategy or "hybrid").strip().lower()
        if strategy_str not in ("dense", "sparse", "hybrid", "mmr"):
            raise ValueError(f"unsupported retrieval strategy: {strategy_str}")

        # 尝试命中缓存
        if self._cache is not None:
            cache_key = self._cache.make_search_key(query, strategy_str, top_k, score_threshold)
            cached = self._cache.get_search_cache(cache_key)
            if cached is not None:
                _logger.debug("缓存命中（key=%s）", cache_key)
                return self._resolve_from_cache_dicts(cached)
        else:
            cache_key = None

        with self._index_lock:
            # 执行实际检索
            if strategy_str == "dense":
                results = self._dense_search(query, top_k=top_k, score_threshold=score_threshold)
            elif strategy_str == "sparse":
                results = self._sparse_search(query, top_k=top_k, score_threshold=score_threshold)
            elif strategy_str == "hybrid":
                results = self._hybrid_search(query, top_k=top_k, score_threshold=score_threshold)
            else:  # mmr
                results = self._mmr_search(query, top_k=top_k, score_threshold=score_threshold, diversity=diversity)

        # 存入缓存
        if self._cache is not None and cache_key is not None:
            result_dicts = [
                {
                    "document_id": item.document.id,
                    "chunk_id": item.chunk.id,
                    "score": item.score,
                }
                for item in results
            ]
            self._cache.set_search_cache(cache_key, result_dicts)

        return results

    def _dense_search(self, query: str, *, top_k: int, score_threshold: float) -> list[RetrievedChunk]:
        if self._embedder is None:
            return []
        if not self._vector_store.is_ready():
            return []
        query_vec = self._embedder.embed_query(query)
        hits = self._vector_store.search(query_vec, top_k=top_k)
        return self._resolve_chunk_hits(hits, score_threshold=score_threshold)

    def _sparse_search(self, query: str, *, top_k: int, score_threshold: float) -> list[RetrievedChunk]:
        if not self._lexical_index.is_ready():
            return []
        hits = self._lexical_index.search(query, top_k=top_k)
        return self._resolve_chunk_hits(hits, score_threshold=score_threshold)

    def _hybrid_search(self, query: str, *, top_k: int, score_threshold: float) -> list[RetrievedChunk]:
        dense_hits = self._dense_search(query, top_k=max(top_k * 3, top_k), score_threshold=0.0)
        sparse_hits = self._sparse_search(query, top_k=max(top_k * 3, top_k), score_threshold=0.0)

        fused = reciprocal_rank_fuse(
            {
                "dense": [(item.chunk.id, item.score) for item in dense_hits],
                "sparse": [(item.chunk.id, item.score) for item in sparse_hits],
            },
            top_k=top_k,
            rank_constant=5,
            weights={"dense": 1.0, "sparse": 1.0},
        )
        # RRF scores are much lower than raw similarity scores (typically 0.01-0.1),
        # so we use 0.0 threshold after fusion and rely on top_k to limit results
        return self._resolve_chunk_hits(fused, score_threshold=0.0)

    def _mmr_search(
        self, query: str, *, top_k: int, score_threshold: float, diversity: float = 0.5
    ) -> list[RetrievedChunk]:
        """先 dense 检索候选集 (top_k*3)，再用 MMR 重排序减少冗余。"""
        if self._embedder is None:
            return []
        candidates = self._dense_search(query, top_k=top_k * 3, score_threshold=0.0)
        if not candidates:
            return []
        # 候选数不超过 top_k 时，直接按 score_threshold 过滤即可
        if len(candidates) <= top_k:
            return self._resolve_chunk_hits(
                [(c.chunk.id, c.score) for c in candidates],
                score_threshold=score_threshold,
            )
        # 用 embedder 计算 query 向量和候选向量
        import numpy as np  # noqa: PLC0415
        query_vec = self._embedder.embed_query(query)
        texts = [c.chunk.content for c in candidates]
        candidate_vecs = self._embedder.embed_texts(texts)
        candidate_ids = [c.chunk.id for c in candidates]
        candidate_scores = [c.score for c in candidates]
        reranked = mmr_rerank(
            query_vec,
            candidate_vecs,
            candidate_ids,
            candidate_scores,
            top_k=top_k,
            diversity=diversity,
        )
        return self._resolve_chunk_hits(reranked, score_threshold=score_threshold)

    def _resolve_chunk_hits(self, hits: list[tuple[str, float]], *, score_threshold: float) -> list[RetrievedChunk]:
        if not hits:
            return []
        chunk_ids = [chunk_id for chunk_id, score in hits if score >= score_threshold]
        if not chunk_ids:
            return []
        chunks = self._repo.get_chunks_by_ids(chunk_ids)
        chunk_map = {chunk.id: chunk for chunk in chunks}
        doc_ids = {chunk.document_id for chunk in chunks}
        docs = self._repo.get_documents_by_ids(doc_ids)
        results: list[RetrievedChunk] = []
        for chunk_id, score in hits:
            if score < score_threshold:
                continue
            chunk = chunk_map.get(chunk_id)
            if chunk is None:
                continue
            doc = docs.get(chunk.document_id)
            if doc is None:
                continue
            weight = self._feedback_weights.get(chunk_id, 1.0)
            results.append(RetrievedChunk(document=doc, chunk=chunk, score=score * weight))
        return results

    def record_feedback(self, chunk_id: str, positive: bool) -> None:
        """记录用户对检索结果的反馈，正反馈提升权重，负反馈降低权重。"""
        with self._index_lock:
            current = self._feedback_weights.get(chunk_id, 1.0)
            delta = 0.1 if positive else -0.05
            self._feedback_weights[chunk_id] = max(0.1, min(3.0, current + delta))

    def _resolve_from_cache_dicts(self, cache_dicts: list[dict]) -> list[RetrievedChunk]:
        """将缓存中存储的精简字典还原为 RetrievedChunk 列表。

        缓存格式：[{"document_id": str, "chunk_id": str, "score": float}, ...]
        若 chunk 或 document 已从库中删除，则静默跳过该条目。
        """
        if not cache_dicts:
            return []
        chunk_ids = [d["chunk_id"] for d in cache_dicts if "chunk_id" in d]
        if not chunk_ids:
            return []
        chunks = self._repo.get_chunks_by_ids(chunk_ids)
        chunk_map = {chunk.id: chunk for chunk in chunks}
        doc_ids = {chunk.document_id for chunk in chunks}
        docs = self._repo.get_documents_by_ids(doc_ids)
        results: list[RetrievedChunk] = []
        for entry in cache_dicts:
            chunk_id = entry.get("chunk_id")
            score = entry.get("score", 0.0)
            if chunk_id is None:
                continue
            chunk = chunk_map.get(chunk_id)
            if chunk is None:
                continue
            doc = docs.get(chunk.document_id)
            if doc is None:
                continue
            weight = self._feedback_weights.get(chunk_id, 1.0)
            results.append(RetrievedChunk(document=doc, chunk=chunk, score=score * weight))
        return results


    @staticmethod
    def build_web_summary_source_uri(query: str, urls: list[str]) -> str:
        digest = hashlib.sha256((query + "\n" + "\n".join(sorted(urls))).encode("utf-8")).hexdigest()
        return f"web-summary://{digest}"

    def _upsert_document(
        self,
        *,
        title: str,
        source_type: str,
        source_uri: str,
        mime_type: str | None,
        content_text: str,
        summary_text: str,
        status: str,
        metadata: dict,
    ) -> DocumentRecord:
        existing = self._repo.get_document_by_source_uri(source_uri)
        if existing is None:
            return self._repo.create_document(
                title=title,
                source_type=source_type,
                source_uri=source_uri,
                mime_type=mime_type,
                content_text=content_text,
                summary_text=summary_text,
                status=status,
                metadata=metadata,
            )
        self._repo.update_document(
            existing.id,
            title=title,
            content_text=content_text,
            summary_text=summary_text,
            status=status,
            metadata=metadata,
        )
        refreshed = self._repo.get_document(existing.id)
        if refreshed is None:
            raise RuntimeError(f"document disappeared after update: {existing.id}")
        return refreshed
