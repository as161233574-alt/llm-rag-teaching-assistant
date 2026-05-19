from __future__ import annotations

import json
import threading
from pathlib import Path

import faiss
import numpy as np

from .paths import INDEX_DIR


class FaissChunkIndex:
    """基于 FAISS IndexFlatIP 的稠密向量索引，支持持久化到磁盘。"""

    def __init__(self, index_dir: Path | None = None):
        self._index_dir = index_dir or INDEX_DIR
        self._index_path = self._index_dir / "chunks.faiss"
        self._mapping_path = self._index_dir / "chunk_ids.json"
        self._lock = threading.RLock()
        self._index: "faiss.IndexFlatIP | None" = None
        self._chunk_ids: list[str] | None = None
        self._index_dir.mkdir(parents=True, exist_ok=True)

    def clear(self) -> None:
        with self._lock:
            self._index = None
            self._chunk_ids = None
            if self._index_path.exists():
                self._index_path.unlink()
            if self._mapping_path.exists():
                self._mapping_path.unlink()

    def rebuild(self, vectors: np.ndarray, chunk_ids: list[str]) -> None:
        if len(chunk_ids) == 0 or vectors.size == 0:
            self.clear()
            return
        if vectors.shape[0] != len(chunk_ids):
            raise ValueError("vector count and chunk id count do not match")

        matrix = np.asarray(vectors, dtype=np.float32)
        index = faiss.IndexFlatIP(int(matrix.shape[1]))
        index.add(matrix)

        with self._lock:
            self._index_dir.mkdir(parents=True, exist_ok=True)
            # 先写临时文件再原子重命名，防止进程崩溃留下损坏索引
            tmp_index = self._index_path.with_suffix(".faiss.tmp")
            faiss.write_index(index, str(tmp_index))
            tmp_index.replace(self._index_path)
            self._mapping_path.write_text(json.dumps(chunk_ids, ensure_ascii=False), encoding="utf-8")
            self._index = index
            self._chunk_ids = list(chunk_ids)

    def _ensure_loaded(self) -> tuple[faiss.IndexFlatIP, list[str]] | None:
        with self._lock:
            if self._index is not None and self._chunk_ids is not None:
                return self._index, self._chunk_ids
            if not self._index_path.exists() or not self._mapping_path.exists():
                return None
            try:
                self._index = faiss.read_index(str(self._index_path))
                self._chunk_ids = json.loads(self._mapping_path.read_text(encoding="utf-8"))
            except Exception:
                self.clear()
                return None
            return self._index, self._chunk_ids

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        loaded = self._ensure_loaded()
        if loaded is None or top_k <= 0:
            return []
        index, chunk_ids = loaded
        matrix = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        scores, positions = index.search(matrix, top_k)
        hits: list[tuple[str, float]] = []
        for pos, score in zip(positions[0], scores[0]):
            if pos < 0 or pos >= len(chunk_ids):
                continue
            hits.append((chunk_ids[pos], float(score)))
        return hits

    def is_ready(self) -> bool:
        return self._ensure_loaded() is not None
