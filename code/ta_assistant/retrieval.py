from __future__ import annotations

import math
import re
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable


_LATIN_RE = re.compile(r"[A-Za-z0-9_]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_for_search(text: str) -> list[str]:
    text = (text or "").lower()
    tokens: list[str] = []

    for match in _LATIN_RE.finditer(text):
        tokens.append(match.group(0))

    for match in _CJK_RE.finditer(text):
        run = match.group(0)
        tokens.extend(list(run))
        if len(run) >= 2:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))

    return tokens


@dataclass(frozen=True)
class SparseHit:
    chunk_id: str
    score: float


class Bm25ChunkIndex:
    def __init__(self, *, k1: float = 1.5, b: float = 0.75):
        self._k1 = k1
        self._b = b
        self._lock = threading.RLock()
        self._chunk_ids: list[str] = []
        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._doc_freqs: Counter[str] = Counter()
        self._avg_doc_len: float = 0.0

    def clear(self) -> None:
        with self._lock:
            self._chunk_ids = []
            self._doc_term_freqs = []
            self._doc_lens = []
            self._doc_freqs = Counter()
            self._avg_doc_len = 0.0

    def rebuild(self, rows: Iterable[tuple[str, str]]) -> None:
        chunk_ids: list[str] = []
        doc_term_freqs: list[Counter[str]] = []
        doc_lens: list[int] = []
        doc_freqs: Counter[str] = Counter()

        for chunk_id, content in rows:
            tokens = tokenize_for_search(content)
            tf = Counter(tokens)
            if not tf:
                continue
            chunk_ids.append(chunk_id)
            doc_term_freqs.append(tf)
            doc_lens.append(sum(tf.values()))
            for term in tf:
                doc_freqs[term] += 1

        with self._lock:
            self._chunk_ids = chunk_ids
            self._doc_term_freqs = doc_term_freqs
            self._doc_lens = doc_lens
            self._doc_freqs = doc_freqs
            self._avg_doc_len = (sum(doc_lens) / len(doc_lens)) if doc_lens else 0.0

    def is_ready(self) -> bool:
        with self._lock:
            return bool(self._chunk_ids)

    def search(self, query: str, *, top_k: int = 5) -> list[tuple[str, float]]:
        terms = Counter(tokenize_for_search(query))
        if not terms or top_k <= 0:
            return []

        with self._lock:
            if not self._chunk_ids:
                return []

            n_docs = len(self._chunk_ids)
            avgdl = self._avg_doc_len or 1.0
            scored: list[SparseHit] = []

            for idx, tf in enumerate(self._doc_term_freqs):
                doc_len = self._doc_lens[idx]
                score = 0.0
                for term, qtf in terms.items():
                    freq = tf.get(term, 0)
                    if freq <= 0:
                        continue
                    doc_freq = self._doc_freqs.get(term, 0)
                    idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
                    denom = freq + self._k1 * (1.0 - self._b + self._b * doc_len / avgdl)
                    score += qtf * idf * ((freq * (self._k1 + 1.0)) / max(denom, 1e-9))
                if score > 0:
                    scored.append(SparseHit(chunk_id=self._chunk_ids[idx], score=score))

        scored.sort(key=lambda item: item.score, reverse=True)
        return [(item.chunk_id, float(item.score)) for item in scored[:top_k]]


def reciprocal_rank_fuse(
    rankings: dict[str, list[tuple[str, float]]],
    *,
    top_k: int = 5,
    rank_constant: int = 5,
    weights: dict[str, float] | None = None,
) -> list[tuple[str, float]]:
    fused: defaultdict[str, float] = defaultdict(float)
    weights = weights or {}

    for source_name, hits in rankings.items():
        weight = float(weights.get(source_name, 1.0))
        for rank, (chunk_id, _score) in enumerate(hits, start=1):
            fused[chunk_id] += weight / float(rank_constant + rank)

    ranked = sorted(fused.items(), key=lambda item: item[1], reverse=True)
    return [(chunk_id, float(score)) for chunk_id, score in ranked[:top_k]]


def mmr_rerank(
    query_vec: "np.ndarray",
    candidate_vecs: "np.ndarray",
    candidate_ids: list[str],
    candidate_scores: list[float],
    *,
    top_k: int = 5,
    diversity: float = 0.5,
) -> list[tuple[str, float]]:
    """最大边际相关性 (MMR) 重排序。

    diversity: 0.0 = 纯相关性排序（等同原始排序），1.0 = 纯多样性排序。
    内部使用 λ = 1 - diversity，符合标准 MMR 公式：
        score = λ * relevance - (1-λ) * max_redundancy
    返回 [(chunk_id, combined_score), ...] 长度 <= top_k
    """
    import numpy as np  # noqa: PLC0415 — 延迟导入，避免在稀疏/词法路径下引入 numpy

    if not candidate_ids:
        return []

    n = len(candidate_ids)
    top_k = min(top_k, n)

    # 归一化 query 向量和 candidate 向量，用于余弦相似度计算
    q_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    c_norms = candidate_vecs / (np.linalg.norm(candidate_vecs, axis=1, keepdims=True) + 1e-10)

    # 计算每个候选与 query 的相关性
    relevance = (c_norms @ q_norm).astype(float)

    # λ 越大越偏相关，diversity 越大 λ 越小（越多样）
    lam = 1.0 - float(diversity)

    selected_indices: list[int] = []
    remaining: set[int] = set(range(n))

    for _ in range(top_k):
        if not remaining:
            break
        if not selected_indices:
            # 第一轮直接选相关性最高的
            best_idx = max(remaining, key=lambda i: relevance[i])
        else:
            # 标准 MMR：λ * relevance - (1-λ) * max_redundancy
            sel_vecs = c_norms[selected_indices]  # shape: (k, dim)
            best_idx = max(
                remaining,
                key=lambda i: lam * float(relevance[i])
                - (1.0 - lam) * float(np.max(c_norms[i] @ sel_vecs.T)),
            )
        selected_indices.append(best_idx)
        remaining.discard(best_idx)

    return [(candidate_ids[i], float(candidate_scores[i])) for i in selected_indices]
