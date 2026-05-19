from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .paths import MODELS_DIR
from .torch_utils import resolve_device_and_dtype


@dataclass(frozen=True)
class EmbeddingParams:
    batch_size: int = 8
    normalize: bool = True
    max_length: int = 512  # bge-small-zh 最大支持 512 token


class LocalTextEmbedder:
    """Text embedder using local BAAI/bge-small-zh-v1.5 model.

    Provides Chinese text embeddings with mean pooling.
    """

    def __init__(
        self,
        model_dir=None,
        *,
        query_instruction: str = "为这个句子生成表示以用于检索相关文章：",
    ):
        self._model_dir = model_dir or MODELS_DIR / "bge-small-zh-v1.5"
        self._query_instruction = query_instruction
        self._model = None
        self._tokenizer = None
        self._load_lock = threading.Lock()
        self.model_name = "bge-small-zh-v1.5"

    def _ensure_loaded(self):
        """Lazy load the model and tokenizer with thread safety."""
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            device, dtype = resolve_device_and_dtype()
            self._tokenizer = AutoTokenizer.from_pretrained(
                str(self._model_dir), trust_remote_code=True
            )
            self._model = AutoModel.from_pretrained(
                str(self._model_dir),
                trust_remote_code=True,
                torch_dtype=dtype,
            )
            self._model.to(device)
            self._model.eval()

    def _mean_pooling(self, token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Apply mean pooling to token embeddings using attention mask."""
        attention_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * attention_mask_expanded, dim=1)
        sum_mask = torch.clamp(attention_mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask

    def embed_query(self, text: str, params: EmbeddingParams | None = None) -> np.ndarray:
        """将单条查询文本编码为归一化向量。"""
        if not text or not text.strip():
            raise ValueError("query text must not be empty")
        vectors = self.embed_texts([text], params=params, is_query=True)
        return vectors[0]

    def embed_texts(
        self,
        texts: list[str],
        params: EmbeddingParams | None = None,
        *,
        is_query: bool = False,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        self._ensure_loaded()
        params = params or EmbeddingParams()

        prepared = [
            f"{self._query_instruction}{text.strip()}" if is_query else text.strip()
            for text in texts
        ]

        all_embeddings = []
        for i in range(0, len(prepared), params.batch_size):
            batch = prepared[i : i + params.batch_size]
            encoded = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=params.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self._model.device) for k, v in encoded.items()}

            with torch.no_grad():
                outputs = self._model(**encoded)
                embeddings = self._mean_pooling(outputs.last_hidden_state, encoded["attention_mask"])

            if params.normalize:
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

            all_embeddings.append(embeddings.cpu().numpy())

        return np.vstack(all_embeddings)
