from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .minimax_client import MiniMaxChat, MiniMaxGenerateParams


@dataclass(frozen=True)
class GenerateParams:
    """Generation parameters for chat completion."""
    max_new_tokens: int = 8192
    temperature: float = 0.7
    top_p: float = 0.9
    model: str = "MiniMax-M2.7"


# Backwards-compatible alias — maps the removed local-model class name to the API client
QwenLocalChat = MiniMaxChat