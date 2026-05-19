from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# 对话
# ---------------------------------------------------------------------------

class ConversationOut(BaseModel):
    model_config = {"from_attributes": True}
    id: str
    title: str
    created_at: str
    updated_at: str


class ConversationCreate(BaseModel):
    title: str = Field("新对话", max_length=128, min_length=1)


# ---------------------------------------------------------------------------
# 消息
# ---------------------------------------------------------------------------

class MessageOut(BaseModel):
    model_config = {"from_attributes": True}
    id: str
    conversation_id: str
    role: str
    content: str
    created_at: str


# ---------------------------------------------------------------------------
# 发送消息（multipart form 字段通过 routers/messages.py 中的 Form() 声明）
# 此类仅用于文档 / 类型检查辅助
# ---------------------------------------------------------------------------

class SendMessageRequest(BaseModel):
    text: str = Field("", max_length=8000)
    run_ocr: bool = False
    # ReplyOptions
    response_mode: str = Field("answer", max_length=32)
    context_limit: int = Field(20, ge=1, le=100)
    retrieval_top_k: int = Field(4, ge=1, le=20)
    retrieval_score_threshold: float = Field(0.25, ge=0.0, le=1.0)
    retrieval_strategy: str = Field("hybrid", max_length=16)
    rewrite_followup_queries: bool = True
    enable_web_search: bool = True
    web_max_results: int = Field(5, ge=1, le=20)
    enable_react: bool = True
    mmr_diversity: float = Field(0.5, ge=0.0, le=1.0)
    # GenerateParams
    max_new_tokens: int = Field(8192, ge=1, le=8192)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.9, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# 文档
# ---------------------------------------------------------------------------

class DocumentOut(BaseModel):
    model_config = {"from_attributes": True}
    id: str
    title: str
    source_type: str
    status: str


# ---------------------------------------------------------------------------
# 来源引用
# ---------------------------------------------------------------------------

class SourceOut(BaseModel):
    id: str
    citation_label: str
    source_type: str
    url: str | None
    title: str | None
    snippet: str | None
    score: float | None


# ---------------------------------------------------------------------------
# 检索反馈
# ---------------------------------------------------------------------------

class FeedbackRequest(BaseModel):
    chunk_id: str = Field(..., max_length=64)
    positive: bool


# ---------------------------------------------------------------------------
# 知识库搜索请求
# ---------------------------------------------------------------------------

class KnowledgeSearchRequest(BaseModel):
    query: str = Field(..., max_length=500, min_length=1)
    top_k: int = Field(5, ge=1, le=20)
    strategy: str = Field("hybrid")

    @field_validator("strategy")
    @classmethod
    def validate_strategy(cls, v: str) -> str:
        allowed = {"dense", "sparse", "hybrid", "mmr"}
        if v not in allowed:
            raise ValueError(f"strategy 必须是 {allowed} 之一")
        return v


# ---------------------------------------------------------------------------
# 系统状态
# ---------------------------------------------------------------------------

class SystemStatus(BaseModel):
    ok: bool
    llm_ready: bool
    kb_ready: bool
    ocr_ready: bool
    document_count: int
