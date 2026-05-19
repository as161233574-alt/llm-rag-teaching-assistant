from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from ..deps import get_service
from ..schemas import FeedbackRequest, KnowledgeSearchRequest
from ta_assistant.chat_service import ChatService

router = APIRouter(prefix="/knowledge", tags=["knowledge"])


@router.post("/rebuild")
def rebuild_index(service: ChatService = Depends(get_service)):
    """重建知识库向量索引。耗时操作，同步等待完成后返回。"""
    try:
        service.rebuild_knowledge_index()
        return {"ok": True}
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        raise HTTPException(status_code=500, detail="索引重建失败，请稍后重试")


@router.post("/feedback")
def record_feedback(
    body: FeedbackRequest,
    service: ChatService = Depends(get_service),
):
    """记录用户对某个检索结果的正/负反馈，用于调整权重。"""
    try:
        service.record_retrieval_feedback(body.chunk_id, body.positive)
        return {"ok": True}
    except Exception:
        raise HTTPException(status_code=500, detail="反馈记录失败，请稍后重试")


@router.post("/search")
def search_knowledge(
    body: KnowledgeSearchRequest,
    service: ChatService = Depends(get_service),
):
    """对知识库执行语义搜索，返回匹配 chunk 列表。"""
    try:
        kb = service._knowledge_base  # type: ignore[attr-defined]
        if kb is None:
            raise HTTPException(status_code=400, detail="知识库未配置或嵌入模型未加载")

        results = kb.search(
            query=body.query,
            top_k=body.top_k,
            strategy=body.strategy,
        )
        return [
            {
                "document_id": r.document.id,
                "document_title": r.document.title,
                "chunk_id": r.chunk.id,
                "chunk_index": r.chunk.chunk_index,
                "content": r.chunk.content,
                "score": r.score,
                "source_type": r.document.source_type,
            }
            for r in results
        ]
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail="知识库搜索失败，请稍后重试")
