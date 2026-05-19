from __future__ import annotations

from fastapi import APIRouter, Depends

from ..deps import get_service
from ..schemas import SystemStatus
from ta_assistant.chat_service import ChatService

router = APIRouter(prefix="/system", tags=["system"])


@router.get("/status", response_model=SystemStatus)
def get_status(service: ChatService = Depends(get_service)):
    """返回各组件就绪状态及文档数量。"""
    s = service.get_status()
    return SystemStatus(**s)


@router.get("/stats")
def get_stats(service: ChatService = Depends(get_service)):
    """返回对话数、文档数、消息总数等统计数据。"""
    return service.get_stats()


@router.post("/cache/clear")
def clear_cache(service: ChatService = Depends(get_service)):
    """清空查询缓存（Redis + 内存 LRU）。"""
    service.clear_cache()
    return {"ok": True}
