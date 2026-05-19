from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from ..deps import get_service
from ..schemas import ConversationCreate, ConversationOut
from ta_assistant.chat_service import ChatService

router = APIRouter(prefix="/conversations", tags=["conversations"])


def _conv_out(conv) -> ConversationOut:
    return ConversationOut(
        id=conv.id,
        title=conv.title,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


@router.get("", response_model=list[ConversationOut])
def list_conversations(service: ChatService = Depends(get_service)):
    """列出所有对话，按更新时间倒序。"""
    return [_conv_out(c) for c in service.list_conversations()]


@router.post("", response_model=ConversationOut, status_code=201)
def create_conversation(
    body: ConversationCreate,
    service: ChatService = Depends(get_service),
):
    """创建新对话，返回对话信息。"""
    conv_id = service.create_conversation(title=body.title)
    conv = service.get_conversation(conv_id)
    if conv is None:
        raise HTTPException(status_code=500, detail="创建对话后无法查询到该对话")
    return _conv_out(conv)


@router.get("/{conv_id}", response_model=ConversationOut)
def get_conversation(
    conv_id: str,
    service: ChatService = Depends(get_service),
):
    """获取单个对话信息。"""
    conv = service.get_conversation(conv_id)
    if conv is None:
        raise HTTPException(status_code=404, detail=f"对话 {conv_id} 不存在")
    return _conv_out(conv)


@router.delete("/{conv_id}")
def delete_conversation(
    conv_id: str,
    service: ChatService = Depends(get_service),
):
    """删除对话及其所有消息。"""
    service.delete_conversation(conv_id)
    return {"ok": True}


@router.patch("/{conv_id}", response_model=ConversationOut)
def rename_conversation(
    conv_id: str,
    body: ConversationCreate,
    service: ChatService = Depends(get_service),
):
    """重命名对话。"""
    service.rename_conversation(conv_id, body.title)
    conv = service.get_conversation(conv_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="对话不存在")
    return _conv_out(conv)
