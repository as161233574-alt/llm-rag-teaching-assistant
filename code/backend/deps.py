from __future__ import annotations

from fastapi import Request

from ta_assistant.chat_service import ChatService


def get_service(request: Request) -> ChatService:
    """从 app.state 中提取已初始化的 ChatService 实例。"""
    return request.app.state.service
