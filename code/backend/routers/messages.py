from __future__ import annotations

import asyncio
import json
import queue
import re
import tempfile
import threading
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from ..deps import get_service
from ..schemas import MessageOut, SourceOut
from ta_assistant.chat_service import ChatService, ReplyOptions
from ta_assistant.llm import GenerateParams

_ALLOWED_IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
_MAX_IMG_SIZE = 20 * 1024 * 1024  # 20 MB

# 图片文件魔数签名
_IMG_MAGIC_SIGNATURES: dict[str, list[bytes]] = {
    ".png":  [b"\x89PNG"],
    ".jpg":  [b"\xff\xd8\xff"],
    ".jpeg": [b"\xff\xd8\xff"],
    ".bmp":  [b"BM"],
    ".webp": [b"RIFF"],
}


def _verify_img_magic(content: bytes, ext: str) -> bool:
    """验证图片内容的魔数签名是否与扩展名匹配。"""
    sigs = _IMG_MAGIC_SIGNATURES.get(ext)
    if not sigs:
        return True
    return any(content.startswith(sig) for sig in sigs)


def _safe_img_filename(raw: str | None, index: int) -> str:
    if not raw:
        return f"image_{index}.jpg"
    name = Path(raw).name
    name = re.sub(r"[^\w\-. ]", "_", name, flags=re.UNICODE)
    return name[:128] or f"image_{index}.jpg"


router = APIRouter(tags=["messages"])


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _msg_out(msg) -> MessageOut:
    return MessageOut(
        id=msg.id,
        conversation_id=msg.conversation_id,
        role=msg.role,
        content=msg.content,
        created_at=msg.created_at,
    )


def _src_out(src) -> SourceOut:
    return SourceOut(
        id=src.id,
        citation_label=src.citation_label,
        source_type=src.source_type,
        url=src.url,
        title=src.title,
        snippet=getattr(src, "snippet", None),
        score=src.score,
    )


# ---------------------------------------------------------------------------
# GET /api/conversations/{conv_id}/messages
# ---------------------------------------------------------------------------

@router.get("/conversations/{conv_id}/messages", response_model=list[MessageOut])
def list_messages(
    conv_id: str,
    service: ChatService = Depends(get_service),
):
    """获取指定对话的所有消息，按时间正序。"""
    try:
        msgs = service.load_messages(conv_id)
        return [_msg_out(m) for m in msgs]
    except Exception:
        raise HTTPException(status_code=500, detail="获取消息失败，请稍后重试")


# ---------------------------------------------------------------------------
# GET /api/messages/{msg_id}/sources
# ---------------------------------------------------------------------------

@router.get("/messages/{msg_id}/sources", response_model=list[SourceOut])
def list_sources(
    msg_id: str,
    service: ChatService = Depends(get_service),
):
    """获取某条消息关联的知识来源。"""
    try:
        srcs = service.list_sources_for_message(msg_id)
        return [_src_out(s) for s in srcs]
    except Exception:
        raise HTTPException(status_code=500, detail="获取来源失败，请稍后重试")


# ---------------------------------------------------------------------------
# POST /api/conversations/{conv_id}/chat  — SSE 流式聊天
# ---------------------------------------------------------------------------

@router.post("/conversations/{conv_id}/chat")
async def chat_stream(
    conv_id: str,
    # 文本及 OCR 开关
    text: str = Form(""),
    run_ocr: bool = Form(False),
    # ReplyOptions 字段
    response_mode: str = Form("answer"),
    context_limit: int = Form(20),
    retrieval_top_k: int = Form(4),
    retrieval_score_threshold: float = Form(0.25),
    retrieval_strategy: str = Form("hybrid"),
    rewrite_followup_queries: bool = Form(True),
    enable_web_search: bool = Form(True),
    web_max_results: int = Form(5),
    web_fallback_min_score: float = Form(0.6),
    enable_react: bool = Form(True),
    mmr_diversity: float = Form(0.5),
    # GenerateParams 字段
    max_new_tokens: int = Form(1024),
    temperature: float = Form(0.7),
    top_p: float = Form(0.9),
    # 可选图片
    images: list[UploadFile] = File(default=[]),
    service: ChatService = Depends(get_service),
):
    """
    SSE 流式聊天端点。

    客户端接收格式：
      data: {"type": "chunk",   "text": "..."}
      data: {"type": "done",    "message_id": "..."}
      data: {"type": "error",   "message": "..."}
    """
    options = ReplyOptions(
        response_mode=response_mode,
        context_limit=context_limit,
        retrieval_top_k=retrieval_top_k,
        retrieval_score_threshold=retrieval_score_threshold,
        retrieval_strategy=retrieval_strategy,
        rewrite_followup_queries=rewrite_followup_queries,
        enable_web_search=enable_web_search,
        web_max_results=web_max_results,
        web_fallback_min_score=web_fallback_min_score,
        enable_react=enable_react,
        mmr_diversity=mmr_diversity,
    )
    params = GenerateParams(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
    )

    # 将上传的图片保存到临时目录
    tmp_dir = tempfile.mkdtemp(prefix="ta_chat_imgs_")
    tmp_paths: list[Path] = []
    try:
        for i, upload in enumerate(images or []):
            if not upload.filename:
                continue
            safe_name = _safe_img_filename(upload.filename, i)
            ext = Path(safe_name).suffix.lower()
            if ext not in _ALLOWED_IMG_EXT:
                raise HTTPException(status_code=400, detail=f"不支持的图片格式：{ext}")
            content_bytes = await upload.read()
            if len(content_bytes) > _MAX_IMG_SIZE:
                raise HTTPException(status_code=400, detail=f"图片 {safe_name} 超过 20 MB 限制")
            if not _verify_img_magic(content_bytes, ext):
                raise HTTPException(status_code=400, detail=f"图片 {safe_name} 内容与扩展名 {ext} 不匹配")
            dest = Path(tmp_dir) / safe_name
            dest.write_bytes(content_bytes)
            tmp_paths.append(dest)
    except HTTPException:
        # 验证失败时清理已写入的临时文件，再向上抛出
        for p in tmp_paths:
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
        try:
            Path(tmp_dir).rmdir()
        except Exception:
            pass
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="图片处理失败，请稍后重试")

    result_queue: queue.Queue = queue.Queue()

    def _run_in_thread() -> None:
        """在线程中执行同步的 send_user_message + stream_assistant_reply。"""
        try:
            service.send_user_message(
                conversation_id=conv_id,
                text=text,
                image_paths=tmp_paths if tmp_paths else None,
                run_ocr=run_ocr,
            )
            for piece in service.stream_assistant_reply(
                conversation_id=conv_id,
                options=options,
                params=params,
            ):
                result_queue.put(("chunk", piece))
            # stream_assistant_reply 的 finally 块已保存 assistant 消息和 sources
            # 此处查询最新 assistant 消息及其 sources，随 done 事件一并推送给前端
            msgs = service.load_messages(conv_id)
            assistant_msg = next((m for m in reversed(msgs) if m.role == "assistant"), None)
            assistant_msg_id = assistant_msg.id if assistant_msg else None
            sources = []
            if assistant_msg_id:
                raw_sources = service.list_sources_for_message(assistant_msg_id)
                sources = [
                    {
                        "citation_label": s.citation_label,
                        "source_type": s.source_type,
                        "title": s.title,
                        "url": getattr(s, "url", None),
                        "snippet": getattr(s, "snippet", None),
                        "score": s.score,
                    }
                    for s in raw_sources
                ]
            result_queue.put(("done", {"message_id": assistant_msg_id, "sources": sources}))
        except Exception as exc:
            result_queue.put(("error", str(exc)))
        finally:
            # 清理临时图片文件
            for p in tmp_paths:
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass
            try:
                Path(tmp_dir).rmdir()
            except Exception:
                pass

    thread = threading.Thread(target=_run_in_thread, daemon=True)
    thread.start()

    # SSE 生成器总超时：600 秒（10 分钟）足以覆盖最长推理
    _SSE_TIMEOUT = 600.0

    async def _generate():
        deadline = asyncio.get_event_loop().time() + _SSE_TIMEOUT
        while True:
            if asyncio.get_event_loop().time() > deadline:
                payload = json.dumps({"type": "error", "message": "推理超时，请缩短问题或减少 max_new_tokens"}, ensure_ascii=False)
                yield f"data: {payload}\n\n"
                break
            # 非阻塞方式轮询队列，避免阻塞事件循环
            try:
                item = result_queue.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.02)
                continue

            kind, value = item
            if kind == "chunk":
                payload = json.dumps({"type": "chunk", "text": value}, ensure_ascii=False)
                yield f"data: {payload}\n\n"
            elif kind == "done":
                payload = json.dumps({"type": "done", **value}, ensure_ascii=False)
                yield f"data: {payload}\n\n"
                break
            elif kind == "error":
                payload = json.dumps({"type": "error", "message": value}, ensure_ascii=False)
                yield f"data: {payload}\n\n"
                break

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
