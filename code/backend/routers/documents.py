from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

# 允许的文件扩展名白名单
_ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".rst", ".png", ".jpg", ".jpeg", ".bmp", ".webp"}
# 单文件最大 50 MB
_MAX_FILE_SIZE = 50 * 1024 * 1024

# 文件魔数签名（用于验证文件内容与扩展名一致）
_MAGIC_SIGNATURES: dict[str, list[bytes]] = {
    ".pdf":  [b"%PDF"],
    ".png":  [b"\x89PNG"],
    ".jpg":  [b"\xff\xd8\xff"],
    ".jpeg": [b"\xff\xd8\xff"],
    ".bmp":  [b"BM"],
    ".webp": [b"RIFF"],
}


def _verify_magic(content: bytes, ext: str) -> bool:
    """验证文件内容的魔数签名是否与扩展名匹配。无已知签名的类型直接放行。"""
    sigs = _MAGIC_SIGNATURES.get(ext)
    if not sigs:
        return True
    return any(content.startswith(sig) for sig in sigs)


def _safe_filename(raw: str | None, index: int) -> str:
    """净化上传文件名，防止路径遍历。只取最后一个路径组件，去除危险字符。"""
    if not raw:
        return f"file_{index}.bin"
    name = Path(raw).name  # 只取文件名部分，丢弃所有目录前缀
    name = re.sub(r"[^\w\-. ]", "_", name, flags=re.UNICODE)
    return (name[:128] or f"file_{index}.bin")

from ..deps import get_service
from ..schemas import DocumentOut
from ta_assistant.chat_service import ChatService

router = APIRouter(prefix="/documents", tags=["documents"])


def _doc_out(doc) -> DocumentOut:
    return DocumentOut(
        id=doc.id,
        title=doc.title,
        source_type=doc.source_type,
        status=doc.status,
    )


@router.get("", response_model=list[DocumentOut])
def list_documents(service: ChatService = Depends(get_service)):
    """列出所有已入库的文档。"""
    try:
        docs = service.list_documents()
        return [_doc_out(d) for d in docs]
    except Exception:
        raise HTTPException(status_code=500, detail="获取文档列表失败，请稍后重试")


@router.post("", status_code=200)
async def upload_documents(
    files: list[UploadFile] = File(...),
    service: ChatService = Depends(get_service),
):
    """上传一批文件并入库到知识库。"""
    if not files:
        raise HTTPException(status_code=400, detail="未提供任何文件")

    tmp_dir = tempfile.mkdtemp(prefix="ta_upload_")
    saved_paths: list[Path] = []

    try:
        for i, upload in enumerate(files):
            # 安全净化文件名，防路径遍历
            filename = _safe_filename(upload.filename, i)
            # 校验扩展名白名单
            ext = Path(filename).suffix.lower()
            if ext not in _ALLOWED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"不支持的文件类型：{ext or '(无扩展名)'}，允许：{', '.join(sorted(_ALLOWED_EXTENSIONS))}",
                )
            content = await upload.read()
            # 限制文件大小
            if len(content) > _MAX_FILE_SIZE:
                raise HTTPException(status_code=400, detail=f"文件 {filename} 超过 50 MB 限制")
            # 验证文件魔数（防止扩展名欺骗）
            if not _verify_magic(content, ext):
                raise HTTPException(status_code=400, detail=f"文件 {filename} 内容与扩展名 {ext} 不匹配")
            dest = Path(tmp_dir) / filename
            dest.write_bytes(content)
            saved_paths.append(dest)

        service.ingest_knowledge_files(saved_paths)
        return {"ok": True, "count": len(saved_paths)}

    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=500, detail="文件入库失败，请稍后重试")
    finally:
        # 无论成功失败都清理临时文件
        for p in saved_paths:
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
        try:
            shutil.rmtree(tmp_dir)
        except Exception:
            pass


@router.delete("/{doc_id}")
def delete_document(
    doc_id: str,
    service: ChatService = Depends(get_service),
):
    """从知识库中删除指定文档。"""
    try:
        service.delete_document(doc_id)
        return {"ok": True}
    except Exception:
        raise HTTPException(status_code=500, detail="删除文档失败，请稍后重试")


