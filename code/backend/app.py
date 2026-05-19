from __future__ import annotations

import logging
import pathlib
import sys
from contextlib import asynccontextmanager

# ---------------------------------------------------------------------------
# 运行环境准备 — 必须在所有业务导入之前完成
# ---------------------------------------------------------------------------
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# 加载 .env 文件（项目根目录）
from pathlib import Path as _P
_env_file = _P(__file__).resolve().parents[2] / ".env"
if _env_file.exists():
    with open(_env_file) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _key, _val = _line.split("=", 1)
                os.environ.setdefault(_key.strip(), _val.strip())

# 将 /d/biyeshej/biye/code 插入 sys.path，使 ta_assistant 包可导入
_CODE_DIR = pathlib.Path(__file__).resolve().parents[1]  # code/
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

# ---------------------------------------------------------------------------
# 业务模块导入
# ---------------------------------------------------------------------------
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ta_assistant.paths import DB_PATH, INDEX_DIR, MODELS_DIR, TESSERACT_CMD
from ta_assistant.db import connect
from ta_assistant.repository import Repository
from ta_assistant.llm import MiniMaxChat
from ta_assistant.ocr import TesseractOcr, PaddleOcrVl, MiniMaxVision
from ta_assistant.embeddings import LocalTextEmbedder
from ta_assistant.vector_store import FaissChunkIndex
from ta_assistant.document_processing import DocumentProcessor
from ta_assistant.knowledge_base import KnowledgeBaseService
from ta_assistant.retrieval import Bm25ChunkIndex
from ta_assistant.cache import CacheManager
from ta_assistant.web_search import DdgsWebSearch
from ta_assistant.chat_service import ChatService, AppModels

from .routers import conversations, documents, knowledge, messages, system

_logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


# ---------------------------------------------------------------------------
# Lifespan — 初始化 & 清理
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """在应用启动时初始化所有服务，在关闭时清理资源。"""
    _logger.info("正在初始化 TA Assistant 后端服务...")

    tesseract_exe = pathlib.Path(TESSERACT_CMD)
    ocr_dir = MODELS_DIR / "PaddleOCR-VL"
    embed_dir = MODELS_DIR / "bge-small-zh-v1.5"

    # 数据库连接
    conn = connect(DB_PATH)
    repo = Repository(conn)

    # API key
    api_key = os.environ.get("MINIMAX_API_KEY", "")

    # LLM：仅使用 MiniMax API
    if api_key:
        _logger.info("加载 MiniMax Chat LLM")
        llm = MiniMaxChat(api_key=api_key)
    else:
        _logger.warning("未配置 MINIMAX_API_KEY，LLM 功能将不可用")
        llm = None

    # OCR：优先 Tesseract > PaddleOCR-VL > MiniMaxVision
    if tesseract_exe.exists():
        _logger.info("使用 Tesseract OCR")
        ocr = TesseractOcr()
    elif ocr_dir.exists():
        _logger.info("使用 PaddleOCR-VL")
        ocr = PaddleOcrVl(ocr_dir)
    elif api_key:
        _logger.info("使用 MiniMax Vision OCR")
        ocr = MiniMaxVision(api_key=api_key)
    else:
        _logger.warning("未找到 OCR 引擎，OCR 功能将不可用")
        ocr = None

    # 嵌入模型：本地 bge-small-zh
    if embed_dir.exists():
        _logger.info("加载本地嵌入模型: %s", embed_dir)
        embedder = LocalTextEmbedder(embed_dir)
    else:
        _logger.warning("嵌入模型目录不存在，知识库功能将不可用: %s", embed_dir)
        embedder = None

    # 知识库
    if embedder is not None:
        _logger.info("初始化知识库服务")
        cache = CacheManager()
        lexical_index = Bm25ChunkIndex()
        kb: KnowledgeBaseService | None = KnowledgeBaseService(
            repo,
            embedder=embedder,
            vector_store=FaissChunkIndex(INDEX_DIR),
            processor=DocumentProcessor(),
            ocr_engine=ocr,
            lexical_index=lexical_index,
            cache=cache,
        )
        _logger.info("重建知识库索引...")
        kb.rebuild_index()
        _logger.info("知识库索引重建完成，共 %d 个 chunks", len(kb.list_documents()))
    else:
        kb = None

    # ChatService
    service = ChatService(
        repo,
        AppModels(llm=llm, ocr=ocr, embedder=embedder),
        knowledge_base=kb,
        web_search=DdgsWebSearch(allowed_domains=(
        "juejin.cn", "csdn.net", "github.com", "stackoverflow.com",
        "cnblogs.com", "segmentfault.com", "zhihu.com", "bilibili.com",
        "cloud.google.com", "docs.python.org", "realpython.com", "fastapi.tiangolo.com",
    )),
    )

    app.state.service = service
    _logger.info("所有服务初始化完成，API 服务就绪")

    yield  # 应用运行期间

    # 关闭时清理
    _logger.info("关闭 TA Assistant 后端服务...")
    try:
        repo.close()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# FastAPI 应用实例
# ---------------------------------------------------------------------------

app = FastAPI(
    title="TA Assistant API",
    description="智能体助教后端 RESTful API（支持 SSE 流式输出）",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def _global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """统一 500 错误处理：记录详细日志，对外只返回通用提示，避免泄漏内部路径/栈信息。"""
    _logger.exception("未处理异常 %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "服务器内部错误，请稍后重试"},
    )

# CORS：从环境变量读取允许来源，本地开发默认只允许 Streamlit 前端
_CORS_ORIGINS = [
    o.strip()
    for o in os.environ.get("CORS_ORIGINS", "http://localhost:5173,http://localhost:5174,http://localhost:5175,http://localhost:5176,http://localhost:5177,http://localhost:5178,http://localhost:5179").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "PATCH"],
    allow_headers=["Content-Type", "Authorization"],
)

# ---------------------------------------------------------------------------
# 挂载路由
# ---------------------------------------------------------------------------

app.include_router(conversations.router, prefix="/api")
app.include_router(messages.router,      prefix="/api")
app.include_router(documents.router,     prefix="/api")
app.include_router(knowledge.router,     prefix="/api")
app.include_router(system.router,        prefix="/api")


@app.get("/")
def root():
    return {"status": "ok", "service": "TA Assistant API"}


# ---------------------------------------------------------------------------
# 直接运行入口
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "code.backend.app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )