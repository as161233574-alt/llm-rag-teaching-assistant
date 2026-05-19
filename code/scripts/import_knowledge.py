"""批量导入知识库文件。

用法：
    cd D:\\biyeshej\\biye
    python code/scripts/import_knowledge.py D:\\pac\\output\\categories

支持导入 .md / .txt / .rst / .pdf 文件，自动递归扫描子目录。
导入前会检查同名文档是否已存在（按 source_uri 去重），已存在则跳过。
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from ta_assistant.db import connect
from ta_assistant.document_processing import DocumentProcessor
from ta_assistant.embeddings import LocalTextEmbedder
from ta_assistant.knowledge_base import KnowledgeBaseService
from ta_assistant.paths import DB_PATH, INDEX_DIR
from ta_assistant.repository import Repository
from ta_assistant.retrieval import Bm25ChunkIndex
from ta_assistant.vector_store import FaissChunkIndex

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
_logger = logging.getLogger(__name__)

_SUPPORTED_SUFFIXES = {".md", ".txt", ".rst", ".pdf"}


def _collect_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in _SUPPORTED_SUFFIXES:
            files.append(path)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description="批量导入知识库文件")
    parser.add_argument("source_dir", help="要导入的文件或目录路径")
    parser.add_argument("--pattern", default="*.md", help="文件匹配模式（默认 *.md）")
    parser.add_argument("--chunk-size", type=int, default=900, help="分块大小（字符数，默认 900）")
    parser.add_argument("--chunk-overlap", type=int, default=180, help="分块重叠（字符数，默认 180）")
    parser.add_argument("--dry-run", action="store_true", help="只列出文件，不实际导入")
    args = parser.parse_args()

    source = Path(args.source_dir)
    if not source.exists():
        _logger.error("路径不存在: %s", source)
        return 1

    if source.is_file():
        files = [source]
    else:
        files = _collect_files(source)

    if not files:
        _logger.warning("未找到可导入的文件（支持 %s）", ", ".join(sorted(_SUPPORTED_SUFFIXES)))
        return 1

    _logger.info("找到 %d 个文件待导入：", len(files))
    total_bytes = 0
    for f in files:
        size = f.stat().st_size
        total_bytes += size
        _logger.info("  %s (%.1f KB)", f.name, size / 1024)
    _logger.info("总计 %.1f MB", total_bytes / 1024 / 1024)

    if args.dry_run:
        _logger.info("[dry-run] 仅列出文件，未执行导入。")
        return 0

    _logger.info("初始化服务...")
    conn = connect(DB_PATH)
    repo = Repository(conn)
    embedder = LocalTextEmbedder()
    processor = DocumentProcessor(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    kb = KnowledgeBaseService(
        repo,
        embedder=embedder,
        vector_store=FaissChunkIndex(INDEX_DIR),
        processor=processor,
        ocr_engine=None,
        lexical_index=Bm25ChunkIndex(),
    )

    existing_uris = {doc.source_uri for doc in kb.list_documents()}
    to_import: list[Path] = []
    for f in files:
        uri = str(f.resolve())
        if uri in existing_uris:
            _logger.info("  跳过（已存在）: %s", f.name)
        else:
            to_import.append(f)

    if not to_import:
        _logger.info("所有文件均已导入，无需重复操作。")
        repo.close()
        return 0

    _logger.info("开始导入 %d 个文件...", len(to_import))
    start = time.perf_counter()
    docs = kb.ingest_files(to_import)
    elapsed = time.perf_counter() - start

    _logger.info("导入完成！")
    _logger.info("  成功: %d / %d 个文件", len(docs), len(to_import))
    _logger.info("  耗时: %.1f 秒", elapsed)
    for doc in docs:
        chunk_count = len(repo.list_chunks_for_document(doc.id))
        _logger.info("  📄 %s → %d 个分块", doc.title, chunk_count)

    total_chunks = len(repo.list_all_chunks())
    _logger.info("  知识库总分块数: %d", total_chunks)

    repo.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
