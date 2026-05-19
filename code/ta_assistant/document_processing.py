from __future__ import annotations

import logging
import mimetypes
import re
import shutil
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from pypdf import PdfReader

_logger = logging.getLogger(__name__)


_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
_TEXT_SUFFIXES = {".txt", ".md", ".rst"}


@dataclass(frozen=True)
class ExtractedChunk:
    content: str
    metadata: dict
    token_count: int


@dataclass(frozen=True)
class ExtractedDocument:
    title: str
    source_type: str
    mime_type: str | None
    content_text: str
    chunks: list[ExtractedChunk]
    metadata: dict


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _token_count(text: str) -> int:
    """估算 token 数：CJK 字符逐字计，其余按空格分词（避免中文零计数）。"""
    cjk_count = sum(
        1 for ch in text if unicodedata.category(ch).startswith("Lo")
    )
    latin_words = len(text.split())
    return max(1, cjk_count + latin_words)


class DocumentProcessor:
    def __init__(self, *, chunk_size: int = 900, chunk_overlap: int = 180):
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    def build_chunks(self, text: str, *, base_metadata: dict | None = None) -> list[ExtractedChunk]:
        base_metadata = dict(base_metadata or {})
        normalized = _normalize_text(text)
        if not normalized:
            return []

        paragraphs = [part.strip() for part in re.split(r"\n{2,}", normalized) if part.strip()]
        chunks: list[str] = []
        current = ""
        for para in paragraphs:
            proposed = para if not current else f"{current}\n\n{para}"
            if len(proposed) <= self._chunk_size or not current:
                current = proposed
                continue
            chunks.append(current)
            overlap_tail = current[-self._chunk_overlap :] if self._chunk_overlap > 0 else ""
            current = f"{overlap_tail}\n\n{para}".strip()
        if current:
            chunks.append(current)

        return [
            ExtractedChunk(
                content=chunk,
                metadata={**base_metadata, "char_length": len(chunk)},
                token_count=_token_count(chunk),
            )
            for chunk in chunks
        ]

    def extract_from_path(self, path: Path, *, ocr_engine=None) -> ExtractedDocument:
        suffix = path.suffix.lower()
        mime_type = mimetypes.guess_type(path.name)[0]
        if suffix == ".pdf":
            return self._extract_pdf(path, ocr_engine=ocr_engine)
        if suffix in _IMAGE_SUFFIXES:
            return self._extract_image(path, ocr_engine=ocr_engine)
        if suffix in _TEXT_SUFFIXES:
            return self._extract_text_file(path, source_type="text", mime_type=mime_type or "text/plain")
        raise ValueError(f"unsupported document type: {path.suffix}")

    def _extract_text_file(self, path: Path, *, source_type: str, mime_type: str) -> ExtractedDocument:
        text = _normalize_text(path.read_text(encoding="utf-8", errors="ignore"))
        chunks = self.build_chunks(text, base_metadata={"filename": path.name})
        return ExtractedDocument(
            title=path.stem,
            source_type=source_type,
            mime_type=mime_type,
            content_text=text,
            chunks=chunks,
            metadata={"filename": path.name},
        )

    def _extract_image(self, path: Path, *, ocr_engine=None) -> ExtractedDocument:
        if ocr_engine is None:
            raise RuntimeError("OCR model is not available for image ingestion")

        with Image.open(path) as im:
            width, height = im.size
            text = _normalize_text(ocr_engine.ocr(im.convert("RGB")))

        if not text:
            text = f"(图片: {path.name}，OCR 未识别到文字内容)"

        chunks = self.build_chunks(text, base_metadata={"filename": path.name, "page": 1})
        return ExtractedDocument(
            title=path.stem,
            source_type="image",
            mime_type=mimetypes.guess_type(path.name)[0] or "image/*",
            content_text=text,
            chunks=chunks,
            metadata={"filename": path.name, "width": width, "height": height},
        )

    def _extract_pdf(self, path: Path, *, ocr_engine=None) -> ExtractedDocument:
        reader = PdfReader(str(path))
        page_texts: list[str] = []
        chunk_rows: list[ExtractedChunk] = []
        ocr_pages: list[int] = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = _normalize_text(page.extract_text() or "")
            if len(text) < 20 and ocr_engine is not None:
                try:
                    ocr_text = _normalize_text(self._ocr_pdf_page(path, page_number, ocr_engine))
                except Exception:
                    _logger.warning(
                        "OCR 失败：%s 第 %d 页，回退为空文本",
                        path.name,
                        page_number,
                        exc_info=True,
                    )
                    ocr_text = ""
                if ocr_text:
                    text = ocr_text
                    ocr_pages.append(page_number)
            if text:
                page_texts.append(text)
                chunk_rows.extend(
                    self.build_chunks(
                        text,
                        base_metadata={"filename": path.name, "page": page_number},
                    )
                )

        content_text = _normalize_text("\n\n".join(page_texts))
        return ExtractedDocument(
            title=path.stem,
            source_type="pdf",
            mime_type="application/pdf",
            content_text=content_text,
            chunks=chunk_rows,
            metadata={"filename": path.name, "pages": len(reader.pages), "ocr_pages": ocr_pages},
        )

    def _ocr_pdf_page(self, path: Path, page_number: int, ocr_engine) -> str:
        if not path.is_file() or path.suffix.lower() != ".pdf":
            raise ValueError(f"期望 PDF 文件，实际: {path}")
        if shutil.which("pdftoppm") is None:
            _logger.warning("pdftoppm not found, PDF OCR will not work")
            return ""

        with tempfile.TemporaryDirectory() as temp_dir:
            prefix = Path(temp_dir) / f"page_{page_number}"
            subprocess.run(
                [
                    "pdftoppm",
                    "-f",
                    str(page_number),
                    "-l",
                    str(page_number),
                    "-png",
                    str(path),
                    str(prefix),
                ],
                check=True,
                capture_output=True,
                timeout=60,
            )
            image_path = Path(f"{prefix}-1.png")
            if not image_path.exists():
                return ""
            with Image.open(image_path) as im:
                return str(ocr_engine.ocr(im.convert("RGB")))
