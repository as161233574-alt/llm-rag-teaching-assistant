from __future__ import annotations

import os
from pathlib import Path

# 支持通过环境变量覆盖项目根目录（适配打包部署）
PROJECT_ROOT = Path(os.environ.get("TA_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
CODE_DIR = PROJECT_ROOT / "code"
MODELS_DIR = PROJECT_ROOT / "models"
DB_PATH = PROJECT_ROOT / "assistant.sqlite3"
DATA_DIR = PROJECT_ROOT / "data"
INDEX_DIR = DATA_DIR / "faiss"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
BENCHMARK_DIR = EXPERIMENTS_DIR / "benchmark"
RESULTS_DIR = EXPERIMENTS_DIR / "results"

# Tesseract 路径（优先从环境变量读取，方便多机部署）
_TESSERACT_DEFAULT = str(PROJECT_ROOT / "models" / "tesseract" / "tesseract.exe")
_tesseract_fallback = str(PROJECT_ROOT / "ocr" / "tesseract.exe")
if not Path(_TESSERACT_DEFAULT).exists() and Path(_tesseract_fallback).exists():
    _TESSERACT_DEFAULT = _tesseract_fallback
TESSERACT_CMD: str = os.environ.get("TESSERACT_CMD", _TESSERACT_DEFAULT)
TESSDATA_DIR: str = os.environ.get(
    "TESSDATA_DIR", str(PROJECT_ROOT / "models" / "tesseract" / "tessdata")
)
