from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from PIL import ImageEnhance

from .minimax_client import MiniMaxVision as VisionClient
from .paths import MODELS_DIR, TESSERACT_CMD as _TESSERACT_CMD, TESSDATA_DIR as _TESSDATA_DIR
from .torch_utils import release_cuda_cache, resolve_device_and_dtype


@dataclass(frozen=True)
class OcrParams:
    task: str = "ocr"  # 'ocr' | 'table' | 'chart' | 'formula'
    max_new_tokens: int = 1024


def _strip_chat_template(raw: str) -> str:
    """去除 PaddleOCR-VL batch_decode 输出中的对话模板前缀。

    模型原始输出格式可能为（大小写不固定）：
        user\nOCR:\nassistant\n<实际识别文字>
        User: OCR:\nAssistant: <实际识别文字>
    此函数大小写不敏感地提取最后一个 'assistant' 标记之后的实际内容。
    若找不到标记则原样返回，保证安全降级。
    """
    raw = raw.strip()
    if not raw:
        return ""
    lower = raw.lower()
    idx = lower.rfind("assistant")
    if idx >= 0:
        # 跳过 "assistant" 本身以及紧随其后的冒号、空白
        after = raw[idx + len("assistant"):]
        cleaned = after.lstrip(": \n\r\t")
        return cleaned if cleaned else raw
    return raw


def _load_transformer_classes():
    """Patch missing symbols in transformers that PaddleOCR-VL remote code depends on."""
    import transformers.cache_utils as cache_utils
    import transformers.modeling_rope_utils as rope_utils
    import transformers.utils.generic as generic_utils
    import torch.nn as nn
    from transformers import AutoModelForCausalLM, AutoProcessor

    # PaddleOCR-VL remote code still imports this legacy cache type.
    if not hasattr(cache_utils, "SlidingWindowCache"):
        cache_utils.SlidingWindowCache = cache_utils.StaticCache
    if not hasattr(generic_utils, "check_model_inputs"):
        generic_utils.check_model_inputs = lambda fn: fn
    if "default" not in rope_utils.ROPE_INIT_FUNCTIONS:
        def _default_rope_init(config, device=None, seq_len=None, **kwargs):
            del seq_len, kwargs
            head_dim = getattr(config, "head_dim", None)
            if head_dim is None:
                head_dim = getattr(config, "hidden_size") // getattr(config, "num_attention_heads")
            partial_rotary_factor = getattr(config, "partial_rotary_factor", None)
            dim = int(head_dim * partial_rotary_factor) if partial_rotary_factor else int(head_dim)
            base = float(getattr(config, "rope_theta", 10000.0))
            inv_freq = 1.0 / (
                base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim)
            )
            return inv_freq, 1.0

        rope_utils.ROPE_INIT_FUNCTIONS["default"] = _default_rope_init
    if not hasattr(nn.Module, "compute_default_rope_parameters"):
        def _compute_default_rope_parameters(self, config=None, device=None, seq_len=None, **kwargs):
            cfg = config or getattr(self, "config", None)
            if cfg is None:
                raise AttributeError("compute_default_rope_parameters requires a config")
            return rope_utils.ROPE_INIT_FUNCTIONS["default"](cfg, device=device, seq_len=seq_len, **kwargs)

        nn.Module.compute_default_rope_parameters = _compute_default_rope_parameters

    return AutoModelForCausalLM, AutoProcessor


class PaddleOcrVl:
    """基于本地 PaddleOCR-VL 模型的 OCR 识别（需 GPU + ~6 GB 显存）。

    模型从 MODELS_DIR / "PaddleOCR-VL" 加载，使用 bfloat16 在 GPU 运行。
    若显存不足则自动回退到 MiniMaxVision API。
    """

    def __init__(self, model_dir: Path | None = None):
        if model_dir is None:
            model_dir = MODELS_DIR / "PaddleOCR-VL"
        self._model_dir = str(model_dir)
        self._model = None
        self._processor = None

    def _ensure_loaded(self) -> None:
        """Lazy-load model and processor on first use."""
        if self._model is not None and self._processor is not None:
            return

        # Validate model_dir is within MODELS_DIR (only for real paths, allow fake paths in tests)
        resolved = Path(self._model_dir).resolve()
        allowed = MODELS_DIR.resolve()
        if resolved.exists() and not str(resolved).startswith(str(allowed)):
            raise ValueError(f"model_dir 超出允许范围: {resolved}")

        release_cuda_cache()
        auto_model_cls, auto_processor_cls = _load_transformer_classes()

        # PaddleOCR-VL ~3B params, bfloat16 ≈ 6 GB; require at least 5 GB free
        device, dtype = resolve_device_and_dtype(min_free_gb=5.0)

        self._model = (
            auto_model_cls.from_pretrained(self._model_dir, trust_remote_code=True, torch_dtype=dtype)
            .to(device)
            .eval()
        )
        self._processor = auto_processor_cls.from_pretrained(self._model_dir, trust_remote_code=True)

    def ocr(self, image: Image.Image, params: OcrParams | None = None) -> str:
        self._ensure_loaded()
        if self._model is None or self._processor is None:
            raise RuntimeError("OCR model failed to load")

        params = params or OcrParams()
        prompts = {
            "ocr": "请识别图片中的所有文字，保持原有格式和换行，选项之间请换行分隔：",
            "table": "Table Recognition:",
            "formula": "Formula Recognition:",
            "chart": "Chart Recognition:",
        }
        prompt = prompts.get(params.task, prompts["ocr"])

        image = image.convert("RGB")
        # 预处理：等比缩小超大图，避免显存OOM且提升识别稳定性
        max_side = 2048
        w, h = image.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            image = image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        # 轻度对比度增强，提升截图文字清晰度
        image = ImageEnhance.Contrast(image).enhance(1.3)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self._model.device)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=int(params.max_new_tokens),
                repetition_penalty=1.3,
                no_repeat_ngram_size=8,
            )
        text = self._processor.batch_decode(outputs, skip_special_tokens=True)[0]
        return _strip_chat_template(text)


class TesseractOcr:
    """基于 Tesseract 的截图文字识别，适合题目截图、UI截图等场景。

    优先使用中文+英文混合识别（chi_sim+eng），若中文包不存在则退回纯英文。
    """

    def __init__(self, tesseract_cmd: str = _TESSERACT_CMD, tessdata_dir: str = _TESSDATA_DIR):
        self._cmd = tesseract_cmd
        self._tessdata_dir = tessdata_dir
        self._lang: str | None = None  # 懒初始化，首次 ocr() 时确定

    def _get_lang(self) -> str:
        if self._lang is not None:
            return self._lang
        chi_path = Path(self._tessdata_dir) / "chi_sim.traineddata"
        self._lang = "chi_sim+eng" if chi_path.exists() else "eng"
        return self._lang

    def ocr(self, image: Image.Image, params: OcrParams | None = None) -> str:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = self._cmd

        image = image.convert("RGB")
        # 预处理：缩放到合适分辨率（Tesseract 对 150-300 DPI 效果最好）
        w, h = image.size
        if max(w, h) < 1000:
            scale = 1000 / max(w, h)
            image = image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        elif max(w, h) > 3000:
            scale = 3000 / max(w, h)
            image = image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

        image = ImageEnhance.Contrast(image).enhance(1.5)

        lang = self._get_lang()
        # 用环境变量传 tessdata 路径，避免路径含空格时引号解析问题
        import os
        env_backup = os.environ.get("TESSDATA_PREFIX")
        os.environ["TESSDATA_PREFIX"] = self._tessdata_dir
        try:
            text = pytesseract.image_to_string(image, lang=lang, config="--psm 6")
        finally:
            if env_backup is None:
                os.environ.pop("TESSDATA_PREFIX", None)
            else:
                os.environ["TESSDATA_PREFIX"] = env_backup
        return _fix_chinese_spaces(text.strip())


def _fix_chinese_spaces(text: str) -> str:
    """去除 Tesseract 中文识别结果中汉字之间多余的空格。"""
    import re
    # 两个汉字之间的空格去掉
    text = re.sub(r'([一-鿿])\s+([一-鿿])', r'\1\2', text)
    # 汉字与常见标点之间的空格去掉
    text = re.sub(r'([一-鿿])\s+([，。！？、：；])', r'\1\2', text)
    text = re.sub(r'([，。！？、：；])\s+([一-鿿])', r'\1\2', text)
    return text


class MiniMaxVision:
    """基于 MiniMax Vision API 的 OCR 识别（无 GPU 时的备选方案）。"""

    def __init__(self, model_dir: Path | None = None):
        self._client = VisionClient()

    def ocr(self, image: Image.Image, params: OcrParams | None = None) -> str:
        params = params or OcrParams()

        prompts = {
            "ocr": "请识别图片中的所有文字，保持原有格式和换行，选项之间请换行分隔：",
            "table": "Table Recognition:",
            "formula": "Formula Recognition:",
            "chart": "Chart Recognition:",
        }
        prompt = prompts.get(params.task, prompts["ocr"])

        image = image.convert("RGB")
        # 预处理：等比缩小超大图
        max_side = 2048
        w, h = image.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            image = image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

        # Convert PIL Image to base64
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        img_bytes = buffered.getvalue()
        img_base64 = base64.b64encode(img_bytes).decode("utf-8")

        return self._client.chat(img_base64, prompt)