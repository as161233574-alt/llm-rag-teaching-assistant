from __future__ import annotations

import torch


def resolve_device_and_dtype(min_free_gb: float = 1.0) -> tuple[str, torch.dtype]:
    """返回推荐的 (device, dtype)。

    只有当 CUDA 可用且空闲显存超过 min_free_gb 时才使用 GPU，
    否则回退 CPU（float32）。这样多个大模型可以按需各自判断，
    避免同时抢占显存而 OOM。
    """
    if not torch.cuda.is_available():
        return "cpu", torch.float32
    free_bytes = torch.cuda.mem_get_info()[0]
    free_gb = free_bytes / 1024 ** 3
    if free_gb < min_free_gb:
        return "cpu", torch.float32
    return "cuda", torch.bfloat16


def release_cuda_cache() -> None:
    """释放 CUDA 显存碎片缓存（不卸载模型权重）。"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()