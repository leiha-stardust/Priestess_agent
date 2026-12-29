from __future__ import annotations

import zlib
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """零依赖的字符 n-gram 哈希嵌入：给单元测试和离线兜底用。"""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            t = (t or "").strip()
            grams = list(t) + [t[j : j + 2] for j in range(len(t) - 1)]
            for g in grams:
                h = zlib.crc32(g.encode("utf-8")) % self.dim
                out[i, h] += 1.0
            n = float(np.linalg.norm(out[i]))
            if n > 0:
                out[i] /= n
        return out


class BgeSmallZhEmbedder:
    """BAAI/bge-small-zh-v1.5：CLS pooling + L2 normalize，CPU 可跑，懒加载。"""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._tok = None
        self._model = None
        self._torch = None

    def _ensure(self) -> None:
        if self._model is not None:
            return
        import torch  # noqa: F401
        from transformers import AutoModel, AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name).to(self.device).eval()
        self._torch = torch

    def encode(self, texts: list[str]) -> np.ndarray:
        self._ensure()
        torch = self._torch
        inp = self._tok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
        inp = {k: v.to(self.device) for k, v in inp.items()}
        with torch.no_grad():
            out = self._model(**inp)
        v = torch.nn.functional.normalize(out.last_hidden_state[:, 0].float(), dim=-1)
        return v.cpu().numpy().astype("float32")
