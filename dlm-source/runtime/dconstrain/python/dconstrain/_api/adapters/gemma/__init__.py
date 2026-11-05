"""DiffusionGemma native vLLM adapter. CUDA dependencies load on construction."""

from .runner import GemmaRunner

__all__ = ["GemmaRunner"]
