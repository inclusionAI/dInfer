"""Four explicit backbone entry points; importing this registry loads no model."""

from dataclasses import dataclass
from importlib import import_module
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class Backbone:
    name: str
    display_name: str
    family: str
    block_length: int
    entry_module: str
    entry_name: str
    validation_scope: str

    def entrypoint(self):
        """Load only the explicitly chosen integration."""
        return getattr(import_module(self.entry_module, __package__), self.entry_name)


BACKBONES = MappingProxyType(
    {
        "diffusiongemma": Backbone(
            "diffusiongemma",
            "DiffusionGemma",
            "gemma",
            256,
            ".gemma_runner",
            "GemmaRunner",
            "existing vLLM runner; prior model gates",
        ),
        "llada2": Backbone(
            "llada2",
            "LLaDA 2.2",
            "llada2",
            32,
            ".llada_sglang",
            "main",
            "existing SGLang launcher; prior model gates",
        ),
        "llada8b": Backbone(
            "llada8b",
            "LLaDA-8B-Instruct",
            "llada1",
            32,
            ".hf_generation",
            "generate_llada",
            "native FP32 evaluation path; new package CPU gates",
        ),
        "dream7b": Backbone(
            "dream7b",
            "Dream-v0-Instruct-7B",
            "dream",
            256,
            ".hf_generation",
            "generate_dream",
            "native FP32 evaluation path; new package CPU gates",
        ),
    }
)
_ALIASES = {
    "gemma": "diffusiongemma",
    "llada2.2": "llada2",
    "llada-8b": "llada8b",
    "llada": "llada8b",
    "dream": "dream7b",
}


def get_backbone(name):
    if not isinstance(name, str):
        raise TypeError("backbone name must be a string")
    key = name.lower()
    key = _ALIASES.get(key, key)
    try:
        return BACKBONES[key]
    except KeyError:
        raise ValueError("Unknown backbone; choose " + ", ".join(BACKBONES)) from None


def create_compiler(
    backbone,
    tokenizer_info,
    *,
    mask_token_id,
    control_token_ids=(),
    property_order="schema",
    depth=4,
    cpu_threads=1,
    schema_cache_capacity=300,
    numeric_backend="native_fp32_tiled",
):
    """Shared compiler settings; native sampler and scheduling remain model-owned.

    Physical mask/stop/token bytes must come from the actual checkpoint. The
    existing Gemma/SGLang runners retain their explicit launcher settings.
    """
    get_backbone(backbone)
    from ..compiler import GrammarCompiler
    from ..config import CompilerConfig

    controls = tuple(control_token_ids)
    if mask_token_id not in controls:
        controls += (mask_token_id,)
    return GrammarCompiler(
        tokenizer_info,
        config=CompilerConfig(property_order=property_order, depth=depth, cpu_threads=cpu_threads),
        control_token_ids=controls,
        schema_cache_capacity=schema_cache_capacity,
        numeric_backend=numeric_backend,
        mask_token_id=mask_token_id,
    )


__all__ = ["Backbone", "BACKBONES", "get_backbone", "create_compiler"]
