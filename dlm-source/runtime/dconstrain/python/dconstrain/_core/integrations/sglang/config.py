"""SGLang registry identifiers and shared semantic block policy."""
from ...models.llada.serving_config import LLaDABlockPolicy
ALGORITHM_NAME = "FaDecodeResearchV1"
NATIVE_ALGORITHM_NAME = "FaDecodeNativeSGLang"
__all__ = ["ALGORITHM_NAME", "NATIVE_ALGORITHM_NAME", "LLaDABlockPolicy"]
