"""Grammar, tokenizer, token-effect, and symbolic block compilation."""

from importlib import import_module

_ATTRIBUTE_MODULES = {
    "ByteDFA": ".automata",
    "ByteNFA": ".automata",
    "DecodedVocabIndex": ".decoded_vocab",
    "DeterministicByteTransitionPlan": ".residual",
    "ResidualTokenPlan": ".residual",
    "VocabularyByteTrie": ".tokenizer",
    "build_residual_token_plan": ".residual",
    "compile_deterministic_byte_partition": ".residual",
    "replay_residual_tokens": ".residual",
}


def __getattr__(name: str) -> object:
    """Load compiler facilities only when a caller requests them."""
    module_name = _ATTRIBUTE_MODULES.get(name)
    if module_name is None:
        raise AttributeError(name)
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value

__all__ = [
    "ByteDFA",
    "ByteNFA",
    "DecodedVocabIndex",
    "DeterministicByteTransitionPlan",
    "ResidualTokenPlan",
    "VocabularyByteTrie",
    "build_residual_token_plan",
    "compile_deterministic_byte_partition",
    "replay_residual_tokens",
]
