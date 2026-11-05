"""Constrained diffusion generation for XGrammar.

The DLM layer owns algorithms, generation control, public APIs and model adaptation.
DConstrain is an installation dependency of this DLM distribution, loaded only
when compiling, decoding, querying backend
capabilities, or resolving its shared NoAcceptingPathError exception. Public
configuration, controllers and adapters can be imported without loading it.
"""

import sys
from importlib import import_module

if not (3, 10) <= sys.version_info[:2] < (3, 14):
    raise ImportError(
        "xgrammar.dlm supports Python 3.10 through 3.13. "
        "XGrammar's autoregressive APIs remain available without DLM."
    )

__version__ = "0.4.3.dev0"
_EXPORTS = {
    "BACKBONES": ".models",
    "get_backbone": ".models",
    "create_compiler": ".models",
    "NativeGenerationConfig": ".models",
    "NativeGenerationResult": ".models",
    "generate_llada": ".models",
    "generate_dream": ".models",
    "SamplingRuntime": ".contracts",
    "ModelAdapter": ".contracts",
    "AlgorithmInfo": ".algorithm",
    "Sampler": ".algorithm",
    "algorithm_catalog": ".algorithm",
    "MapSampler": ".algorithm",
    "FastMapSampler": ".algorithm",
    "FastViterbiSampler": ".algorithm",
    "PosteriorSampler": ".algorithm",
    "LocalSampler": ".algorithm",
    "MaxLegalCommitSampler": ".algorithm",
    "SemanticLossLocalSampler": ".algorithm",
    "get_sampler": ".algorithm",
    "resolve_sampler": ".algorithm",
    "CompilerConfig": ".config",
    "GrammarCompiler": ".compiler",
    "CompiledGrammar": ".compiler",
    "BlockDecoder": ".decoder",
    "GenerationConfig": ".generation",
    "GenerationResult": ".generation",
    "GenerationCleanupError": ".generation",
    "StepEvent": ".generation",
    "generate": ".generation",
    "ModelOutput": ".contracts",
    "CallableAdapter": ".models",
    "LladaAdapter": ".models",
    "LladaBatchAdapter": ".models",
    "BatchModelInput": ".models",
    "GemmaAdapter": ".models",
    "COMMIT_POLICIES": ".policies",
    "select_commit": ".policies",
    "supported_algorithms": "._backend",
    "NativeStepResult": ".contracts",
    "NativeStepSubmission": ".contracts",
    "NativeSamplerHook": ".native",
    "constrain_native_step": ".native",
    "complete_native_block": ".native",
    "DecodedOutput": ".output",
    "TokenizerCodec": ".output",
    "decode_output": ".output",
    "BatchDecoder": ".serving",
    "SolveItem": ".serving",
    "SolveResult": ".serving",
    "CommitResult": ".serving",
    "BatchCleanupError": ".serving",
}
__all__ = [*_EXPORTS, "NoAcceptingPathError"]


def __getattr__(name):
    if name == "NoAcceptingPathError":
        from ._backend import load_backend

        value = load_backend().NoAcceptingPathError
    elif name in _EXPORTS:
        value = getattr(import_module(_EXPORTS[name], __name__), name)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
