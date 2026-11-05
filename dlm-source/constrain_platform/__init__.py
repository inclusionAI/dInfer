"""Reusable experiment services around the existing XGrammar DLM engine.

Importing the platform does not load Torch, a model, a dataset or a native library.
Numerical algorithms remain in xgrammar.dlm.algorithm; this package composes them.
"""

from .contracts import Case, Dataset, Generation, ModelDriver, PreparedRequest, RequestContext, Strategy
from .runner import ExperimentRunner, RunOptions, RunReport

__all__ = [
    "Case",
    "Dataset",
    "Generation",
    "ModelDriver",
    "PreparedRequest",
    "RequestContext",
    "Strategy",
    "ExperimentRunner",
    "RunOptions",
    "RunReport",
]
