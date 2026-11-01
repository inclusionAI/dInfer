#!/usr/bin/python
# ****************************************************************#
# ScriptName: python/llada/__init__.py
# Author: $SHTERM_REAL_USER@alibaba-inc.com
# Create Date: 2025-09-15 19:48
# Modify Author: $SHTERM_REAL_USER@alibaba-inc.com
# Modify Date: 2025-09-15 19:48
# Function:
# ***************************************************************#

__version__ = "0.1"

from .decoding.parallel_strategy import (
    ThresholdParallelDecoder,
    CreditThresholdParallelDecoder,
    HierarchyDecoder,
    EditingParallelDecoder,
)

from .decoding.generate_uniform import (
    DiffusionLLM,
    BlockWiseDiffusionLLM,
    VicinityCacheDiffusionLLM,
    BlockWiseDiffusionLLMWithSP,
    BlockDiffusionLLMAttnmask,
    BlockDiffusionLLM,
    EditBlockDiffusionLLM,
    MBEBlockDiffusionLLM,
)
from .decoding.generate_uniform import BlockDiffusionLLMSGLangKV
from .decoding.generate_uniform import (
    IterSmoothDiffusionLLM,
    IterSmoothWithVicinityCacheDiffusionLLM,
)


def __getattr__(name):
    if name in {"DiffusionLLMServing", "SamplingParams"}:
        from .decoding import serving

        return getattr(serving, name)
    raise AttributeError(name)


from .decoding.utils import BlockIteratorFactory, KVCacheFactory
