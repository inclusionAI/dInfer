"""SGLang grammar registry adapter over opaque tool-grammar requests."""
from __future__ import annotations
import json
from collections.abc import Mapping
from functools import cache
from typing import Any
from ...models.llada.compiler import ToolCompiler
from ...protocols.kimi.descriptor import KimiToolConstraintError

BACKEND_NAME = "fa_decode_research_v1"
PASSTHROUGH_BACKEND_NAME = "fa_decode_research_v1_passthrough"

def kimi_tools_from_sglang_tool_schema(
    schema: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Recover ordered OpenAI tools from SGLang's tool-choice schema.

    SGLang represents required tool choice as a JSON array whose item branches
    contain ``name`` and ``parameters``.  That representation describes the
    parsed OpenAI response, not the Kimi wire protocol.  Keeping recovery
    separate from descriptor construction lets the normal serving path use the
    canonical-tools and descriptor portable-cache tiers.
    """
    if schema.get("type") != "array" or not isinstance(schema.get("items"), Mapping):
        raise KimiToolConstraintError(
            "JSON constraint is not an SGLang tool-choice schema"
        )
    item = schema["items"]
    branches = item.get("anyOf")
    if branches is None:
        branches = [item]
    if not isinstance(branches, list) or not branches:
        raise KimiToolConstraintError("tool-choice schema has no tool branches")
    shared_defs = schema.get("$defs")
    tools: list[dict[str, Any]] = []
    for branch in branches:
        if not isinstance(branch, Mapping):
            raise KimiToolConstraintError("tool branch must be an object")
        properties = branch.get("properties")
        if not isinstance(properties, Mapping):
            raise KimiToolConstraintError("tool branch has no properties")
        name_schema = properties.get("name")
        parameters = properties.get("parameters")
        if not isinstance(name_schema, Mapping) or not isinstance(
            parameters, (Mapping, bool)
        ):
            raise KimiToolConstraintError("tool branch must define name and parameters")
        names = name_schema.get("enum")
        if (
            not isinstance(names, list)
            or len(names) != 1
            or (not isinstance(names[0], str))
        ):
            raise KimiToolConstraintError(
                "tool branch name must be a singleton string enum"
            )
        if (
            shared_defs
            and isinstance(parameters, Mapping)
            and ("$defs" not in parameters)
        ):
            parameters = dict(parameters)
            parameters["$defs"] = shared_defs
        tools.append(
            {
                "type": "function",
                "function": {"name": names[0], "parameters": parameters},
            }
        )
    return tools


class KimiGrammarHandle:
    """SGLang lifetime wrapper; all decoding state belongs to its request."""
    __slots__ = ("request", "enabled", "grammar_stats")
    def __init__(self, request, *, enabled=True, grammar_stats=None):
        self.request, self.enabled, self.grammar_stats = request, enabled, grammar_stats

    def fresh(self, *, grammar_stats=None):
        return type(self)(self.request.fresh(), enabled=self.enabled, grammar_stats=grammar_stats)

    def is_terminated(self):
        return self.request.complete

    @property
    def eos_token_id(self):
        return self.request.eos_token_id

    @property
    def mask_token_id(self):
        return self.request.mask_token_id

    def mark_complete(self, complete):
        self.request.synchronize_completion(complete)

    def mark_auto_prefix(self, active):
        self.request.synchronize_completion(self.request.complete, auto_prefix=active)


def _build_backend_class(grammar_enabled):
    from sglang.srt.constrained.base_grammar_backend import BaseGrammarBackend, BaseGrammarObject, GrammarStats
    from sglang.srt.distributed.parallel_state import get_tp_group
    from sglang.srt.dllm.utils import get_block_size

    class SGLangKimiGrammar(KimiGrammarHandle, BaseGrammarObject):
        def __init__(self, request, *, enabled=True, grammar_stats=None):
            BaseGrammarObject.__init__(self)
            KimiGrammarHandle.__init__(self, request, enabled=enabled,
                grammar_stats=grammar_stats or GrammarStats())

        def copy(self):
            return self.fresh(grammar_stats=GrammarStats(is_cache_hit=True))

        def accept_token(self, token):
            raise RuntimeError("the DLLM algorithm advances Kimi state by committed block")

        def rollback(self, k):
            raise RuntimeError("DLLM block checkpoints do not support AR rollback")

        def allocate_vocab_mask(self, vocab_size, batch_size, device):
            raise RuntimeError("fa_decode uses block semirings, not AR vocab masks")

        def fill_vocab_mask(self, vocab_mask, idx):
            raise RuntimeError("fa_decode uses block semirings, not AR vocab masks")

        @staticmethod
        def move_vocab_mask(vocab_mask, device):
            raise RuntimeError("fa_decode uses block semirings, not AR vocab masks")

        @staticmethod
        def apply_vocab_mask(logits, vocab_mask):
            raise RuntimeError("fa_decode uses block semirings, not AR vocab masks")

    class SGLangKimiGrammarBackend(BaseGrammarBackend):
        def __init__(self, server_args, tokenizer, vocab_size, eos_token_ids=None):
            super().__init__()
            self.is_tp_leader = get_tp_group().rank_in_group == 0
            self._request_geometry = dict(vocab_size=vocab_size,
                block_size=get_block_size(server_args), eos_token_ids=eos_token_ids)
            self._compiler = ToolCompiler(tokenizer, **self._request_geometry) if grammar_enabled and self.is_tp_leader else None

        def get_cached_or_future_value(self, key, require_reasoning):
            # Grammar admission stays synchronous across TP ranks. Block CPU
            # preparation may overlap model execution after request admission.
            grammar = self._init_value_dispatch(key, require_reasoning)
            if grammar is None:
                raise ValueError(f"unsupported grammar request: {key[0]}")
            grammar.maybe_init_reasoning(require_reasoning)
            return grammar, True

        def set_cache(self, key, value):
            # The bounded compiler service is the sole schema cache. SGLang's
            # unbounded handle dictionary must not pin evicted artifacts.
            del key, value

        def reset(self):
            self.cache.clear()
            if self._compiler is not None:
                self._compiler.reset()

        def _compile(self, descriptor, *, require_tool_call, tools=None):
            if self._compiler is None:
                from ...models.llada.serving import LLaDARequest
                request = LLaDARequest.replica(**self._request_geometry,
                    require_tool_call=require_tool_call)
            else:
                request = self._compiler.compile(descriptor,
                    require_tool_call=require_tool_call, tools=tools).new_request()
            return SGLangKimiGrammar(request, enabled=grammar_enabled)

        def dispatch_structural_tag(self, key_string):
            if not grammar_enabled:
                return self._compile({}, require_tool_call=False)
            descriptor = json.loads(key_string)
            if not isinstance(descriptor, dict):
                raise TypeError("structural_tag must encode one JSON object")
            return self._compile(descriptor, require_tool_call=False)

        def dispatch_json(self, key_string):
            if not grammar_enabled:
                return self._compile({}, require_tool_call=True)
            schema = json.loads(key_string)
            if not isinstance(schema, dict):
                raise TypeError("json_schema must encode one JSON object")
            return self._compile({}, require_tool_call=True,
                tools=kimi_tools_from_sglang_tool_schema(schema))

    SGLangKimiGrammar.__name__ = "SGLangKimiGrammar"
    SGLangKimiGrammarBackend.__name__ = "SGLangKimiGrammarBackend"
    return SGLangKimiGrammarBackend


@cache
def build_backend_class():
    return _build_backend_class(True)


@cache
def build_passthrough_backend_class():
    return _build_backend_class(False)


__all__ = ["BACKEND_NAME", "PASSTHROUGH_BACKEND_NAME", "KimiGrammarHandle",
           "build_backend_class", "build_passthrough_backend_class",
           "kimi_tools_from_sglang_tool_schema"]
