"""JSON call arrays with each tool's parameter schema retaining its own $ref root."""

from dconstrain._core.grammars.json.rtn import _SchemaRTNCompiler
from dconstrain._core.grammars.json.rtn_builder import _RTNBuilder
from dconstrain._api.frontends.call_envelope import tool_branches
from .membership import (LIMIT, SemanticRTNBuilder, compile_rtn, membership_pda,
                         prepare_call_schemas)


def compile_calls(schema, profile, *, semantic_loss=False):
    outer, parameter_schemas = prepare_call_schemas(schema, profile)
    builder_type = SemanticRTNBuilder if semantic_loss else _RTNBuilder
    builder = builder_type(max_states=LIMIT, max_literal_bytes=LIMIT)
    replacements = {}
    for index, (branch, parameters) in enumerate(zip(tool_branches(outer), parameter_schemas, strict=True)):
        _, rule = compile_rtn(
            parameters, profile, builder=builder,
            semantic_path_prefix=(f"$/items/anyOf/{index}/properties/parameters"
                                  if semantic_loss else None))
        placeholder = branch["properties"]["parameters"]
        replacements[id(placeholder)] = rule

    class EnvelopeCompiler(_SchemaRTNCompiler):
        def _rule_for(self, value, *, path, depth):
            replacement = replacements.get(id(value))
            if replacement is not None:
                return replacement
            return super()._rule_for(value, path=path, depth=depth)

    builder, root = compile_rtn(
        outer, profile, builder=builder, compiler_type=EnvelopeCompiler
    )
    return membership_pda(builder, root, max_epsilon_threads=LIMIT,
                          semantic_loss=semantic_loss)
