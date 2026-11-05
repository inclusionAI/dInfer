"""Schema frontend with explicit retention of semantic provenance.

By default the MAP compiler erases only zero-cost provenance annotations. With
semantic_loss enabled they survive into the native replay and numeric columns.
Choice guards, duplicate checks, required masks and calls are always retained.
"""

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace

from dconstrain._core.grammars.json.normalization import (
    _normalize_json_schema_dialect,
)
from dconstrain._core.grammars.json.pda import SchemaPDA
from dconstrain._core.grammars.json.preflight import (
    SchemaPDACompileError,
    _preflight_schema_document,
)
from dconstrain._core.grammars.json.rtn import _SchemaRTNCompiler
from dconstrain._core.grammars.json.rtn_builder import _RTNBuilder

LIMIT = 2**31 - 1


class SemanticRTNBuilder(_RTNBuilder):
    """Keep independent tool documents' provenance in distinct namespaces."""

    semantic_path_prefix = ""

    def semantic_choice_spec(self, spec):
        if self.semantic_path_prefix:
            spec = replace(spec, path=self.semantic_path_prefix + spec.path.removeprefix("$"))
        return super().semantic_choice_spec(spec)


def prepare_schema(schema, profile):
    """Validate and copy one schema document without changing its reference root."""
    profile.validate()
    if not isinstance(schema, (Mapping, bool)):
        raise SchemaPDACompileError("schema must be an object or boolean")
    declared = schema.get("$schema") if isinstance(schema, Mapping) else None
    dialect = declared if isinstance(declared, str) else profile.default_dialect
    _preflight_schema_document(
        schema,
        root_dialect=_normalize_json_schema_dialect(dialect) if dialect is not None else None,
    )
    return json.loads(json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":")))


def prepare_call_schemas(schema, profile):
    """Prepare an envelope and independent argument documents for either wire.

    Replace argument documents before preflighting the envelope: local $refs and
    dialect declarations inside each tool belong to that tool's schema root.
    The returned null placeholders may be bound to already compiled RTN rules.
    """
    from dconstrain._api.frontends.call_envelope import tool_branches

    outer = deepcopy(schema)
    parameters = []
    for branch in tool_branches(outer):
        parameters.append(prepare_schema(branch["properties"]["parameters"], profile))
        branch["properties"]["parameters"] = {"type": "null"}
    return prepare_schema(outer, profile), parameters


def compile_rtn(
    schema,
    profile,
    *,
    builder=None,
    compiler_type=_SchemaRTNCompiler,
    max_rtn_states=LIMIT,
    max_literal_bytes=LIMIT,
    parameterized_any_order=True,
    max_parameterized_choice_depth=None,
    semantic_path_prefix=None,
):
    """Build a rule from a document already returned by prepare_schema.

    Keeping normalization outside this function preserves the envelope's
    placeholder identities, and lets NativeCompiler retain its byte encoding.
    """
    compiler = compiler_type(
        schema,
        profile,
        builder=builder,
        max_rtn_states=max_rtn_states,
        max_literal_bytes=max_literal_bytes,
        parameterized_any_order=parameterized_any_order,
        max_parameterized_choice_depth=max_parameterized_choice_depth,
    )
    if semantic_path_prefix is None:
        return compiler.compile()
    previous = compiler.builder.semantic_path_prefix
    compiler.builder.semantic_path_prefix = semantic_path_prefix
    try:
        return compiler.compile()
    finally:
        compiler.builder.semantic_path_prefix = previous


def membership_pda(builder, root_rule, *, max_epsilon_threads, semantic_loss=False):
    if type(semantic_loss) is not bool:
        raise TypeError("semantic_loss must be bool")
    if semantic_loss:
        parser = SchemaPDA(builder, root_rule, max_epsilon_threads=max_epsilon_threads)
        parser._membership_erased_provenance_edges = 0
        return parser
    erased = 0
    for source, edges in enumerate(builder.choice_edges):
        retained = []
        for target, op in edges:
            if op.kind == "semantic":
                builder.epsilon_edges[source].add(target)
                erased += 1
            else:
                retained.append((target, op))
        builder.choice_edges[source] = retained
    builder.semantic_choice_specs = []
    builder._semantic_choice_spec_ids = {}
    parser = SchemaPDA(builder, root_rule, max_epsilon_threads=max_epsilon_threads)
    parser._membership_erased_provenance_edges = erased
    return parser


def compile_map_schema_pda(
    schema,
    *,
    profile,
    parameterized_any_order,
    max_rtn_states,
    max_literal_bytes,
    max_epsilon_threads,
    max_parameterized_choice_depth=None,
    semantic_loss=False,
):
    canonical = prepare_schema(schema, profile)
    from dconstrain._core.grammars.json.object_applicators import lower_object_applicators

    declared = canonical.get("$schema") if isinstance(canonical, Mapping) else None
    dialect = _normalize_json_schema_dialect(declared or profile.default_dialect)
    canonical, lowerings = lower_object_applicators(canonical, dialect=dialect)
    builder, root = compile_rtn(
        canonical,
        profile,
        max_rtn_states=max_rtn_states,
        max_literal_bytes=max_literal_bytes,
        parameterized_any_order=parameterized_any_order,
        max_parameterized_choice_depth=max_parameterized_choice_depth,
    )
    parser = membership_pda(
        builder, root, max_epsilon_threads=max_epsilon_threads, semantic_loss=semantic_loss
    )
    parser._schema_lowering_events = lowerings
    return parser
