"""Gemma native tool transport over the frozen JSON-schema RTN compiler.

The leaf transducer maps raw native string bytes to canonical JSON encoding;
it does not reinterpret a native backslash escape as a JSON escape.
"""

import json
import re

from dconstrain._core.grammars.json.rtn import _SchemaRTNCompiler
from dconstrain._core.grammars.json.rtn_builder import _RTNBuilder

from .gemma_controls import MARKERS, SYMBOLS, native_literal, native_nfa, native_string, validate_marker_ids
from .membership import LIMIT, compile_rtn, membership_pda, prepare_call_schemas


class NativeBuilder(_RTNBuilder):
    def literal(self, source, data, target, **kwargs):
        if data == b"<|tool_call>call:":
            data = SYMBOLS[MARKERS[0]] + b"call:"
        elif data == b"<tool_call|>":
            data = SYMBOLS[MARKERS[1]]
        return super().literal(source, data, target, **kwargs)

    def nfa(self, source, automaton, target):
        super().nfa(source, native_nfa(automaton), target)

    def literal_port(self, source, data, target, *, literal_kind, binding_path, container_deltas=None):
        if literal_kind == "property_name":
            key = json.loads(data)
            alternatives = [native_literal(key)]
            if re.fullmatch(r"[^\s:,{}\[\]<>]+", key):
                raw = key.encode("utf-8")
                alternatives.append((raw, (0,) * len(raw)))
            self.literal_alternatives(source, alternatives, target)
        else:
            raw, deltas = native_literal(json.loads(data))
            self.literal(source, raw, target, container_deltas=deltas)

    def literal_port_alternatives(
        self,
        source,
        alternatives,
        target,
        *,
        literal_kind,
        binding_path,
        semantic_spec_id=None,
    ):
        converted = [native_literal(json.loads(raw)) for raw, _ in alternatives]
        self.literal_alternatives(source, converted, target, semantic_spec_id=semantic_spec_id)


class NativeCompiler(_SchemaRTNCompiler):
    def _emit_scalar(self, schema, schema_type, source, target, *, path):
        from dconstrain._core.grammars.json.normalization import (
            _NON_ASSERTION_KEYWORDS,
        )

        if schema_type == "string" and not (set(schema) - {"type"} - set(_NON_ASSERTION_KEYWORDS)):
            return _RTNBuilder.nfa(self.builder, source, native_string(), target)
        return super()._emit_scalar(schema, schema_type, source, target, path=path)


def compile_tools(schema, profile, *, semantic_loss=False, native_marker_ids=None):
    """Native Gemma transport; each arguments schema retains its own $ref root."""
    if semantic_loss:
        raise ValueError("Current physical Gemma frontend is MAP-only")
    native_marker_ids = validate_marker_ids(native_marker_ids)
    from dconstrain._api.frontends.call_envelope import tool_branches

    schema, parameter_schemas = prepare_call_schemas(schema, profile)
    if schema.get("minItems", 0) not in (0, 1) or "maxItems" in schema:
        raise ValueError("Native tool transport supports only an unbounded call list with minItems 0 or 1")
    builder = NativeBuilder(max_states=LIMIT, max_literal_bytes=LIMIT)
    root = builder.rule()
    after_call = builder.state()
    branches = tool_branches(schema)
    tool_names = tuple(
        name
        for branch in branches
        for name in branch["properties"]["name"].get("enum", [branch["properties"]["name"].get("const")])
    )
    builder.eps(after_call, root.accept)
    builder.eps(after_call, root.start)
    if schema.get("minItems", 0) == 0:
        builder.eps(root.start, root.accept)
    for byte in b" \t\r\n":
        builder.byte(root.start, byte, root.start)
        builder.byte(after_call, byte, after_call)
    for branch, parameters in zip(branches, parameter_schemas, strict=True):
        props = branch["properties"]
        names = props["name"].get("enum", [props["name"].get("const")])
        _, rule = compile_rtn(
            parameters,
            profile,
            builder=builder,
            compiler_type=NativeCompiler,
        )
        for name in names:
            if not isinstance(name, str) or not re.fullmatch(r"[^\s{}<>]+", name):
                raise ValueError("Function name cannot be represented by native tool transport")
            start, args, end = builder.state(), builder.state(), builder.state()
            builder.literal(root.start, b"<|tool_call>call:", start)
            for byte in b" \t\r\n":
                builder.byte(start, byte, start)
            builder.literal(start, name.encode(), args)
            for byte in b" \t\r\n":
                builder.byte(args, byte, args)
            builder.call(args, rule, end)
            for byte in b" \t\r\n":
                builder.byte(end, byte, end)
            builder.literal(end, b"<tool_call|>", after_call)
    parser = membership_pda(builder, root, max_epsilon_threads=LIMIT, semantic_loss=semantic_loss)
    parser._native_tool_names = tool_names
    parser._gemma_atomic_control_sentinels = {
        native_marker_ids[text]: symbol for text, symbol in SYMBOLS.items()
    }
    return parser
