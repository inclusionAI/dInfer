"""Regular byte-automaton compilers for function-call schemas.

The paper does not publish its schema compiler.  This module makes every
language decision explicit in :class:`SyntaxProfile` and returns warnings for
schema annotations that do not affect the accepted text language.  The core
pipeline is

``JSON/Python schema -> byte epsilon-NFA -> byte DFA -> tokenizer lifting``.

The implementation deliberately compiles bytes, so a tokenizer token may span
keys, quotes, punctuation, function names, and values without alignment hacks.

There are two different notions of "correctness" to keep separate while
reading this file:

* *schema soundness* means every emitted JSON/Python value satisfies the input
  schema under the documented dialect; and
* *serialization completeness* would mean accepting every textual spelling of
  every satisfying value.

The compiler promises the first property.  It deliberately gives up the
second one whenever :class:`SyntaxProfile` chooses a canonical subset (for
example schema-ordered object keys, canonical enum spellings, bounded generic
containers, or finitely many format witnesses).  Those choices make the
language regular and keep its automaton usable.  Unsupported assertion
semantics fail closed; intentional canonicalization is recorded by the
profile or by a warning.

The JSON frontend is organized as five conceptual stages:

1. normalize the BFCL/xLAM surface dialect without discarding assertions;
2. select and validate the effective JSON Schema dialect at every resource;
3. audit keyword shapes and reject unsupported interactions before emission;
4. compose byte epsilon-NFA fragments for scalar and container languages; and
5. optionally determinize/minimize the result before tokenizer lifting.

This module owns the regular schema-assembly stages.  Normalization and scalar
automata live in sibling modules, whose state machines also operate on raw
UTF-8/ASCII bytes.  Unicode code points are reconstructed by the JSON string
recognizer rather than assumed to align with tokenizer pieces.
"""

from __future__ import annotations

import keyword
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

from ...compiler.automata import (
    ByteDFA,
    ByteNFA,
)
from .containers import _ContainerCompilerMixin
from .dialect_projection import _DialectProjectionMixin
from .lexical import (
    _choice,
    _json_whitespace,
    _literal,
    _sequence,
    json_string_automaton,
)
from .normalization import (
    SchemaCompileError,
    SyntaxProfile,
    _contains_bfcl_type_alias,
    _normalize_json_schema_dialect,
    normalize_tool_schema,
)
from .not_proofs import _NotProofMixin
from .oneof_proofs import _OneOfProofMixin
from .references import _SchemaReferenceMixin
from .regular_values import _RegularValueCompilerMixin
from .schema_audit import _SchemaAuditMixin
from .strings import (
    _json_string_literal,
)


@dataclass(frozen=True)
class CompiledByteConstraint:
    """A compiled byte language plus reproducibility metadata.

    ``warnings`` identify intentional schema-sound subset decisions.  They do
    not report ignored assertions: unsupported assertion semantics raise
    :class:`SchemaCompileError`.  ``deterministic`` describes the returned
    byte topology only; tokenizer lifting is a later, tokenizer-specific
    stage.
    """

    automaton: ByteDFA | ByteNFA
    profile: SyntaxProfile
    syntax: str
    warnings: tuple[str, ...]

    @property
    def deterministic(self) -> bool:
        return isinstance(self.automaton, ByteDFA)

    def manifest(self) -> dict[str, Any]:
        return {
            "syntax": self.syntax,
            "profile": asdict(self.profile),
            "warnings": list(self.warnings),
            "automaton_type": type(self.automaton).__name__,
            "states": self.automaton.num_states,
            "byte_arcs": len(self.automaton.arcs),
        }


class SchemaCompiler(
    _RegularValueCompilerMixin,
    _ContainerCompilerMixin,
    _SchemaReferenceMixin,
    _OneOfProofMixin,
    _NotProofMixin,
    _DialectProjectionMixin,
    _SchemaAuditMixin,
):
    """Compile one schema or tool set under a fixed syntax profile.

    Instances maintain per-document reference, dialect, and prepared-target
    caches while one root is compiled.  Public entry points reset those caches
    before each root.  Every recursive emission occurs only after its schema
    node has passed the dialect-aware audit, so emission helpers can focus on
    automaton structure instead of reinterpreting keyword legality.

    This regular backend statically expands nested containers up to the
    profile bound.  Recursive schemas that need a prefix-carried stack belong
    to :mod:`fa_decode_research_v1.grammars.json.pda` and the symbolic block
    compiler.
    """

    def __init__(self, profile: SyntaxProfile | None = None) -> None:
        self.profile = profile or SyntaxProfile()
        self.profile.validate()
        self.warnings: list[str] = []
        # Keep the reference document separate from the validation-effective
        # lowering view.  Inert keywords can still contain legal schema
        # locations addressed by a JSON Pointer from elsewhere in the raw
        # document, so physically deleting them from the reference tree would
        # make valid references unresolvable.
        self._root_schema: Mapping[str, Any] | None = None
        self._root_dialect: str | None = None
        # JSON Pointer targets must be prepared under the dialect of their
        # schema location, not blindly under the document-root dialect.  The
        # map is populated both by the validation projection and by the raw
        # schema-location index below.  The latter is important for legal
        # references to contextually inert locations such as a lone ``then``
        # or a ``definitions`` sibling of a legacy ``$ref``.
        self._schema_dialect_by_path: dict[str, str | None] = {}
        self._schema_resource_scope_changed_by_path: dict[str, bool] = {}
        self._resolved_ref_cache: dict[str, Any] = {}
        self._local_named_ref_targets: dict[str, tuple[Any, str]] = {}
        self._normalize_tool_refs = False
        self._tool_bfcl_dialect = False

    def warn(self, message: str) -> None:
        if message not in self.warnings:
            self.warnings.append(message)

    def _begin_root(self, schema: Mapping[str, Any] | bool) -> None:
        """Reset document-scoped state before compiling one schema resource."""

        self._root_schema = schema if isinstance(schema, Mapping) else None
        self._root_dialect = (
            _normalize_json_schema_dialect(schema["$schema"])
            if isinstance(schema, Mapping) and isinstance(schema.get("$schema"), str)
            else (
                _normalize_json_schema_dialect(self.profile.default_dialect)
                if self.profile.default_dialect is not None
                else None
            )
        )
        self._schema_dialect_by_path.clear()
        self._schema_resource_scope_changed_by_path.clear()
        self._resolved_ref_cache.clear()
        self._local_named_ref_targets.clear()
        self._normalize_tool_refs = False
        self._tool_bfcl_dialect = False

    # Reference discovery is intentionally separate from validation lowering.
    # Annotation/inert branches may still be legal JSON Pointer locations, so
    # the raw document is indexed even when those branches do not contribute
    # assertions at their parent location.  Conversely, crossing a resource
    # identifier changes URI scope and is not treated as an in-document target.
    @staticmethod
    def _valid_python_callable(name: str) -> bool:
        parts = name.split(".")
        return bool(parts) and all(
            part.isidentifier() and not keyword.iskeyword(part) for part in parts
        )

    def _python_arguments(
        self,
        schema: Mapping[str, Any],
        *,
        depth: int,
    ) -> ByteNFA:
        properties = schema.get("properties", {})
        if not isinstance(properties, Mapping):
            raise SchemaCompileError("function parameters.properties must be an object")
        required = frozenset(str(x) for x in schema.get("required", ()))
        if required.difference(properties):
            raise SchemaCompileError(
                "function required list references unknown parameters"
            )
        if schema.get("additionalProperties", False) is not False:
            raise SchemaCompileError(
                "Python additional keyword arguments are unsupported"
            )
        forbidden_names = self._schema_dependency_triggers(schema)
        if forbidden_names:
            self.warn(
                "schema dependencies compiled as a trigger-absent "
                "schema-sound canonical subset"
            )
        if required.intersection(forbidden_names):
            return ByteNFA.empty()
        ws = _json_whitespace(self.profile)
        fields: list[tuple[str, ByteNFA]] = []
        for raw_name, subschema in properties.items():
            name = str(raw_name)
            if name in forbidden_names:
                continue
            if not name.isidentifier() or keyword.iskeyword(name):
                raise SchemaCompileError(
                    f"parameter name is not a Python identifier: {name!r}"
                )
            value = self.compile_value(subschema, syntax="python", depth=depth + 1)
            fields.append(
                (name, _sequence((_literal(name), ws, _literal("="), ws, value)))
            )
        return self._members(
            fields,
            required,
            separator=_sequence((ws, _literal(","), ws)),
            min_properties=schema.get("minProperties", 0),
            max_properties=schema.get("maxProperties"),
            property_dependencies=self._property_dependencies(schema),
        )

    # ------------------------------------------------------------------
    # Public roots: tool dispatch and standalone schemas
    # ------------------------------------------------------------------

    def compile_function_calls(
        self,
        tools: Sequence[Mapping[str, Any]],
        *,
        syntax: Literal["json", "python"],
        determinize: bool = True,
        minimize: bool = True,
        max_dfa_states: int | None = 100_000,
    ) -> CompiledByteConstraint:
        """Compile a list of tool calls with name/schema coupling preserved.

        Each tool name is concatenated with *that tool's* argument language
        before tools are unioned.  Unioning names and argument schemas
        independently would incorrectly admit arguments from another tool.
        The JSON wrapper uses a fixed name-before-arguments field order as a
        documented canonical serialization subset.
        """

        if syntax not in {"json", "python"}:
            raise ValueError("syntax must be 'json' or 'python'")
        if not tools:
            raise SchemaCompileError("at least one function/tool is required")
        self.warnings.clear()
        ws = _json_whitespace(self.profile)
        calls: list[ByteNFA] = []
        tool_names: set[str] = set()
        for raw_tool in tools:
            if not isinstance(raw_tool, Mapping):
                raise SchemaCompileError("each tool must be an object")
            tool: Mapping[str, Any]
            if raw_tool.get("type") == "function" and isinstance(
                raw_tool.get("function"), Mapping
            ):
                tool = raw_tool["function"]  # OpenAI wrapper
            else:
                tool = raw_tool
            name = tool.get("name")
            if not isinstance(name, str) or not name:
                raise SchemaCompileError("each tool requires a non-empty string name")
            if name in tool_names:
                raise SchemaCompileError(f"duplicate tool name: {name!r}")
            tool_names.add(name)
            parameters = tool.get(
                "parameters",
                {
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
            )
            if not isinstance(parameters, Mapping):
                raise SchemaCompileError(
                    f"parameters for {name!r} must be an object schema"
                )
            raw_parameters = parameters
            self._begin_root(raw_parameters)
            prepared_parameters = self._prepare_schema_for_dialect(
                raw_parameters,
                dialect=self._root_dialect,
            )
            self._tool_bfcl_dialect = _contains_bfcl_type_alias(prepared_parameters)
            parameters = normalize_tool_schema(
                prepared_parameters,
                bfcl_dialect=self._tool_bfcl_dialect,
            )
            if not isinstance(parameters, Mapping):
                raise SchemaCompileError(
                    f"parameters for {name!r} normalize to an unconstrained value; "
                    "a function argument record is required"
                )
            if "additionalProperties" not in parameters:
                parameters = {**parameters, "additionalProperties": False}
            self._local_named_ref_targets = self._index_local_named_references(
                raw_parameters,
                dialect=self._root_dialect,
            )
            self._normalize_tool_refs = True
            self._audit_schema(parameters, dialect=self._root_dialect)

            if syntax == "json":
                # The detailed prompt table is the strongest paper evidence:
                # [{"name": "...", "arguments": {...}}, ...]
                args = self.compile_value(parameters, syntax="json", depth=0)
                call = _sequence(
                    (
                        _literal("{"),
                        ws,
                        _json_string_literal("name"),
                        ws,
                        _literal(":"),
                        ws,
                        _json_string_literal(name),
                        ws,
                        _literal(","),
                        ws,
                        _json_string_literal("arguments"),
                        ws,
                        _literal(":"),
                        ws,
                        args,
                        ws,
                        _literal("}"),
                    )
                )
            elif syntax == "python":
                if not self._valid_python_callable(name):
                    raise SchemaCompileError(
                        f"tool name is not a Python callable path: {name!r}"
                    )
                arguments = self._python_arguments(parameters, depth=0)
                call = _sequence(
                    (_literal(name), _literal("("), ws, arguments, ws, _literal(")"))
                )
            calls.append(call)

        call = _choice(calls)
        separator = _sequence((ws, _literal(","), ws))
        if self.profile.max_calls is None:
            members = _sequence((call, _sequence((separator, call)).star()))
        elif self.profile.max_calls == 0:
            members = ByteNFA.epsilon()
        else:
            members = _choice(
                _sequence(
                    (call, _sequence((separator, call)).repeat(count - 1, count - 1))
                )
                for count in range(1, self.profile.max_calls + 1)
            )
        nfa = _sequence((_literal("["), ws, members, ws, _literal("]"))).trim()
        if determinize:
            automaton: ByteDFA | ByteNFA = nfa.to_dfa(max_states=max_dfa_states).trim()
            if minimize and hasattr(automaton, "minimize"):
                automaton = automaton.minimize()  # type: ignore[union-attr]
        else:
            automaton = nfa
        return CompiledByteConstraint(
            automaton=automaton,
            profile=self.profile,
            syntax=syntax,
            warnings=tuple(self.warnings),
        )

    def compile_schema(
        self,
        schema: Mapping[str, Any] | bool,
        *,
        syntax: Literal["json", "python"] = "json",
        determinize: bool = True,
        minimize: bool = True,
        max_dfa_states: int | None = 100_000,
    ) -> CompiledByteConstraint:
        """Compile one standalone schema, optionally returning a minimized DFA.

        Determinization changes representation, not language.  If the exact
        subset construction exceeds ``max_dfa_states`` it raises; the compiler
        never returns a partially determinized or pruned topology.
        """

        if syntax not in {"json", "python"}:
            raise ValueError("syntax must be 'json' or 'python'")
        self.warnings.clear()
        self._begin_root(schema)
        prepared_schema = self._prepare_schema_for_dialect(
            schema,
            dialect=self._root_dialect,
        )
        self._local_named_ref_targets = self._index_local_named_references(
            schema,
            dialect=self._root_dialect,
        )
        self._normalize_tool_refs = False
        self._tool_bfcl_dialect = False
        self._audit_schema(prepared_schema, dialect=self._root_dialect)
        nfa = self.compile_value(prepared_schema, syntax=syntax).trim()
        if determinize:
            automaton: ByteDFA | ByteNFA = nfa.to_dfa(max_states=max_dfa_states).trim()
            if minimize and hasattr(automaton, "minimize"):
                automaton = automaton.minimize()  # type: ignore[union-attr]
        else:
            automaton = nfa
        return CompiledByteConstraint(
            automaton=automaton,
            profile=self.profile,
            syntax=syntax,
            warnings=tuple(self.warnings),
        )


def compile_json_schema(
    schema: Mapping[str, Any] | bool,
    *,
    profile: SyntaxProfile | None = None,
    determinize: bool = True,
) -> CompiledByteConstraint:
    return SchemaCompiler(profile).compile_schema(
        schema,
        syntax="json",
        determinize=determinize,
    )


def compile_function_calls(
    tools: Sequence[Mapping[str, Any]],
    *,
    syntax: Literal["json", "python"] = "json",
    profile: SyntaxProfile | None = None,
    determinize: bool = True,
) -> CompiledByteConstraint:
    return SchemaCompiler(profile).compile_function_calls(
        tools,
        syntax=syntax,
        determinize=determinize,
    )


__all__ = [
    "CompiledByteConstraint",
    "SchemaCompileError",
    "SchemaCompiler",
    "SyntaxProfile",
    "compile_function_calls",
    "compile_json_schema",
    "json_string_automaton",
    "normalize_tool_schema",
]
