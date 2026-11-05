"""Recursive-transition-network construction for JSON Schema.

This module owns schema capability preflight and immutable RTN construction.
Runtime parser configurations, persistent stacks, and byte execution live in
:mod:`fa_decode_research_v1.grammars.json.pda`.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import lru_cache
from typing import Any

from ...compiler.automata import ByteNFA
from .actions import SemanticChoiceSpec
from .compiler import compile_json_schema
from .normalization import (
    _DIALECT_KEYWORDS,
    _KNOWN_SCHEMA_KEYWORDS,
    _NON_ASSERTION_KEYWORDS,
    _PRIVATE_COMPILER_KEYWORDS,
    _SINGLE_SUBSCHEMA_KEYWORDS,
    _SUBSCHEMA_ARRAY_KEYWORDS,
    _SUBSCHEMA_MAP_KEYWORDS,
    SchemaCompileError,
    SyntaxProfile,
    _json_type_atoms,
    _json_values_equal,
    _normalize_json_schema_dialect,
)
from .preflight import (
    _ARRAY_ASSERTION_KEYWORDS,
    _NUMBER_ASSERTION_HINTS,
    _NUMERIC_ASSERTION_KEYWORDS,
    _OBJECT_ASSERTION_KEYWORDS,
    _SCALAR_TYPES,
    _STRING_ASSERTION_HINTS,
    _STRING_ASSERTION_KEYWORDS,
    _TYPE_SPECIFIC_ASSERTION_KEYWORDS,
    SchemaPDACompileError,
    _json_value_atom,
    _literal_bytes,
    _literal_container_deltas,
    _serialized_type_value,
    _type_names_from_atoms,
    _validated_type_names,
)
from .rtn_builder import _RTNBuilder, _Rule
from .rtn_containers import _ContainerRTNCompilerMixin
from .rtn_objects import _ObjectRTNCompilerMixin


def _scalar_cache_json(schema: Mapping[str, Any] | bool) -> str:
    # Validate serialization before removing annotations, preserving the old
    # rejection of NaN and non-JSON values even inside description/title.
    options = dict(ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)
    serialized = json.dumps(schema, **options)
    if os.environ.get("DCONSTRAIN_SCALAR_CACHE_ANNOTATIONS", "1") == "0":
        return serialized
    if isinstance(schema, Mapping) and ("description" in schema or "title" in schema):
        # Only top-level annotations: never remove literal object properties
        # inside enum/const, reference definitions, dialects, or assertions.
        return json.dumps({k: v for k, v in schema.items() if k not in {"description", "title"}}, **options)
    return serialized


@lru_cache(maxsize=4096)
def _compile_scalar_automaton(
    canonical_schema_json: str,
    scalar_profile: SyntaxProfile,
) -> ByteNFA:
    """Compile one immutable scalar language shared across tool schemas.

    Fixed-order object construction exposes this reuse particularly clearly:
    fields no longer create seen-mask states, but large tool sets may still
    contain hundreds of identical bare string/number/boolean leaves.  Their
    byte automata depend only on the scalar schema and profile, not on the
    surrounding object path or tool identity, so rebuilding them per field is
    pure cold-compile work.  The bounded process cache retains immutable NFAs;
    the caller still copies their topology into its own RTN builder.
    """

    compiled = compile_json_schema(
        json.loads(canonical_schema_json),
        profile=scalar_profile,
        determinize=False,
    )
    if not isinstance(compiled.automaton, ByteNFA):
        raise TypeError("non-determinized scalar compiler did not return ByteNFA")
    return compiled.automaton


class _SchemaRTNCompiler(
    _ObjectRTNCompilerMixin,
    _ContainerRTNCompilerMixin,
):
    """Compile raw schema nodes to finite RTN rules, preserving recursion.

    ``_rules`` is populated with a placeholder rule *before* its body is
    emitted.  A recursive ``$ref`` can therefore call the existing rule rather
    than recursively expanding Python objects.  The resulting graph is finite
    even though runtime return stacks are not statically bounded.

    Object emitters honor the profile's schema-order or bounded arbitrary-order
    policy; array emitters retain their canonical textual subset.  Both own
    every structural JSON-whitespace boundary.  Scalar assertions are
    delegated to the mature regular compiler with a whitespace-free clone of
    the profile; container calls are the only semantics added here.
    """

    def __init__(
        self,
        schema: Mapping[str, Any] | bool,
        profile: SyntaxProfile,
        *,
        max_rtn_states: int,
        max_literal_bytes: int,
        parameterized_any_order: bool,
        max_parameterized_choice_depth: int | None,
        builder: _RTNBuilder | None = None,
    ) -> None:
        self.root = schema
        self.profile = profile
        self.parameterized_any_order = parameterized_any_order
        self.max_parameterized_choice_depth = max_parameterized_choice_depth
        declared_dialect = (
            schema.get("$schema") if isinstance(schema, Mapping) else None
        )
        self._root_dialect = (
            _normalize_json_schema_dialect(declared_dialect)
            if isinstance(declared_dialect, str)
            else (
                _normalize_json_schema_dialect(profile.default_dialect)
                if profile.default_dialect is not None
                else None
            )
        )
        self.builder = builder or _RTNBuilder(
            max_states=max_rtn_states,
            max_literal_bytes=max_literal_bytes,
        )
        self._rules: dict[tuple[str, object], _Rule] = {}
        # Structural reuse is depth-sensitive only for the compatibility
        # profile's bounded generic JSON.  The recursive generic component is
        # depth-independent, as are recursive ``$ref`` rules: a reference that
        # re-enters the exact same source mapping while its rule is being
        # emitted observes that rule's placeholder.
        self._in_progress_rules_by_identity: dict[int, _Rule] = {}
        self._semantic_keys_by_identity: dict[tuple[int, str], object] = {}
        # Synthetic intersection schemas are keyed by object identity in
        # ``_rules`` just like source-document mappings.  Retain them for the
        # compiler lifetime so Python cannot recycle an id for another branch.
        self._synthetic_schemas: list[Mapping[str, Any]] = []
        # Serving's current symbolic-mask IR has one finite-choice mask axis.
        # When a depth limit is requested, compile deepest reusable child
        # objects first and retain whether every active rule already reaches a
        # parameterized choice.  An enclosing object is then emitted with the
        # independent enumerated seen-mask representation instead of creating
        # a nested persistent choice frame that symbolic serving cannot
        # factor.  The default remains unlimited for the authoritative
        # reference parser, which fully supports nested choice stacks.
        self._rule_emission_stack: list[_Rule] = []
        self._rules_with_parameterized_choice: set[_Rule] = set()
        self._rules_with_unresolved_recursion: set[_Rule] = set()
        # Integer depth profiles retain the regular compiler's finite family.
        # The unbounded profile uses one self-recursive value rule; its call
        # edges are consuming-guarded and its finite topology is independent
        # of runtime nesting depth.  Bare generic records keep a distinct
        # object-only root but call the shared value component.
        self._generic_value_rules: dict[int, _Rule] = {}
        self._generic_object_rules: dict[int, _Rule] = {}
        self._recursive_generic_value_rule: _Rule | None = None
        self._recursive_generic_object_rule: _Rule | None = None

    def _semantic_node_payload(self, value: Any, *, context: str = "schema") -> object:
        """Return a collision-free, hashable key for compiled schema meaning.

        The compiler deliberately ignores JSON-Schema annotation keywords,
        so they must not prevent safe lexical-program reuse.  Mapping order is
        retained: in ``property_order="schema"`` the declaration order of a
        ``properties`` mapping is part of the accepted canonical language.
        Only actual schema objects discard annotation keywords: property-name
        maps and const/enum literal objects retain every key and value. The
        context is part of the identity cache because a shared mapping may
        appear as both a schema and literal data.
        Scalar types are tagged so Python equality such as ``1 == 1.0`` cannot
        accidentally merge compiler inputs before their exact semantics have
        been checked.

        This is an in-process structural key, not a serialized cache format.
        It therefore stores the full immutable payload instead of trusting a
        digest whose collision would silently change the accepted language.
        """

        if isinstance(value, Mapping):
            cache_key = (id(value), context)
            cached = self._semantic_keys_by_identity.get(cache_key)
            if cached is not None:
                return cached
            entries: list[tuple[object, object]] = []
            for key, child in value.items():
                child_context = "literal"
                if context == "schema":
                    if key in _NON_ASSERTION_KEYWORDS or key in _PRIVATE_COMPILER_KEYWORDS:
                        continue
                    if key in _SINGLE_SUBSCHEMA_KEYWORDS or key in _SUBSCHEMA_ARRAY_KEYWORDS:
                        child_context = "schema"
                    elif key in _SUBSCHEMA_MAP_KEYWORDS:
                        child_context = "schema_map"
                    elif key == "dependencies":
                        child_context = "dependencies"
                elif context == "schema_map" or (
                    context == "dependencies" and isinstance(child, (Mapping, bool))
                ):
                    child_context = "schema"
                entries.append((
                    self._semantic_node_payload(key, context="literal"),
                    self._semantic_node_payload(child, context=child_context),
                ))
            payload = ("mapping", tuple(entries))
            self._semantic_keys_by_identity[cache_key] = payload
            return payload
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return (
                "sequence",
                tuple(self._semantic_node_payload(item, context=context) for item in value),
            )
        if value is None:
            return ("none",)
        if isinstance(value, bool):
            return ("bool", value)
        if isinstance(value, int):
            return ("int", value)
        if isinstance(value, float):
            return ("float", value.hex())
        if isinstance(value, str):
            return ("str", value)
        if isinstance(value, bytes):
            return ("bytes", value)
        # Preflight rejects non-JSON schema values before compilation.  Keep a
        # fail-closed identity fallback here so this cache can never broaden
        # the language if an internal synthetic node uses another scalar.
        return ("identity", type(value).__qualname__, id(value))

    def _node_key(
        self,
        schema: Mapping[str, Any] | bool,
        *,
        depth: int,
    ) -> tuple[str, object]:
        if isinstance(schema, bool):
            return ("bool", schema)
        payload = self._semantic_node_payload(schema)
        if self.profile.max_generic_nesting_depth is None:
            return ("semantic", payload)
        # Depth remains in the compatibility key because bounded generic JSON
        # depends on the remaining nesting budget.
        return (
            "semantic",
            (depth, payload),
        )

    def compile(self) -> tuple[_RTNBuilder, _Rule]:
        root_rule = self._rule_for(self.root, path="$", depth=0)
        return self.builder, root_rule

    def _rule_for(self, schema: Any, *, path: str, depth: int) -> _Rule:
        if not isinstance(schema, (Mapping, bool)):
            raise SchemaPDACompileError(
                f"{path} must be a schema object or boolean, got "
                f"{type(schema).__name__}"
            )
        if schema is True:
            if self.profile.max_generic_nesting_depth is None:
                return self._generic_json_rule()
            # Compatibility mode mirrors the regular compiler's bounded
            # generic value.  Static container depth reduces the available
            # budget; a shared bool-keyed rule would lose that distinction.
            remaining = min(
                self.profile.max_generic_nesting_depth,
                max(0, self.profile.max_nesting_depth - depth),
            )
            return self._generic_json_rule(remaining)
        if isinstance(schema, Mapping) and path != "$":
            nested_dialect = schema.get("$schema")
            if nested_dialect is not None and (
                not isinstance(nested_dialect, str)
                or _normalize_json_schema_dialect(nested_dialect) != self._root_dialect
            ):
                raise SchemaPDACompileError(
                    f"{path}/$schema changes the root JSON Schema dialect; "
                    "nested dialect changes are not implemented by the schema PDA MVP"
                )
            resource_keywords = tuple(
                keyword
                for keyword in (
                    "$id",
                    "id",
                    "$anchor",
                    "$dynamicAnchor",
                )
                if keyword in schema
            )
            if resource_keywords:
                raise SchemaPDACompileError(
                    f"{path} changes schema dialect/resource scope via "
                    + ", ".join(resource_keywords)
                    + "; nested resources are not implemented by the schema PDA MVP"
                )
        schema_identity = id(schema) if isinstance(schema, Mapping) else None
        if schema_identity is not None:
            recursive = self._in_progress_rules_by_identity.get(schema_identity)
            if recursive is not None:
                if self.max_parameterized_choice_depth is not None:
                    # The callee is still being emitted, so its eventual
                    # choice depth is unknown.  Conservatively keep every
                    # active enclosing rule out of the single-mask serving
                    # representation.  This changes only the exact RTN
                    # encoding, never the accepted language.
                    self._rules_with_unresolved_recursion.update(
                        self._rule_emission_stack
                    )
                if recursive in self._rules_with_parameterized_choice:
                    self._rules_with_parameterized_choice.update(
                        self._rule_emission_stack
                    )
                return recursive

        # Local references are root-relative and nested resource/dialect
        # changes were rejected above.  Equal schema substructures at the same
        # depth budget therefore have identical compiled meaning and may share
        # one RTN rule, including across distinct source-document locations.
        key = self._node_key(schema, depth=depth)
        cached = self._rules.get(key)
        if cached is not None:
            if cached in self._rules_with_parameterized_choice:
                self._rules_with_parameterized_choice.update(self._rule_emission_stack)
            if cached in self._rules_with_unresolved_recursion:
                self._rules_with_unresolved_recursion.update(self._rule_emission_stack)
            return cached
        # Install the placeholder before emission.  Recursive references that
        # re-enter this node will observe the same start/accept pair.
        rule = self.builder.rule()
        self._rules[key] = rule
        if schema_identity is not None:
            self._in_progress_rules_by_identity[schema_identity] = rule
        self._rule_emission_stack.append(rule)
        try:
            self._emit_schema(
                schema,
                rule.start,
                rule.accept,
                path=path,
                depth=depth,
            )
        finally:
            popped = self._rule_emission_stack.pop()
            if popped is not rule:  # pragma: no cover - internal invariant
                raise RuntimeError("schema rule emission stack is corrupted")
            if (
                schema_identity is not None
                and self._in_progress_rules_by_identity.get(schema_identity) is rule
            ):
                del self._in_progress_rules_by_identity[schema_identity]
        return rule

    def _resolve_pointer(self, reference: str) -> tuple[Any, str]:
        if reference == "#":
            return self.root, "$"
        if not reference.startswith("#/"):
            raise SchemaPDACompileError(
                "schema PDA supports only in-document JSON Pointer references, "
                f"got {reference!r}"
            )
        if "%" in reference:
            raise SchemaPDACompileError(
                "percent-encoded JSON Pointer fragments are not implemented by "
                f"the schema PDA MVP: {reference!r}"
            )
        value: Any = self.root
        path = "$"
        for raw_part in reference[2:].split("/"):
            cursor = 0
            while cursor < len(raw_part):
                if raw_part[cursor] != "~":
                    cursor += 1
                    continue
                if cursor + 1 >= len(raw_part) or raw_part[cursor + 1] not in "01":
                    raise SchemaPDACompileError(
                        f"invalid JSON Pointer escape in local reference {reference!r}"
                    )
                cursor += 2
            part = raw_part.replace("~1", "/").replace("~0", "~")
            path += "/" + raw_part
            if isinstance(value, Mapping) and part in value:
                value = value[part]
                continue
            if (
                isinstance(value, Sequence)
                and not isinstance(value, (str, bytes))
                and (part == "0" or (part.isdigit() and not part.startswith("0")))
                and int(part) < len(value)
            ):
                value = value[int(part)]
                continue
            raise SchemaPDACompileError(
                f"unresolvable local schema reference: {reference!r}"
            )
        if not isinstance(value, (Mapping, bool)):
            raise SchemaPDACompileError(
                f"reference target {reference!r} is not a schema"
            )
        return value, path

    def _assert_only(
        self,
        schema: Mapping[str, Any],
        allowed: frozenset[str],
        *,
        path: str,
    ) -> None:
        candidates = (
            set(schema)
            .difference(allowed)
            .difference(_NON_ASSERTION_KEYWORDS)
            .difference(_PRIVATE_COMPILER_KEYWORDS)
        )
        unsupported = sorted(
            keyword
            for keyword in candidates
            if keyword in _KNOWN_SCHEMA_KEYWORDS
            or self.profile.unknown_keyword_policy != "standard_annotations"
            or self._root_dialect is None
        )
        if unsupported:
            raise SchemaPDACompileError(
                f"{path} uses unsupported assertion/applicator keyword(s): "
                + ", ".join(unsupported)
            )

    def _retain_synthetic_schema(
        self,
        schema: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        self._synthetic_schemas.append(schema)
        return schema

    def _project_schema_to_type(
        self,
        schema: Mapping[str, Any],
        schema_type: str,
    ) -> Mapping[str, Any]:
        """Keep only assertions applicable to one explicit instance type."""

        if schema_type in {"integer", "number"}:
            applicable = _NUMERIC_ASSERTION_KEYWORDS
        elif schema_type == "string":
            applicable = _STRING_ASSERTION_KEYWORDS
        elif schema_type == "array":
            applicable = _ARRAY_ASSERTION_KEYWORDS
        elif schema_type == "object":
            applicable = _OBJECT_ASSERTION_KEYWORDS
        else:
            applicable = frozenset()
        inapplicable = _TYPE_SPECIFIC_ASSERTION_KEYWORDS.difference(applicable)
        active_keywords = _DIALECT_KEYWORDS.get(self._root_dialect)
        if (
            active_keywords is not None
            and self.profile.unknown_keyword_policy == "standard_annotations"
        ):
            inapplicable = inapplicable.union(
                _TYPE_SPECIFIC_ASSERTION_KEYWORDS.difference(active_keywords)
            )
        projected = {
            keyword: value
            for keyword, value in schema.items()
            if keyword not in inapplicable
        }
        projected["type"] = schema_type
        return projected

    def _intersect_schema_with_type(
        self,
        schema: Any,
        allowed_atoms: frozenset[str],
        *,
        path: str,
    ) -> Mapping[str, Any] | bool:
        """Return a schema for ``schema AND type(allowed_atoms)``."""

        if schema is False:
            return False
        names = _type_names_from_atoms(allowed_atoms)
        if schema is True:
            return self._retain_synthetic_schema(
                {"type": _serialized_type_value(names)}
            )
        if not isinstance(schema, Mapping):
            raise SchemaPDACompileError(
                f"{path} must be a schema object or boolean, got "
                f"{type(schema).__name__}"
            )
        schema_names = _validated_type_names(schema, path=path)
        intersection = allowed_atoms
        reference = schema.get("$ref")
        legacy_reference = isinstance(reference, str) and self._root_dialect in {
            "04",
            "06",
            "07",
        }
        if schema_names is not None and not legacy_reference:
            intersection = intersection.intersection(_json_type_atoms(schema_names))
        if not intersection:
            return False
        if isinstance(reference, str):
            resolved, _ = self._resolve_pointer(reference)
            target_support = self._emitted_type_support(resolved)
            if target_support is None:
                raise SchemaPDACompileError(
                    f"{path} intersects $ref {reference!r} with an outer type, "
                    "but the target's type support is not statically provable"
                )
            if target_support.isdisjoint(intersection):
                return False
            if not target_support.issubset(intersection):
                raise SchemaPDACompileError(
                    f"{path} only partially overlaps the outer type through "
                    f"$ref {reference!r}; general reference intersection is "
                    "not implemented by the schema PDA MVP"
                )
            # The reference target itself proves the outer type redundant.
            # This is also the only sound lowering for Drafts 4--7, where
            # validation siblings of $ref are ignored.
            return schema
        narrowed_names = _type_names_from_atoms(intersection)
        if schema_names is not None and _json_type_atoms(schema_names) == intersection:
            return schema
        narrowed = dict(schema)
        narrowed["type"] = _serialized_type_value(narrowed_names)
        return self._retain_synthetic_schema(narrowed)

    def _emit_typed_branch(
        self,
        schema: Mapping[str, Any],
        schema_type: str,
        source: int,
        target: int,
        *,
        path: str,
        depth: int,
    ) -> None:
        projected = self._project_schema_to_type(schema, schema_type)
        if schema_type in _SCALAR_TYPES:
            self._emit_scalar(
                projected,
                schema_type,
                source,
                target,
                path=path,
            )
        elif schema_type == "object":
            self._emit_object(
                projected,
                source,
                target,
                path=path,
                depth=depth,
            )
        elif schema_type == "array":
            self._emit_array(
                projected,
                source,
                target,
                path=path,
                depth=depth,
            )
        else:  # pragma: no cover - guarded by validated JSON type names
            raise RuntimeError(f"unknown validated JSON type {schema_type!r}")

    def _emit_schema(
        self,
        schema: Mapping[str, Any] | bool,
        source: int,
        target: int,
        *,
        path: str,
        depth: int,
    ) -> None:
        # Applicators are handled before the type dispatch.  In particular,
        # treating a $ref as just another union branch would lose its call/return
        # behavior and turn recursive schemas back into static unrolling.
        if schema is False:
            return
        if schema is True:
            limit = self.profile.max_generic_nesting_depth
            remaining = (
                None
                if limit is None
                else min(limit, max(0, self.profile.max_nesting_depth - depth))
            )
            self.builder.call(
                source,
                self._generic_json_rule(remaining),
                target,
            )
            return

        if "allOf" in schema:
            raise SchemaPDACompileError(
                f"{path}/allOf requires parser-product semantics and is not "
                "implemented by the schema PDA MVP"
            )
        if "$ref" in schema:
            reference = schema["$ref"]
            if not isinstance(reference, str):
                raise SchemaPDACompileError(f"{path}/$ref must be a string")
            resolved, resolved_path = self._resolve_pointer(reference)
            if self._root_dialect not in {"04", "06", "07"}:
                self._assert_only(
                    schema,
                    frozenset(("$ref", "type")),
                    path=path,
                )
                names = _validated_type_names(schema, path=path)
                if names is not None:
                    allowed_atoms = _json_type_atoms(names)
                    target_support = self._emitted_type_support(resolved)
                    if target_support is None:
                        raise SchemaPDACompileError(
                            f"{path}/type intersects $ref {reference!r}, but "
                            "the target's type support is not statically provable"
                        )
                    if target_support.isdisjoint(allowed_atoms):
                        return
                    if not target_support.issubset(allowed_atoms):
                        raise SchemaPDACompileError(
                            f"{path}/type only partially overlaps $ref "
                            f"{reference!r}; general reference intersection is "
                            "not implemented by the schema PDA MVP"
                        )
            self.builder.call(
                source,
                self._rule_for(resolved, path=resolved_path, depth=depth),
                target,
            )
            return

        if "const" in schema or "enum" in schema:
            self._emit_finite(schema, source, target, path=path)
            return

        union_keyword = (
            "oneOf" if "oneOf" in schema else "anyOf" if "anyOf" in schema else None
        )
        if union_keyword is not None:
            self._assert_only(
                schema,
                frozenset((union_keyword, "type")),
                path=path,
            )
            alternatives = schema[union_keyword]
            if not isinstance(alternatives, Sequence) or isinstance(
                alternatives, (str, bytes)
            ):
                raise SchemaPDACompileError(f"{path}/{union_keyword} must be an array")
            type_names = _validated_type_names(schema, path=path)
            effective_alternatives: list[Mapping[str, Any] | bool]
            if type_names is None:
                effective_alternatives = list(alternatives)
            else:
                allowed_atoms = _json_type_atoms(type_names)
                effective_alternatives = []
                for index, alternative in enumerate(alternatives):
                    narrowed = self._intersect_schema_with_type(
                        alternative,
                        allowed_atoms,
                        path=f"{path}/{union_keyword}/{index}",
                    )
                    if narrowed is not False:
                        effective_alternatives.append(narrowed)
            provably_disjoint = self._oneof_is_provably_disjoint(
                effective_alternatives
            )
            if union_keyword == "oneOf" and not provably_disjoint:
                raise SchemaPDACompileError(
                    f"{path}/oneOf alternatives are not provably disjoint by "
                    "the schema PDA's conservative type/finite-value proof"
                )
            semantic_spec_id = None
            if len(effective_alternatives) >= 2 and provably_disjoint:
                semantic_spec_id = self.builder.semantic_choice_spec(
                    SemanticChoiceSpec(
                        kind=f"{union_keyword}_alternative",
                        path=f"{path}/{union_keyword}",
                        alternative_count=len(effective_alternatives),
                    )
                )
            for index, alternative in enumerate(effective_alternatives):
                branch_source = source
                if semantic_spec_id is not None:
                    branch_source = self.builder.state()
                    self.builder.semantic(
                        source,
                        branch_source,
                        spec_id=semantic_spec_id,
                        alternative_id=index,
                    )
                self.builder.call(
                    branch_source,
                    self._rule_for(
                        alternative,
                        path=f"{path}/{union_keyword}/{index}",
                        depth=depth,
                    ),
                    target,
                )
            return

        type_names = _validated_type_names(schema, path=path)
        if type_names is None:
            if any(
                key in schema
                for key in ("properties", "required", "additionalProperties")
            ):
                type_names = ("object",)
            elif any(key in schema for key in ("items", "minItems", "maxItems")):
                type_names = ("array",)
            elif _STRING_ASSERTION_HINTS.intersection(schema):
                # String assertions are inert on other JSON instance types.
                # Retaining their constrained string branch is a sound subset.
                type_names = ("string",)
            elif _NUMBER_ASSERTION_HINTS.intersection(schema):
                type_names = ("number",)
            else:
                self._assert_only(schema, frozenset(), path=path)
                limit = self.profile.max_generic_nesting_depth
                remaining = (
                    None
                    if limit is None
                    else min(
                        limit,
                        max(0, self.profile.max_nesting_depth - depth),
                    )
                )
                self.builder.call(
                    source,
                    self._generic_json_rule(remaining),
                    target,
                )
                return
        branch_types = _type_names_from_atoms(_json_type_atoms(type_names))
        type_spec_id = None
        if len(branch_types) >= 2:
            type_spec_id = self.builder.semantic_choice_spec(
                SemanticChoiceSpec(
                    kind="type_union",
                    path=f"{path}/type",
                    alternative_count=len(branch_types),
                )
            )
        for type_index, schema_type in enumerate(branch_types):
            branch_source = source
            if type_spec_id is not None:
                branch_source = self.builder.state()
                self.builder.semantic(
                    source,
                    branch_source,
                    spec_id=type_spec_id,
                    alternative_id=type_index,
                )
            self._emit_typed_branch(
                schema,
                schema_type,
                branch_source,
                target,
                path=path,
                depth=depth,
            )

    def _emit_finite(
        self,
        schema: Mapping[str, Any],
        source: int,
        target: int,
        *,
        path: str,
    ) -> None:
        values: list[Any]
        if "const" in schema:
            values = [schema["const"]]
        else:
            raw_values = schema["enum"]
            if not isinstance(raw_values, Sequence) or isinstance(
                raw_values, (str, bytes)
            ):
                raise SchemaPDACompileError(f"{path}/enum must be an array")
            values = list(raw_values)
        if "const" in schema and "enum" in schema:
            raw_enum = schema["enum"]
            if not isinstance(raw_enum, Sequence) or isinstance(raw_enum, (str, bytes)):
                raise SchemaPDACompileError(f"{path}/enum must be an array")
            values = [
                value
                for value in values
                if any(_json_values_equal(value, candidate) for candidate in raw_enum)
            ]
        type_names = _validated_type_names(schema, path=path)
        if type_names is not None:
            allowed_atoms = _json_type_atoms(type_names)
            values = [
                value for value in values if _json_value_atom(value) in allowed_atoms
            ]
        # A proven empty conjunction stays empty regardless of other valid
        # assertions (for example array + scalar enum + items). Preflight has
        # already checked the schema document; do not widen or coerce values.
        if not values:
            return
        self._assert_only(
            schema,
            frozenset(("const", "enum", "type")),
            path=path,
        )
        seen: set[bytes] = set()
        alternatives: list[tuple[bytes, tuple[int, ...]]] = []
        for value in values:
            literal = _literal_bytes(value)
            if literal in seen:
                continue
            seen.add(literal)
            alternatives.append(
                (
                    literal,
                    _literal_container_deltas(literal),
                )
            )
        if alternatives:
            semantic_spec_id = (
                self.builder.semantic_choice_spec(
                    SemanticChoiceSpec(
                        kind="enum_value",
                        path=f"{path}/enum",
                        alternative_count=len(alternatives),
                    )
                )
                if "enum" in schema and len(alternatives) >= 2
                else None
            )
            self.builder.literal_port_alternatives(
                source,
                alternatives,
                target,
                literal_kind="const" if "const" in schema else "enum",
                binding_path=(f"{path}/const" if "const" in schema else f"{path}/enum"),
                semantic_spec_id=semantic_spec_id,
            )

    def _emit_scalar(
        self,
        schema: Mapping[str, Any],
        schema_type: str,
        source: int,
        target: int,
        *,
        path: str,
    ) -> None:
        assert schema_type in _SCALAR_TYPES
        # Reuse the mature regular compiler for finite-state leaf constraints
        # (pattern/length/format/numeric bounds/not/conditionals). The PDA is
        # responsible only for recursive container structure and call stacks.
        # The regular JSON compiler places whitespace only in container
        # structure.  Cloning the profile here makes that ownership explicit
        # and prevents a future scalar feature from admitting whitespace
        # inside string/number lexical languages.
        scalar_profile = replace(self.profile, whitespace="none")
        try:
            automaton = _compile_scalar_automaton(
                _scalar_cache_json(schema),
                scalar_profile,
            )
        except (SchemaCompileError, TypeError, ValueError, UnicodeEncodeError) as error:
            raise SchemaPDACompileError(str(error)) from error
        self.builder.nfa(source, automaton, target)

    def _emit_json_whitespace_loop(self, state: int) -> None:
        """Accept JSON whitespace at one structural boundary only.

        A self-loop is the RTN equivalent of the regular compiler's
        ``[ \\t\\r\\n]*`` fragment.  Callers deliberately place it only after
        an opening delimiter, around ``:``/``,`` separators, and before a
        closing delimiter.  String/number NFAs never receive this loop.
        """

        if self.profile.whitespace == "json":
            for value in b" \t\r\n":
                self.builder.byte(state, value, state)
