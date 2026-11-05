"""Regular JSON/Python value-language lowering for SchemaCompiler."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from ...compiler.automata import ByteNFA, difference_dfas, intersect_dfas
from .lexical import _choice, _literal, json_string_automaton
from .normalization import (
    _NON_ASSERTION_KEYWORDS,
    _STANDARD_FORMAT_WITNESSES,
    SchemaCompileError,
    _json_pointer_part,
    _json_type_atoms,
    _json_type_names,
    _json_values_equal,
    _value_matches_json_type,
)
from .numbers import _bounded_integer, _json_integer_lexical, _json_number_lexical
from .strings import _bounded_ascii_json_string, _constrained_ascii_json_string
from .formats import EXPANDED_FORMATS
from .decimal_numbers import bounded_number


class _RegularValueCompilerMixin:
    def _intersect_schema_components(
        self,
        components: Sequence[Any],
        *,
        syntax: Literal["json", "python"],
        depth: int,
        ref_stack: tuple[str, ...],
    ) -> ByteNFA:
        # allOf and sibling assertions denote language intersection.  Product
        # construction can be expensive, but widening to union would be
        # unsound; the conjunction state budget therefore raises on excess.
        if not components:
            return self._generic_value(syntax=syntax, depth=depth)
        compiled = [
            self.compile_value(
                component,
                syntax=syntax,
                depth=depth,
                ref_stack=ref_stack,
            ).trim()
            for component in components
        ]
        return self._intersect_nfas(compiled)

    def _intersect_nfas(self, compiled: Sequence[ByteNFA]) -> ByteNFA:
        if len(compiled) == 1:
            return compiled[0]
        deterministic = [
            automaton.to_dfa(max_states=self.profile.max_conjunction_states).trim()
            for automaton in compiled
        ]
        return (
            intersect_dfas(
                *deterministic,
                max_states=self.profile.max_conjunction_states,
            )
            .trim()
            .to_nfa()
        )

    def _compile_supported_not(
        self,
        schema: Mapping[str, Any],
        *,
        syntax: Literal["json", "python"],
        depth: int,
        ref_stack: tuple[str, ...],
    ) -> ByteNFA:
        condition = schema["not"]
        kind = self._supported_not_kind(condition, path="$/not")
        if kind is None:
            raise SchemaCompileError(
                "not/complement is implemented only for boolean/empty, type, "
                "required-presence, regular ASCII pattern, resolved supported "
                "$ref, and finite const/enum conditions"
            )
        siblings = {
            key: value
            for key, value in schema.items()
            if key != "not" and key not in _NON_ASSERTION_KEYWORDS
        }

        def compile_siblings() -> ByteNFA:
            return self.compile_value(
                siblings if siblings else True,
                syntax=syntax,
                depth=depth,
                ref_stack=ref_stack,
            )

        if kind == "boolean":
            return ByteNFA.empty() if condition is True else compile_siblings()
        if kind == "always":
            return ByteNFA.empty()

        if kind == "type":
            assert isinstance(condition, Mapping)
            excluded_names = _json_type_names(condition["type"], path="$/not/type")
            assert excluded_names is not None
            allowed_atoms = {
                "null",
                "boolean",
                "integer",
                "non_integer_number",
                "string",
                "array",
                "object",
            }.difference(_json_type_atoms(excluded_names))
            allowed_names: list[str] = []
            for name in ("null", "boolean", "string", "array", "object"):
                if name in allowed_atoms:
                    allowed_names.append(name)
            if {"integer", "non_integer_number"}.issubset(allowed_atoms):
                allowed_names.append("number")
            elif "integer" in allowed_atoms:
                allowed_names.append("integer")
            elif "non_integer_number" in allowed_atoms:
                # Omitting this atom is a sound subset.  Recognizing decimal
                # spellings whose mathematical value is non-integral would
                # otherwise require a separate numeric-value automaton.
                self.warn(
                    "not/type complement omits the non-integer-number-only "
                    "serialization subset"
                )
            if not allowed_names:
                return ByteNFA.empty()
            complement = {"type": allowed_names}
            if not siblings:
                return self.compile_value(
                    complement,
                    syntax=syntax,
                    depth=depth,
                    ref_stack=ref_stack,
                )
            return self._intersect_schema_components(
                (siblings, complement),
                syntax=syntax,
                depth=depth,
                ref_stack=ref_stack,
            )

        if kind == "ref":
            assert isinstance(condition, Mapping)
            ref = condition["$ref"]
            assert isinstance(ref, str)
            recursive_step = ref in ref_stack
            recursive_unrolls = len(ref_stack) - len(set(ref_stack))
            if recursive_step and recursive_unrolls >= self.profile.max_nesting_depth:
                raise SchemaCompileError(
                    f"recursive schema exceeds max_nesting_depth="
                    f"{self.profile.max_nesting_depth}"
                )
            self.warn("not/$ref compiled through its resolved in-document target")
            return self._compile_supported_not(
                {**siblings, "not": self._resolve_ref(ref)},
                syntax=syntax,
                # Reference traversal never adds an emitted JSON container.
                # Repeated references are guarded independently above by the
                # number of repeated entries in this call path.
                depth=depth,
                ref_stack=ref_stack + (ref,),
            )

        if kind == "required":
            assert isinstance(condition, Mapping)
            forbidden_sets = self._not_required_forbidden_sets(condition, path="$/not")
            assert forbidden_sets is not None
            object_local = {
                "type",
                "properties",
                "required",
                "additionalProperties",
                "minProperties",
                "maxProperties",
                "dependencies",
                "dependentRequired",
                "patternProperties",
                "propertyNames",
                "x-fa-python-container",
            }
            if not set(siblings).issubset(object_local):
                raise SchemaCompileError(
                    "not/required is supported only with direct object-local siblings"
                )
            sibling_types = _json_type_names(siblings.get("type"), path="$")
            if sibling_types is not None and "object" not in _json_type_atoms(
                sibling_types
            ):
                return ByteNFA.empty()
            base = dict(siblings)
            base["type"] = "object"
            properties = base.get("properties", {})
            if not isinstance(properties, Mapping):
                raise SchemaCompileError("properties must be an object")
            augmented_properties = dict(properties)
            additional = base.get("additionalProperties", True)
            missing_candidates = frozenset().union(*forbidden_sets)
            for name in missing_candidates:
                if name in augmented_properties or additional is False:
                    continue
                augmented_properties[name] = True if additional is True else additional
            base["properties"] = augmented_properties
            self.warn(
                "not condition compiled as a required-key-absence "
                "schema-sound canonical subset"
            )
            alternatives = [
                self._object(
                    base,
                    syntax=syntax,
                    depth=depth,
                    ref_stack=ref_stack,
                    forbidden_names=forbidden,
                )
                for forbidden in forbidden_sets
            ]
            return _choice(alternatives)

        if kind == "pattern":
            assert isinstance(condition, Mapping)
            # Difference is safe only relative to a base language for which
            # the condition automaton is complete.  Restricting the candidate
            # language to canonical unescaped ASCII strings makes JSON Schema
            # code-point lengths and the regular pattern automaton exact on
            # every emitted byte string.  Non-ASCII and escaped spellings are
            # deliberately omitted rather than risking an under-approximate
            # excluded language.
            ascii_strings = _bounded_ascii_json_string(
                0,
                None,
                profile=self.profile,
                warn=self.warn,
            )
            if siblings:
                base = self._intersect_nfas((compile_siblings(), ascii_strings))
            else:
                base = ascii_strings
            excluded = _constrained_ascii_json_string(
                {"pattern": condition["pattern"]},
                profile=self.profile,
                warn=self.warn,
            )
            result = difference_dfas(
                base.to_dfa(max_states=self.profile.max_conjunction_states),
                excluded.to_dfa(max_states=self.profile.max_conjunction_states),
                max_states=self.profile.max_conjunction_states,
            ).trim()
            self.warn(
                "not/pattern compiled exactly over the canonical unescaped-ASCII "
                "schema-sound subset"
            )
            return result.to_nfa()

        if kind == "array_count":
            assert isinstance(condition, Mapping)
            violation_schemas: list[dict[str, Any]] = []
            minimum = condition.get("minItems", 0)
            maximum = condition.get("maxItems")
            assert isinstance(minimum, int) and not isinstance(minimum, bool)
            assert maximum is None or (
                isinstance(maximum, int) and not isinstance(maximum, bool)
            )
            if minimum > 0:
                violation_schemas.append(
                    {"type": "array", "minItems": 0, "maxItems": minimum - 1}
                )
            if maximum is not None:
                violation_schemas.append(
                    {
                        "type": "array",
                        "minItems": maximum + 1,
                        "maxItems": maximum + 1,
                    }
                )
            components = siblings if siblings else True
            alternatives = [
                self._intersect_schema_components(
                    (components, violation),
                    syntax=syntax,
                    depth=depth,
                    ref_stack=ref_stack,
                )
                for violation in violation_schemas
            ]
            self.warn(
                "not/array cardinality compiled as an outside-bound "
                "schema-sound canonical subset"
            )
            return _choice(alternatives)

        if kind == "property":
            assert isinstance(condition, Mapping)
            properties = condition["properties"]
            assert isinstance(properties, Mapping)
            components = siblings if siblings else True
            alternatives: list[ByteNFA] = []
            for name, subschema in properties.items():
                assert isinstance(name, str)
                if (
                    self._supported_not_kind(
                        subschema,
                        path=f"$/not/properties/{_json_pointer_part(name)}",
                    )
                    is None
                ):
                    continue
                violation = {
                    "type": "object",
                    "properties": {name: {"not": subschema}},
                    "required": [name],
                }
                alternatives.append(
                    self._intersect_schema_components(
                        (components, violation),
                        syntax=syntax,
                        depth=depth,
                        ref_stack=ref_stack,
                    )
                )
            self.warn(
                "not/properties compiled by emitting a present property that "
                "violates its subschema"
            )
            return _choice(alternatives)

        assert kind == "finite" and isinstance(condition, Mapping)
        finite_constraints: list[tuple[Any, ...]] = []
        if "const" in condition:
            finite_constraints.append((condition["const"],))
        if "enum" in condition:
            finite_constraints.append(self._deduplicate_json_values(condition["enum"]))
        excluded = finite_constraints[0]
        for values in finite_constraints[1:]:
            excluded = self._intersect_json_values(excluded, values)
        condition_types = _json_type_names(condition.get("type"), path="$/not")
        if condition_types is not None:
            excluded = tuple(
                value
                for value in excluded
                if _value_matches_json_type(value, condition_types)
            )
        if not excluded:
            return compile_siblings()

        candidates: list[Any] = [
            None,
            False,
            True,
            0,
            1,
            -1,
            "",
            "a",
            "x",
            [],
            {},
        ]
        sibling_finite = self._oneof_finite_values(siblings) if siblings else None
        if sibling_finite is not None:
            candidates.extend(sibling_finite)
        candidates = list(self._deduplicate_json_values(candidates))
        allowed = [
            value
            for value in candidates
            if not any(_json_values_equal(value, denied) for denied in excluded)
        ]
        if not allowed:
            return ByteNFA.empty()
        self.warn(
            "not with finite const/enum condition compiled as a finite "
            "canonical schema-sound subset"
        )
        literals = _choice(
            self._literal_value(value, syntax=syntax) for value in allowed
        )
        return self._intersect_nfas((literals, compile_siblings()))

    # ------------------------------------------------------------------
    # Applicator lowering and central value dispatch
    # ------------------------------------------------------------------

    def _compile_conditional_subset(
        self,
        schema: Mapping[str, Any],
        *,
        syntax: Literal["json", "python"],
        depth: int,
        ref_stack: tuple[str, ...],
    ) -> ByteNFA:
        """Lower one active conditional to a provably valid branch subset.

        For a non-constant condition ``I`` the emitted language is
        ``siblings AND I AND then`` (with an implicit true ``then``).  Every
        emitted instance therefore selects and satisfies the true branch; the
        false branch is deliberately omitted.  Boolean conditions are known
        exactly, so selecting their actual branch loses no conditional
        semantics and avoids turning ``if: false`` into an empty language.
        """

        siblings = {
            key: value
            for key, value in schema.items()
            if key not in {"if", "then", "else"} and key not in _NON_ASSERTION_KEYWORDS
        }
        condition = schema["if"]
        if "then" not in schema and "else" not in schema:
            # Defensive fallback for callers bypassing dialect preparation.
            return self.compile_value(
                siblings if siblings else True,
                syntax=syntax,
                depth=depth,
                ref_stack=ref_stack,
            )

        components: list[Any] = [siblings] if siblings else []
        if condition is True:
            if "then" in schema:
                components.append(schema["then"])
            self.warn("boolean-true conditional compiled through its exact then branch")
        elif condition is False:
            if "else" in schema:
                components.append(schema["else"])
            self.warn(
                "boolean-false conditional compiled through its exact else branch"
            )
        else:
            components.append(condition)
            if "then" in schema:
                components.append(schema["then"])
            self.warn(
                "if/then/else compiled as a schema-sound true-branch-only "
                "canonical subset"
            )
        return self._intersect_schema_components(
            components,
            syntax=syntax,
            depth=depth,
            ref_stack=ref_stack,
        )

    def compile_value(
        self,
        schema: Any,
        *,
        syntax: Literal["json", "python"] = "json",
        depth: int = 0,
        ref_stack: tuple[str, ...] = (),
    ) -> ByteNFA:
        # Dispatch order is semantically significant.  Applicators and $ref
        # are handled before the simple type switch so that a scalar-looking
        # sibling cannot make an unsupported/contradictory assertion vanish.
        # Every returned fragment consumes exactly one serialized value.
        if schema is False:
            return ByteNFA.empty()
        if schema is True or schema is None:
            return self._generic_value(syntax=syntax, depth=depth)
        if not isinstance(schema, Mapping):
            raise SchemaCompileError(
                f"schema must be an object or boolean, got {type(schema).__name__}"
            )
        if "allOf" in schema:
            alternatives = schema["allOf"]
            if not isinstance(alternatives, Sequence) or isinstance(
                alternatives, (str, bytes)
            ):
                raise SchemaCompileError("allOf must be an array")
            semantic_siblings = {
                key: value
                for key, value in schema.items()
                if key != "allOf" and key not in _NON_ASSERTION_KEYWORDS
            }
            components = list(alternatives)
            if semantic_siblings:
                components.append(semantic_siblings)
            return self._intersect_schema_components(
                components,
                syntax=syntax,
                depth=depth,
                ref_stack=ref_stack,
            )
        if "$ref" in schema:
            ref = schema["$ref"]
            if not isinstance(ref, str):
                raise SchemaCompileError("$ref must be a string")
            recursive_step = ref in ref_stack
            recursive_unrolls = len(ref_stack) - len(set(ref_stack))
            if recursive_step and recursive_unrolls >= self.profile.max_nesting_depth:
                raise SchemaCompileError(
                    f"recursive schema exceeds max_nesting_depth={self.profile.max_nesting_depth}"
                )
            referenced = self.compile_value(
                self._resolve_ref(ref),
                syntax=syntax,
                # Reference indirection is not instance nesting.  Counting
                # every ordinary $ref here made long acyclic definition
                # chains consume max_nesting_depth before any `{` or `[` was
                # emitted.  Repeated-reference unrolling is guarded by the
                # call-path multiplicity above instead of this depth value.
                depth=depth,
                ref_stack=ref_stack + (ref,),
            )
            semantic_siblings = {
                key: value
                for key, value in schema.items()
                if key != "$ref" and key not in _NON_ASSERTION_KEYWORDS
            }
            if not semantic_siblings:
                return referenced
            sibling = self.compile_value(
                semantic_siblings,
                syntax=syntax,
                depth=depth,
                ref_stack=ref_stack,
            )
            return self._intersect_nfas((referenced, sibling))
        if "const" in schema:
            literal = self._literal_value(schema["const"], syntax=syntax)
            semantic_siblings = {
                key: value
                for key, value in schema.items()
                if key != "const" and key not in _NON_ASSERTION_KEYWORDS
            }
            if not semantic_siblings:
                return literal
            sibling = self.compile_value(
                semantic_siblings,
                syntax=syntax,
                depth=depth,
                ref_stack=ref_stack,
            )
            return self._intersect_nfas((literal, sibling))
        if "enum" in schema:
            values = schema["enum"]
            if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
                raise SchemaCompileError("enum must be an array")
            literals = _choice(
                self._literal_value(value, syntax=syntax) for value in values
            )
            semantic_siblings = {
                key: value
                for key, value in schema.items()
                if key != "enum" and key not in _NON_ASSERTION_KEYWORDS
            }
            if not semantic_siblings:
                return literals
            sibling = self.compile_value(
                semantic_siblings,
                syntax=syntax,
                depth=depth,
                ref_stack=ref_stack,
            )
            return self._intersect_nfas((literals, sibling))
        union_keyword = "oneOf" if "oneOf" in schema else "anyOf"
        alternatives = schema.get(union_keyword)
        if alternatives is not None:
            if not isinstance(alternatives, Sequence):
                raise SchemaCompileError(f"{union_keyword} must be an array")
            union = _choice(
                self.compile_value(
                    option,
                    syntax=syntax,
                    depth=depth,
                    ref_stack=ref_stack,
                )
                for option in alternatives
            )
            semantic_siblings = {
                key: value
                for key, value in schema.items()
                if key != union_keyword and key not in _NON_ASSERTION_KEYWORDS
            }
            if not semantic_siblings:
                return union
            sibling = self.compile_value(
                semantic_siblings,
                syntax=syntax,
                depth=depth,
                ref_stack=ref_stack,
            )
            return self._intersect_nfas((union, sibling))
        if "not" in schema:
            return self._compile_supported_not(
                schema,
                syntax=syntax,
                depth=depth,
                ref_stack=ref_stack,
            )
        if "if" in schema:
            return self._compile_conditional_subset(
                schema,
                syntax=syntax,
                depth=depth,
                ref_stack=ref_stack,
            )

        schema_type = schema.get("type")
        if isinstance(schema_type, Sequence) and not isinstance(schema_type, str):
            return _choice(
                self.compile_value(
                    {**schema, "type": item},
                    syntax=syntax,
                    depth=depth,
                    ref_stack=ref_stack,
                )
                for item in schema_type
            )
        if schema_type is None:
            if any(
                key in schema
                for key in (
                    "properties",
                    "required",
                    "additionalProperties",
                    "minProperties",
                    "maxProperties",
                    "dependencies",
                    "dependentRequired",
                    "dependentSchemas",
                    "patternProperties",
                    "propertyNames",
                    "unevaluatedProperties",
                )
            ):
                schema_type = "object"
            elif any(
                key in schema for key in ("minLength", "maxLength", "pattern", "format")
            ):
                # JSON Schema length assertions ignore non-string instances.
                # Emitting only satisfying strings is a sound subset.
                schema_type = "string"
            elif any(
                key in schema
                for key in (
                    "items",
                    "prefixItems",
                    "minItems",
                    "maxItems",
                    "uniqueItems",
                    "contains",
                    "minContains",
                    "maxContains",
                )
            ):
                # Array assertions ignore non-array instances.  Emitting only
                # a satisfying array language is a schema-sound subset.
                schema_type = "array"
            elif any(
                key in schema
                for key in (
                    "minimum",
                    "maximum",
                    "exclusiveMinimum",
                    "exclusiveMaximum",
                    "multipleOf",
                )
            ):
                # Numeric assertions are validation-inert for non-numbers.
                # Decimal number instances form a regular, schema-sound
                # subset and allow these assertions to participate in
                # conditionals and `contains` without pretending to compile
                # the full real-number value semantics.
                self.warn(
                    "untyped numeric assertions compiled as a number-only schema-sound subset"
                )
                schema_type = "number"
            else:
                self.warn("schema without type compiled as bounded generic value")
                return self._generic_value(syntax=syntax, depth=depth)

        if schema_type == "null":
            return _literal("null" if syntax == "json" else "None")
        if schema_type == "boolean":
            return _choice(
                (_literal("true"), _literal("false"))
                if syntax == "json"
                else (_literal("True"), _literal("False"))
            )
        if schema_type == "integer":
            bounded = _bounded_integer(schema, self.profile)
            if bounded is not None:
                return bounded
            return _json_integer_lexical()
        if schema_type == "number":
            if any(
                key in schema
                for key in (
                    "minimum",
                    "maximum",
                    "exclusiveMinimum",
                    "exclusiveMaximum",
                    "multipleOf",
                )
            ):
                self.warn(
                    "bounded numbers retain fixed-point decimal values; scientific "
                    "serialization uses the documented exponent profile [-16,16] "
                    "(multipleOf: fixed-point and exponent zero)"
                )
                return bounded_number(schema, self.profile)
            return _json_number_lexical()
        if schema_type == "string":
            format_name = schema.get("format")
            if format_name in EXPANDED_FORMATS:
                self.warn(f"format {format_name!r} compiled as a general ASCII format language")
            elif format_name in _STANDARD_FORMAT_WITNESSES:
                self.warn(
                    f"format {format_name!r} compiled as a finite canonical "
                    "schema-sound subset"
                )
            elif format_name is not None:
                self.warn(
                    f"unknown/vendor format {format_name!r} treated as a "
                    "standard JSON Schema annotation"
                )
            if "pattern" in schema or format_name in _STANDARD_FORMAT_WITNESSES or format_name in EXPANDED_FORMATS:
                self.warn(
                    "string pattern/format compiled over a canonical "
                    "unescaped-ASCII instance subset"
                )
                return _constrained_ascii_json_string(
                    schema,
                    profile=self.profile,
                    warn=self.warn,
                )
            if "minLength" in schema or "maxLength" in schema:
                minimum = schema.get("minLength", 0)
                maximum = schema.get("maxLength")
                if maximum is not None and maximum < minimum:
                    return ByteNFA.empty()
                self.warn(
                    "string length assertion compiled as an unescaped-ASCII "
                    "canonical subset"
                )
                return _bounded_ascii_json_string(
                    minimum,
                    maximum,
                    profile=self.profile,
                    warn=self.warn,
                )
            return json_string_automaton()
        if schema_type == "array":
            if depth >= self.profile.max_nesting_depth:
                raise SchemaCompileError(
                    "array nesting exceeds profile max_nesting_depth"
                )
            if syntax == "python" and schema.get("x-fa-python-container") == "tuple":
                return self._tuple(
                    schema,
                    depth=depth,
                    ref_stack=ref_stack,
                )
            return self._array(schema, syntax=syntax, depth=depth, ref_stack=ref_stack)
        if schema_type == "object":
            if depth >= self.profile.max_nesting_depth:
                raise SchemaCompileError(
                    "object nesting exceeds profile max_nesting_depth"
                )
            return self._object(schema, syntax=syntax, depth=depth, ref_stack=ref_stack)
        raise SchemaCompileError(f"unsupported schema type: {schema_type!r}")

    def _literal_value(
        self, value: Any, *, syntax: Literal["json", "python"]
    ) -> ByteNFA:
        if syntax == "json":
            try:
                rendered = json.dumps(
                    value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
                )
            except (TypeError, ValueError) as exc:
                raise SchemaCompileError(
                    f"value is not JSON serializable: {value!r}"
                ) from exc
        else:
            if value is None:
                rendered = "None"
            elif value is True:
                rendered = "True"
            elif value is False:
                rendered = "False"
            elif isinstance(value, str):
                rendered = json.dumps(value, ensure_ascii=False)
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                if isinstance(value, float) and not math.isfinite(value):
                    raise SchemaCompileError("non-finite numbers are unsupported")
                rendered = repr(value)
            elif isinstance(value, list):
                rendered = (
                    "["
                    + ",".join(
                        self._literal_text(item, syntax="python") for item in value
                    )
                    + "]"
                )
            elif isinstance(value, Mapping):
                rendered = (
                    "{"
                    + ",".join(
                        f"{json.dumps(str(key), ensure_ascii=False)}:{self._literal_text(item, syntax='python')}"
                        for key, item in value.items()
                    )
                    + "}"
                )
            else:
                raise SchemaCompileError(f"unsupported Python literal: {value!r}")
        return _literal(rendered)

    def _literal_text(self, value: Any, *, syntax: Literal["json", "python"]) -> str:
        if syntax == "json":
            return json.dumps(
                value, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            )
        if value is None:
            return "None"
        if value is True:
            return "True"
        if value is False:
            return "False"
        if isinstance(value, str):
            return json.dumps(value, ensure_ascii=False)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return repr(value)
        if isinstance(value, list):
            return (
                "["
                + ",".join(self._literal_text(item, syntax=syntax) for item in value)
                + "]"
            )
        if isinstance(value, Mapping):
            return (
                "{"
                + ",".join(
                    f"{json.dumps(str(key), ensure_ascii=False)}:{self._literal_text(item, syntax=syntax)}"
                    for key, item in value.items()
                )
                + "}"
            )
        raise SchemaCompileError(f"unsupported literal: {value!r}")



__all__ = ["_RegularValueCompilerMixin"]
