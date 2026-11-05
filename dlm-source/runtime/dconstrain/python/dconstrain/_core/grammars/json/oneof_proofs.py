"""Conservative disjointness proofs for regular ``oneOf`` lowering."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from typing import Any

from .normalization import (
    _NON_ASSERTION_KEYWORDS,
    SchemaCompileError,
    _json_type_atoms,
    _json_type_names,
    _json_value_type_atom,
    _json_values_equal,
    _value_matches_json_type,
)
from .strings import (
    _regex_branch_literal_prefixes,
    _regular_pattern_matches_literal,
)


class _OneOfProofMixin:
    """One-sided disjointness proofs for ``oneOf`` branches."""

    @staticmethod
    def _deduplicate_json_values(values: Iterable[Any]) -> tuple[Any, ...]:
        unique: list[Any] = []
        for value in values:
            if not any(_json_values_equal(value, previous) for previous in unique):
                unique.append(value)
        return tuple(unique)

    @classmethod
    def _intersect_json_values(
        cls,
        left: Sequence[Any],
        right: Sequence[Any],
    ) -> tuple[Any, ...]:
        return cls._deduplicate_json_values(
            value
            for value in left
            if any(_json_values_equal(value, candidate) for candidate in right)
        )

    def _oneof_type_support(
        self,
        schema: Any,
        *,
        path: str,
        ref_stack: tuple[str, ...] = (),
    ) -> frozenset[str] | None:
        """Conservative semantic type support for a ``oneOf`` branch.

        A returned set is an upper bound on the branch's possible JSON type
        atoms.  ``None`` means that no useful upper bound was proved.  Local
        references and conjunctions are followed so common nullable-ref and
        ref-to-ref unions do not need redundant ``type`` siblings.
        """

        if schema is False:
            return frozenset()
        if schema is True or not isinstance(schema, Mapping):
            return None

        constraints: list[frozenset[str]] = []
        names = _json_type_names(schema.get("type"), path=path)
        if names is not None:
            constraints.append(_json_type_atoms(names))
        if "const" in schema:
            constraints.append(frozenset((_json_value_type_atom(schema["const"]),)))
        if "enum" in schema:
            constraints.append(
                frozenset(_json_value_type_atom(value) for value in schema["enum"])
            )

        ref = schema.get("$ref")
        if isinstance(ref, str) and ref not in ref_stack:
            constraints_from_ref = self._oneof_type_support(
                self._resolve_ref(ref),
                path=f"{path}/$ref",
                ref_stack=ref_stack + (ref,),
            )
            if constraints_from_ref is not None:
                constraints.append(constraints_from_ref)

        if "allOf" in schema:
            for index, component in enumerate(schema["allOf"]):
                support = self._oneof_type_support(
                    component,
                    path=f"{path}/allOf/{index}",
                    ref_stack=ref_stack,
                )
                if support is not None:
                    constraints.append(support)

        for union_keyword in ("anyOf", "oneOf"):
            if union_keyword not in schema:
                continue
            alternatives = [
                self._oneof_type_support(
                    alternative,
                    path=f"{path}/{union_keyword}/{index}",
                    ref_stack=ref_stack,
                )
                for index, alternative in enumerate(schema[union_keyword])
            ]
            if all(support is not None for support in alternatives):
                constraints.append(
                    frozenset().union(
                        *(support for support in alternatives if support is not None)
                    )
                )

        if not constraints:
            return None
        result = constraints[0]
        for constraint in constraints[1:]:
            result = result.intersection(constraint)
        return result

    def _oneof_finite_values(
        self,
        schema: Any,
        *,
        ref_stack: tuple[str, ...] = (),
    ) -> tuple[Any, ...] | None:
        """Return a finite upper bound on a branch's possible values."""

        if schema is False:
            return ()
        if schema is True or not isinstance(schema, Mapping):
            return None

        constraints: list[tuple[Any, ...]] = []
        if "const" in schema:
            constraints.append((schema["const"],))
        if "enum" in schema:
            constraints.append(self._deduplicate_json_values(schema["enum"]))

        ref = schema.get("$ref")
        if isinstance(ref, str) and ref not in ref_stack:
            finite = self._oneof_finite_values(
                self._resolve_ref(ref),
                ref_stack=ref_stack + (ref,),
            )
            if finite is not None:
                constraints.append(finite)

        if "allOf" in schema:
            for component in schema["allOf"]:
                finite = self._oneof_finite_values(
                    component,
                    ref_stack=ref_stack,
                )
                if finite is not None:
                    constraints.append(finite)

        for union_keyword in ("anyOf", "oneOf"):
            if union_keyword not in schema:
                continue
            alternatives = [
                self._oneof_finite_values(
                    alternative,
                    ref_stack=ref_stack,
                )
                for alternative in schema[union_keyword]
            ]
            if all(values is not None for values in alternatives):
                constraints.append(
                    self._deduplicate_json_values(
                        value
                        for values in alternatives
                        if values is not None
                        for value in values
                    )
                )

        if not constraints:
            return None
        result = constraints[0]
        for constraint in constraints[1:]:
            result = self._intersect_json_values(result, constraint)
        return result

    def _oneof_value_is_provably_rejected(
        self,
        schema: Any,
        value: Any,
        *,
        ref_stack: tuple[str, ...] = (),
    ) -> bool:
        """Whether one finite JSON value is certainly invalid for ``schema``.

        The proof is intentionally one-sided.  It handles exact basic types,
        finite values, string assertions, numeric assertions, local refs, and
        conjunction/union structure.  Unknown cases return false rather than
        guessing validity.  In particular, regex rejection is used only when
        interegular and Python's ``re.search`` agree for this exact literal.
        """

        if schema is False:
            return True
        if schema is True or not isinstance(schema, Mapping):
            return False

        names = _json_type_names(schema.get("type"), path="$/oneOf")
        if names is not None and not _value_matches_json_type(value, names):
            return True
        if "const" in schema and not _json_values_equal(value, schema["const"]):
            return True
        if "enum" in schema and not any(
            _json_values_equal(value, candidate) for candidate in schema["enum"]
        ):
            return True

        ref = schema.get("$ref")
        if isinstance(ref, str) and ref not in ref_stack:
            try:
                referenced = self._resolve_ref(ref)
            except SchemaCompileError:
                referenced = None
            if referenced is not None and self._oneof_value_is_provably_rejected(
                referenced,
                value,
                ref_stack=ref_stack + (ref,),
            ):
                return True

        if "allOf" in schema and any(
            self._oneof_value_is_provably_rejected(
                component,
                value,
                ref_stack=ref_stack,
            )
            for component in schema["allOf"]
        ):
            return True
        for union_keyword in ("anyOf", "oneOf"):
            if union_keyword in schema and all(
                self._oneof_value_is_provably_rejected(
                    alternative,
                    value,
                    ref_stack=ref_stack,
                )
                for alternative in schema[union_keyword]
            ):
                # Proving that every branch rejects is sufficient for both
                # applicators.  We intentionally do not reason about the
                # multiple-matching rejection case of oneOf here.
                return True

        if isinstance(value, str):
            if "minLength" in schema and len(value) < schema["minLength"]:
                return True
            if "maxLength" in schema and len(value) > schema["maxLength"]:
                return True
            pattern = schema.get("pattern")
            if isinstance(pattern, str):
                prefixes = _regex_branch_literal_prefixes(
                    pattern,
                    max_branches=max(1, self.profile.max_pattern_length),
                )
                if prefixes is not None and not any(
                    value.startswith(prefix) for prefix in prefixes
                ):
                    return True
                try:
                    if not _regular_pattern_matches_literal(
                        pattern,
                        value,
                        profile=self.profile,
                    ):
                        return True
                except SchemaCompileError:
                    # A dialect disagreement cannot justify disjointness.
                    pass

        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if is_number:
            exact_value = Fraction(str(value))
            for keyword_name, comparison in (
                ("minimum", lambda left, right: left < right),
                ("maximum", lambda left, right: left > right),
                ("exclusiveMinimum", lambda left, right: left <= right),
                ("exclusiveMaximum", lambda left, right: left >= right),
            ):
                if keyword_name in schema and comparison(
                    exact_value,
                    Fraction(str(schema[keyword_name])),
                ):
                    return True
            if "multipleOf" in schema:
                quotient = exact_value / Fraction(str(schema["multipleOf"]))
                if quotient.denominator != 1:
                    return True
        return False

    def _oneof_string_prefixes(
        self,
        schema: Any,
        *,
        ref_stack: tuple[str, ...] = (),
    ) -> tuple[str, ...] | None:
        """Return literal start prefixes guaranteed by one branch."""

        if not isinstance(schema, Mapping):
            return None
        # Pattern constrains strings only. A known non-string type must not
        # acquire a prefix guarantee merely from an inapplicable pattern.
        support = self._oneof_type_support(schema, path="$/oneOf", ref_stack=ref_stack)
        if support is not None and not support.issubset({"string"}):
            return None
        pattern = schema.get("pattern")
        if isinstance(pattern, str):
            prefixes = _regex_branch_literal_prefixes(
                pattern,
                max_branches=max(1, self.profile.max_pattern_length),
            )
            if prefixes is not None:
                return prefixes
        ref = schema.get("$ref")
        if isinstance(ref, str) and ref not in ref_stack:
            try:
                referenced = self._resolve_ref(ref)
            except SchemaCompileError:
                referenced = None
            prefixes = (
                None
                if referenced is None
                else self._oneof_string_prefixes(
                    referenced,
                    ref_stack=ref_stack + (ref,),
                )
            )
            if prefixes is not None:
                return prefixes
        for component in schema.get("allOf", ()):
            prefixes = self._oneof_string_prefixes(
                component,
                ref_stack=ref_stack,
            )
            if prefixes is not None:
                return prefixes
        for union_keyword in ("anyOf", "oneOf"):
            if union_keyword not in schema:
                continue
            alternatives = [
                self._oneof_string_prefixes(
                    alternative,
                    ref_stack=ref_stack,
                )
                for alternative in schema[union_keyword]
            ]
            if all(prefixes is not None for prefixes in alternatives):
                return tuple(
                    dict.fromkeys(
                        prefix
                        for prefixes in alternatives
                        if prefixes is not None
                        for prefix in prefixes
                    )
                )
        return None

    def _oneof_not_required_absent_names(
        self,
        condition: Any,
        *,
        ref_stack: tuple[str, ...] = (),
    ) -> frozenset[str]:
        """Keys guaranteed absent by a narrowly recognized ``not`` schema."""

        if not isinstance(condition, Mapping):
            return frozenset()
        semantic = set(condition).difference(_NON_ASSERTION_KEYWORDS)
        if semantic == {"required"}:
            required = condition["required"]
            if (
                isinstance(required, Sequence)
                and not isinstance(required, (str, bytes))
                and len(required) == 1
                and isinstance(required[0], str)
            ):
                # not(required[x]) is exactly the assertion that x is absent
                # for object instances.
                return frozenset((required[0],))
        if semantic == {"$ref"}:
            ref = condition["$ref"]
            if isinstance(ref, str) and ref not in ref_stack:
                try:
                    referenced = self._resolve_ref(ref)
                except SchemaCompileError:
                    return frozenset()
                return self._oneof_not_required_absent_names(
                    referenced,
                    ref_stack=ref_stack + (ref,),
                )
        return frozenset()

    @staticmethod
    def _oneof_prefix_sets_are_disjoint(
        left: Sequence[str],
        right: Sequence[str],
    ) -> bool:
        return all(
            not left_prefix.startswith(right_prefix)
            and not right_prefix.startswith(left_prefix)
            for left_prefix in left
            for right_prefix in right
        )

    def _oneof_emits_only_objects(
        self,
        schema: Any,
        *,
        ref_stack: tuple[str, ...] = (),
    ) -> bool:
        """Whether the canonical compiler branch can emit only objects."""

        if schema is False:
            return True
        if schema is True or not isinstance(schema, Mapping):
            return False
        names = _json_type_names(schema.get("type"), path="$")
        if names is not None and _json_type_atoms(names) == frozenset(("object",)):
            return True
        finite = self._oneof_finite_values(schema, ref_stack=ref_stack)
        if finite is not None and all(isinstance(value, Mapping) for value in finite):
            return True
        if names is None and any(
            key in schema
            for key in (
                "properties",
                "required",
                "additionalProperties",
                "minProperties",
                "maxProperties",
                "dependencies",
                "dependentRequired",
                "patternProperties",
                "propertyNames",
            )
        ):
            return True
        ref = schema.get("$ref")
        if (
            isinstance(ref, str)
            and ref not in ref_stack
            and self._oneof_emits_only_objects(
                self._resolve_ref(ref),
                ref_stack=ref_stack + (ref,),
            )
        ):
            return True
        if "allOf" in schema and any(
            self._oneof_emits_only_objects(component, ref_stack=ref_stack)
            for component in schema["allOf"]
        ):
            return True
        for union_keyword in ("anyOf", "oneOf"):
            if union_keyword in schema and all(
                self._oneof_emits_only_objects(
                    alternative,
                    ref_stack=ref_stack,
                )
                for alternative in schema[union_keyword]
            ):
                return True
        return False

    def _oneof_object_facts(
        self,
        schema: Any,
        *,
        ref_stack: tuple[str, ...] = (),
    ) -> tuple[
        frozenset[str],
        Mapping[str, tuple[Any, ...]],
        Mapping[str, tuple[Any, ...]],
        tuple[frozenset[str], ...],
        frozenset[str],
    ]:
        """Collect conjunctive required/property facts for object branches."""

        if not isinstance(schema, Mapping):
            return frozenset(), {}, {}, (), frozenset()
        required: set[str] = set()
        property_constraints: dict[str, list[tuple[Any, ...]]] = {}
        property_schemas: dict[str, list[Any]] = {}
        closed_key_sets: list[frozenset[str]] = []
        absent: set[str] = set()

        def absorb(component: Any, stack: tuple[str, ...]) -> None:
            if not isinstance(component, Mapping):
                return
            required.update(component.get("required", ()))
            properties = component.get("properties", {})
            if isinstance(properties, Mapping):
                for name, property_schema in properties.items():
                    property_schemas.setdefault(name, []).append(property_schema)
                    finite = self._oneof_finite_values(
                        property_schema,
                        ref_stack=stack,
                    )
                    if finite is not None:
                        property_constraints.setdefault(name, []).append(finite)
                if component.get("additionalProperties") is False and not component.get(
                    "patternProperties"
                ):
                    closed_key_sets.append(frozenset(properties))
            if "not" in component:
                absent.update(
                    self._oneof_not_required_absent_names(
                        component["not"],
                        ref_stack=stack,
                    )
                )
            ref = component.get("$ref")
            if isinstance(ref, str) and ref not in stack:
                absorb(self._resolve_ref(ref), stack + (ref,))
            for child in component.get("allOf", ()):
                absorb(child, stack)

        absorb(schema, ref_stack)
        finite_properties: dict[str, tuple[Any, ...]] = {}
        for name, constraints in property_constraints.items():
            values = constraints[0]
            for constraint in constraints[1:]:
                values = self._intersect_json_values(values, constraint)
            finite_properties[name] = values
        return (
            frozenset(required),
            finite_properties,
            {
                name: tuple(constraints)
                for name, constraints in property_schemas.items()
            },
            tuple(closed_key_sets),
            frozenset(absent),
        )

    # ``oneOf`` is a cardinality assertion, not ordinary union.  Emitting a
    # union is sound only after proving that no instance can satisfy two
    # alternatives.  The helpers above assemble several conservative proof
    # systems (finite values, disjoint type atoms, string prefixes, and closed
    # object facts).  Failure to prove disjointness is not proof of overlap;
    # it means this regular backend must reject the construct.
    def _oneof_pair_is_disjoint(
        self,
        left: Any,
        right: Any,
        *,
        left_path: str,
        right_path: str,
    ) -> bool:
        left_values = self._oneof_finite_values(left)
        right_values = self._oneof_finite_values(right)
        if (
            left_values is not None
            and right_values is not None
            and not self._intersect_json_values(left_values, right_values)
        ):
            return True
        finite_proof_limit = 256
        if (
            left_values is not None
            and len(left_values) <= finite_proof_limit
            and all(
                self._oneof_value_is_provably_rejected(right, value)
                for value in left_values
            )
        ):
            return True
        if (
            right_values is not None
            and len(right_values) <= finite_proof_limit
            and all(
                self._oneof_value_is_provably_rejected(left, value)
                for value in right_values
            )
        ):
            return True

        left_types = self._oneof_type_support(left, path=left_path)
        right_types = self._oneof_type_support(right, path=right_path)
        if (
            left_types is not None
            and right_types is not None
            and left_types.isdisjoint(right_types)
        ):
            return True

        left_prefixes = self._oneof_string_prefixes(left)
        right_prefixes = self._oneof_string_prefixes(right)
        if (
            left_prefixes is not None
            and right_prefixes is not None
            and self._oneof_prefix_sets_are_disjoint(
                left_prefixes,
                right_prefixes,
            )
        ):
            return True

        if self._oneof_emits_only_objects(left) and self._oneof_emits_only_objects(
            right
        ):
            (
                left_required,
                left_properties,
                left_property_schemas,
                left_closed,
                left_absent,
            ) = self._oneof_object_facts(left)
            (
                right_required,
                right_properties,
                right_property_schemas,
                right_closed,
                right_absent,
            ) = self._oneof_object_facts(right)
            if left_required.intersection(right_absent) or right_required.intersection(
                left_absent
            ):
                return True
            for name in left_required.intersection(right_required):
                left_finite = left_properties.get(name)
                right_finite = right_properties.get(name)
                if (
                    left_finite is not None
                    and right_finite is not None
                    and not self._intersect_json_values(left_finite, right_finite)
                ):
                    return True
                left_constraints = left_property_schemas.get(name, ())
                right_constraints = right_property_schemas.get(name, ())
                if (
                    left_finite is not None
                    and len(left_finite) <= finite_proof_limit
                    and all(
                        any(
                            self._oneof_value_is_provably_rejected(
                                constraint,
                                value,
                            )
                            for constraint in right_constraints
                        )
                        for value in left_finite
                    )
                ):
                    return True
                if (
                    right_finite is not None
                    and len(right_finite) <= finite_proof_limit
                    and all(
                        any(
                            self._oneof_value_is_provably_rejected(
                                constraint,
                                value,
                            )
                            for constraint in left_constraints
                        )
                        for value in right_finite
                    )
                ):
                    return True

                def constrained_prefixes(
                    constraints: Sequence[Any],
                ) -> tuple[str, ...] | None:
                    for constraint in constraints:
                        prefixes = self._oneof_string_prefixes(constraint)
                        if prefixes is not None:
                            return prefixes
                    return None

                left_property_prefixes = constrained_prefixes(left_constraints)
                right_property_prefixes = constrained_prefixes(right_constraints)
                if (
                    left_property_prefixes is not None
                    and right_property_prefixes is not None
                    and self._oneof_prefix_sets_are_disjoint(
                        left_property_prefixes,
                        right_property_prefixes,
                    )
                ):
                    return True
            if any(
                any(name not in allowed for name in left_required)
                for allowed in right_closed
            ):
                return True
            if any(
                any(name not in allowed for name in right_required)
                for allowed in left_closed
            ):
                return True
        return False
