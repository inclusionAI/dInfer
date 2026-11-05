"""Array, object, and member-order automata for the regular compiler."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from ...compiler.automata import ByteNFA
from .lexical import _choice, _json_whitespace, _literal, _sequence
from .nfa import _counted_sequence_nfa, _NfaBuilder
from .normalization import SchemaCompileError
from .numbers import _json_number_lexical
from .strings import (
    _json_string_literal,
    _regular_pattern_matches_literal,
    json_string_automaton,
)


def _intern_nfa_state(
    builder: _NfaBuilder,
    states: dict[tuple[int, int], int],
    key: tuple[int, int],
) -> int:
    state = states.get(key)
    if state is None:
        state = builder.state()
        states[key] = state
    return state


class _ContainerCompilerMixin:
    """Compile generic, array, object, and member-order languages."""

    def _array_item_language(
        self,
        item_schema: Any,
        schema: Mapping[str, Any],
        *,
        syntax: Literal["json", "python"],
        depth: int,
        ref_stack: tuple[str, ...],
    ) -> ByteNFA:
        if "contains" not in schema:
            return self.compile_value(
                item_schema,
                syntax=syntax,
                depth=depth + 1,
                ref_stack=ref_stack,
            )

        contains_schema = schema["contains"]
        self.warn(
            "contains/minContains/maxContains compiled as an all-items-match "
            "schema-sound canonical subset"
        )
        if item_schema is False or contains_schema is False:
            return ByteNFA.empty()
        if item_schema is True:
            components: tuple[Any, ...] = (contains_schema,)
        elif contains_schema is True:
            components = (item_schema,)
        else:
            components = (item_schema, contains_schema)
        return self._intersect_schema_components(
            components,
            syntax=syntax,
            depth=depth + 1,
            ref_stack=ref_stack,
        )

    def _homogeneous_item_language(
        self,
        schema: Mapping[str, Any],
        *,
        syntax: Literal["json", "python"],
        depth: int,
        ref_stack: tuple[str, ...],
    ) -> ByteNFA:
        item_schema = schema.get("items", True)
        if isinstance(item_schema, Sequence) and not isinstance(
            item_schema, (str, bytes)
        ):
            raise SchemaCompileError(
                "BFCL Python tuple containers require one homogeneous items schema"
            )
        return self._array_item_language(
            item_schema,
            schema,
            syntax=syntax,
            depth=depth,
            ref_stack=ref_stack,
        )

    def _homogeneous_array_bounds(
        self,
        schema: Mapping[str, Any],
    ) -> tuple[int, int | None]:
        min_items = schema.get("minItems", 0)
        max_items = schema.get("maxItems", self.profile.max_array_items)
        if (
            not isinstance(min_items, int)
            or isinstance(min_items, bool)
            or min_items < 0
        ):
            raise SchemaCompileError("minItems must be a non-negative integer")
        if max_items is not None and (
            not isinstance(max_items, int)
            or isinstance(max_items, bool)
            or max_items < 0
        ):
            raise SchemaCompileError("maxItems must be None or a non-negative integer")

        if self.profile.max_array_items is not None:
            max_items = (self.profile.max_array_items if max_items is None
                         else min(max_items, self.profile.max_array_items))

        if "contains" in schema:
            min_contains = schema.get("minContains", 1)
            max_contains = schema.get("maxContains")
            if (
                not isinstance(min_contains, int)
                or isinstance(min_contains, bool)
                or min_contains < 0
            ):
                raise SchemaCompileError("minContains must be a non-negative integer")
            if max_contains is not None and (
                not isinstance(max_contains, int)
                or isinstance(max_contains, bool)
                or max_contains < 0
            ):
                raise SchemaCompileError("maxContains must be a non-negative integer")
            # Every emitted item validates `contains`, so the match count is
            # exactly the emitted length.
            min_items = max(min_items, min_contains)
            if max_contains is not None:
                max_items = (
                    max_contains if max_items is None else min(max_items, max_contains)
                )
        return min_items, max_items

    def _positional_array(
        self,
        schema: Mapping[str, Any],
        positional_schemas: Sequence[Any],
        remainder_schema: Any,
        *,
        syntax: Literal["json", "python"],
        depth: int,
        ref_stack: tuple[str, ...],
    ) -> ByteNFA:
        """Compile legacy tuple validation or 2020-12 prefix validation.

        Positional schemas constrain only array elements which are present, so
        every shorter prefix down to ``minItems`` is a separate legal branch.
        Once all positional schemas have been consumed, the draft-specific
        remainder schema is repeated with the ordinary comma separator.
        """

        ws = _json_whitespace(self.profile)
        separator = _sequence((ws, _literal(","), ws))
        min_items, max_items = self._homogeneous_array_bounds(schema)
        positional_count = len(positional_schemas)

        if remainder_schema is False:
            max_items = (
                positional_count
                if max_items is None
                else min(max_items, positional_count)
            )
        if schema.get("uniqueItems"):
            # This is the same exact schema-sound subset used for homogeneous
            # arrays.  Position zero retains its own schema; later tuple
            # positions and the remainder are unreachable after the cap.
            self.warn(
                "uniqueItems compiled as the exact at-most-one-item schema-sound subset"
            )
            max_items = 1 if max_items is None else min(max_items, 1)
        if max_items is not None and max_items < min_items:
            return _sequence((_literal("["), ws, ByteNFA.empty(), ws, _literal("]")))

        reachable_prefix_count = min(
            positional_count,
            positional_count if max_items is None else max_items,
        )
        positional_languages = tuple(
            self._array_item_language(
                subschema,
                schema,
                syntax=syntax,
                depth=depth,
                ref_stack=ref_stack,
            )
            for subschema in positional_schemas[:reachable_prefix_count]
        )

        # Every valid short array is a prefix of the next one.  Keep one
        # boundary per item count instead of unioning separately concatenated
        # prefixes, which would copy the first k item fragments for every k
        # and make a long tuple schema quadratic in size.
        builder = _NfaBuilder()
        boundaries = [builder.state()]
        for index, language in enumerate(positional_languages):
            target = builder.state()
            builder.fragment(
                boundaries[-1],
                language if index == 0 else _sequence((separator, language)),
                target,
            )
            boundaries.append(target)
        accepting = list(boundaries[min_items : reachable_prefix_count + 1])

        extras_possible = remainder_schema is not False and (
            max_items is None or max_items > positional_count
        )
        if extras_possible:
            extra_min = max(1, min_items - positional_count)
            extra_max = None if max_items is None else max_items - positional_count
            remainder = self._array_item_language(
                remainder_schema,
                schema,
                syntax=syntax,
                depth=depth,
                ref_stack=ref_stack,
            )
            first_extra = (
                _sequence((separator, remainder)) if positional_count else remainder
            )
            continuation = _sequence((separator, remainder))
            extras = _counted_sequence_nfa(
                first_extra,
                continuation,
                extra_min,
                extra_max,
            )
            extras_accept = builder.state()
            builder.fragment(boundaries[positional_count], extras, extras_accept)
            accepting.append(extras_accept)

        members = builder.build(boundaries[0], accepting)
        return _sequence((_literal("["), ws, members, ws, _literal("]")))

    # ------------------------------------------------------------------
    # Array languages
    # ------------------------------------------------------------------

    # Positional and homogeneous arrays use count-layered NFAs.  Min/max item
    # counts live in the layer index; separators belong to transitions after
    # the first item.  Unbounded generic items are accepted only when the
    # profile supplies a finite nesting/item boundary elsewhere.
    def _array(
        self,
        schema: Mapping[str, Any],
        *,
        syntax: Literal["json", "python"],
        depth: int,
        ref_stack: tuple[str, ...],
    ) -> ByteNFA:
        prefix_items = schema.get("prefixItems")
        if isinstance(prefix_items, Sequence) and not isinstance(
            prefix_items,
            (str, bytes),
        ):
            return self._positional_array(
                schema,
                prefix_items,
                schema.get("items", True),
                syntax=syntax,
                depth=depth,
                ref_stack=ref_stack,
            )
        legacy_items = schema.get("items")
        if isinstance(legacy_items, Sequence) and not isinstance(
            legacy_items,
            (str, bytes),
        ):
            return self._positional_array(
                schema,
                legacy_items,
                schema.get("additionalItems", True),
                syntax=syntax,
                depth=depth,
                ref_stack=ref_stack,
            )

        ws = _json_whitespace(self.profile)
        item = self._homogeneous_item_language(
            schema,
            syntax=syntax,
            depth=depth,
            ref_stack=ref_stack,
        )
        separator = _sequence((ws, _literal(","), ws))
        min_items, max_items = self._homogeneous_array_bounds(schema)
        if max_items is not None and max_items < min_items:
            return ByteNFA.empty()
        if schema.get("uniqueItems"):
            # Every zero- or one-element array is unique under JSON Schema's
            # semantic equality.  This exact sublanguage avoids pretending to
            # compare arbitrary nested values in finite-state memory.
            self.warn(
                "uniqueItems compiled as the exact at-most-one-item schema-sound subset"
            )
            max_items = 1 if max_items is None else min(max_items, 1)
            if min_items > max_items:
                return ByteNFA.empty()

        members = _counted_sequence_nfa(
            item,
            _sequence((separator, item)),
            min_items,
            max_items,
        )
        return _sequence((_literal("["), ws, members, ws, _literal("]")))

    def _tuple(
        self,
        schema: Mapping[str, Any],
        *,
        depth: int,
        ref_stack: tuple[str, ...],
    ) -> ByteNFA:
        """Compile BFCL's Python ``tuple`` container syntax."""

        ws = _json_whitespace(self.profile)
        item = self._homogeneous_item_language(
            schema,
            syntax="python",
            depth=depth,
            ref_stack=ref_stack,
        )
        separator = _sequence((ws, _literal(","), ws))
        min_items, max_items = self._homogeneous_array_bounds(schema)
        if max_items is not None and max_items < min_items:
            return ByteNFA.empty()
        if schema.get("uniqueItems"):
            self.warn(
                "uniqueItems compiled as the exact at-most-one-item schema-sound subset"
            )
            max_items = 1 if max_items is None else min(max_items, 1)
            if min_items > max_items:
                return ByteNFA.empty()

        alternatives: list[ByteNFA] = []
        if min_items == 0:
            alternatives.append(ByteNFA.epsilon())
        if min_items <= 1 and (max_items is None or max_items >= 1):
            # Python requires the trailing comma to distinguish a tuple from
            # a parenthesized scalar expression.
            alternatives.append(_sequence((item, ws, _literal(","))))
        repeated_minimum = max(2, min_items)
        if max_items is None or repeated_minimum <= max_items:
            alternatives.append(
                _counted_sequence_nfa(
                    item,
                    _sequence((separator, item)),
                    repeated_minimum,
                    max_items,
                )
            )
        members = _choice(alternatives)
        return _sequence((_literal("("), ws, members, ws, _literal(")")))

    def _generic_value(
        self,
        *,
        syntax: Literal["json", "python"],
        depth: int,
        remaining: int | None = None,
    ) -> ByteNFA:
        primitive = _choice(
            (
                json_string_automaton(),
                _json_number_lexical(),
                _literal("true" if syntax == "json" else "True"),
                _literal("false" if syntax == "json" else "False"),
                _literal("null" if syntax == "json" else "None"),
            )
        )
        if remaining is None:
            remaining = min(
                self.profile.max_generic_nesting_depth,
                max(0, self.profile.max_nesting_depth - depth),
            )
        if remaining <= 0:
            return primitive

        child = self._generic_value(
            syntax=syntax,
            depth=depth + 1,
            remaining=remaining - 1,
        )
        ws = _json_whitespace(self.profile)
        separator = _sequence((ws, _literal(","), ws))
        array_members = _counted_sequence_nfa(
            child,
            _sequence((separator, child)),
            0,
            self.profile.max_array_items,
        )
        array = _sequence((_literal("["), ws, array_members, ws, _literal("]")))
        generic_object = self._generic_object(
            syntax=syntax,
            depth=depth,
            remaining=remaining,
        )
        return _choice((primitive, array, generic_object))

    def _generic_object(
        self,
        *,
        syntax: Literal["json", "python"],
        depth: int,
        remaining: int | None = None,
    ) -> ByteNFA:
        if remaining is None:
            remaining = max(1, self.profile.max_generic_nesting_depth)
        ws = _json_whitespace(self.profile)
        key = json_string_automaton()
        value = self._generic_value(
            syntax=syntax,
            depth=depth + 1,
            remaining=max(0, remaining - 1),
        )
        field = _sequence((key, ws, _literal(":"), ws, value))
        separator = _sequence((ws, _literal(","), ws))
        members = _sequence((field, _sequence((separator, field)).star())).optional()
        return _sequence((_literal("{"), ws, members, ws, _literal("}")))

    # ------------------------------------------------------------------
    # Object languages
    # ------------------------------------------------------------------

    # An object transition emits a complete ``key : value`` field fragment.
    # Duplicate-key rejection is structural: ordered mode visits each declared
    # field once, while any-order mode stores the exact seen-key set.  Schema
    # dependencies that cannot be represented completely are lowered only to
    # an explicitly warned trigger-absent subset.
    def _object(
        self,
        schema: Mapping[str, Any],
        *,
        syntax: Literal["json", "python"],
        depth: int,
        ref_stack: tuple[str, ...],
        forbidden_names: frozenset[str] = frozenset(),
    ) -> ByteNFA:
        schema_dependency_triggers = self._schema_dependency_triggers(schema)
        if schema_dependency_triggers:
            self.warn(
                "schema dependencies compiled as a trigger-absent "
                "schema-sound canonical subset"
            )
            forbidden_names = forbidden_names.union(schema_dependency_triggers)
        properties = schema.get("properties", {})
        if not isinstance(properties, Mapping):
            raise SchemaCompileError("properties must be an object")
        required_raw = schema.get("required", ())
        if not isinstance(required_raw, Sequence) or isinstance(
            required_raw, (str, bytes)
        ):
            raise SchemaCompileError("required must be an array")
        required = frozenset(str(name) for name in required_raw)
        if required.intersection(forbidden_names):
            return ByteNFA.empty()
        pattern_properties = schema.get("patternProperties", {})
        if not isinstance(pattern_properties, Mapping):
            raise SchemaCompileError("patternProperties must be an object")
        if "unevaluatedProperties" in schema:
            # `required`, `propertyNames`, and dependency keywords do not mark
            # property values as evaluated.  By strengthening the *local*
            # additionalProperties policy to false, every emitted key is
            # guaranteed to be evaluated by this schema object's adjacent
            # properties/patternProperties applicator.  We intentionally do
            # not guess annotation flow through allOf/$ref/conditionals.
            additional = False
            self.warn(
                "unevaluatedProperties compiled as a local-no-extra-key "
                "schema-sound canonical subset"
            )
        else:
            additional = schema.get("additionalProperties", True)
        if (
            additional is True
            and not properties
            and not required
            and not pattern_properties
            and "propertyNames" not in schema
            and not self._property_dependencies(schema)
            and not forbidden_names
            and self.profile.allow_additional_properties
            and "minProperties" not in schema
            and "maxProperties" not in schema
        ):
            self.warn(
                "generic object keys are not duplicate-tracked; accepted text is "
                "validated after decoding"
            )
            return self._generic_object(syntax=syntax, depth=depth)
        if additional is not False:
            # Omitting additional keys is always a schema-sound serialization
            # subset: `additionalProperties` constrains keys not named in
            # `properties`, but never requires such a key to be present.  This
            # is the same explicit canonical-subset boundary as schema-ordered
            # properties.  It is useful for tool arguments and broad schema
            # corpora without pretending to implement arbitrary-key value
            # generation or duplicate-key tracking.
            self.warn(
                "additionalProperties permitted by schema; compiler emits the "
                "declared-properties-only canonical subset plus explicitly "
                "required named keys"
            )

        field_automata: list[tuple[str, ByteNFA]] = []
        ws = _json_whitespace(self.profile)
        property_name_language: ByteNFA | None = None
        if "propertyNames" in schema:
            property_name_language = self.compile_value(
                schema["propertyNames"],
                syntax="json",
                depth=depth + 1,
                ref_stack=ref_stack,
            )

        declared_names = [str(name) for name in properties]
        candidate_names = [
            name
            for name in (declared_names + sorted(required.difference(declared_names)))
            if name not in forbidden_names
        ]
        for name in candidate_names:
            if property_name_language is not None:
                rendered_name = json.dumps(
                    name,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
                if not property_name_language.accepts(rendered_name):
                    continue

            components: list[Any] = []
            is_declared = name in properties
            if is_declared:
                components.append(properties[name])
            uncertain_pattern = False
            matched_pattern = False
            for pattern, pattern_schema in pattern_properties.items():
                try:
                    matches = _regular_pattern_matches_literal(
                        str(pattern),
                        name,
                        profile=self.profile,
                    )
                except SchemaCompileError:
                    # Applying an uncertain pattern constraint to a declared
                    # key only narrows its value language.  For a synthetic
                    # required key, additionalProperties is also conjoined
                    # below so either possible membership remains sound.
                    matches = True
                    uncertain_pattern = True
                    self.warn(
                        f"patternProperties membership for {pattern!r} and "
                        f"key {name!r} was conservatively assumed"
                    )
                if matches:
                    matched_pattern = True
                    components.append(pattern_schema)

            if not is_declared and (not matched_pattern or uncertain_pattern):
                if additional is False:
                    continue
                components.append(True if additional is True else additional)
            value = self._intersect_schema_components(
                components or (True,),
                syntax=syntax,
                depth=depth + 1,
                ref_stack=ref_stack,
            )
            key = _json_string_literal(name)
            field_automata.append(
                (name, _sequence((key, ws, _literal(":"), ws, value)))
            )
        if required.difference(name for name, _ in field_automata):
            return ByteNFA.empty()
        members = self._members(
            field_automata,
            required,
            separator=_sequence((ws, _literal(","), ws)),
            min_properties=schema.get("minProperties", 0),
            max_properties=schema.get("maxProperties"),
            property_dependencies=self._property_dependencies(schema),
        )
        return _sequence((_literal("{"), ws, members, ws, _literal("}")))

    @staticmethod
    def _schema_dependency_triggers(
        schema: Mapping[str, Any],
    ) -> frozenset[str]:
        triggers: set[str] = set()
        modern = schema.get("dependentSchemas", {})
        if isinstance(modern, Mapping):
            triggers.update(str(trigger) for trigger in modern)
        legacy = schema.get("dependencies", {})
        if isinstance(legacy, Mapping):
            triggers.update(
                str(trigger)
                for trigger, dependency in legacy.items()
                if isinstance(dependency, (Mapping, bool))
            )
        return frozenset(triggers)

    @staticmethod
    def _property_dependencies(
        schema: Mapping[str, Any],
    ) -> dict[str, frozenset[str]]:
        merged: dict[str, set[str]] = {}
        for keyword_name in ("dependencies", "dependentRequired"):
            raw = schema.get(keyword_name, {})
            if not isinstance(raw, Mapping):
                continue
            for trigger, targets in raw.items():
                if isinstance(targets, Sequence) and not isinstance(
                    targets, (str, bytes)
                ):
                    merged.setdefault(str(trigger), set()).update(
                        str(target) for target in targets
                    )
        return {trigger: frozenset(targets) for trigger, targets in merged.items()}

    def _members(
        self,
        fields: Sequence[tuple[str, ByteNFA]],
        required: frozenset[str],
        *,
        separator: ByteNFA,
        min_properties: int = 0,
        max_properties: int | None = None,
        property_dependencies: Mapping[str, frozenset[str]] | None = None,
    ) -> ByteNFA:
        # This method selects the state representation, not the semantics:
        # ordered schema position is linear; ordered dependencies add a small
        # relevant-key mask; arbitrary order uses the full property mask.
        # Required keys, cardinality, and dependencies are checked at accepting
        # states, after the complete set of emitted keys is known.
        count = len(fields)
        if max_properties is None:
            max_properties = count
        # The recursive audit validates both values.  Keep this private helper
        # defensive because it is also used by the Python-call backend.
        if (
            not isinstance(min_properties, int)
            or isinstance(min_properties, bool)
            or min_properties < 0
            or not isinstance(max_properties, int)
            or isinstance(max_properties, bool)
            or max_properties < 0
        ):
            raise SchemaCompileError(
                "minProperties/maxProperties must be non-negative integers"
            )
        effective_max = min(max_properties, count)
        dependencies = property_dependencies or {}
        if self.profile.property_order == "schema":
            if dependencies:
                return self._ordered_dependent_members(
                    fields,
                    required,
                    dependencies,
                    separator=separator,
                    min_properties=min_properties,
                    max_properties=effective_max,
                )
            return self._ordered_members(
                fields,
                required,
                separator=separator,
                min_properties=min_properties,
                max_properties=effective_max,
            )
        return self._any_order_members(
            fields,
            required,
            separator=separator,
            min_properties=min_properties,
            max_properties=effective_max,
            property_dependencies=dependencies,
        )

    def _ordered_dependent_members(
        self,
        fields: Sequence[tuple[str, ByteNFA]],
        required: frozenset[str],
        property_dependencies: Mapping[str, frozenset[str]],
        *,
        separator: ByteNFA,
        min_properties: int,
        max_properties: int,
    ) -> ByteNFA:
        relevant_names = sorted(
            set(property_dependencies).union(
                *(set(targets) for targets in property_dependencies.values())
            )
        )
        if len(relevant_names) > self.profile.max_dependency_keys:
            raise SchemaCompileError(
                f"property dependencies mention {len(relevant_names)} keys, "
                "exceeding max_dependency_keys="
                f"{self.profile.max_dependency_keys}"
            )
        bit_by_name = {name: 1 << index for index, name in enumerate(relevant_names)}
        builder = _NfaBuilder()
        current: dict[tuple[int, int], int] = {(0, 0): builder.state()}
        start = current[(0, 0)]
        for name, field in fields:
            following: dict[tuple[int, int], int] = {}

            for (emitted, mask), source in current.items():
                if name not in required:
                    builder.eps(
                        source,
                        _intern_nfa_state(builder, following, (emitted, mask)),
                    )
                next_mask = mask | bit_by_name.get(name, 0)
                fragment = field if emitted == 0 else _sequence((separator, field))
                builder.fragment(
                    source,
                    fragment,
                    _intern_nfa_state(
                        builder,
                        following,
                        (emitted + 1, next_mask),
                    ),
                )
            current = following

        def dependencies_hold(mask: int) -> bool:
            for trigger, targets in property_dependencies.items():
                trigger_bit = bit_by_name[trigger]
                if mask & trigger_bit and any(
                    not mask & bit_by_name[target] for target in targets
                ):
                    return False
            return True

        accepting = [
            state
            for (emitted, mask), state in current.items()
            if min_properties <= emitted <= max_properties and dependencies_hold(mask)
        ]
        return builder.build(start, accepting)

    @staticmethod
    def _ordered_members(
        fields: Sequence[tuple[str, ByteNFA]],
        required: frozenset[str],
        *,
        separator: ByteNFA,
        min_properties: int = 0,
        max_properties: int | None = None,
    ) -> ByteNFA:
        field_count = len(fields)
        if max_properties is None:
            max_properties = field_count
        if min_properties == 0 and max_properties >= field_count:
            # Preserve the compact O(n) construction for the overwhelmingly
            # common case without an object-cardinality assertion.
            builder = _NfaBuilder()
            no_field: int | None = builder.state()
            start = no_field
            has_field: int | None = None
            for name, field in fields:
                is_required = name in required
                next_no = (
                    builder.state()
                    if no_field is not None and not is_required
                    else None
                )
                next_yes = builder.state()
                if no_field is not None:
                    if not is_required and next_no is not None:
                        builder.eps(no_field, next_no)
                    builder.fragment(no_field, field, next_yes)
                if has_field is not None:
                    if not is_required:
                        builder.eps(has_field, next_yes)
                    builder.fragment(has_field, _sequence((separator, field)), next_yes)
                no_field, has_field = next_no, next_yes
            accepting = [state for state in (no_field, has_field) if state is not None]
            return builder.build(start, accepting)

        # Cardinality assertions require knowing how many fields were emitted.
        # A layered (schema index, emitted count) NFA keeps that memory exactly
        # while retaining the fixed schema order and duplicate-key prohibition.
        builder = _NfaBuilder()
        layers: list[list[int]] = [
            [builder.state() for _ in range(index + 1)]
            for index in range(field_count + 1)
        ]
        for index, (name, field) in enumerate(fields):
            is_required = name in required
            for emitted in range(index + 1):
                source = layers[index][emitted]
                if not is_required:
                    builder.eps(source, layers[index + 1][emitted])
                fragment = field if emitted == 0 else _sequence((separator, field))
                builder.fragment(source, fragment, layers[index + 1][emitted + 1])
        accepting = [
            layers[field_count][emitted]
            for emitted in range(field_count + 1)
            if min_properties <= emitted <= max_properties
        ]
        return builder.build(layers[0][0], accepting)

    def _any_order_members(
        self,
        fields: Sequence[tuple[str, ByteNFA]],
        required: frozenset[str],
        *,
        separator: ByteNFA,
        min_properties: int = 0,
        max_properties: int | None = None,
        property_dependencies: Mapping[str, frozenset[str]] | None = None,
    ) -> ByteNFA:
        count = len(fields)
        if max_properties is None:
            max_properties = count
        if count > self.profile.max_any_order_properties:
            raise SchemaCompileError(
                f"any-order object has {count} properties, exceeding "
                f"max_any_order_properties={self.profile.max_any_order_properties}"
            )
        builder = _NfaBuilder()
        mask_states = [builder.state() for _ in range(1 << count)]
        required_mask = sum(
            1 << index for index, (name, _) in enumerate(fields) if name in required
        )
        field_bits = {name: 1 << index for index, (name, _) in enumerate(fields)}
        dependencies = property_dependencies or {}

        def dependencies_hold(mask: int) -> bool:
            for trigger, targets in dependencies.items():
                trigger_bit = field_bits.get(trigger)
                if trigger_bit is None or not mask & trigger_bit:
                    continue
                if any(
                    (target_bit := field_bits.get(target)) is None
                    or not mask & target_bit
                    for target in targets
                ):
                    return False
            return True

        for mask in range(1 << count):
            for index, (_, field) in enumerate(fields):
                if mask & (1 << index):
                    continue
                fragment = field if mask == 0 else _sequence((separator, field))
                builder.fragment(
                    mask_states[mask], fragment, mask_states[mask | (1 << index)]
                )
        accepting = [
            mask_states[mask]
            for mask in range(1 << count)
            if mask & required_mask == required_mask
            and min_properties <= mask.bit_count() <= max_properties
            and dependencies_hold(mask)
        ]
        return builder.build(mask_states[0], accepting)
