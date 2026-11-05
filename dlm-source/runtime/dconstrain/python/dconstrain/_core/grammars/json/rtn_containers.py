"""Recursive JSON container lowering mixin."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ...compiler.automata import ByteNFA
from .actions import SemanticChoiceSpec
from .lexical import json_string_automaton
from .normalization import _DIALECT_KEYWORDS, _json_type_atoms
from .numbers import _json_number_lexical
from .preflight import (
    _NUMBER_ASSERTION_HINTS,
    _STRING_ASSERTION_HINTS,
    SchemaPDACompileError,
    _json_value_atom,
    _validated_nonnegative_integer,
    _validated_type_names,
)
from .rtn_builder import _Rule


class _ContainerRTNCompilerMixin:
    def _emit_array(
        self,
        schema: Mapping[str, Any],
        source: int,
        target: int,
        *,
        path: str,
        depth: int,
    ) -> None:
        """Emit bounded-prefix or homogeneous recursive array control flow.

        The item language is a rule call, so an item may recursively invoke
        the containing schema without copying its RTN.  Item-count states carry
        only comma/cardinality phase; JSON nesting itself remains in each
        runtime thread's ``container_depth``.
        """

        self._assert_only(
            schema,
            frozenset(
                (
                    "type",
                    "items",
                    "additionalItems",
                    "minItems",
                    "maxItems",
                    "uniqueItems",
                )
            ),
            path=path,
        )
        item_schema = schema.get("items", True)
        if isinstance(item_schema, Sequence) and not isinstance(
            item_schema, (str, bytes)
        ):
            raise SchemaPDACompileError(
                f"{path}/items tuple form is outside the homogeneous-array MVP"
            )
        # Across the supported dialects, legacy ``additionalItems`` has no
        # effect when ``items`` is a single homogeneous schema.  Draft 2020-12
        # also no longer assigns validation semantics to this keyword.  Keep
        # accepting it here as an inert annotation; tuple items still fail
        # closed immediately above.
        item_rule = self._rule_for(
            item_schema,
            path=f"{path}/items",
            depth=depth + 1,
        )
        minimum = _validated_nonnegative_integer(
            schema.get("minItems", 0),
            path=f"{path}/minItems",
        )
        maximum_raw = schema.get("maxItems")
        maximum = (
            None
            if maximum_raw is None
            else _validated_nonnegative_integer(
                maximum_raw,
                path=f"{path}/maxItems",
            )
        )
        if self.profile.max_array_items is not None:
            maximum = (
                self.profile.max_array_items
                if maximum is None
                else min(maximum, self.profile.max_array_items)
            )
        if maximum is not None and maximum < minimum:
            return
        unique_items = schema.get("uniqueItems", False)
        if not isinstance(unique_items, bool):
            raise SchemaPDACompileError(f"{path}/uniqueItems must be a boolean")
        if unique_items:
            if minimum > 1:
                return
            maximum = 1 if maximum is None else min(maximum, 1)

        semantic_spec_id = self.builder.semantic_choice_spec(
            SemanticChoiceSpec(
                kind="array_item_or_close",
                path=f"{path}/items",
                alternative_count=2,
                terminal_alternative_ids=(1,),
            )
        )

        def emit_close(state: int) -> None:
            close_source = self.builder.state()
            self.builder.semantic(
                state,
                close_source,
                spec_id=semantic_spec_id,
                alternative_id=1,
            )
            self.builder.literal(
                close_source, b"]", target, container_deltas=(-1,)
            )

        after_open = self.builder.state()
        self.builder.literal(source, b"[", after_open, container_deltas=(1,))
        self._emit_json_whitespace_loop(after_open)
        if maximum is not None:
            count_states = [after_open]
            count_states.extend(self.builder.state() for _ in range(maximum))
            for state in count_states[1:]:
                self._emit_json_whitespace_loop(state)
            for count, state in enumerate(count_states):
                if count >= minimum:
                    emit_close(state)
                if count < maximum:
                    self._array_item_then_call(
                        state,
                        separator=count != 0,
                        rule=item_rule,
                        target=count_states[count + 1],
                        semantic_spec_id=semantic_spec_id,
                    )
            return

        if minimum == 0:
            positive = self.builder.state()
            self._emit_json_whitespace_loop(positive)
            emit_close(after_open)
            self._array_item_then_call(
                after_open,
                separator=False,
                rule=item_rule,
                target=positive,
                semantic_spec_id=semantic_spec_id,
            )
            emit_close(positive)
            self._array_item_then_call(
                positive,
                separator=True,
                rule=item_rule,
                target=positive,
                semantic_spec_id=semantic_spec_id,
            )
            return

        count_states = [after_open]
        count_states.extend(self.builder.state() for _ in range(minimum))
        for state in count_states[1:]:
            self._emit_json_whitespace_loop(state)
        for count in range(minimum):
            self._array_item_then_call(
                count_states[count],
                separator=count != 0,
                rule=item_rule,
                target=count_states[count + 1],
            )
        terminal = count_states[-1]
        emit_close(terminal)
        self._array_item_then_call(
            terminal,
            separator=True,
            rule=item_rule,
            target=terminal,
            semantic_spec_id=semantic_spec_id,
        )

    def _array_item_then_call(
        self,
        source: int,
        *,
        separator: bool,
        rule: _Rule,
        target: int,
        semantic_spec_id: int | None = None,
    ) -> None:
        """Emit the first item or ``WS , WS`` plus a subsequent item."""

        call_state = source
        if semantic_spec_id is not None:
            call_state = self.builder.state()
            self.builder.semantic(
                source,
                call_state,
                spec_id=semantic_spec_id,
                alternative_id=0,
            )
        if separator:
            after_separator = self.builder.state()
            self.builder.literal(call_state, b",", after_separator)
            self._emit_json_whitespace_loop(after_separator)
            call_state = after_separator
        self.builder.call(call_state, rule, target)

    def _emit_generic_array_language(
        self,
        source: int,
        target: int,
        *,
        child_rule: _Rule,
    ) -> None:
        """Emit the regular compiler's unbounded-count generic JSON array.

        The item *count* is unbounded when ``profile.max_array_items`` is
        ``None``; only generic container nesting is bounded.  A finite
        ``max_array_items`` is part of the language profile and is therefore
        represented by explicit count states rather than treated as a build
        limit.
        """

        after_open = self.builder.state()
        self.builder.literal(source, b"[", after_open, container_deltas=(1,))
        self._emit_json_whitespace_loop(after_open)

        maximum = self.profile.max_array_items
        if maximum is not None:
            count_states = [after_open]
            count_states.extend(self.builder.state() for _ in range(maximum))
            for state in count_states[1:]:
                self._emit_json_whitespace_loop(state)
            for count, state in enumerate(count_states):
                self.builder.literal(state, b"]", target, container_deltas=(-1,))
                if count < maximum:
                    self._array_item_then_call(
                        state,
                        separator=count != 0,
                        rule=child_rule,
                        target=count_states[count + 1],
                    )
            return

        positive = self.builder.state()
        self._emit_json_whitespace_loop(positive)
        self.builder.literal(after_open, b"]", target, container_deltas=(-1,))
        self._array_item_then_call(
            after_open,
            separator=False,
            rule=child_rule,
            target=positive,
        )
        self.builder.literal(positive, b"]", target, container_deltas=(-1,))
        self._array_item_then_call(
            positive,
            separator=True,
            rule=child_rule,
            target=positive,
        )

    def _generic_object_member_then_call(
        self,
        source: int,
        *,
        separator: bool,
        child_rule: _Rule,
        target: int,
    ) -> None:
        """Emit one arbitrary JSON-string key and its generic value call."""

        current = source
        if separator:
            after_comma = self.builder.state()
            self.builder.literal(current, b",", after_comma)
            self._emit_json_whitespace_loop(after_comma)
            current = after_comma

        after_key = self.builder.state()
        self.builder.nfa(current, json_string_automaton(), after_key)
        self._emit_json_whitespace_loop(after_key)

        after_colon = self.builder.state()
        self.builder.literal(after_key, b":", after_colon)
        self._emit_json_whitespace_loop(after_colon)
        self.builder.call(after_colon, child_rule, target)

    def _emit_generic_object_language(
        self,
        source: int,
        target: int,
        *,
        child_rule: _Rule,
    ) -> None:
        """Emit the legacy bounded-generic record language exactly.

        Keys are unrestricted canonical JSON strings and field count is
        unbounded.  As in the regular compiler, duplicate names are not tracked
        by the automaton and remain a mandatory strict post-decode validation.
        This is not a widening: both backends expose precisely the same
        documented canonical language and audit obligation.
        """

        after_open = self.builder.state()
        positive = self.builder.state()
        self.builder.literal(source, b"{", after_open, container_deltas=(1,))
        self._emit_json_whitespace_loop(after_open)
        self._emit_json_whitespace_loop(positive)
        self.builder.literal(after_open, b"}", target, container_deltas=(-1,))
        self._generic_object_member_then_call(
            after_open,
            separator=False,
            child_rule=child_rule,
            target=positive,
        )
        self.builder.literal(positive, b"}", target, container_deltas=(-1,))
        self._generic_object_member_then_call(
            positive,
            separator=True,
            child_rule=child_rule,
            target=positive,
        )

    def _generic_json_rule(self, remaining: int | None = None) -> _Rule:
        """Return the exact generic-value rule for the selected profile.

        With ``max_generic_nesting_depth=None`` there is one finite recursive
        RTN component.  Arrays and objects call that component after consuming
        their structural prefix, while the persistent return stack represents
        arbitrary runtime nesting.  Integer profiles retain the historical
        remaining-depth family exactly.
        """

        if remaining is None and self.profile.max_generic_nesting_depth is None:
            cached = self._recursive_generic_value_rule
            if cached is not None:
                return cached
            rule = self.builder.rule()
            self._recursive_generic_value_rule = rule
            for automaton in (
                ByteNFA.literal(b"null"),
                ByteNFA.literal(b"true").union(ByteNFA.literal(b"false")),
                _json_number_lexical(),
                json_string_automaton(),
            ):
                self.builder.nfa(rule.start, automaton, rule.accept)
            self._emit_generic_array_language(
                rule.start,
                rule.accept,
                child_rule=rule,
            )
            self._emit_generic_object_language(
                rule.start,
                rule.accept,
                child_rule=rule,
            )
            return rule
        if remaining is None:
            remaining = self.profile.max_generic_nesting_depth
        if (
            isinstance(remaining, bool)
            or not isinstance(remaining, int)
            or remaining < 0
        ):
            raise ValueError("remaining generic depth must be a non-negative integer")
        cached = self._generic_value_rules.get(remaining)
        if cached is not None:
            return cached

        rule = self.builder.rule()
        self._generic_value_rules[remaining] = rule
        for automaton in (
            ByteNFA.literal(b"null"),
            ByteNFA.literal(b"true").union(ByteNFA.literal(b"false")),
            _json_number_lexical(),
            json_string_automaton(),
        ):
            self.builder.nfa(rule.start, automaton, rule.accept)

        if remaining > 0:
            child = self._generic_json_rule(remaining - 1)
            self._emit_generic_array_language(
                rule.start,
                rule.accept,
                child_rule=child,
            )
            self._emit_generic_object_language(
                rule.start,
                rule.accept,
                child_rule=child,
            )
        return rule

    def _generic_object_rule(self, remaining: int | None = None) -> _Rule:
        """Return the object-only root used by a bare open object schema."""

        if remaining is None and self.profile.max_generic_nesting_depth is None:
            cached = self._recursive_generic_object_rule
            if cached is not None:
                return cached
            rule = self.builder.rule()
            self._recursive_generic_object_rule = rule
            self._emit_generic_object_language(
                rule.start,
                rule.accept,
                child_rule=self._generic_json_rule(),
            )
            return rule
        if remaining is None:
            remaining = max(1, self.profile.max_generic_nesting_depth)
        if (
            isinstance(remaining, bool)
            or not isinstance(remaining, int)
            or remaining <= 0
        ):
            raise ValueError("generic object remaining depth must be positive")
        cached = self._generic_object_rules.get(remaining)
        if cached is not None:
            return cached
        rule = self.builder.rule()
        self._generic_object_rules[remaining] = rule
        self._emit_generic_object_language(
            rule.start,
            rule.accept,
            child_rule=self._generic_json_rule(remaining - 1),
        )
        return rule

    def _type_support(
        self,
        schema: Any,
        *,
        seen_references: frozenset[str] = frozenset(),
    ) -> frozenset[str] | None:
        if schema is False:
            return frozenset()
        if schema is True or not isinstance(schema, Mapping):
            return None

        active_keywords = _DIALECT_KEYWORDS.get(self._root_dialect)

        def is_active(keyword: str) -> bool:
            return active_keywords is None or keyword in active_keywords

        reference = schema.get("$ref")
        if isinstance(reference, str) and self._root_dialect in {"04", "06", "07"}:
            if reference in seen_references:
                return None
            target, _ = self._resolve_pointer(reference)
            return self._type_support(
                target,
                seen_references=seen_references.union((reference,)),
            )

        constraints: list[frozenset[str]] = []
        type_names = _validated_type_names(schema, path="$")
        if type_names is not None and is_active("type"):
            constraints.append(_json_type_atoms(type_names))
        if "const" in schema and is_active("const"):
            constraints.append(frozenset((_json_value_atom(schema["const"]),)))
        if "enum" in schema and is_active("enum"):
            values = schema["enum"]
            if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
                constraints.append(
                    frozenset(_json_value_atom(value) for value in values)
                )
        if isinstance(reference, str) and reference not in seen_references:
            target, _ = self._resolve_pointer(reference)
            reference_support = self._type_support(
                target,
                seen_references=seen_references.union((reference,)),
            )
            if reference_support is not None:
                constraints.append(reference_support)
        for union_keyword in ("anyOf", "oneOf"):
            if not is_active(union_keyword):
                continue
            alternatives = schema.get(union_keyword)
            if not isinstance(alternatives, Sequence) or isinstance(
                alternatives, (str, bytes)
            ):
                continue
            supports = [
                self._type_support(
                    item,
                    seen_references=seen_references,
                )
                for item in alternatives
            ]
            if all(item is not None for item in supports):
                constraints.append(
                    frozenset().union(*(item for item in supports if item is not None))
                )
        if not constraints:
            return None
        result = constraints[0]
        for constraint in constraints[1:]:
            result = result.intersection(constraint)
        return result

    def _emitted_type_support(
        self,
        schema: Any,
        *,
        seen_references: frozenset[str] = frozenset(),
    ) -> frozenset[str] | None:
        """Upper-bound the JSON types emitted by this canonical compiler.

        This differs deliberately from ``_type_support``, whose bounds are
        semantic and therefore suitable for proving oneOf disjointness.  An
        untyped ``properties`` schema semantically accepts non-objects, but
        this PDA emits only its schema-sound object subset.
        """

        semantic_support = self._type_support(
            schema,
            seen_references=seen_references,
        )
        if semantic_support is not None:
            return semantic_support
        if schema is True or not isinstance(schema, Mapping):
            return None

        reference = schema.get("$ref")
        if isinstance(reference, str):
            if reference in seen_references:
                return None
            target, _ = self._resolve_pointer(reference)
            return self._emitted_type_support(
                target,
                seen_references=seen_references.union((reference,)),
            )

        for union_keyword in ("anyOf", "oneOf"):
            alternatives = schema.get(union_keyword)
            if not isinstance(alternatives, Sequence) or isinstance(
                alternatives, (str, bytes)
            ):
                continue
            supports = [
                self._emitted_type_support(
                    alternative,
                    seen_references=seen_references,
                )
                for alternative in alternatives
            ]
            if all(support is not None for support in supports):
                return frozenset().union(
                    *(support for support in supports if support is not None)
                )
            return None

        if any(
            key in schema for key in ("properties", "required", "additionalProperties")
        ):
            return frozenset(("object",))
        if any(key in schema for key in ("items", "minItems", "maxItems")):
            return frozenset(("array",))
        if _STRING_ASSERTION_HINTS.intersection(schema):
            return frozenset(("string",))
        if _NUMBER_ASSERTION_HINTS.intersection(schema):
            return frozenset(("integer", "non_integer_number"))
        return None

    def _oneof_is_provably_disjoint(self, alternatives: Sequence[Any]) -> bool:
        supports = [self._type_support(alternative) for alternative in alternatives]
        for left_index, left in enumerate(supports):
            if left is None:
                return False
            for right in supports[left_index + 1 :]:
                if right is None or not left.isdisjoint(right):
                    return False
        return True


__all__ = ["_ContainerRTNCompilerMixin"]
