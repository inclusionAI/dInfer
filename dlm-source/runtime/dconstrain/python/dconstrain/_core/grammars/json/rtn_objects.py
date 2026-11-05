"""Recursive JSON container lowering mixin."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .actions import ChoiceOp, ChoiceSpec, SemanticChoiceSpec
from .preflight import (
    SchemaPDACompileError,
    _literal_bytes,
    _validated_nonnegative_integer,
)
from .rtn_builder import _Rule


class _ObjectRTNCompilerMixin:
    def _object_member_then_call(
        self,
        source: int,
        *,
        name: str,
        separator: bool,
        rule: _Rule,
        target: int,
        binding_path: str | None = None,
    ) -> None:
        """Emit ``[, WS] key WS : WS`` followed by one value call."""

        current = source
        if separator:
            after_comma = self.builder.state()
            self.builder.literal(current, b",", after_comma)
            self._emit_json_whitespace_loop(after_comma)
            current = after_comma

        after_key = self.builder.state()
        self.builder.literal_port(
            current,
            _literal_bytes(name),
            after_key,
            literal_kind="property_name",
            binding_path=binding_path or f"property:{name}",
        )
        self._emit_json_whitespace_loop(after_key)

        after_colon = self.builder.state()
        self.builder.literal(after_key, b":", after_colon)
        self._emit_json_whitespace_loop(after_colon)
        self.builder.call(after_colon, rule, target)

    def _emit_object(
        self,
        schema: Mapping[str, Any],
        source: int,
        target: int,
        *,
        path: str,
        depth: int,
    ) -> None:
        """Emit the profile-selected declared-object member control flow.

        Schema-order mode preserves the compact historical construction.
        Any-order mode stores the exact set of emitted declared keys in a
        bounded bit mask, so every property permutation is accepted while
        duplicates and missing required keys remain impossible.  Unknown or
        additional keys are normally omitted exactly like the regular
        compiler's declared-properties-only subset.  A truly bare open object
        is the one exception: when the profile explicitly permits it, it uses
        the regular compiler's bounded generic-record language and relies on
        the same post-decode duplicate-key validation contract.
        """

        properties = schema.get("properties", {})
        if not isinstance(properties, Mapping):
            raise SchemaPDACompileError(f"{path}/properties must be an object")
        required_raw = schema.get("required", ())
        if not isinstance(required_raw, Sequence) or isinstance(
            required_raw, (str, bytes)
        ):
            raise SchemaPDACompileError(f"{path}/required must be an array")
        if any(not isinstance(name, str) for name in required_raw):
            raise SchemaPDACompileError(f"{path}/required entries must be strings")
        required = frozenset(required_raw)
        dynamic_key_keywords = tuple(
            keyword
            for keyword in ("patternProperties", "propertyNames")
            if keyword in schema
        )
        if dynamic_key_keywords:
            minimum = _validated_nonnegative_integer(
                schema.get("minProperties", 0),
                path=f"{path}/minProperties",
            )
            maximum_raw = schema.get("maxProperties")
            if maximum_raw is not None:
                _validated_nonnegative_integer(
                    maximum_raw,
                    path=f"{path}/maxProperties",
                )
            if required or minimum > 0 or "not" in schema or "if" in schema:
                raise SchemaPDACompileError(
                    f"{path}/{dynamic_key_keywords[0]} cannot use the empty-object "
                    "canonical subset because another assertion requires "
                    "object members or conditionals"
                )
            after_open = self.builder.state()
            self.builder.literal(source, b"{", after_open, container_deltas=(1,))
            self._emit_json_whitespace_loop(after_open)
            self.builder.literal(after_open, b"}", target, container_deltas=(-1,))
            return

        for raw_name in properties:
            if not isinstance(raw_name, str):
                raise SchemaPDACompileError(f"{path}/properties keys must be strings")
        additional_schema = schema.get("additionalProperties", True)
        if not isinstance(additional_schema, (Mapping, bool)):
            raise SchemaPDACompileError(
                f"{path}/additionalProperties must be a schema object or boolean"
            )

        # Keep this predicate in lock-step with ``_SchemaCompiler._object`` for
        # bounded compatibility profiles.
        # It is intentionally narrow: declared properties, required names,
        # dynamic-name assertions, dependency assertions and cardinality
        # bounds all route elsewhere or fail closed rather than accidentally
        # widening to arbitrary keys.  The regular compiler's generic object
        # An unbounded RTN profile instead calls one recursive generic-value
        # component and therefore has no schema-language nesting truncation.
        if (
            additional_schema is True
            and not properties
            and not required
            and self.profile.allow_additional_properties
            and "minProperties" not in schema
            and "maxProperties" not in schema
        ):
            self._assert_only(
                schema,
                frozenset(("type", "properties", "required", "additionalProperties")),
                path=path,
            )
            self.builder.call(
                source,
                self._generic_object_rule(),
                target,
            )
            return

        self._assert_only(
            schema,
            frozenset(("type", "properties", "required", "additionalProperties")),
            path=path,
        )

        # JSON Schema permits ``required`` names that are absent from
        # ``properties``.  Preserve the schema-order canonical subset by
        # appending those names in ``required`` array order, while continuing
        # to omit every unrequested additional key.
        undeclared_required = tuple(
            name for name in required_raw if name not in properties
        )
        additional_rule: _Rule | None = None
        if undeclared_required:
            if additional_schema is False:
                return
            if additional_schema is True:
                additional_rule = self._rule_for(
                    True,
                    path=f"{path}/additionalProperties",
                    depth=depth + 1,
                )
            else:
                additional_rule = self._rule_for(
                    additional_schema,
                    path=f"{path}/additionalProperties",
                    depth=depth + 1,
                )

        after_open = self.builder.state()
        self.builder.literal(source, b"{", after_open, container_deltas=(1,))
        # Schema-order objects own their whitespace boundary immediately.
        # Any-order objects choose their exact representation only after all
        # fields have been collected below: the enumerated representation
        # loops here, while the parameterized representation must first push
        # its semantic frame and then loop on the post-push state.
        if self.profile.property_order != "any":
            self._emit_json_whitespace_loop(after_open)
        no_field: int | None = after_open
        has_field: int | None = None
        fields: list[tuple[str, _Rule, bool]] = []
        for name, child_schema in properties.items():
            escaped_name = name.replace("~", "~0").replace("/", "~1")
            fields.append(
                (
                    name,
                    self._rule_for(
                        child_schema,
                        path=f"{path}/properties/{escaped_name}",
                        depth=depth + 1,
                    ),
                    name in required,
                )
            )
        if additional_rule is not None:
            fields.extend((name, additional_rule, True) for name in undeclared_required)

        if self.profile.property_order == "any":
            semantic_spec_id = (
                self.builder.semantic_choice_spec(
                    SemanticChoiceSpec(
                        kind="object_member_or_close",
                        path=f"{path}/properties",
                        alternative_count=len(fields) + 1,
                        terminal_alternative_ids=(len(fields),),
                    )
                )
                if fields
                else None
            )
            selected = self._select_any_order_state_strategy(fields, path=path)
            if selected == "parameterized_choice_frame":
                self._emit_parameterized_any_order_object_members(
                    fields,
                    after_open=after_open,
                    target=target,
                    path=path,
                    semantic_spec_id=semantic_spec_id,
                )
            else:
                self._emit_json_whitespace_loop(after_open)
                self._emit_any_order_object_members(
                    fields,
                    after_open=after_open,
                    target=target,
                    path=path,
                    semantic_spec_id=semantic_spec_id,
                )
            return

        for name, child_rule, is_required in fields:
            semantic_spec_id = (
                None
                if is_required
                else self.builder.semantic_choice_spec(
                    SemanticChoiceSpec(
                        kind="object_optional_property",
                        path=(
                            f"{path}/properties/"
                            f"{name.replace('~', '~0').replace('/', '~1')}"
                        ),
                        alternative_count=2,
                    )
                )
            )
            next_no = (
                self.builder.state()
                if no_field is not None and not is_required
                else None
            )
            next_yes = self.builder.state()
            self._emit_json_whitespace_loop(next_yes)
            if no_field is not None:
                if next_no is not None:
                    self._emit_json_whitespace_loop(next_no)
                    self.builder.semantic(
                        no_field,
                        next_no,
                        spec_id=semantic_spec_id,
                        alternative_id=0,
                    )
                include_source = no_field
                if semantic_spec_id is not None:
                    include_source = self.builder.state()
                    self.builder.semantic(
                        no_field,
                        include_source,
                        spec_id=semantic_spec_id,
                        alternative_id=1,
                    )
                self._object_member_then_call(
                    include_source,
                    name=name,
                    separator=False,
                    rule=child_rule,
                    target=next_yes,
                )
            if has_field is not None:
                if not is_required:
                    assert semantic_spec_id is not None
                    self.builder.semantic(
                        has_field,
                        next_yes,
                        spec_id=semantic_spec_id,
                        alternative_id=0,
                    )
                include_source = has_field
                if semantic_spec_id is not None:
                    include_source = self.builder.state()
                    self.builder.semantic(
                        has_field,
                        include_source,
                        spec_id=semantic_spec_id,
                        alternative_id=1,
                    )
                self._object_member_then_call(
                    include_source,
                    name=name,
                    separator=True,
                    rule=child_rule,
                    target=next_yes,
                )
            no_field, has_field = next_no, next_yes
        for final_state in (no_field, has_field):
            if final_state is not None:
                self.builder.literal(final_state, b"}", target, container_deltas=(-1,))

    def _select_any_order_state_strategy(
        self,
        fields: Sequence[tuple[str, _Rule, bool]],
        *,
        path: str,
    ) -> str:
        """Choose the smaller of two exact generic any-order encodings.

        The persistent choice frame carries the complete seen mask, including
        the required-field predicate used by ``ChoiceOp("close")``.  The RTN
        therefore needs only the structural empty/nonempty distinction; it
        must not re-encode required-field subsets as lexical PCs.
        ``parameterized_any_order=False`` continues to force the independent
        enumerated seen-mask reference.

        Costs count representation-specific RTN states and arcs, excluding
        the shared member rules.  The formulas describe the two emitters
        below exactly and depend only on schema shape.  Ties prefer the
        reference representation, avoiding a runtime choice frame when it
        offers no structural saving.
        """

        if not self.parameterized_any_order:
            return "enumerated_seen_mask_reference"

        field_count = len(fields)
        if field_count > self.profile.max_any_order_properties:
            raise SchemaPDACompileError(
                f"{path} any-order object has "
                f"{field_count} properties, exceeding "
                "max_any_order_properties="
                f"{self.profile.max_any_order_properties}"
            )
        required_count = sum(1 for _name, _rule, is_required in fields if is_required)
        mask_count = 1 << field_count
        enumerated_states = (mask_count - 1) + max(0, mask_count - 2)
        enumerated_member_calls = (
            0 if field_count == 0 else field_count * (1 << (field_count - 1))
        )
        enumerated_arcs = (
            enumerated_member_calls
            + max(0, mask_count - 2)  # comma dispatches
            + (1 << (field_count - required_count))  # legal closes
        )

        parameterized_states = (
            3  # post-push empty, shared nonempty, and close literal
            + field_count  # first-field guarded branches
            + 2 * field_count  # subsequent select + comma states
        )
        parameterized_arcs = (
            1  # frame push
            + 1  # close literal
            + 1  # dynamically guarded nonempty close
            + 1  # dynamically guarded empty-object close
            + 4 * field_count  # first/next choice + member calls
            + field_count  # comma literals
        )

        if (
            parameterized_states + parameterized_arcs
            < enumerated_states + enumerated_arcs
        ):
            active_rule = (
                self._rule_emission_stack[-1] if self._rule_emission_stack else None
            )
            if (
                self.max_parameterized_choice_depth == 1
                and active_rule is not None
                and (
                    active_rule in self._rules_with_parameterized_choice
                    or active_rule in self._rules_with_unresolved_recursion
                )
            ):
                # The symbolic serving IR has one exact seen-mask axis.  Keep
                # the deeper parameterized child and encode this enclosing
                # object's independent mask in the enumerated reference RTN.
                # Calls into sibling parameterized objects remain safe because
                # their choice frames are never live simultaneously.
                return "enumerated_seen_mask_reference"
            if self.max_parameterized_choice_depth == 1:
                # Every active caller now reaches this parameterized choice.
                # Recording the whole emission stack makes an enclosing
                # object's later strategy decision aware of the nested frame
                # without changing any runtime parser state.
                self._rules_with_parameterized_choice.update(self._rule_emission_stack)
            return "parameterized_choice_frame"
        return "enumerated_seen_mask_reference"

    def _emit_any_order_object_members(
        self,
        fields: Sequence[tuple[str, _Rule, bool]],
        *,
        after_open: int,
        target: int,
        path: str,
        semantic_spec_id: int | None,
    ) -> None:
        """Emit arbitrary declared-key order with an exact bounded seen mask.

        Field byte programs are built once and called from every compatible
        mask state.  This keeps RTN states ``O(2**n + schema size)`` instead of
        cloning every key/value byte path for each of the
        ``n * 2**(n-1)`` logical transitions.  The configured property-count
        limit is a fail-closed construction guard; no schema-order fallback is
        permitted when arbitrary order was requested.
        """

        count = len(fields)
        if count > self.profile.max_any_order_properties:
            raise SchemaPDACompileError(
                f"{path} any-order object has {count} properties, exceeding "
                "max_any_order_properties="
                f"{self.profile.max_any_order_properties}"
            )

        # One reusable rule owns each complete ``key WS : WS value`` member.
        # Calling the rule from a mask state lets the persistent return stack
        # select that member's exact next-mask state without copying its bytes.
        member_rules: list[_Rule] = []
        for name, child_rule, _is_required in fields:
            member_rule = self.builder.rule()
            self._object_member_then_call(
                member_rule.start,
                name=name,
                separator=False,
                rule=child_rule,
                target=member_rule.accept,
            )
            member_rules.append(member_rule)

        mask_count = 1 << count
        mask_states = [after_open]
        mask_states.extend(self.builder.state() for _ in range(mask_count - 1))
        for state in mask_states[1:]:
            self._emit_json_whitespace_loop(state)

        required_mask = sum(
            1 << index
            for index, (_name, _rule, is_required) in enumerate(fields)
            if is_required
        )
        full_mask = mask_count - 1
        for mask, state in enumerate(mask_states):
            if mask & required_mask == required_mask:
                close_source = state
                if semantic_spec_id is not None:
                    close_source = self.builder.state()
                    self.builder.semantic(
                        state,
                        close_source,
                        spec_id=semantic_spec_id,
                        alternative_id=count,
                    )
                self.builder.literal(
                    close_source, b"}", target, container_deltas=(-1,)
                )
            if mask == full_mask:
                continue

            # After the first member, one shared comma/whitespace dispatcher
            # per mask fans out to every still-unseen field.
            dispatch = state
            if mask:
                dispatch = self.builder.state()
                self.builder.literal(state, b",", dispatch)
                self._emit_json_whitespace_loop(dispatch)
            for index, member_rule in enumerate(member_rules):
                bit = 1 << index
                if mask & bit:
                    continue
                member_source = dispatch
                if semantic_spec_id is not None:
                    member_source = self.builder.state()
                    self.builder.semantic(
                        dispatch,
                        member_source,
                        spec_id=semantic_spec_id,
                        alternative_id=index,
                    )
                self.builder.call(
                    member_source,
                    member_rule,
                    mask_states[mask | bit],
                )

    def _emit_parameterized_any_order_object_members(
        self,
        fields: Sequence[tuple[str, _Rule, bool]],
        *,
        after_open: int,
        target: int,
        path: str,
        semantic_spec_id: int | None,
    ) -> None:
        """Emit exact arbitrary order with a guarded persistent choice frame.

        The complete seen-key mask lives in a path-local persistent frame and
        is therefore still part of concrete parser-configuration identity.
        Lexical PCs retain only whether a comma is necessary.  Required and
        optional key subsets live exclusively in the persistent semantic
        frame; duplicate selection and object close are guarded by the full
        mask.  This prevents either subset from leaking back into token-effect
        namespace identity.

        This is a generic finite-choice-without-replacement construction.  It
        neither recognizes BFCL names nor changes the accepted JSON language.
        The enumerated emitter above remains the independent reference path.
        """

        count = len(fields)
        if count > self.profile.max_any_order_properties:
            raise SchemaPDACompileError(
                f"{path} any-order object has {count} properties, exceeding "
                "max_any_order_properties="
                f"{self.profile.max_any_order_properties}"
            )

        member_rules: list[_Rule] = []
        for name, child_rule, _is_required in fields:
            member_rule = self.builder.rule()
            self._object_member_then_call(
                member_rule.start,
                name=name,
                separator=False,
                rule=child_rule,
                target=member_rule.accept,
            )
            member_rules.append(member_rule)

        required_full_mask = sum(
            1 << index
            for index, (_name, _rule, is_required) in enumerate(fields)
            if is_required
        )
        spec_id = self.builder.choice_spec(
            ChoiceSpec(
                field_count=count,
                required_mask=required_full_mask,
            )
        )

        empty = self.builder.state()
        self.builder.choice(
            after_open,
            empty,
            ChoiceOp("push", spec_id),
        )
        self._emit_json_whitespace_loop(empty)

        nonempty = self.builder.state()
        self._emit_json_whitespace_loop(nonempty)
        self.builder.choice_member_rule_starts[spec_id] = tuple(
            rule.start for rule in member_rules
        )

        close_literal = self.builder.state()
        self.builder.literal(
            close_literal,
            b"}",
            target,
            container_deltas=(-1,),
        )
        close_op = ChoiceOp("close", spec_id)
        # The same exact guard rejects ``{}`` when required fields are absent
        # and accepts it when the required mask is empty.  Keeping both arcs
        # unconditional in the RTN is safe because the persistent choice
        # frame is authoritative at closure/materialization time.
        for close_source in (empty, nonempty):
            guarded_close = self.builder.state()
            self.builder.choice(close_source, guarded_close, close_op)
            if semantic_spec_id is None:
                self.builder.eps(guarded_close, close_literal)
            else:
                self.builder.semantic(
                    guarded_close,
                    close_literal,
                    spec_id=semantic_spec_id,
                    alternative_id=count,
                )

        def emit_choices(
            dispatch: int,
            *,
            first: bool,
        ) -> None:
            op_kind = "select_first" if first else "select_next"
            for field_index, member_rule in enumerate(member_rules):
                selected = self.builder.state()
                guarded_selected = self.builder.state()
                self.builder.choice(
                    dispatch,
                    guarded_selected,
                    ChoiceOp(op_kind, spec_id, field_index),
                )
                if semantic_spec_id is None:
                    self.builder.eps(guarded_selected, selected)
                else:
                    self.builder.semantic(
                        guarded_selected,
                        selected,
                        spec_id=semantic_spec_id,
                        alternative_id=field_index,
                    )
                call_source = selected
                if not first:
                    # Select the concrete unseen field *before* consuming the
                    # comma.  The epsilon closure can then discard duplicate
                    # branches using the full persistent seen mask.  Every
                    # byte-ready post-comma thread is already tied to one
                    # viable field, so productivity and exact minimum-
                    # completion queries cannot take a statically shorter
                    # duplicate-key branch whose guard would later fail.
                    call_source = self.builder.state()
                    self.builder.literal(selected, b",", call_source)
                    self._emit_json_whitespace_loop(call_source)
                self.builder.call(
                    call_source,
                    member_rule,
                    nonempty,
                )

        emit_choices(empty, first=True)
        emit_choices(nonempty, first=False)


__all__ = ["_ObjectRTNCompilerMixin"]
