"""Capability audit for the regular JSON Schema frontend."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .normalization import (
    _DEFINITION_KEYWORDS,
    _DRAFT201909_ANCHOR_RE,
    _DRAFT202012_ANCHOR_RE,
    _KNOWN_SCHEMA_KEYWORDS,
    _UNSUPPORTED_SCHEMA_KEYWORDS,
    SchemaCompileError,
    _is_fragment_only_identifier,
    _json_pointer_part,
    _json_type_names,
    _json_values_equal,
    _normalize_json_schema_dialect,
    _scope_identifier_keyword,
    _validate_json_literal,
)


class _SchemaAuditMixin:
    """Reject unsupported semantics before automaton emission."""

    def _audit_schema(
        self,
        schema: Any,
        *,
        path: str = "$",
        resource_scope_changed: bool = False,
        dialect: str | None = None,
    ) -> None:
        """Recursively reject semantics the compiler cannot preserve.

        This is intentionally a capability gate, not a JSON Schema
        metaschema validator.  Its invariant is narrower and more important
        for constrained decoding: every accepted assertion/applicator must be
        implemented by the automaton compiler.  Unsupported and unknown
        keywords fail before any branch such as ``const`` or ``$ref`` can
        return early and discard their siblings.
        """

        if isinstance(schema, bool):
            return
        if not isinstance(schema, Mapping):
            raise SchemaCompileError(
                f"{path} must be a schema object or boolean, got {type(schema).__name__}"
            )
        non_string_keys = [key for key in schema if not isinstance(key, str)]
        if non_string_keys:
            raise SchemaCompileError(
                f"{path} has non-string keyword(s): {non_string_keys!r}"
            )

        dialect_uri = schema.get("$schema")
        if dialect_uri is not None:
            if not isinstance(dialect_uri, str):
                raise SchemaCompileError(f"{path}/$schema must be a string")
            declared_dialect = _normalize_json_schema_dialect(dialect_uri)
            if declared_dialect is None:
                raise SchemaCompileError(
                    f"unsupported JSON Schema dialect at {path}/$schema: "
                    f"{dialect_uri!r}"
                )
            dialect = declared_dialect
        elif dialect is None:
            # The default is an explicit, serialized profile decision rather
            # than an implicit guess.  Setting it to None restores fail-closed
            # handling for schemas without a metaschema URI.
            dialect = (
                _normalize_json_schema_dialect(self.profile.default_dialect)
                if self.profile.default_dialect is not None
                else None
            )

        vocabulary = schema.get("$vocabulary")
        if vocabulary is not None:
            if not isinstance(vocabulary, Mapping) or not all(
                isinstance(uri, str) and isinstance(required, bool)
                for uri, required in vocabulary.items()
            ):
                raise SchemaCompileError(
                    f"{path}/$vocabulary must map URI strings to booleans"
                )
            # $vocabulary declares the vocabulary of a meta-schema-derived
            # dialect; it does not modify the validation semantics of the
            # schema object in which we happen to encounter it.  Custom
            # dialects are rejected via $schema, while this member itself is
            # validation-inert for the instance language compiled here.
            self.warn(
                f"$vocabulary at {path}/$vocabulary is meta-schema metadata "
                "and does not affect this instance constraint"
            )
        identifier_key = _scope_identifier_keyword(dialect)
        identifier = schema.get(identifier_key) if identifier_key else None
        if identifier_key is not None and identifier_key in schema:
            if not isinstance(identifier, str):
                raise SchemaCompileError(f"{path}/{identifier_key} must be a string")
            if (
                dialect in {"2019-09", "2020-12"}
                and "#" in identifier
                and identifier.split("#", 1)[1]
            ):
                raise SchemaCompileError(
                    f"{path}/{identifier_key} must not contain a non-empty "
                    f"fragment in Draft {dialect}; use $anchor"
                )
        elif dialect is None:
            # Without a declared/default standard dialect, accepting either
            # historical spelling would guess at core reference semantics.
            ambiguous_identifiers = [
                schema[possible_identifier]
                for possible_identifier in ("id", "$id")
                if possible_identifier in schema
            ]
            for possible_identifier in ("id", "$id"):
                if possible_identifier in schema and not isinstance(
                    schema[possible_identifier], str
                ):
                    raise SchemaCompileError(
                        f"{path}/{possible_identifier} must be a string"
                    )
            if ambiguous_identifiers:
                identifier = ambiguous_identifiers[0]

        anchor_keywords = (
            ("$anchor", "$dynamicAnchor")
            if dialect == "2020-12"
            else ("$anchor",)
            if dialect == "2019-09"
            else ()
        )
        for anchor_keyword in anchor_keywords:
            if anchor_keyword not in schema:
                continue
            anchor = schema[anchor_keyword]
            if not isinstance(anchor, str):
                raise SchemaCompileError(f"{path}/{anchor_keyword} must be a string")
            anchor_pattern = (
                _DRAFT201909_ANCHOR_RE
                if dialect == "2019-09"
                else _DRAFT202012_ANCHOR_RE
                if dialect == "2020-12"
                else None
            )
            if anchor_pattern is not None and anchor_pattern.fullmatch(anchor) is None:
                raise SchemaCompileError(
                    f"{path}/{anchor_keyword} is not a valid Draft {dialect} plain name"
                )

        # In Drafts 4--7, a fragment-only identifier changes the full
        # resolution scope but preserves the underlying schema resource.
        # Local JSON Pointers and plain-name fragments therefore remain
        # resolvable in the root document.  Draft 2019-09 and later define
        # every nested $id as a distinct resource; all other URI forms also
        # remain fail-closed here.
        resource_scope_changed = resource_scope_changed or (
            path != "$"
            and identifier is not None
            and not (
                dialect in {"04", "06", "07"}
                and _is_fragment_only_identifier(identifier)
            )
        )
        # Preparation records dialects, while the raw-location index records
        # resource scopes for schema locations known from their containing
        # keyword.  A JSON Pointer may also explicitly designate an object
        # or boolean below an extension/annotation container as a schema.  In
        # that case this audit is the first traversal which knows that the raw
        # value is a schema, so persist both pieces of context for any later
        # pointer into one of its active descendants.
        self._schema_dialect_by_path[path] = dialect
        self._schema_resource_scope_changed_by_path[path] = resource_scope_changed

        for key in schema:
            keyword_path = f"{path}/{_json_pointer_part(key)}"
            if key in _UNSUPPORTED_SCHEMA_KEYWORDS:
                if (
                    key == "not"
                    and self._supported_not_kind(schema[key], path=keyword_path)
                    is not None
                ):
                    continue
                raise SchemaCompileError(
                    f"unsupported JSON Schema keyword {key!r} at {keyword_path}"
                )
            if key not in _KNOWN_SCHEMA_KEYWORDS:
                if (
                    self.profile.unknown_keyword_policy == "standard_annotations"
                    and dialect is not None
                ):
                    self.warn(
                        f"unrecognized keyword {key!r} at {keyword_path} treated "
                        "as an annotation under the standard JSON Schema dialect"
                    )
                else:
                    raise SchemaCompileError(
                        f"unrecognized JSON Schema keyword {key!r} at {keyword_path}; "
                        "it cannot safely be assumed to be an annotation"
                    )

        if "type" in schema and schema["type"] is None:
            raise SchemaCompileError(f"{path}/type must be a string or non-empty array")
        _json_type_names(schema.get("type"), path=path)
        # $ref siblings are conjunctive in modern drafts.  The compiler uses
        # DFA product intersection for their validation semantics.  Nested
        # resource scopes remain unsupported because resolving the reference
        # target itself would otherwise be wrong.
        if "$ref" in schema:
            ref = schema["$ref"]
            if not isinstance(ref, str):
                raise SchemaCompileError(f"{path}/$ref must be a string")
            if resource_scope_changed:
                raise SchemaCompileError(
                    f"{path}/$ref is below a nested $id/id resource boundary; "
                    "nested resource-scope resolution is unsupported"
                )
        if "const" in schema:
            _validate_json_literal(schema["const"], path=f"{path}/const")
        if "enum" in schema:
            values = schema["enum"]
            if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
                raise SchemaCompileError(f"{path}/enum must be an array")
            if not values:
                raise SchemaCompileError(f"{path}/enum must be non-empty")
            for index, value in enumerate(values):
                _validate_json_literal(value, path=f"{path}/enum/{index}")
                if any(
                    _json_values_equal(value, previous) for previous in values[:index]
                ):
                    raise SchemaCompileError(
                        f"{path}/enum contains duplicate JSON values"
                    )

        if "allOf" in schema:
            alternatives = schema["allOf"]
            if not isinstance(alternatives, Sequence) or isinstance(
                alternatives, (str, bytes)
            ):
                raise SchemaCompileError(f"{path}/allOf must be an array")
            if not alternatives:
                raise SchemaCompileError(f"{path}/allOf must be non-empty")
            for index, alternative in enumerate(alternatives):
                self._audit_schema(
                    alternative,
                    path=f"{path}/allOf/{index}",
                    resource_scope_changed=resource_scope_changed,
                    dialect=dialect,
                )

        for union_keyword in ("anyOf", "oneOf"):
            if union_keyword not in schema:
                continue
            alternatives = schema[union_keyword]
            if not isinstance(alternatives, Sequence) or isinstance(
                alternatives, (str, bytes)
            ):
                raise SchemaCompileError(f"{path}/{union_keyword} must be an array")
            if not alternatives:
                raise SchemaCompileError(f"{path}/{union_keyword} must be non-empty")
            for index, alternative in enumerate(alternatives):
                self._audit_schema(
                    alternative,
                    path=f"{path}/{union_keyword}/{index}",
                    resource_scope_changed=resource_scope_changed,
                    dialect=dialect,
                )
            if union_keyword == "oneOf":
                supports = tuple(
                    self._oneof_type_support(
                        alternative,
                        path=f"{path}/oneOf/{index}",
                    )
                    for index, alternative in enumerate(alternatives)
                )
                for left_index, left in enumerate(alternatives):
                    for right_index in range(left_index + 1, len(supports)):
                        right = alternatives[right_index]
                        if self._oneof_pair_is_disjoint(
                            left,
                            right,
                            left_path=f"{path}/oneOf/{left_index}",
                            right_path=f"{path}/oneOf/{right_index}",
                        ):
                            continue
                        left_support = supports[left_index]
                        right_support = supports[right_index]
                        if left_support is not None and right_support is not None:
                            overlap = left_support.intersection(right_support)
                            raise SchemaCompileError(
                                f"{path}/oneOf alternatives {left_index} and "
                                f"{right_index} have overlapping JSON type support: "
                                + (", ".join(sorted(overlap)) or "unknown")
                            )
                        raise SchemaCompileError(
                            f"{path}/oneOf is supported only when types, finite "
                            "values, resolved references, or required object "
                            "discriminators prove all alternatives pairwise disjoint"
                        )

        # These are genuine schema locations only when they survived the
        # dialect/context projection above.  Validate every active child even
        # when lowering later chooses just one canonical branch: malformed
        # schema shapes and unsupported semantics must not be hidden in an
        # applicator value.
        for child_keyword in (
            "if",
            "then",
            "else",
            "contains",
            "unevaluatedProperties",
        ):
            if child_keyword not in schema:
                continue
            self._audit_schema(
                schema[child_keyword],
                path=f"{path}/{child_keyword}",
                resource_scope_changed=resource_scope_changed,
                dialect=dialect,
            )

        for definitions_key in _DEFINITION_KEYWORDS:
            if definitions_key not in schema:
                continue
            definitions = schema[definitions_key]
            if not isinstance(definitions, Mapping):
                raise SchemaCompileError(f"{path}/{definitions_key} must be an object")
            for name, subschema in definitions.items():
                if not isinstance(name, str):
                    raise SchemaCompileError(
                        f"{path}/{definitions_key} has a non-string definition name"
                    )
                self._audit_schema(
                    subschema,
                    path=f"{path}/{definitions_key}/{_json_pointer_part(name)}",
                    resource_scope_changed=resource_scope_changed,
                    dialect=dialect,
                )

        if "properties" in schema:
            properties = schema["properties"]
            if not isinstance(properties, Mapping):
                raise SchemaCompileError(f"{path}/properties must be an object")
            for name, subschema in properties.items():
                if not isinstance(name, str):
                    raise SchemaCompileError(
                        f"{path}/properties has a non-string property name"
                    )
                self._audit_schema(
                    subschema,
                    path=f"{path}/properties/{_json_pointer_part(name)}",
                    resource_scope_changed=resource_scope_changed,
                    dialect=dialect,
                )

        if "patternProperties" in schema:
            patterns = schema["patternProperties"]
            if not isinstance(patterns, Mapping):
                raise SchemaCompileError(f"{path}/patternProperties must be an object")
            for pattern, subschema in patterns.items():
                if not isinstance(pattern, str):
                    raise SchemaCompileError(
                        f"{path}/patternProperties has a non-string pattern"
                    )
                self._audit_schema(
                    subschema,
                    path=(f"{path}/patternProperties/{_json_pointer_part(pattern)}"),
                    resource_scope_changed=resource_scope_changed,
                    dialect=dialect,
                )

        if "propertyNames" in schema:
            self._audit_schema(
                schema["propertyNames"],
                path=f"{path}/propertyNames",
                resource_scope_changed=resource_scope_changed,
                dialect=dialect,
            )

        if "required" in schema:
            required = schema["required"]
            if not isinstance(required, Sequence) or isinstance(required, (str, bytes)):
                raise SchemaCompileError(f"{path}/required must be an array")
            if not all(isinstance(name, str) for name in required):
                raise SchemaCompileError(f"{path}/required entries must be strings")
            if len(set(required)) != len(required):
                raise SchemaCompileError(f"{path}/required entries must be unique")

        for dependency_keyword in (
            "dependencies",
            "dependentRequired",
            "dependentSchemas",
        ):
            if dependency_keyword not in schema:
                continue
            dependencies = schema[dependency_keyword]
            if not isinstance(dependencies, Mapping):
                raise SchemaCompileError(
                    f"{path}/{dependency_keyword} must be an object"
                )
            for trigger, targets in dependencies.items():
                if not isinstance(trigger, str):
                    raise SchemaCompileError(
                        f"{path}/{dependency_keyword} has a non-string property name"
                    )
                dependency_path = (
                    f"{path}/{dependency_keyword}/{_json_pointer_part(trigger)}"
                )
                is_schema_dependency = dependency_keyword == "dependentSchemas" or (
                    dependency_keyword == "dependencies"
                    and isinstance(targets, (Mapping, bool))
                )
                if is_schema_dependency:
                    self._audit_schema(
                        targets,
                        path=dependency_path,
                        resource_scope_changed=resource_scope_changed,
                        dialect=dialect,
                    )
                    continue
                if not isinstance(targets, Sequence) or isinstance(
                    targets, (str, bytes)
                ):
                    raise SchemaCompileError(
                        f"{dependency_path} must be an array of property names"
                    )
                if not all(isinstance(target, str) for target in targets):
                    raise SchemaCompileError(
                        f"{dependency_path} entries must be strings"
                    )
                if len(set(targets)) != len(targets):
                    raise SchemaCompileError(
                        f"{dependency_path} entries must be unique"
                    )

        for count_keyword in ("minProperties", "maxProperties"):
            if count_keyword not in schema:
                continue
            count = schema[count_keyword]
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise SchemaCompileError(
                    f"{path}/{count_keyword} must be a non-negative integer"
                )

        items = schema.get("items")
        items_are_positional = isinstance(items, Sequence) and not isinstance(
            items,
            (str, bytes),
        )
        if items_are_positional:
            if dialect not in {"04", "06", "07", "2019-09"}:
                raise SchemaCompileError(
                    f"{path}/items array form is defined only through Draft "
                    "2019-09; Draft 2020-12 uses prefixItems"
                )
            if not items:
                raise SchemaCompileError(f"{path}/items array must be non-empty")
            for index, subschema in enumerate(items):
                self._audit_schema(
                    subschema,
                    path=f"{path}/items/{index}",
                    resource_scope_changed=resource_scope_changed,
                    dialect=dialect,
                )
        elif "items" in schema:
            self._audit_schema(
                items,
                path=f"{path}/items",
                resource_scope_changed=resource_scope_changed,
                dialect=dialect,
            )

        if "prefixItems" in schema:
            prefix_items = schema["prefixItems"]
            if dialect != "2020-12":
                raise SchemaCompileError(
                    f"{path}/prefixItems requires an explicit Draft 2020-12 dialect"
                )
            if not isinstance(prefix_items, Sequence) or isinstance(
                prefix_items,
                (str, bytes),
            ):
                raise SchemaCompileError(f"{path}/prefixItems must be an array")
            if not prefix_items:
                raise SchemaCompileError(f"{path}/prefixItems array must be non-empty")
            for index, subschema in enumerate(prefix_items):
                self._audit_schema(
                    subschema,
                    path=f"{path}/prefixItems/{index}",
                    resource_scope_changed=resource_scope_changed,
                    dialect=dialect,
                )

        if "additionalItems" in schema:
            if not items_are_positional:
                self.warn(
                    f"additionalItems at {path}/additionalItems is inert because "
                    "items is not a tuple schema"
                )
            else:
                self._audit_schema(
                    schema["additionalItems"],
                    path=f"{path}/additionalItems",
                    resource_scope_changed=resource_scope_changed,
                    dialect=dialect,
                )

        if "additionalProperties" in schema:
            self._audit_schema(
                schema["additionalProperties"],
                path=f"{path}/additionalProperties",
                resource_scope_changed=resource_scope_changed,
                dialect=dialect,
            )

        if "uniqueItems" in schema:
            unique = schema["uniqueItems"]
            if not isinstance(unique, bool):
                raise SchemaCompileError(f"{path}/uniqueItems must be a boolean")

        for count_keyword in (
            "minItems",
            "maxItems",
            "minContains",
            "maxContains",
        ):
            if count_keyword not in schema:
                continue
            count = schema[count_keyword]
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise SchemaCompileError(
                    f"{path}/{count_keyword} must be a non-negative integer"
                )
        for count_keyword in ("minLength", "maxLength"):
            if count_keyword not in schema:
                continue
            count = schema[count_keyword]
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                raise SchemaCompileError(
                    f"{path}/{count_keyword} must be a non-negative integer"
                )
        if "pattern" in schema and not isinstance(schema["pattern"], str):
            raise SchemaCompileError(f"{path}/pattern must be a string")
        if "format" in schema and not isinstance(schema["format"], str):
            raise SchemaCompileError(f"{path}/format must be a string")
        for numeric_keyword in (
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
        ):
            if numeric_keyword not in schema:
                continue
            value = schema[numeric_keyword]
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or (isinstance(value, float) and not math.isfinite(value))
            ):
                raise SchemaCompileError(
                    f"{path}/{numeric_keyword} must be a finite number"
                )
        if "multipleOf" in schema:
            multiple = schema["multipleOf"]
            if (
                not isinstance(multiple, (int, float))
                or isinstance(multiple, bool)
                or (isinstance(multiple, float) and not math.isfinite(multiple))
                or multiple <= 0
            ):
                raise SchemaCompileError(
                    f"{path}/multipleOf must be a positive finite number"
                )
        if (
            "x-fa-python-container" in schema
            and schema["x-fa-python-container"] != "tuple"
        ):
            raise SchemaCompileError(
                f"{path}/x-fa-python-container only supports the value 'tuple'"
            )


__all__ = ["_SchemaAuditMixin"]
