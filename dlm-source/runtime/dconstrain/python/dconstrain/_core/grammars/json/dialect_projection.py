"""Dialect and context projection for regular JSON constraints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .normalization import (
    _DIALECT_KEYWORDS,
    _KNOWN_SCHEMA_KEYWORDS,
    _NONNEGATIVE_INTEGER_KEYWORDS,
    _PRIVATE_COMPILER_KEYWORDS,
    SchemaCompileError,
    _json_pointer_part,
    _normalize_json_schema_dialect,
    _normalize_nonnegative_integer,
)


class _DialectProjectionMixin:
    """Select a dialect and erase contextually inert schema keywords."""

    # ------------------------------------------------------------------
    # Dialect projection and capability audit
    # ------------------------------------------------------------------

    def _prepare_schema_for_dialect(
        self,
        schema: Any,
        *,
        path: str = "$",
        dialect: str | None = None,
    ) -> Any:
        """Return the validation-relevant schema for one standard dialect.

        Unknown keywords are annotations in the supported standard dialects.
        Their values are deliberately dropped without recursion: annotation
        data which happens to look like a schema must not activate keywords in
        that data.  The same pass removes contextually inert applicators and
        translates Draft-4's boolean exclusive-bound modifiers into the
        numeric representation used by the lowering backend.
        """

        if isinstance(schema, bool):
            if dialect is None:
                dialect = (
                    _normalize_json_schema_dialect(self.profile.default_dialect)
                    if self.profile.default_dialect is not None
                    else None
                )
            self._schema_dialect_by_path[path] = dialect
            if dialect == "04":
                raise SchemaCompileError(
                    f"{path} is a boolean schema, which Draft 4 does not define"
                )
            return schema
        if not isinstance(schema, Mapping):
            raise SchemaCompileError(
                f"{path} must be a schema object or boolean, got "
                f"{type(schema).__name__}"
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
            dialect = (
                _normalize_json_schema_dialect(self.profile.default_dialect)
                if self.profile.default_dialect is not None
                else None
            )

        self._schema_dialect_by_path[path] = dialect

        active: dict[str, Any] = {}
        defined_keywords = _DIALECT_KEYWORDS.get(dialect) if dialect else None
        for key, value in schema.items():
            keyword_path = f"{path}/{_json_pointer_part(key)}"
            is_private = key in _PRIVATE_COMPILER_KEYWORDS
            if (
                defined_keywords is not None
                and key not in defined_keywords
                and not is_private
            ):
                if self.profile.unknown_keyword_policy == "standard_annotations":
                    self.warn(
                        f"keyword {key!r} at {keyword_path} is not defined in "
                        f"JSON Schema Draft {dialect} and was treated as an annotation"
                    )
                    continue
                raise SchemaCompileError(
                    f"unrecognized JSON Schema keyword {key!r} at {keyword_path} "
                    f"for Draft {dialect}"
                )
            if (
                defined_keywords is None
                and key not in _KNOWN_SCHEMA_KEYWORDS
                and not is_private
            ):
                raise SchemaCompileError(
                    f"unrecognized JSON Schema keyword {key!r} at {keyword_path}; "
                    "it cannot safely be assumed to be an annotation"
                )
            active[key] = value

        # Conditional branches are paired only within the same schema object.
        # A lone condition, or then/else without a sibling condition, has no
        # direct assertion effect.  The raw root document is deliberately
        # retained separately, so these values remain addressable by a JSON
        # Pointer even when they are omitted from this validation projection.
        if "if" not in active:
            for key in ("then", "else"):
                if key in active:
                    active.pop(key)
                    self.warn(f"{key} at {path}/{key} is inert without a sibling if")
        elif "then" not in active and "else" not in active:
            active.pop("if")
            self.warn(f"if at {path}/if is inert without a sibling then or else")

        # The cardinality modifiers are examined only by an active contains.
        if "contains" not in active:
            for key in ("minContains", "maxContains"):
                if key in active:
                    active.pop(key)
                    self.warn(f"{key} at {path}/{key} is inert without contains")

        # Through Draft 7, every sibling of $ref is ignored for validation.
        # The raw reference document remains intact, so definitions or even an
        # ignored sibling can still be reached by a pointer from elsewhere.
        if "$ref" in active and dialect in {"04", "06", "07"}:
            for key in tuple(active):
                # Retain $schema solely so the later audit keeps the selected
                # dialect.  It has no instance-validation effect.
                if key in {"$ref", "$schema"}:
                    continue
                active.pop(key)
                self.warn(
                    f"keyword {key!r} at {path}/{_json_pointer_part(key)} "
                    f"is ignored next to $ref under Draft {dialect}"
                )

        # Draft 4 represents exclusivity as a boolean modifier of minimum or
        # maximum.  Convert true to the numeric bound expected internally and
        # remove false or a modifier with no corresponding bound.
        if dialect == "04":
            for exclusive_key, bound_key in (
                ("exclusiveMinimum", "minimum"),
                ("exclusiveMaximum", "maximum"),
            ):
                if exclusive_key not in active:
                    continue
                exclusive = active[exclusive_key]
                if not isinstance(exclusive, bool):
                    raise SchemaCompileError(
                        f"{path}/{exclusive_key} must be a boolean in Draft 4"
                    )
                if exclusive and bound_key in active:
                    active[exclusive_key] = active[bound_key]
                else:
                    active.pop(exclusive_key)

        legacy_tuple_items = isinstance(
            active.get("items"), Sequence
        ) and not isinstance(active.get("items"), (str, bytes))
        if "additionalItems" in active and not legacy_tuple_items:
            active.pop("additionalItems")
            self.warn(
                f"additionalItems at {path}/additionalItems is inert because "
                "items is not a tuple schema"
            )

        # Apply this only after dialect and context projection.  In particular,
        # pre-2019 min/maxContains values are unknown annotations, legacy $ref
        # siblings are ignored, and min/maxContains without contains is inert.
        # Values which remain active are validation keywords and use JSON's
        # mathematical-integer semantics rather than Python's int-only test.
        for count_keyword in _NONNEGATIVE_INTEGER_KEYWORDS:
            if count_keyword in active:
                active[count_keyword] = _normalize_nonnegative_integer(
                    active[count_keyword],
                    path=f"{path}/{count_keyword}",
                )

        def prepare_child(value: Any, child_path: str) -> Any:
            return self._prepare_schema_for_dialect(
                value,
                path=child_path,
                dialect=dialect,
            )

        result = dict(active)
        for container_key in (
            "properties",
            "patternProperties",
            "definitions",
            "$defs",
            "dependentSchemas",
        ):
            values = active.get(container_key)
            if not isinstance(values, Mapping):
                continue
            result[container_key] = {
                name: prepare_child(
                    subschema,
                    f"{path}/{container_key}/{_json_pointer_part(name)}",
                )
                for name, subschema in values.items()
            }

        # Draft <= 7 overloads `dependencies`: array values are property
        # dependencies, while schema values are schema dependencies.  Only
        # the latter are schema locations and therefore dialect-prepared.
        legacy_dependencies = active.get("dependencies")
        if isinstance(legacy_dependencies, Mapping):
            result["dependencies"] = {
                name: (
                    prepare_child(
                        value,
                        f"{path}/dependencies/{_json_pointer_part(name)}",
                    )
                    if isinstance(value, (Mapping, bool))
                    else value
                )
                for name, value in legacy_dependencies.items()
            }

        for alternatives_key in ("allOf", "anyOf", "oneOf"):
            alternatives = active.get(alternatives_key)
            if not isinstance(alternatives, Sequence) or isinstance(
                alternatives, (str, bytes)
            ):
                continue
            result[alternatives_key] = [
                prepare_child(
                    alternative,
                    f"{path}/{alternatives_key}/{index}",
                )
                for index, alternative in enumerate(alternatives)
            ]

        positional_keywords = (
            ("items",)
            if dialect in {"04", "06", "07", "2019-09"}
            else ("prefixItems",)
            if dialect == "2020-12"
            else ()
        )
        for positional_key in positional_keywords:
            positional = active.get(positional_key)
            if not isinstance(positional, Sequence) or isinstance(
                positional,
                (str, bytes),
            ):
                continue
            result[positional_key] = [
                prepare_child(
                    subschema,
                    f"{path}/{positional_key}/{index}",
                )
                for index, subschema in enumerate(positional)
            ]

        for child_key in (
            "items",
            "additionalItems",
            "additionalProperties",
            "propertyNames",
            "not",
            "if",
            "then",
            "else",
            "contains",
            "unevaluatedProperties",
        ):
            child = active.get(child_key)
            if (
                dialect == "04"
                and child_key in {"additionalItems", "additionalProperties"}
                and isinstance(child, bool)
            ):
                # Draft 4 has no boolean *schemas*, but this keyword itself
                # explicitly permits a boolean value.
                result[child_key] = child
                continue
            if isinstance(child, (Mapping, bool)):
                result[child_key] = prepare_child(
                    child,
                    f"{path}/{child_key}",
                )
        return result
