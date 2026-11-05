"""JSON Schema validation and canonical literal preparation for the PDA."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

from .normalization import (
    _DIALECT_KEYWORDS,
    SchemaCompileError,
    _json_type_names,
    _json_value_type_atom,
    _json_values_equal,
    _normalize_json_schema_dialect,
    _normalize_nonnegative_integer,
    _validate_json_literal,
)


class SchemaPDACompileError(SchemaCompileError):
    """The schema is outside the sound subset implemented by this parser."""


# ---------------------------------------------------------------------------
# Schema capability preflight
# ---------------------------------------------------------------------------

# The PDA backend delegates finite scalar leaves to the regular compiler but
# owns recursive container structure.  Keyword groups below let preflight and
# type projection reject unsupported cross-type interactions before any RTN
# rules are allocated.
_SCALAR_TYPES = frozenset(("null", "boolean", "integer", "number", "string"))
_STRING_ASSERTION_HINTS = frozenset(("format", "pattern", "minLength", "maxLength"))
_NUMBER_ASSERTION_HINTS = frozenset(
    (
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
    )
)

_TYPE_NAME_ORDER = (
    "null",
    "boolean",
    "integer",
    "number",
    "string",
    "array",
    "object",
)
_NUMERIC_ASSERTION_KEYWORDS = frozenset(
    (
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
    )
)
_STRING_ASSERTION_KEYWORDS = frozenset(("minLength", "maxLength", "pattern", "format"))
_ARRAY_ASSERTION_KEYWORDS = frozenset(
    (
        "items",
        "prefixItems",
        "additionalItems",
        "minItems",
        "maxItems",
        "uniqueItems",
        "contains",
        "minContains",
        "maxContains",
        "unevaluatedItems",
    )
)
_OBJECT_ASSERTION_KEYWORDS = frozenset(
    (
        "properties",
        "required",
        "additionalProperties",
        "patternProperties",
        "propertyNames",
        "minProperties",
        "maxProperties",
        "dependencies",
        "dependentRequired",
        "dependentSchemas",
        "unevaluatedProperties",
    )
)
_TYPE_SPECIFIC_ASSERTION_KEYWORDS = (
    _NUMERIC_ASSERTION_KEYWORDS
    | _STRING_ASSERTION_KEYWORDS
    | _ARRAY_ASSERTION_KEYWORDS
    | _OBJECT_ASSERTION_KEYWORDS
)


def _validated_type_names(
    schema: Mapping[str, Any],
    *,
    path: str,
) -> tuple[str, ...] | None:
    """Validate one explicit JSON Schema ``type`` assertion.

    The shared helper uses ``None`` to represent an absent keyword, so this
    wrapper deliberately distinguishes ``{"type": null}`` from absence.
    """

    if "type" not in schema:
        return None
    if schema["type"] is None:
        raise SchemaPDACompileError(f"{path}/type must be a string or non-empty array")
    try:
        names = _json_type_names(schema["type"], path=path)
    except SchemaCompileError as error:
        raise SchemaPDACompileError(str(error)) from error
    assert names is not None
    return names


def _validated_nonnegative_integer(value: Any, *, path: str) -> int:
    try:
        return _normalize_nonnegative_integer(value, path=path)
    except SchemaCompileError as error:
        raise SchemaPDACompileError(str(error)) from error


def _type_names_from_atoms(atoms: frozenset[str]) -> tuple[str, ...]:
    """Return a minimal standard type spelling for type-constraint atoms."""

    remaining = set(atoms)
    result: list[str] = []
    for name in _TYPE_NAME_ORDER:
        if name == "integer" and {
            "integer",
            "non_integer_number",
        }.issubset(remaining):
            continue
        if name == "number" and {
            "integer",
            "non_integer_number",
        }.issubset(remaining):
            result.append("number")
            remaining.difference_update(("integer", "non_integer_number"))
            continue
        if name in remaining:
            result.append(name)
            remaining.remove(name)
    if remaining:
        raise RuntimeError(f"unknown JSON type atoms: {sorted(remaining)!r}")
    return tuple(result)


def _serialized_type_value(names: tuple[str, ...]) -> str | list[str]:
    return names[0] if len(names) == 1 else list(names)


def _json_value_atom(value: Any) -> str:
    try:
        return _json_value_type_atom(value)
    except SchemaCompileError:
        return "unknown"


def _validate_json_value(
    value: Any,
    *,
    path: str = "$",
    active_containers: frozenset[int] = frozenset(),
) -> None:
    """Require the actual JSON data model instead of json.dumps coercions."""

    try:
        _validate_json_literal(value, path=path, active_containers=active_containers)
    except SchemaCompileError as error:
        raise SchemaPDACompileError(str(error)) from error


def _literal_bytes(value: Any) -> bytes:
    _validate_json_value(value)
    try:
        rendered = json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )
        return rendered.encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as error:
        raise SchemaPDACompileError(f"const/enum value is not finite JSON: {value!r}") from error


def _literal_container_deltas(data: bytes) -> tuple[int, ...]:
    """Mark structural delimiters in canonical ``json.dumps`` output."""

    deltas: list[int] = []
    in_string = False
    escaped = False
    for value in data:
        delta = 0
        if in_string:
            if escaped:
                escaped = False
            elif value == ord("\\"):
                escaped = True
            elif value == ord('"'):
                in_string = False
        elif value == ord('"'):
            in_string = True
        elif value in (ord("{"), ord("[")):
            delta = 1
        elif value in (ord("}"), ord("]")):
            delta = -1
        deltas.append(delta)
    return tuple(deltas)


_SCHEMA_MAP_CONTAINERS = (
    "properties",
    "patternProperties",
    "definitions",
    "$defs",
    "dependentSchemas",
)
_SCHEMA_ARRAY_CONTAINERS = ("allOf", "anyOf", "oneOf", "prefixItems")
_SINGLE_SCHEMA_CHILDREN = (
    "items",
    "additionalItems",
    "additionalProperties",
    "propertyNames",
    "not",
    "if",
    "then",
    "else",
    "contains",
    "unevaluatedItems",
    "unevaluatedProperties",
    "contentSchema",
)


def _validate_type_specific_keyword_shapes(
    schema: Mapping[str, Any],
    *,
    path: str,
    dialect: str | None,
) -> None:
    """Validate assertions that type-branch projection may make inert.

    A mixed ``type`` schema is compiled as a union of type-specific branches.
    Assertions for the other instance types are removed from each branch, but
    malformed keyword values must not disappear merely because a branch makes
    the assertion inapplicable.
    """

    active_keywords = _DIALECT_KEYWORDS.get(dialect)

    def is_active(keyword: str) -> bool:
        return keyword in schema and (active_keywords is None or keyword in active_keywords)

    for keyword in (
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
        "minContains",
        "maxContains",
        "minProperties",
        "maxProperties",
    ):
        if not is_active(keyword):
            continue
        _validated_nonnegative_integer(
            schema[keyword],
            path=f"{path}/{keyword}",
        )

    for keyword in ("pattern", "format"):
        if is_active(keyword) and not isinstance(schema[keyword], str):
            raise SchemaPDACompileError(f"{path}/{keyword} must be a string")

    for keyword in (
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
    ):
        if not is_active(keyword):
            continue
        value = schema[keyword]
        if keyword.startswith("exclusive") and dialect == "04":
            if not isinstance(value, bool):
                raise SchemaPDACompileError(f"{path}/{keyword} must be a boolean in Draft 4")
            continue
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or (isinstance(value, float) and not math.isfinite(value))
        ):
            raise SchemaPDACompileError(f"{path}/{keyword} must be a finite number")

    if is_active("multipleOf"):
        value = schema["multipleOf"]
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or (isinstance(value, float) and not math.isfinite(value))
            or value <= 0
        ):
            raise SchemaPDACompileError(f"{path}/multipleOf must be a positive finite number")

    if is_active("uniqueItems") and not isinstance(schema["uniqueItems"], bool):
        raise SchemaPDACompileError(f"{path}/uniqueItems must be a boolean")

    for keyword in ("properties", "patternProperties"):
        if not is_active(keyword):
            continue
        value = schema[keyword]
        if not isinstance(value, Mapping):
            raise SchemaPDACompileError(f"{path}/{keyword} must be an object")
        for name, child in value.items():
            if not isinstance(name, str):
                raise SchemaPDACompileError(f"{path}/{keyword} keys must be strings")
            if not isinstance(child, (Mapping, bool)):
                raise SchemaPDACompileError(f"{path}/{keyword}/{name} must be a schema object or boolean")

    for keyword in (
        "additionalProperties",
        "propertyNames",
        "contains",
        "unevaluatedItems",
        "unevaluatedProperties",
    ):
        if is_active(keyword) and not isinstance(schema[keyword], (Mapping, bool)):
            raise SchemaPDACompileError(f"{path}/{keyword} must be a schema object or boolean")

    if is_active("items"):
        items = schema["items"]
        if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
            if not all(isinstance(item, (Mapping, bool)) for item in items):
                raise SchemaPDACompileError(f"{path}/items entries must be schema objects or booleans")
        elif not isinstance(items, (Mapping, bool)):
            raise SchemaPDACompileError(f"{path}/items must be a schema object, boolean, or array")

    if is_active("prefixItems"):
        items = schema["prefixItems"]
        if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
            raise SchemaPDACompileError(f"{path}/prefixItems must be an array")
        if not all(isinstance(item, (Mapping, bool)) for item in items):
            raise SchemaPDACompileError(f"{path}/prefixItems entries must be schema objects or booleans")

    if is_active("additionalItems") and not isinstance(schema["additionalItems"], (Mapping, bool)):
        raise SchemaPDACompileError(f"{path}/additionalItems must be a schema object or boolean")

    for keyword in ("dependencies", "dependentRequired", "dependentSchemas"):
        if not is_active(keyword):
            continue
        dependencies = schema[keyword]
        if not isinstance(dependencies, Mapping):
            raise SchemaPDACompileError(f"{path}/{keyword} must be an object")
        for name, dependency in dependencies.items():
            if not isinstance(name, str):
                raise SchemaPDACompileError(f"{path}/{keyword} keys must be strings")
            if keyword == "dependentSchemas" or (
                keyword == "dependencies" and isinstance(dependency, (Mapping, bool))
            ):
                if not isinstance(dependency, (Mapping, bool)):
                    raise SchemaPDACompileError(f"{path}/{keyword}/{name} must be a schema object or boolean")
                continue
            if not isinstance(dependency, Sequence) or isinstance(dependency, (str, bytes)):
                raise SchemaPDACompileError(f"{path}/{keyword}/{name} must be an array of property names")
            if any(not isinstance(item, str) for item in dependency):
                raise SchemaPDACompileError(f"{path}/{keyword}/{name} entries must be strings")
            if len(set(dependency)) != len(dependency):
                raise SchemaPDACompileError(f"{path}/{keyword}/{name} entries must be unique")


def _preflight_schema_document(
    schema: Mapping[str, Any] | bool,
    *,
    root_dialect: str | None,
) -> None:
    """Reject schema/resource shapes the raw-pointer MVP could misinterpret.

    Validate the PDA capability boundary over live schema locations.

    This pass is deliberately earlier than RTN allocation.  A schema is either
    represented with the documented semantics or rejected as a whole; no
    partially built recursive grammar escapes.  Contextually inert keywords
    are not descended into, matching JSON Schema's schema-location rules.
    """

    visited: set[int] = set()
    active_keywords = _DIALECT_KEYWORDS.get(root_dialect)

    def is_active(keyword: str) -> bool:
        return active_keywords is None or keyword in active_keywords

    def visit(node: Any, *, path: str, root: bool = False) -> None:
        if isinstance(node, bool):
            return
        if not isinstance(node, Mapping):
            return
        for key in node:
            if not isinstance(key, str):
                raise SchemaPDACompileError(f"{path} has non-string schema key {key!r}")
        identity = id(node)
        if identity in visited:
            return
        visited.add(identity)

        if root:
            dialect = node.get("$schema")
            if dialect is not None and (
                not isinstance(dialect, str) or _normalize_json_schema_dialect(dialect) is None
            ):
                raise SchemaPDACompileError(
                    "$/$schema must name a supported Draft 4, 6, 7, 2019-09, or 2020-12 dialect"
                )
        else:
            nested_dialect = node.get("$schema")
            if nested_dialect is not None and (
                not isinstance(nested_dialect, str)
                or _normalize_json_schema_dialect(nested_dialect) != root_dialect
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
                if keyword in node
            )
            if resource_keywords:
                raise SchemaPDACompileError(
                    f"{path} changes schema dialect/resource scope via "
                    + ", ".join(resource_keywords)
                    + "; nested resources are not implemented by the schema PDA MVP"
                )
        if "$vocabulary" in node:
            raise SchemaPDACompileError(f"{path}/$vocabulary is not implemented by the schema PDA MVP")

        _validated_type_names(node, path=path)
        _validate_type_specific_keyword_shapes(
            node,
            path=path,
            dialect=root_dialect,
        )

        if "const" in node:
            _validate_json_value(node["const"], path=f"{path}/const")

        if "enum" in node:
            values = node["enum"]
            if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
                raise SchemaPDACompileError(f"{path}/enum must be an array")
            if not values:
                raise SchemaPDACompileError(f"{path}/enum must be non-empty")
            for index, value in enumerate(values):
                _validate_json_value(value, path=f"{path}/enum/{index}")
                if any(_json_values_equal(value, previous) for previous in values[:index]):
                    raise SchemaPDACompileError(f"{path}/enum contains duplicate JSON values")

        if "required" in node:
            required = node["required"]
            if not isinstance(required, Sequence) or isinstance(required, (str, bytes)):
                raise SchemaPDACompileError(f"{path}/required must be an array")
            if any(not isinstance(name, str) for name in required):
                raise SchemaPDACompileError(f"{path}/required entries must be strings")
            if len(set(required)) != len(required):
                raise SchemaPDACompileError(f"{path}/required contains duplicate names")

        for keyword in _SCHEMA_MAP_CONTAINERS:
            if not is_active(keyword):
                continue
            if keyword not in node:
                continue
            children = node[keyword]
            if not isinstance(children, Mapping):
                raise SchemaPDACompileError(f"{path}/{keyword} must be an object")
            for name, child in children.items():
                if not isinstance(name, str):
                    raise SchemaPDACompileError(f"{path}/{keyword} keys must be strings")
                if not isinstance(child, (Mapping, bool)):
                    raise SchemaPDACompileError(f"{path}/{keyword}/{name} must be a schema object or boolean")
                escaped = name.replace("~", "~0").replace("/", "~1")
                visit(child, path=f"{path}/{keyword}/{escaped}")
        dependencies = node.get("dependencies")
        if is_active("dependencies") and isinstance(dependencies, Mapping):
            for name, child in dependencies.items():
                if isinstance(child, (Mapping, bool)):
                    escaped = str(name).replace("~", "~0").replace("/", "~1")
                    visit(child, path=f"{path}/dependencies/{escaped}")
        for keyword in _SCHEMA_ARRAY_CONTAINERS:
            if not is_active(keyword):
                continue
            if keyword not in node:
                continue
            children = node[keyword]
            if not isinstance(children, Sequence) or isinstance(children, (str, bytes)):
                raise SchemaPDACompileError(f"{path}/{keyword} must be an array")
            for index, child in enumerate(children):
                if not isinstance(child, (Mapping, bool)):
                    raise SchemaPDACompileError(
                        f"{path}/{keyword}/{index} must be a schema object or boolean"
                    )
                visit(child, path=f"{path}/{keyword}/{index}")
        for keyword in _SINGLE_SCHEMA_CHILDREN:
            if not is_active(keyword):
                continue
            if keyword == "additionalItems" and not (
                isinstance(node.get("items"), Sequence) and not isinstance(node.get("items"), (str, bytes))
            ):
                # A homogeneous/non-tuple ``items`` schema makes the legacy
                # keyword inert, so its value is not a live schema location.
                continue
            if keyword not in node:
                continue
            child = node[keyword]
            if keyword == "items" and isinstance(child, Sequence) and not isinstance(child, (str, bytes)):
                for index, item in enumerate(child):
                    if not isinstance(item, (Mapping, bool)):
                        raise SchemaPDACompileError(
                            f"{path}/{keyword}/{index} must be a schema object or boolean"
                        )
                    visit(item, path=f"{path}/{keyword}/{index}")
            elif isinstance(child, (Mapping, bool)):
                visit(child, path=f"{path}/{keyword}")
            else:
                raise SchemaPDACompileError(f"{path}/{keyword} must be a schema object or boolean")

    visit(schema, path="$", root=True)
