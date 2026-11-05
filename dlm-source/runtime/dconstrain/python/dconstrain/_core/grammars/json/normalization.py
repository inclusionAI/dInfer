"""JSON Schema dialect, type, and BFCL surface normalization."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal


class SchemaCompileError(ValueError):
    """A schema cannot be represented under the selected regular profile."""


# ---------------------------------------------------------------------------
# Surface dialect normalization and keyword policy
# ---------------------------------------------------------------------------

# These aliases describe the tool-schema *surface syntax* used by BFCL.  Once
# normalized, downstream code reasons only in JSON Schema type names.  Keeping
# that boundary explicit prevents Python-flavoured aliases from leaking into
# semantic type and oneOf-disjointness checks.
_BFCL_TYPE_ALIASES = {
    "dict": "object",
    "float": "number",
    "list": "array",
}


# Other standard formats keep explicit finite canonical representatives.
# date/date-time/time/email/idn-email use general automata in formats.py.
# Finite representatives are deliberately used instead of claiming
# a complete RFC recognizer.  Every emitted value is valid for the named
# standard format, while unknown/vendor format names retain the standard
# annotation behavior.  Multiple common representatives make intersections
# with pattern/length constraints less needlessly empty.
_STANDARD_FORMAT_WITNESSES: Mapping[str, tuple[str, ...]] = {
    "hostname": ("example.com", "localhost"),
    "idn-hostname": ("example.com", "localhost"),
    "ipv4": ("192.0.2.1", "127.0.0.1"),
    "ipv6": ("2001:db8::1", "::1"),
    "uri": ("https://example.com/", "urn:example:test"),
    "uri-reference": ("/", "https://example.com/"),
    "iri": ("https://example.com/",),
    "iri-reference": ("/", "https://example.com/"),
    "uuid": (
        "00000000-0000-0000-0000-000000000000",
        "123e4567-e89b-42d3-a456-426614174000",
    ),
    "regex": ("", "a", "a+"),
    "duration": ("P0D", "P1D"),
    "json-pointer": ("", "/value"),
    "relative-json-pointer": ("0", "1/value"),
}


# JSON Schema permits vocabularies to add keywords, so accepting an unknown
# keyword as if it were an annotation is not conservative: it may be an
# assertion in the declared dialect.  Keep this allow-list deliberately small.
# These keywords have no effect on instance validity in the standard dialects
# supported by the compiler.
_ANNOTATION_KEYWORDS = frozenset(
    {
        "title",
        "description",
        "default",
        "examples",
        "example",  # Common draft/OpenAPI annotation.
        "deprecated",
        "readOnly",
        "writeOnly",
        "readonly",  # Legacy spelling seen in JSONSchemaBench.
        "$comment",
        "contentEncoding",
        "contentMediaType",
        "contentSchema",
    }
)
_DIALECT_METADATA_KEYWORDS = frozenset(
    {
        "$schema",
        "$id",
        "id",  # Draft-04 and earlier resource identifier.
        "$anchor",
        "$dynamicAnchor",
        "$vocabulary",
    }
)
_DEFINITION_KEYWORDS = frozenset({"$defs", "definitions"})
_NON_ASSERTION_KEYWORDS = (
    _ANNOTATION_KEYWORDS | _DIALECT_METADATA_KEYWORDS | _DEFINITION_KEYWORDS
)

# These assertions/applicators are understood as schema keywords but are not
# representable by the current regular compiler.  They must never fall through
# to a type branch and be silently ignored.
_UNSUPPORTED_SCHEMA_KEYWORDS = frozenset(
    {
        # Boolean/combinational applicators.  General allOf intersection and
        # complement are not soundly implemented by merging schema maps.
        "not",
        # Array applicators/assertions not tracked by the current automaton.
        "unevaluatedItems",
        # Reference mechanisms requiring resource/dynamic-scope handling.
        "$dynamicRef",
        "$recursiveRef",
        "$recursiveAnchor",
        # Obsolete assertion spellings whose semantics vary by draft.
        "extends",
        "disallow",
        "divisibleBy",
    }
)
_SUPPORTED_ASSERTION_KEYWORDS = frozenset(
    {
        "$ref",
        "type",
        "const",
        "enum",
        "anyOf",
        "oneOf",
        "properties",
        "required",
        "additionalProperties",
        "minProperties",
        "maxProperties",
        "items",
        "prefixItems",
        "additionalItems",
        "minItems",
        "maxItems",
        "uniqueItems",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "pattern",
        "format",
        "dependencies",
        "dependentRequired",
        "allOf",
        "patternProperties",
        "propertyNames",
        # These applicators are lowered to explicit schema-sound canonical
        # subsets.  See the corresponding compiler helpers for the exact
        # subset boundary.
        "if",
        "then",
        "else",
        "dependentSchemas",
        "unevaluatedProperties",
        "contains",
        "minContains",
        "maxContains",
        # Private marker introduced only by normalize_tool_schema().
        "x-fa-python-container",
    }
)
_KNOWN_SCHEMA_KEYWORDS = (
    _NON_ASSERTION_KEYWORDS
    | _UNSUPPORTED_SCHEMA_KEYWORDS
    | _SUPPORTED_ASSERTION_KEYWORDS
)

# JSON Schema's ``integer`` type is mathematical rather than lexical: a JSON
# number such as ``2.0`` has an integer value even though Python's JSON parser
# represents it as ``float``.  Normalize every standard non-negative integer
# cardinality keyword at the dialect-preparation boundary so all later audits
# and automaton builders can retain their stronger Python-``int`` invariant.
_NONNEGATIVE_INTEGER_KEYWORDS = (
    "minProperties",
    "maxProperties",
    "minItems",
    "maxItems",
    "minContains",
    "maxContains",
    "minLength",
    "maxLength",
)

_SINGLE_SUBSCHEMA_KEYWORDS = (
    "additionalItems",
    "additionalProperties",
    "contains",
    "else",
    "if",
    "items",
    "not",
    "propertyNames",
    "then",
    "unevaluatedItems",
    "unevaluatedProperties",
)
_SUBSCHEMA_ARRAY_KEYWORDS = ("allOf", "anyOf", "oneOf", "prefixItems")
_SUBSCHEMA_MAP_KEYWORDS = (
    "$defs",
    "definitions",
    "dependentSchemas",
    "patternProperties",
    "properties",
)


# Keyword recognition is dialect-specific.  A keyword which is absent from a
# dialect is an unknown annotation; its value is ordinary annotation data, not
# a subschema, and therefore must not be audited or lowered.  Keeping this
# table separate from the implementation capability sets above prevents a
# Draft-4 ``if`` or a modern ``extends`` from being mistaken for an active
# assertion merely because another dialect once assigned it semantics.
_DRAFT4_KEYWORDS = frozenset(
    {
        "$schema",
        "$ref",
        "id",
        "title",
        "description",
        "default",
        "definitions",
        "type",
        "enum",
        "allOf",
        "anyOf",
        "oneOf",
        "not",
        "properties",
        "required",
        "additionalProperties",
        "patternProperties",
        "dependencies",
        "minProperties",
        "maxProperties",
        "items",
        "additionalItems",
        "minItems",
        "maxItems",
        "uniqueItems",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "pattern",
        "format",
    }
)
_DRAFT6_KEYWORDS = (
    (_DRAFT4_KEYWORDS - {"id"})
    | {
        "$id",
        "const",
        "contains",
        "propertyNames",
        "examples",
    }
)
_DRAFT7_KEYWORDS = _DRAFT6_KEYWORDS | {
    "$comment",
    "if",
    "then",
    "else",
    "readOnly",
    "writeOnly",
    "contentEncoding",
    "contentMediaType",
}
_DRAFT201909_KEYWORDS = (
    (_DRAFT7_KEYWORDS - {"dependencies"})
    | {
        "$defs",
        "$anchor",
        "$vocabulary",
        "$recursiveRef",
        "$recursiveAnchor",
        "dependentRequired",
        "dependentSchemas",
        "unevaluatedProperties",
        "unevaluatedItems",
        "minContains",
        "maxContains",
        "deprecated",
        "contentSchema",
    }
)
_DRAFT202012_KEYWORDS = (
    (
        _DRAFT201909_KEYWORDS
        - {"additionalItems", "$recursiveRef", "$recursiveAnchor"}
    )
    | {
        "$dynamicRef",
        "$dynamicAnchor",
        "prefixItems",
    }
)
_DIALECT_KEYWORDS: Mapping[str, frozenset[str]] = {
    "04": _DRAFT4_KEYWORDS,
    "06": frozenset(_DRAFT6_KEYWORDS),
    "07": frozenset(_DRAFT7_KEYWORDS),
    "2019-09": frozenset(_DRAFT201909_KEYWORDS),
    "2020-12": frozenset(_DRAFT202012_KEYWORDS),
}
_PRIVATE_COMPILER_KEYWORDS = frozenset({"x-fa-python-container"})

# Draft 2019-09 and 2020-12 deliberately use slightly different plain-name
# productions.  Earlier drafts encode the plain name in an ``id``/``$id`` URI
# fragment instead of a separate keyword, so URI validation rather than these
# productions applies there.
_DRAFT201909_ANCHOR_RE = re.compile(r"^[A-Za-z][A-Za-z0-9._:-]*$")
_DRAFT202012_ANCHOR_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9._-]*$")


# ---------------------------------------------------------------------------
# JSON Schema value/type normalization
# ---------------------------------------------------------------------------

# These helpers work on in-memory schema values before any automaton is
# created.  They implement JSON equality rather than Python equality: ``True``
# must not compare equal to numeric ``1``.  Disjoint type atoms split
# ``number`` into integer and non-integer regions, allowing conservative
# oneOf-disjointness proofs without pretending that JSON type names are
# pairwise disjoint.

def _scope_identifier_keyword(dialect: str | None) -> str | None:
    if dialect == "04":
        return "id"
    if dialect in {"06", "07", "2019-09", "2020-12"}:
        return "$id"
    return None


def _is_fragment_only_identifier(value: Any) -> bool:
    """Whether an identifier keeps the enclosing schema resource URI.

    Resolving a URI reference which consists only of ``#fragment`` replaces
    the current fragment but leaves the resource URI unchanged.  Such an
    identifier still changes the resolution scope, but local JSON Pointer and
    plain-name references continue to address the same embedded resource.  A
    relative path, query, or absolute URI is intentionally *not* classified as
    local here.
    """

    return isinstance(value, str) and value.startswith("#")


def _json_pointer_part(value: object) -> str:
    return str(value).replace("~", "~0").replace("/", "~1")


def _normalize_nonnegative_integer(value: Any, *, path: str) -> int:
    """Return one JSON mathematical integer as a Python ``int``.

    Python booleans are integers at the language level but distinct JSON
    values.  Non-finite floats cannot represent JSON numbers, and fractional
    or negative values do not satisfy the count-keyword metaschemas.
    """

    if isinstance(value, bool):
        raise SchemaCompileError(f"{path} must be a non-negative integer")
    if isinstance(value, int):
        normalized = value
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        normalized = int(value)
    else:
        raise SchemaCompileError(f"{path} must be a non-negative integer")
    if normalized < 0:
        raise SchemaCompileError(f"{path} must be a non-negative integer")
    return normalized


def _json_type_names(raw_type: Any, *, path: str) -> tuple[str, ...] | None:
    if raw_type is None:
        return None
    if isinstance(raw_type, str):
        names = (raw_type,)
    elif isinstance(raw_type, Sequence) and not isinstance(raw_type, (str, bytes)):
        if not raw_type:
            raise SchemaCompileError(f"{path}/type must be a non-empty array")
        if not all(isinstance(item, str) for item in raw_type):
            raise SchemaCompileError(f"{path}/type array entries must be strings")
        names = tuple(raw_type)
    else:
        raise SchemaCompileError(f"{path}/type must be a string or non-empty array")
    allowed = {"null", "boolean", "integer", "number", "string", "array", "object"}
    invalid = [name for name in names if name not in allowed]
    if invalid:
        raise SchemaCompileError(
            f"{path}/type contains unsupported type name(s): {invalid!r}"
        )
    if len(set(names)) != len(names):
        raise SchemaCompileError(f"{path}/type contains duplicate entries")
    return names


def _value_matches_json_type(value: Any, type_names: tuple[str, ...]) -> bool:
    """Return JSON Schema's basic type assertion for an in-memory value."""

    for name in type_names:
        if name == "null" and value is None:
            return True
        if name == "boolean" and isinstance(value, bool):
            return True
        if name == "integer" and not isinstance(value, bool):
            if isinstance(value, int):
                return True
            if isinstance(value, float) and math.isfinite(value) and value.is_integer():
                return True
        if (
            name == "number"
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and (not isinstance(value, float) or math.isfinite(value))
        ):
            return True
        if name == "string" and isinstance(value, str):
            return True
        if name == "array" and isinstance(value, list):
            return True
        if name == "object" and isinstance(value, Mapping):
            return True
    return False


def _json_type_atoms(type_names: tuple[str, ...]) -> frozenset[str]:
    """Expand JSON Schema types into disjoint semantic atoms."""

    atoms: set[str] = set()
    for name in type_names:
        if name == "number":
            # JSON Schema's number type contains every integer instance.
            atoms.update(("integer", "non_integer_number"))
        else:
            atoms.add(name)
    return frozenset(atoms)


def _json_value_type_atom(value: Any) -> str:
    """Return the disjoint JSON type atom containing ``value``."""

    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "integer" if value.is_integer() else "non_integer_number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, Mapping):
        return "object"
    raise SchemaCompileError(
        f"value of type {type(value).__name__} is not a JSON literal"
    )


def _validate_json_literal(
    value: Any, *, path: str, active_containers: frozenset[int] = frozenset()
) -> None:
    """Reject Python objects that cannot denote the same JSON instance."""

    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SchemaCompileError(f"{path} contains a non-finite number")
        return
    if isinstance(value, (list, Mapping)):
        if id(value) in active_containers:
            raise SchemaCompileError(f"{path} contains a cyclic JSON container")
        active_containers = active_containers.union((id(value),))
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_literal(
                item, path=f"{path}/{index}", active_containers=active_containers
            )
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise SchemaCompileError(f"{path} contains a non-string object key")
            _validate_json_literal(
                item,
                path=f"{path}/{_json_pointer_part(key)}",
                active_containers=active_containers,
            )
        return
    raise SchemaCompileError(
        f"{path} contains a non-JSON value of type {type(value).__name__}"
    )


def _json_values_equal(left: Any, right: Any) -> bool:
    """JSON Schema equality (not Python's bool/int-coercing equality)."""

    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, str) or isinstance(right, str):
        return isinstance(left, str) and isinstance(right, str) and left == right
    if isinstance(left, list) or isinstance(right, list):
        return (
            isinstance(left, list)
            and isinstance(right, list)
            and len(left) == len(right)
            and all(_json_values_equal(a, b) for a, b in zip(left, right))
        )
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        return (
            isinstance(left, Mapping)
            and isinstance(right, Mapping)
            and set(left) == set(right)
            and all(_json_values_equal(left[key], right[key]) for key in left)
        )
    return False


def _contains_bfcl_type_alias(schema: Any) -> bool:
    """Return whether a tool schema uses BFCL's Python-flavoured dialect."""

    if isinstance(schema, Mapping):
        schema_type = schema.get("type")
        if isinstance(schema_type, str) and schema_type in {
            *_BFCL_TYPE_ALIASES,
            "tuple",
            "any",
        }:
            return True
        if (
            isinstance(schema_type, Sequence)
            and not isinstance(schema_type, (str, bytes))
            and any(
                isinstance(item, str)
                and item in {*_BFCL_TYPE_ALIASES, "tuple", "any"}
                for item in schema_type
            )
        ):
            return True
        for key in _SINGLE_SUBSCHEMA_KEYWORDS:
            if key in schema and _contains_bfcl_type_alias(schema[key]):
                return True
        for key in _SUBSCHEMA_ARRAY_KEYWORDS:
            if key in schema and _contains_bfcl_type_alias(schema[key]):
                return True
        for key in _SUBSCHEMA_MAP_KEYWORDS:
            children = schema.get(key)
            if isinstance(children, Mapping) and any(
                _contains_bfcl_type_alias(value) for value in children.values()
            ):
                return True
        dependencies = schema.get("dependencies")
        return isinstance(dependencies, Mapping) and any(
            _contains_bfcl_type_alias(value)
            for value in dependencies.values()
            if isinstance(value, (Mapping, bool))
        )
    if isinstance(schema, Sequence) and not isinstance(schema, (str, bytes)):
        return any(_contains_bfcl_type_alias(value) for value in schema)
    return False


def normalize_tool_schema(
    schema: Any,
    *,
    bfcl_dialect: bool | None = None,
) -> Any:
    """Normalize the BFCL/xLAM tool-schema dialect into the compiler IR.

    BFCL publishes Python-style types such as ``dict``, ``float``, ``tuple``
    and ``any`` rather than strict JSON Schema.  BFCL's evaluator treats
    ``any`` as a string-valued parameter.  Nested empty ``dict`` values remain
    generic bounded objects because no key schema was supplied; the canonical
    tool boundary separately closes the top-level function-argument record.
    Standard JSON Schema inputs retain their normal semantics.
    """

    if bfcl_dialect is None:
        bfcl_dialect = _contains_bfcl_type_alias(schema)

    def visit_schema_map(value: Any, *, keyword: str) -> Any:
        if not isinstance(value, Mapping):
            return value
        if any(not isinstance(name, str) for name in value):
            raise SchemaCompileError(f"{keyword} keys must be strings")
        return {name: visit(subschema) for name, subschema in value.items()}

    def visit(value: Any) -> Any:
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return [visit(item) for item in value]
        if not isinstance(value, Mapping):
            return value

        result = dict(value)
        schema_type = result.get("type")
        if bfcl_dialect and isinstance(schema_type, str):
            if schema_type == "any":
                result["type"] = "string"
            elif schema_type == "tuple":
                result["type"] = "array"
                result["x-fa-python-container"] = "tuple"
            else:
                result["type"] = _BFCL_TYPE_ALIASES.get(schema_type, schema_type)
        elif bfcl_dialect and isinstance(schema_type, Sequence):
            normalized_types = []
            for item in schema_type:
                if item == "any":
                    normalized_types.append("string")
                elif item == "tuple":
                    normalized_types.append("array")
                    result["x-fa-python-container"] = "tuple"
                else:
                    normalized_types.append(_BFCL_TYPE_ALIASES.get(item, item))
            result["type"] = normalized_types

        for keyword_name in _SINGLE_SUBSCHEMA_KEYWORDS:
            if keyword_name in result:
                result[keyword_name] = visit(result[keyword_name])
        for keyword_name in _SUBSCHEMA_ARRAY_KEYWORDS:
            if keyword_name in result:
                result[keyword_name] = visit(result[keyword_name])
        for keyword_name in _SUBSCHEMA_MAP_KEYWORDS:
            if keyword_name in result:
                result[keyword_name] = visit_schema_map(
                    result[keyword_name], keyword=keyword_name
                )
        dependencies = result.get("dependencies")
        if isinstance(dependencies, Mapping):
            if any(not isinstance(name, str) for name in dependencies):
                raise SchemaCompileError("dependencies keys must be strings")
            result["dependencies"] = {
                name: (
                    visit(dependency)
                    if isinstance(dependency, (Mapping, bool))
                    else dependency
                )
                for name, dependency in dependencies.items()
            }

        # BFCL/xLAM occasionally places scalar enum members on an array node
        # while describing the array element schema in ``items``.  Taken as
        # standard JSON Schema that language is empty: none of the scalar enum
        # members is an array.  In the BFCL dialect the published examples and
        # ground truth use those values as element choices, so canonicalize the
        # dialect spelling before the schema reaches either compiler backend.
        # Standard JSON Schema inputs never take this branch.
        raw_enum = result.get("enum")
        item_schema = result.get("items")
        if (
            bfcl_dialect
            and result.get("type") == "array"
            and isinstance(raw_enum, Sequence)
            and not isinstance(raw_enum, (str, bytes))
            and raw_enum
            and all(
                not isinstance(member, Sequence)
                or isinstance(member, (str, bytes))
                for member in raw_enum
            )
            and isinstance(item_schema, Mapping)
            and "enum" not in item_schema
            and "const" not in item_schema
        ):
            result["items"] = {**item_schema, "enum": list(raw_enum)}
            del result["enum"]

        # Some BFCL records describe categorical values as a numeric or
        # boolean scalar while publishing only string-valued choices, for
        # example ``["True", "False", "dontcare"]`` or ``["1", "2"]``.
        # The enum values are the evaluator-visible representation, and
        # treating the declaration as standard JSON Schema would make its
        # language empty.  Repair this narrow dialect mismatch before the same
        # canonical schema is exposed to both the model-facing tool payload
        # and the grammar compiler.  Genuine typed enums and standard JSON
        # Schema inputs are unchanged.
        if (
            bfcl_dialect
            and result.get("type") in ("boolean", "integer", "number")
            and isinstance(raw_enum, Sequence)
            and not isinstance(raw_enum, (str, bytes))
            and raw_enum
            and all(isinstance(member, str) for member in raw_enum)
        ):
            result["type"] = "string"

        if (
            bfcl_dialect
            and result.get("type") == "object"
            and "additionalProperties" not in result
        ):
            # BFCL tool records enumerate legal keyword arguments.  A nested
            # empty `dict` is different: it intentionally supplies no key
            # information, so compile it as a generic bounded object.
            result["additionalProperties"] = not bool(result.get("properties"))
        return result

    return visit(schema)


PropertyOrder = Literal["schema", "any"]
WhitespacePolicy = Literal["none", "json"]
UnknownKeywordPolicy = Literal["reject", "standard_annotations"]


# ---------------------------------------------------------------------------
# Dialect selection and versioned serialization policy
# ---------------------------------------------------------------------------

def _normalize_json_schema_dialect(uri: str) -> str | None:
    """Map an explicitly supported meta-schema URI to a stable draft ID.

    Rolling ``.../schema`` URIs, Draft 3, custom dialects, and URIs with
    non-empty fragments are intentionally rejected.  Treating every published
    draft as one boolean "standard" dialect previously allowed a custom
    ``$schema`` to compile whenever it happened to use only familiar keys.
    """

    normalized = uri.removesuffix("#")
    match = re.fullmatch(
        r"https?://json-schema\.org/(?:"
        r"draft-(04|06|07)/schema|"
        r"draft/(2019-09|2020-12)/schema)",
        normalized,
    )
    if match is None:
        return None
    return match.group(1) or match.group(2)


@dataclass(frozen=True)
class SyntaxProfile:
    """Versioned decisions defining the accepted serialization language.

    A profile is part of the language definition, not merely a collection of
    performance knobs.  Bounds on recursive/generic containers and list sizes
    can remove otherwise valid serializations; property order and whitespace
    choose one schema-sound textual subset.  Construction limits such as
    ``max_pattern_states`` and ``max_conjunction_states`` are different: they
    cause compilation to fail rather than changing a successfully returned
    language.

    ``property_order='schema'`` yields a compact ordered construction but
    accepts only declaration order.  ``property_order='any'`` remembers a
    seen-key mask, accepting arbitrary orders without duplicate keys at an
    unavoidable exponential worst-case state cost.
    """

    name: str = "fa_decode_v4"
    property_order: PropertyOrder = "schema"
    whitespace: WhitespacePolicy = "json"
    max_calls: int | None = None
    max_array_items: int | None = None
    max_nesting_depth: int = 4
    # ``None`` selects the recursive RTN generic-JSON language.  The RTN is
    # finite; runtime call stacks carry JSON container nesting, so this does
    # not statically unroll one grammar copy per supported depth.  Integer
    # values retain the historical bounded language for compatibility with
    # the regular byte-automaton compiler.
    max_generic_nesting_depth: int | None = 1
    max_any_order_properties: int = 12
    # Historical name retained in the serialized profile: integer constraints
    # now use it as a hard construction-state budget rather than enumerating
    # every value in a finite interval.
    max_integer_enumeration: int = 4096
    max_string_length_expansion: int = 256
    max_pattern_states: int = 10_000
    max_pattern_length: int = 4_096
    max_dependency_keys: int = 16
    max_conjunction_states: int = 100_000
    allow_duplicate_keys: bool = False
    allow_additional_properties: bool = False
    unknown_keyword_policy: UnknownKeywordPolicy = "standard_annotations"
    default_dialect: str | None = (
        "https://json-schema.org/draft/2020-12/schema"
    )

    def validate(self) -> None:
        if self.property_order not in ("schema", "any"):
            raise ValueError("property_order must be 'schema' or 'any'")
        if self.whitespace not in ("none", "json"):
            raise ValueError("whitespace must be 'none' or 'json'")
        if self.unknown_keyword_policy not in ("reject", "standard_annotations"):
            raise ValueError(
                "unknown_keyword_policy must be 'reject' or "
                "'standard_annotations'"
            )
        if self.default_dialect is not None and not isinstance(
            self.default_dialect, str
        ):
            raise ValueError("default_dialect must be a URI string or None")
        if (
            self.default_dialect is not None
            and _normalize_json_schema_dialect(self.default_dialect) is None
        ):
            raise ValueError(
                "default_dialect must name a supported Draft 4, 6, 7, "
                "2019-09, or 2020-12 meta-schema"
            )
        for name in (
            "max_nesting_depth",
            "max_any_order_properties",
            "max_integer_enumeration",
            "max_string_length_expansion",
            "max_dependency_keys",
            "max_pattern_length",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.max_generic_nesting_depth is not None and (
            not isinstance(self.max_generic_nesting_depth, int)
            or isinstance(self.max_generic_nesting_depth, bool)
            or self.max_generic_nesting_depth < 0
        ):
            raise ValueError(
                "max_generic_nesting_depth must be a non-negative integer or None"
            )
        for name in ("max_pattern_states", "max_conjunction_states"):
            value = getattr(self, name)
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer")
        for name in ("max_calls", "max_array_items"):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value < 0
            ):
                raise ValueError(f"{name} must be None or a non-negative integer")
        if self.allow_duplicate_keys:
            raise ValueError("duplicate object keys are intentionally unsupported")



__all__ = ["SchemaCompileError", "SyntaxProfile", "normalize_tool_schema"]
