"""Align tool grammar properties with a renderer's explicit schema view."""

import copy
import json

_MAPS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
_SCHEMAS = (
    "items",
    "additionalItems",
    "additionalProperties",
    "unevaluatedProperties",
    "contains",
    "not",
    "if",
    "then",
    "else",
    "propertyNames",
)
_LISTS = ("anyOf", "oneOf", "allOf", "prefixItems")


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _align(schema, displayed):
    if not isinstance(schema, dict):
        return copy.deepcopy(schema)
    result = copy.deepcopy(schema)
    for keyword in _MAPS:
        if keyword in schema:
            # Match by field name, never zip values from different orders.
            result[keyword] = {
                key: _align(schema[keyword][key], value) for key, value in displayed[keyword].items()
            }
    for keyword in _SCHEMAS + _LISTS:
        if keyword not in schema:
            continue
        value = schema[keyword]
        result[keyword] = (
            [_align(child, displayed[keyword][i]) for i, child in enumerate(value)]
            if isinstance(value, list)
            else _align(value, displayed[keyword])
        )
    return result


def align_tool_parameter_order(schema, displayed_tools):
    """Return a new Kimi tool descriptor; only schema object ordering changes.

    ``displayed_tools`` must be the actual renderer input, after its own
    normalization. Required lists, literal objects, tool alternatives and
    all key/value associations remain unchanged.
    """
    tools = [tool.get("function", tool) for tool in displayed_tools]
    by_name = {tool["name"]: tool["parameters"] for tool in tools}
    if len(by_name) != len(tools):
        raise ValueError("duplicate displayed tool name")
    result = copy.deepcopy(schema)
    for branch in result["items"]["anyOf"]:
        properties = branch["properties"]
        name_schema = properties["name"]
        names = name_schema.get("enum", [name_schema.get("const")])
        if len(names) != 1 or names[0] not in by_name:
            raise ValueError("grammar tool is missing from the displayed tools")
        declared, displayed = properties["parameters"], by_name[names[0]]
        if _canonical(declared) != _canonical(displayed):
            raise ValueError("displayed parameters differ in constraints or values")
        properties["parameters"] = _align(declared, displayed)
    return result
