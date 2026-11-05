import copy
import json

import pytest

from constrain_platform.ordering import align_tool_parameter_order


def inputs():
    parameters = dict(
        type="object",
        properties={
            "metal": {"type": "string", "description": "Metal to quote", "enum": ["Gold"]},
            "measure": {"type": "string", "description": "Unit", "enum": ["ounce"]},
            "detail": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "z": {"const": {"properties": {"z": 1, "a": 2}}},
                        "a": {"type": "integer"},
                    },
                },
            },
        },
        required=["metal", "measure"],
        additionalProperties=False,
    )
    schema = {
        "type": "array",
        "items": {
            "anyOf": [
                {"type": "object", "properties": {"name": {"enum": ["quote"]}, "parameters": parameters}}
            ]
        },
    }
    # Match this tokenizer's renderer; JSON loads preserves the resulting order.
    tools = json.loads(json.dumps([{"name": "quote", "parameters": parameters}], sort_keys=True))
    return schema, tools


def test_reorder_matches_names_and_preserves_nested_constraints_and_literals():
    schema, tools = inputs()
    before = copy.deepcopy(schema)
    aligned = align_tool_parameter_order(schema, tools)
    params = aligned["items"]["anyOf"][0]["properties"]["parameters"]
    assert list(params["properties"]) == ["detail", "measure", "metal"]
    assert params["properties"]["metal"]["enum"] == ["Gold"]
    assert params["properties"]["measure"]["enum"] == ["ounce"]
    nested = params["properties"]["detail"]["items"]["properties"]
    assert list(nested) == ["a", "z"]
    assert list(nested["z"]["const"]["properties"]) == ["z", "a"]
    assert params["required"] == ["metal", "measure"]
    assert json.dumps(aligned, sort_keys=True) == json.dumps(before, sort_keys=True)
    assert schema == before


def test_reorder_rejects_swapped_constraints_instead_of_silently_rebinding():
    schema, tools = inputs()
    props = tools[0]["parameters"]["properties"]
    props["metal"], props["measure"] = props["measure"], props["metal"]
    with pytest.raises(ValueError, match="constraints or values"):
        align_tool_parameter_order(schema, tools)
