"""Model-neutral BFCL, JSONSchemaBench and ComplexFuncBench inputs.

Consumes JSONL exports; no network, benchmark downloads, saved token IDs, or
model-specific prompts are needed. CFB yields every target call round with only
its preceding gold history. JSONSchemaBench retains the original schema root.
"""

from copy import deepcopy
import json
from pathlib import Path

from .frontends.call_envelope import (
    call_schema as _schema_for_calls,
    tool_branches as _tool_branches,
)

ONLY_JSON = "Only output the JSON value, no other text or comments."
TOOLS_INSTRUCTION = (
    "Use the provided tools to fulfill the user request. Call all and only relevant functions "
    "with the correct arguments. Preserve argument types and do not invent information. "
    "Output only the tool calls, without other text or comments."
)
ALIASES = {
    "bfcl": "bfcl",
    "jsb": "jsb",
    "jsonschemabench": "jsb",
    "jsonschemabench_train": "jsb",
    "cfb": "cfb",
    "complexfuncbench": "cfb",
}


def _functions(row):
    funcs = row.get("functions") or row.get("function") or row.get("tools")
    if funcs is None:
        funcs = row.get("prompt_entry", {}).get("function")
    if funcs is not None:
        if isinstance(funcs, dict):
            funcs = [funcs]
        return [deepcopy(f.get("function", f)) for f in funcs]
    # Prepared cold-only BFCL exports can still provide complete declarations.
    result = []
    for branch in _tool_branches(row["schema"]):
        props = branch["properties"]
        for name in props["name"].get("enum", [props["name"].get("const")]):
            result.append({"name": name, "parameters": deepcopy(props["parameters"])})
    return result


def _call_schema(row, functions, name_map=None):
    """Keep prompt tools and the compiled call schema on one declaration contract."""
    declarations = {}
    for function in functions:
        name = function.get("name")
        if not isinstance(name, str) or not name or name in declarations:
            raise ValueError("Tool declarations require unique nonempty names")
        parameters = function.get("parameters")
        if not isinstance(parameters, (dict, bool)):
            raise ValueError(f"Tool {name!r} requires a JSON Schema parameters value")
        declarations[name] = parameters
    if not declarations:
        raise ValueError("A tool-call case requires at least one function")
    if row.get("schema") is None:
        return _schema_for_calls(functions)
    schema = deepcopy(row["schema"])
    observed = {}
    for branch in _tool_branches(schema):
        properties = branch["properties"]
        name_schema = properties["name"]
        key = "enum" if "enum" in name_schema else "const"
        names = name_schema.get("enum", [name_schema.get("const")])
        if name_map:
            names = [name_map.get(name, name) for name in names]
            name_schema[key] = names if key == "enum" else names[0]
        for name in names:
            if name in observed:
                raise ValueError(f"Duplicate function branch {name!r}")
            observed[name] = properties["parameters"]
    if observed != declarations:
        raise ValueError(
            "Call schema and tool declarations disagree on names or parameters"
        )
    return schema


def _user_messages(row):
    if row.get("messages"):
        return deepcopy(row["messages"])
    entry = row.get("prompt_entry", row)
    question = entry.get("question") or entry.get("messages")
    if question:
        if isinstance(question, str):
            return [{"role": "user", "content": question}]
        if isinstance(question[0], list):
            if len(question) != 1:
                raise ValueError(
                    "BFCL multi-turn scenarios require an explicit history per input row"
                )
            question = question[0]
        return deepcopy(question)
    prompt = row.get("prompt")
    if isinstance(prompt, str) and prompt:
        return [{"role": "user", "content": prompt}]
    raise ValueError(
        "Input has no model-neutral messages/question; saved token IDs are not reusable between models"
    )


def _jsb_schema(row):
    # Prepared cases carry the original payload separately from the tool wrapper.
    # Honor key presence: False is a valid JSON Schema, not a missing value.
    schema = next(
        (
            row[key]
            for key in ("json_schema", "payload_schema", "schema")
            if key in row and row[key] is not None
        ),
        None,
    )
    if isinstance(schema, str):
        schema = json.loads(schema)
    if not isinstance(schema, (dict, bool)):
        raise ValueError("JSB input requires json_schema or schema")
    # Historical emit_json wrapper must not become the root of payload $refs.
    if (
        "json_schema" not in row
        and "payload_schema" not in row
        and isinstance(schema, dict)
        and (
            row.get("schema_revision")
            or "wrapper" in row.get("input_loader", "").lower()
            or row.get("legacy_emit_json_wrapper", False)
        )
    ):
        try:
            branches = _tool_branches(schema)
            if len(branches) == 1 and branches[0]["properties"]["name"].get("enum") == [
                "emit_json"
            ]:
                schema = branches[0]["properties"]["parameters"]
        except ValueError:
            pass
    return deepcopy(schema)


def _case(
    case_id, dataset, schema, messages, functions=(), output_format="json", **extra
):
    return dict(
        case_id=str(case_id),
        dataset=dataset,
        schema=deepcopy(schema),
        messages=messages,
        tools=[{"type": "function", "function": f} for f in functions],
        output_format=output_format,
        **extra,
    )


def _input_rows(path):
    """Stream exports so --limit does not load the rest of a large dataset."""
    with Path(path).open(encoding="utf-8") as source:
        for index, line in enumerate(source):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{index + 1}: expected a JSON object")
                yield index, row


def iter_cases(path, dataset, *, output_format="auto"):
    dataset = ALIASES.get(dataset, dataset)
    if dataset not in {"bfcl", "jsb", "cfb"}:
        raise ValueError("dataset must be bfcl, jsb or cfb")
    if output_format not in {"auto", "json", "tool_call"}:
        raise ValueError("output_format must be auto, json or tool_call")
    for index, row in _input_rows(path):
        fmt = output_format
        if fmt == "auto":
            fmt = row.get("output_format", "json" if dataset == "jsb" else "tool_call")
        if fmt not in {"json", "tool_call"}:
            raise ValueError("Prepared output_format must be json or tool_call")
        cid = row.get(
            "case_id", row.get("id", row.get("unique_id", f"{dataset}/{index}"))
        )
        if dataset == "jsb":
            schema = _jsb_schema(row)
            messages = deepcopy(row.get("messages")) or [
                {
                    "role": "user",
                    "content": (
                        "Generate a value satisfying the supplied schema and return it using emit_json."
                        if fmt == "tool_call"
                        else "Generate a value satisfying the supplied schema."
                    ),
                }
            ]
            funcs = [
                {
                    "name": "emit_json",
                    "description": "Emit a value satisfying the supplied schema.",
                    "parameters": schema,
                }
            ]
            yield _case(
                cid,
                dataset,
                _schema_for_calls(funcs) if fmt == "tool_call" else schema,
                messages,
                funcs if fmt == "tool_call" else (),
                fmt,
                payload_schema=schema,
            )
        elif dataset == "bfcl":
            functions = _functions(row)
            schema = _call_schema(row, functions)
            yield _case(
                cid,
                dataset,
                schema,
                _user_messages(row),
                functions,
                fmt,
                ground_truth=row.get("ground_truth"),
                source_index=index,
            )
        else:
            functions = _functions(row)
            mapping = row.get(
                "function_name_map", {f["name"]: f["name"] for f in functions}
            )
            for function in functions:
                function["name"] = mapping.get(function["name"], function["name"])
            schema = _call_schema(row, functions, mapping)
            history = []
            previous_calls, previous_index = [], None
            conversations = row.get("conversations")
            if conversations is None:
                # Already flattened target-round record.
                yield _case(
                    cid,
                    dataset,
                    schema,
                    _user_messages(row),
                    functions,
                    fmt,
                    ground_truth=row.get("ground_truth"),
                    parent_case_id=row.get("parent_case_id", cid),
                    **(
                        {"turn_index": row["turn_index"]} if "turn_index" in row else {}
                    ),
                )
                continue
            for turn_index, turn in enumerate(conversations):
                if "function_call" in turn:
                    gold = [
                        {
                            "name": mapping.get(c["name"], c["name"]),
                            "parameters": deepcopy(c["arguments"]),
                        }
                        for c in turn["function_call"]
                    ]
                    yield _case(
                        f"{cid}/turn/{turn_index}",
                        dataset,
                        schema,
                        deepcopy(history),
                        functions,
                        fmt,
                        ground_truth=gold,
                        parent_case_id=cid,
                        turn_index=turn_index,
                    )
                    previous_calls, previous_index = gold, turn_index
                    history.append(
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"call_{turn_index}_{j}",
                                    "type": "function",
                                    "function": {
                                        "name": c["name"],
                                        "arguments": deepcopy(c["parameters"]),
                                    },
                                }
                                for j, c in enumerate(gold)
                            ],
                        }
                    )
                elif turn["role"] == "observation":
                    if previous_index is None or len(turn["content"]) != len(
                        previous_calls
                    ):
                        raise ValueError(
                            f"{cid}: tool observations do not match the preceding call round"
                        )
                    for j, observation in enumerate(turn["content"]):
                        history.append(
                            {
                                "role": "tool",
                                "tool_call_id": f"call_{previous_index}_{j}",
                                "name": previous_calls[j]["name"],
                                "content": json.dumps(observation, ensure_ascii=False),
                            }
                        )
                elif turn["role"] in {"user", "system", "assistant"}:
                    history.append(deepcopy(turn))
                else:
                    raise ValueError(f"Unsupported CFB role: {turn['role']}")


def prompt_messages(row, output_format=None, *, json_transport="value"):
    """Build the output instruction before serializing schema or task literals.

    LLaDA carries a JSON value in one emit_json call. Select that transport here
    instead of rewriting the completed prompt, which would corrupt literal
    strings in schemas and benchmark messages.
    """
    fmt = output_format or row["output_format"]
    if fmt not in {"json", "tool_call"}:
        raise ValueError("output_format must be json or tool_call")
    if json_transport not in {"value", "emit_json"}:
        raise ValueError("json_transport must be value or emit_json")
    if fmt != "json" and json_transport != "value":
        raise ValueError("json_transport only applies to JSON output")
    json_instruction = (
        ONLY_JSON
        if json_transport == "value"
        else "Return exactly one emit_json function call whose argument is the requested JSON value. "
        "Do not output ordinary text or a raw JSON response outside the function call."
    )
    messages = deepcopy(row["messages"])
    # Stored benchmark system prompts may refer to a different output protocol.
    systems = [m["content"] for m in messages if m["role"] == "system"]
    messages = [m for m in messages if m["role"] != "system"]
    if fmt == "tool_call":
        instruction = TOOLS_INSTRUCTION
    elif row["dataset"] == "jsb":
        instruction = (
            "Generate a value satisfying this JSON schema. "
            + json_instruction
            + "\n"
            + json.dumps(row["schema"], ensure_ascii=False)
        )
    else:
        instruction = (
            'Return a nonempty JSON array of calls, each with exactly the keys "name" and "parameters". '
            "Use the complete function definitions below and predict only the next round of calls. "
            + json_instruction
            + "\n"
            + json.dumps([t["function"] for t in row["tools"]], ensure_ascii=False)
        )
        for message in messages:
            if message.get("tool_calls"):
                calls = []
                for tool in message.pop("tool_calls"):
                    f = tool["function"]
                    args = f["arguments"]
                    calls.append(
                        {
                            "name": f["name"],
                            "parameters": json.loads(args)
                            if isinstance(args, str)
                            else args,
                        }
                    )
                message["content"] = json.dumps(calls, ensure_ascii=False)
            elif message["role"] == "tool":
                message["role"] = "user"
                message["content"] = "Tool result: " + message["content"]
                message.pop("tool_call_id", None)
                message.pop("name", None)
    # Keep task-specific system information but drop known old format directives.
    task_systems = [
        s for s in systems if s and s.strip() not in {ONLY_JSON, TOOLS_INSTRUCTION}
    ]
    if task_systems:
        instruction += "\n\n" + "\n".join(task_systems)
    return [{"role": "system", "content": instruction}, *messages]


def render_prompt(row, tokenizer, *, model="gemma", output_format=None):
    fmt = output_format or row["output_format"]
    messages = prompt_messages(row, fmt)
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    if fmt == "tool_call":
        kwargs["tools"] = row["tools"]
    if model == "gemma":
        kwargs["enable_thinking"] = False
    text = tokenizer.apply_chat_template(messages, **kwargs)
    if model == "gemma":
        text += "<|channel>thought\n<channel|>"
    return text, tokenizer.encode(text, add_special_tokens=False)
