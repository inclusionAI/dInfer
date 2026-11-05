"""Kimi tool-call envelope and lossless arbitrary-JSON payload transport.

BFCL / CFB use their native tools. JSB uses a single emit_json tool whose
parameters are the original schema, including non-object root schemas.
"""

from __future__ import annotations

from copy import deepcopy
import json
import re
from typing import Any, Sequence


def request_payload_for_case(
    row: dict[str, Any],
    *,
    model: str,
    temperature: float = 0.0,
    seed: int = 0,
    max_tokens: int = 256,
) -> dict[str, Any]:
    """Adapt the shared dataset row; JSON mode explicitly uses emit_json."""
    from dconstrain._api.datasets import prompt_messages

    fmt = row.get("output_format", "tool_call")
    if fmt == "tool_call":
        return request_payload(
            model=model,
            messages=prompt_messages(row, "tool_call"),
            tools=row["tools"],
            temperature=temperature,
            seed=seed,
            max_tokens=max_tokens,
        )
    if fmt != "json":
        raise ValueError("unsupported output_format")
    messages = prompt_messages(row, "json", json_transport="emit_json")
    return request_payload(
        model=model,
        messages=messages,
        json_schema=row["schema"],
        temperature=temperature,
        seed=seed,
        max_tokens=max_tokens,
    )


def result_for_case(response: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    """Keep format failures as measured outputs rather than aborting evaluation.

    A parsed payload is not evidence of a valid wire format: extra prose also
    violates the prompt. The caller retains the original response alongside
    these explicit format fields, including when no payload can be parsed.
    """
    fmt = row.get("output_format", "tool_call")
    if fmt not in {"json", "tool_call"}:
        raise ValueError("unsupported output_format")
    calls, value, extra_text, errors = [], None, "", []
    try:
        message = _completion_message(response)
        extra_text = message.get("content")
        if extra_text is None:
            extra_text = ""
        if not isinstance(extra_text, str) or extra_text.strip():
            errors.append("unexpected content outside tool calls")
        calls = response_payloads(response)
        if fmt == "json":
            if len(calls) != 1 or calls[0]["name"] != "emit_json":
                raise ValueError("JSON transport requires exactly one emit_json call")
            value = calls[0]["parameters"]
        else:
            value = calls
    except ValueError as error:
        errors.append(str(error))
    return {
        "value": value,
        "calls": calls,
        "wire_format": "kimi_tool_call",
        "payload_format": fmt,
        "schema": row["schema"],
        "format_valid": not errors,
        "extra_text": extra_text,
        "format_error": "; ".join(errors) if errors else None,
    }


def request_payload(
    *,
    model: str,
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None = None,
    json_schema: dict[str, Any] | bool | None = None,
    tool_choice: str | dict[str, Any] = "required",
    temperature: float = 0.0,
    seed: int = 0,
    max_tokens: int = 256,
) -> dict[str, Any]:
    if (tools is None) == (json_schema is None):
        raise ValueError("provide exactly one of tools or json_schema")
    if json_schema is not None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "emit_json",
                    "description": "Emit a JSON value satisfying the parameter schema.",
                    "parameters": json_schema,
                },
            }
        ]
    if not tools:
        raise ValueError("at least one tool is required")
    return {
        "model": model,
        "messages": deepcopy(list(messages)),
        "tools": deepcopy(list(tools)),
        "tool_choice": deepcopy(tool_choice),
        "temperature": temperature,
        "top_k": -1,
        "top_p": 1.0,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": False,
        "custom_params": {"fa_decode_sampling_seed": seed},
    }


def _json_decoder() -> json.JSONDecoder:
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def constant(value):
        raise ValueError(f"non-JSON number: {value}")

    return json.JSONDecoder(object_pairs_hook=pairs, parse_constant=constant)


def _completion_message(response: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(response, dict):
        raise ValueError("expected a completion object")
    choices = response.get("choices", [])
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("expected one completion")
    if not isinstance(choices[0], dict) or not isinstance(
        choices[0].get("message"), dict
    ):
        raise ValueError("expected a completion message")
    return choices[0]["message"]


def response_payloads(response: dict[str, Any]) -> list[dict[str, Any]]:
    """Return all calls without dropping malformed calls or repairing output."""
    calls = _completion_message(response).get("tool_calls")
    if not isinstance(calls, list) or not calls:
        raise ValueError("response contains no complete tool call")
    result = []
    decoder = _json_decoder()
    for call in calls:
        if not isinstance(call, dict) or call.get("type") != "function":
            raise ValueError("non-function call")
        function = call.get("function")
        if (
            not isinstance(function, dict)
            or not isinstance(function.get("name"), str)
            or not function["name"]
            or not isinstance(function.get("arguments"), str)
        ):
            raise ValueError("function call requires a name and JSON argument text")
        result.append(
            {
                "name": function["name"],
                "parameters": decoder.decode(function["arguments"]),
            }
        )
    return result


def parse_kimi(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse complete Kimi envelopes, preserving scalar/array/null arguments."""
    begin, end = "<|tool_calls_section_begin|>", "<|tool_calls_section_end|>"
    call_begin, call_end, arg_begin = (
        "<|tool_call_begin|>",
        "<|tool_call_end|>",
        "<|tool_call_argument_begin|>",
    )
    reserved = (
        begin,
        end,
        call_begin,
        call_end,
        arg_begin,
        "<|role_end|>",
        "<|im_end|>",
    )
    start = text.find(begin)
    if start < 0:
        raise ValueError("missing Kimi section")
    prefix, cursor, calls = text[:start], start + len(begin), []
    if any(marker in prefix for marker in reserved):
        raise ValueError("unexpected control marker in prefix")
    decoder = _json_decoder()
    while text.startswith(call_begin, cursor):
        cursor += len(call_begin)
        match = re.match(r"functions\.([A-Za-z0-9_.-]+):([0-9]+)", text[cursor:])
        if match is None:
            raise ValueError("missing tool name/index")
        name, index = match.group(1), int(match.group(2))
        cursor += match.end()
        if not text.startswith(arg_begin, cursor):
            raise ValueError("missing argument marker")
        cursor += len(arg_begin)
        while cursor < len(text) and text[cursor] in " \t\r\n":
            cursor += 1
        arg_start = cursor
        _, cursor = decoder.raw_decode(text, cursor)
        raw_argument = text[arg_start:cursor]
        while cursor < len(text) and text[cursor] in " \t\r\n":
            cursor += 1
        if not text.startswith(call_end, cursor):
            raise ValueError("unconsumed argument text / missing call end")
        cursor += len(call_end)
        calls.append({"name": name, "parameters": raw_argument, "tool_index": index})
    if not calls or not text.startswith(end, cursor):
        raise ValueError("incomplete Kimi calls section")
    suffix = text[cursor + len(end) :]
    for terminal in ("<|role_end|>", "<|im_end|>"):
        if suffix.endswith(terminal):
            suffix = suffix[: -len(terminal)]
            break
    if suffix.strip():
        raise ValueError("unconsumed text after Kimi section")
    return prefix, calls


def install_complete_json_parser() -> None:
    """Use the existing SGLang extension point, only for non-streaming LLaDA."""
    from sglang.srt.function_call.function_call_parser import FunctionCallParser
    from sglang.srt.function_call.llada25_detector import Llada25Detector
    from sglang.srt.function_call.core_types import ToolCallItem

    if getattr(FunctionCallParser, "_dconstrain_complete_json", False):
        return
    original = FunctionCallParser.parse_non_stream

    def parse(self, full_text):
        if not isinstance(self.detector, Llada25Detector) or not self.tools:
            return original(self, full_text)
        try:
            prefix, calls = parse_kimi(full_text)
        except ValueError:
            return full_text, []
        return prefix, [ToolCallItem(**call) for call in calls]

    FunctionCallParser.parse_non_stream = parse
    FunctionCallParser._dconstrain_complete_json = True
