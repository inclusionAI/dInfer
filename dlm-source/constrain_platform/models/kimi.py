"""Independent wire validator over physical model IDs; no compiler imports."""

import json
import re

SECTION_BEGIN, SECTION_END, CALL_BEGIN, ARGUMENT_BEGIN, CALL_END = 156901, 156902, 156903, 156904, 156905
EOS, ROLE_END = 156892, 156900
CONTROLS = {
    SECTION_BEGIN,
    SECTION_END,
    CALL_BEGIN,
    ARGUMENT_BEGIN,
    CALL_END,
    EOS,
    ROLE_END,
    156895,
    156930,
    156931,
}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"non-JSON number: {value}")


def validate_wire(ids, tokenizer):
    ids = list(ids)
    pos = 0
    calls = []
    numbers = []

    def take(token):
        nonlocal pos
        if pos >= len(ids) or ids[pos] != token:
            raise ValueError(f"expected physical control {token} at {pos}")
        pos += 1

    take(SECTION_BEGIN)
    while pos < len(ids) and ids[pos] == CALL_BEGIN:
        take(CALL_BEGIN)
        start = pos
        while pos < len(ids) and ids[pos] not in CONTROLS:
            pos += 1
        header = tokenizer.decode(ids[start:pos], skip_special_tokens=False)
        match = re.fullmatch(r"functions\.([A-Za-z0-9_.-]+):(0|[1-9][0-9]*)", header)
        if match is None:
            raise ValueError(f"invalid call header {header!r}")
        number = int(match.group(2))
        if number != len(calls):
            raise ValueError(f"counter {number} != {len(calls)}")
        take(ARGUMENT_BEGIN)
        start = pos
        while pos < len(ids) and ids[pos] not in CONTROLS:
            pos += 1
        body = tokenizer.decode(ids[start:pos], skip_special_tokens=False)
        parameters = json.loads(body, parse_constant=_invalid_constant, object_pairs_hook=_unique_object)
        take(CALL_END)
        calls.append(dict(name=match.group(1), parameters=parameters))
        numbers.append(number)
    if not calls:
        raise ValueError("empty call section")
    take(SECTION_END)
    if pos < len(ids) and ids[pos] == ROLE_END:
        pos += 1
    if any(t != EOS for t in ids[pos:]):
        raise ValueError("unexpected tokens after physical section end")
    return dict(valid=True, call_count=len(calls), indices=numbers, calls=calls, has_eos=pos < len(ids))


HEADER = re.compile(r"<\|tool_call_begin\|>functions\.([^<>:]+):\d+<\|tool_call_argument_begin\|>")


def parse_calls(text):
    """Legacy semantic extraction; physical constrained validity is checked separately."""
    calls = []
    cursor = 0
    for match in HEADER.finditer(text):
        if match.start() < cursor:
            continue
        tail = text[match.end() :]
        trim = tail.lstrip()
        spaces = len(tail) - len(trim)
        parameters, used = json.JSONDecoder().raw_decode(trim)
        finish = match.end() + spaces + used
        if not text[finish:].lstrip().startswith("<|tool_call_end|>"):
            raise ValueError("unfinished tool call")
        calls.append(dict(name=match.group(1), parameters=parameters))
        cursor = finish
    if not calls:
        raise ValueError("no complete tool call")
    return calls
