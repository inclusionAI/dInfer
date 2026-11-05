"""Physical Gemma controls; ordinary marker text remains string data.
Migrated from the tested semantic RTN adapter; no process-global patching.
"""

import json
from collections import deque
from functools import lru_cache

MARKERS = ("<|tool_call>", "<tool_call|>", '<|"|>')
SYMBOLS = {text: b"\xffGM" + bytes([65 + i]) + b"\xff" for i, text in enumerate(MARKERS)}


def validate_marker_ids(ids, token_bytes=None):
    """Own one canonical physical-control map, independent of caller key order."""
    if (
        not isinstance(ids, dict)
        or set(ids) != set(MARKERS)
        or any(type(token) is not int or token < 0 for token in ids.values())
        or len(set(ids.values())) != len(MARKERS)
    ):
        raise ValueError("Gemma marker IDs must be three distinct nonnegative integers")
    if token_bytes is not None and any(token_bytes.get(ids[text]) != text.encode() for text in MARKERS):
        raise ValueError("Gemma marker IDs must match the three physical token byte pieces")
    return {text: ids[text] for text in MARKERS}


def ordinary_vocabulary(token_bytes, ids):
    # FF is never a valid UTF-8 byte, including inside a split UTF-8 token.
    # Unlike NUL it cannot be legal Gemma native string data.
    if any(token_bytes.get(token) != text.encode() for text, token in ids.items()):
        return dict(token_bytes)
    return {
        token: piece
        for token, piece in token_bytes.items()
        if token not in ids.values() and b"\xff" not in piece
    }


def native_literal(value):
    quote = SYMBOLS[MARKERS[2]]
    if isinstance(value, str):
        data = quote + value.encode("utf8") + quote
        return data, (0,) * len(data)
    if isinstance(value, (list, dict)):
        opening, closing = (b"[", b"]") if isinstance(value, list) else (b"{", b"}")
        parts = [(opening, (1,))]
        for index, item in enumerate(value.items() if isinstance(value, dict) else value):
            if index:
                parts.append((b",", (0,)))
            if isinstance(value, dict):
                key, item = item
                parts.extend((native_literal(key), (b":", (0,))))
            parts.append(native_literal(item))
        parts.append((closing, (-1,)))
        return b"".join(p[0] for p in parts), sum((p[1] for p in parts), ())
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    return data, (0,) * len(data)


@lru_cache(maxsize=4096)
def native_nfa(automaton):
    """JSON encoder transducer: physical quotes special; marker text is data."""
    if not any(byte == 34 for _state, byte in automaton.transitions):
        return automaton
    from dconstrain._core.compiler.automata import ByteNFA

    states = {}
    queue = deque()
    arcs = []
    epsilon = []
    accepts = set()
    count = 0

    def state(key):
        nonlocal count
        if key not in states:
            states[key] = count
            count += 1
            queue.append(key)
        return states[key]

    def literal(source, data, target):
        nonlocal count
        for index, byte in enumerate(data):
            next_state = target if index + 1 == len(data) else count
            if next_state == count:
                count += 1
            arcs.append((source, byte, next_state))
            source = next_state

    start = state((automaton.start_state, False))
    encodings = [
        json.dumps(chr(byte))[1:-1].encode("ascii") if byte < 32 or byte in (34, 92) else bytes([byte])
        for byte in range(256)
    ]
    while queue:
        old, inside = queue.popleft()
        source = states[(old, inside)]
        closure = automaton.epsilon_closure(old)
        if not inside and not automaton.accept_states.isdisjoint(closure):
            accepts.add(source)
        for target in automaton.advance_set(closure, b'"', close_start=False):
            literal(source, SYMBOLS[MARKERS[2]], state((target, not inside)))
        for byte in range(256):
            if not inside and byte == 34:
                continue
            encoded = encodings[byte] if inside else bytes([byte])
            for target in automaton.advance_set(closure, encoded, close_start=False):
                arcs.append((source, byte, state((target, inside))))
    return ByteNFA(count, start, accepts, arcs, epsilon)


@lru_cache(maxsize=1)
def native_string():
    from dconstrain._core.compiler.automata import ByteNFA, concat_nfas, union_nfas
    from dconstrain._core.grammars.json.lexical import _valid_utf8_non_ascii

    content = union_nfas(ByteNFA.byte_set(range(128)), _valid_utf8_non_ascii()).star()
    return concat_nfas(ByteNFA.literal(SYMBOLS[MARKERS[2]]), content, ByteNFA.literal(SYMBOLS[MARKERS[2]]))
