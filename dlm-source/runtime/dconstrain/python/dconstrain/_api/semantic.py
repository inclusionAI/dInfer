"""Exact semantic prefix extraction for the public JSON and native-tool wires.

Only the revealed, replayable prefix contributes atoms. Byte positions remain
aligned to the original token tape, including native unescaped string bytes.
Previously committed bytes establish parser context across block boundaries.
"""

import json
import re


def scalar_byte_spans(data, *, complete, output_format, tool_names=()):
    """Locate completed scalar values, excluding property and function names.

    The grammar replay has already checked the bytes. This small scanner only
    establishes scalar boundaries; it does not decide language membership.
    Native delimiters are parsed directly, without a lossy JSON conversion.
    """
    native = output_format == "tool_call"
    delimiter = b'<|"|>' if native else b'"'
    spans = []

    def white(pos):
        while pos < len(data) and data[pos] in b" \t\r\n":
            pos += 1
        return pos

    def string(pos):
        stop = pos + len(delimiter)
        while stop < len(data):
            if data.startswith(delimiter, stop):
                return stop + len(delimiter), True
            if not native and data[stop] == 92:
                stop += 2
            else:
                stop += 1
        return len(data), False

    def value(pos):
        pos = white(pos)
        if pos >= len(data):
            return pos, False
        begin = pos
        if data.startswith(delimiter, pos):
            stop, done = string(pos)
            if done:
                spans.append((begin, stop))
            return stop, done
        if data[pos] in (123, 91):
            object_value = data[pos] == 123
            closing = 125 if object_value else 93
            pos = white(pos + 1)
            if pos < len(data) and data[pos] == closing:
                return pos + 1, True
            while pos < len(data):
                if object_value:
                    if data.startswith(delimiter, pos):
                        pos, done = string(pos)
                        if not done:
                            return pos, False
                    elif native:
                        while pos < len(data) and data[pos] not in b" \t\r\n:":
                            pos += 1
                    else:
                        return pos, False
                    pos = white(pos)
                    if pos >= len(data) or data[pos] != 58:
                        return pos, False
                    pos += 1
                pos, done = value(pos)
                if not done:
                    return pos, False
                pos = white(pos)
                if pos < len(data) and data[pos] == closing:
                    return pos + 1, True
                if pos >= len(data) or data[pos] != 44:
                    return pos, False
                pos = white(pos + 1)
            return pos, False
        for literal in (b"true", b"false", b"null"):
            if data.startswith(literal, pos):
                stop = pos + len(literal)
                spans.append((begin, stop))
                return stop, True
        stop = pos
        while stop < len(data) and data[stop] in b"+-.0123456789eE":
            stop += 1
        if stop == pos or (stop == len(data) and not complete):
            return stop, False
        try:
            number = json.loads(data[pos:stop])
        except (ValueError, UnicodeError):
            return stop, False
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            return stop, False
        spans.append((begin, stop))
        return stop, True

    if output_format == "kimi_tool_call":
        from dconstrain._core.protocols.kimi.descriptor import (
            ARGUMENT_BEGIN, CALL_BEGIN, CALL_END, SECTION_BEGIN,
        )

        section, call, argument, end = (
            marker.encode("utf-8")
            for marker in (SECTION_BEGIN, CALL_BEGIN, ARGUMENT_BEGIN, CALL_END)
        )
        pos = white(0)
        if not data.startswith(section, pos):
            return ()
        pos += len(section)
        while data.startswith(call, pos):
            pos += len(call)
            header = re.match(rb"functions\.([A-Za-z0-9_.-]+):0", data[pos:])
            if header is None:
                break
            if tool_names and header.group(1).decode("ascii") not in tool_names:
                break
            pos += header.end()
            if not data.startswith(argument, pos):
                break
            # value() consumes JSON strings before interpreting any following
            # protocol marker. A marker literal inside a string is data, not
            # the end of this call. All offsets remain original wire offsets.
            pos, done = value(pos + len(argument))
            if not done:
                break
            pos = white(pos)
            if not data.startswith(end, pos):
                break
            pos += len(end)
        return tuple(spans)
    if not native:
        value(0)
        return tuple(spans)
    names = sorted((name.encode("utf-8") for name in tool_names), key=len, reverse=True)
    pos = white(0)
    while pos < len(data):
        marker = b"<|tool_call>call:"
        if not data.startswith(marker, pos):
            break
        pos = white(pos + len(marker))
        name = next((name for name in names if data.startswith(name, pos)), None)
        if name is None:
            break
        pos, done = value(pos + len(name))
        if not done:
            break
        pos = white(pos)
        marker = b"<tool_call|>"
        if not data.startswith(marker, pos):
            break
        pos = white(pos + len(marker))
    return tuple(spans)


def semantic_prefix(request, token_ids, holes):
    """Replay native columns, then bind exact branch and scalar source rows."""
    import numpy as np
    from dconstrain._core.models.llada.replay import (
        ParametricSemanticPrefix, ParametricSemanticValueSpan,
    )
    from dconstrain._core.protocols.kimi.parametric import (
        ParametricKimiState, ParametricSemanticGuideEvent, ParametricSemanticAlternative,
    )

    runtime = request._runtime
    snapshot = runtime._snapshot
    columns = snapshot.replay_semantic_views()
    if columns is None:
        raise RuntimeError("semantic compilation did not publish exact replay columns")
    offsets, choices, alternatives, occurrences, enum_flags = columns
    replay_ids = list(token_ids)
    for index, token in enumerate(replay_ids):
        if token in runtime._eos_token_ids:
            replay_ids[index] = runtime._pad_token_id
            break
    result = request._registry.replay(
        replay_ids, start=ParametricKimiState(*request._start[:2]),
        environment=request._start[2], eos_token_id=runtime._pad_token_id,
        pad_token_id=runtime._pad_token_id, non_emitting_token_ids=holes, prefix=True,
    )
    _core, _cont, _env, consumed, ended, reason, trace = result
    events, chunks, sources = [], [], {}
    for position, core, continuation, environment, edge in np.frombuffer(trace, dtype=np.uint32).reshape(-1, 5):
        position, core, continuation, environment, edge = map(int, (position, core, continuation, environment, edge))
        state = ParametricKimiState(core, continuation)
        sources[position] = (state, environment)
        if edge != 2**32 - 1:
            for index in range(int(offsets[edge]), int(offsets[edge + 1])):
                events.append(ParametricSemanticGuideEvent(position, state, environment,
                    ParametricSemanticAlternative(int(choices[index]), int(alternatives[index]), int(occurrences[index]))))
        token = token_ids[position]
        if token not in runtime._eos_token_ids:
            chunks.append((position, runtime._program._service_vocabulary.piece_bytes(token)))
    history = request._semantic_history
    byte_positions = [-1] * len(history)
    data = bytearray(history)
    for position, piece in chunks:
        data.extend(piece)
        byte_positions.extend([position] * len(piece))
    enum_positions = {event.position for event in events if bool(enum_flags[event.alternative.choice_id])}
    spans = []
    for begin, stop in scalar_byte_spans(bytes(data), complete=bool(ended),
            output_format=runtime._output_format, tool_names=runtime._native_tool_names):
        positions = [position for position in byte_positions[begin:stop] if position >= 0]
        if not positions:
            continue
        start, finish = positions[0], positions[-1] + 1
        if any(position in enum_positions for position in range(start, finish)):
            continue
        if spans and start < spans[-1].stop_position:
            old = spans.pop()
            start, finish = old.start_position, max(old.stop_position, finish)
        source, environment = sources[start]
        spans.append(ParametricSemanticValueSpan(start, finish,
            tuple(token_ids[start:finish]), source, environment))
    stopped = {0: "end_of_tape", 1: "native_hole", 2: "invalid_padding", 3: "invalid_eos"}.get(reason, "invalid_prefix")
    return ParametricSemanticPrefix(tuple(events), consumed, stopped, tuple(spans))
