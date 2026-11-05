"""Exact replay of one source-aligned LLaDA grammar tape."""

from __future__ import annotations

import json
from collections.abc import Collection, Sequence
from dataclasses import dataclass

from ...compiler.decoded_vocab import DecodedVocabIndex
from ...protocols.kimi.descriptor import (
    ARGUMENT_BEGIN,
    CALL_END,
    KIMI_CONTROL_TOKEN_ID_BY_LITERAL,
)
from ...protocols.kimi.parametric import (
    ParametricKimiCompiler,
    ParametricKimiState,
    ParametricSemanticAlternative,
    ParametricSemanticGuideEvent,
    normalize_parametric_semantic_occurrences,
)


@dataclass(frozen=True, slots=True)
class ParametricReplay:
    state: ParametricKimiState
    environment_id: int
    ended_in_padding: bool


@dataclass(frozen=True, slots=True)
class ParametricSemanticPrefix:
    """Certain production commitments before the first native hole/error."""

    events: tuple[ParametricSemanticGuideEvent, ...]
    consumed_positions: int
    stopped_reason: str
    value_spans: tuple[ParametricSemanticValueSpan, ...] = ()


@dataclass(frozen=True, slots=True)
class ParametricSemanticValueSpan:
    """One completed native JSON scalar charged as a single leaf atom."""

    start_position: int
    stop_position: int
    token_ids: tuple[int, ...]
    source_state: ParametricKimiState
    source_environment_id: int


@dataclass(frozen=True, slots=True)
class _JsonLexeme:
    kind: str
    start: int
    stop: int


def _json_lexemes(data: bytes, *, complete: bool) -> tuple[_JsonLexeme, ...]:
    """Tokenize the complete portion of one canonical JSON prefix."""

    result: list[_JsonLexeme] = []
    index = 0
    punctuation = {
        ord("{"): "{",
        ord("}"): "}",
        ord("["): "[",
        ord("]"): "]",
        ord(":"): ":",
        ord(","): ",",
    }
    while index < len(data):
        byte = data[index]
        if byte in b" \t\r\n":
            index += 1
            continue
        kind = punctuation.get(byte)
        if kind is not None:
            result.append(_JsonLexeme(kind, index, index + 1))
            index += 1
            continue
        if byte == ord('"'):
            start = index
            index += 1
            escaped = False
            while index < len(data):
                current = data[index]
                index += 1
                if escaped:
                    escaped = False
                    continue
                if current == ord("\\"):
                    escaped = True
                    continue
                if current == ord('"'):
                    result.append(_JsonLexeme("string", start, index))
                    break
            else:
                break
            continue
        literal = next(
            (
                value
                for value in (b"true", b"false", b"null")
                if data.startswith(value, index)
            ),
            None,
        )
        if literal is not None:
            stop = index + len(literal)
            result.append(_JsonLexeme("scalar", index, stop))
            index = stop
            continue
        if byte in b"-0123456789":
            start = index
            while index < len(data) and data[index] in b"+-.0123456789eE":
                index += 1
            # At an incomplete prefix, a terminal number may still receive
            # another digit.  Do not turn that uncertain suffix into evidence.
            if index == len(data) and not complete:
                break
            try:
                parsed = json.loads(data[start:index].decode("ascii"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                break
            if isinstance(parsed, bool) or not isinstance(parsed, (int, float)):
                break
            result.append(_JsonLexeme("scalar", start, index))
            continue
        break
    return tuple(result)


def _json_scalar_spans(
    data: bytes, *, complete: bool
) -> tuple[tuple[int, int], ...]:
    """Return byte spans for completed scalar *values*, excluding keys."""

    tokens = _json_lexemes(data, complete=complete)
    spans: list[tuple[int, int]] = []

    def value(index: int) -> int:
        if index >= len(tokens):
            return index
        token = tokens[index]
        if token.kind in {"string", "scalar"}:
            spans.append((token.start, token.stop))
            return index + 1
        if token.kind == "[":
            index += 1
            while index < len(tokens) and tokens[index].kind != "]":
                advanced = value(index)
                if advanced == index:
                    return index
                index = advanced
                if index < len(tokens) and tokens[index].kind == ",":
                    index += 1
                elif index < len(tokens) and tokens[index].kind != "]":
                    return index
            return index + int(index < len(tokens) and tokens[index].kind == "]")
        if token.kind == "{":
            index += 1
            while index < len(tokens) and tokens[index].kind != "}":
                if tokens[index].kind != "string":
                    return index
                index += 1
                if index >= len(tokens) or tokens[index].kind != ":":
                    return index
                index += 1
                advanced = value(index)
                if advanced == index:
                    return index
                index = advanced
                if index < len(tokens) and tokens[index].kind == ",":
                    index += 1
                elif index < len(tokens) and tokens[index].kind != "}":
                    return index
            return index + int(index < len(tokens) and tokens[index].kind == "}")
        return index

    value(0)
    return tuple(spans)


def _semantic_value_spans(
    documents: tuple[
        tuple[tuple[tuple[int, bytes, ParametricKimiState, int], ...], bool],
        ...,
    ],
    token_ids: Sequence[int],
    events: tuple[ParametricSemanticGuideEvent, ...],
    compiler: ParametricKimiCompiler | None,
    *,
    enum_flags=None,
) -> tuple[ParametricSemanticValueSpan, ...]:
    enum_positions = {
        event.position
        for event in events
        if (bool(enum_flags[event.alternative.choice_id]) if enum_flags is not None
            else compiler.semantic_specs[event.alternative.choice_id].kind == "enum_value")
    }
    raw: list[ParametricSemanticValueSpan] = []
    for chunks, complete in documents:
        data = b"".join(piece for _position, piece, _state, _env in chunks)
        byte_positions = tuple(
            position
            for position, piece, _state, _env in chunks
            for _byte in piece
        )
        source_by_position = {
            position: (state, environment)
            for position, _piece, state, environment in chunks
        }
        if len(data) != len(byte_positions):
            raise RuntimeError("native JSON byte/source alignment drifted")
        for start, stop in _json_scalar_spans(data, complete=complete):
            if not 0 <= start < stop <= len(byte_positions):
                raise RuntimeError("native scalar span is outside its JSON bytes")
            start_position = byte_positions[start]
            stop_position = byte_positions[stop - 1] + 1
            if any(
                position in enum_positions
                for position in range(start_position, stop_position)
            ):
                continue
            source = source_by_position[start_position]
            raw.append(
                ParametricSemanticValueSpan(
                    start_position,
                    stop_position,
                    tuple(token_ids[start_position:stop_position]),
                    source[0],
                    source[1],
                )
            )
    # A tokenizer token may contain several scalar leaves.  Those leaves are
    # observationally inseparable in a token-edge lattice, so merge only
    # overlapping row spans and charge the shared bundle once.
    merged: list[ParametricSemanticValueSpan] = []
    for span in sorted(raw, key=lambda item: (item.start_position, item.stop_position)):
        if not merged or span.start_position >= merged[-1].stop_position:
            merged.append(span)
            continue
        previous = merged[-1]
        stop = max(previous.stop_position, span.stop_position)
        merged[-1] = ParametricSemanticValueSpan(
            previous.start_position,
            stop,
            tuple(token_ids[previous.start_position:stop]),
            previous.source_state,
            previous.source_environment_id,
        )
    return tuple(merged)


def replay_parametric_semantic_prefix(
    compiler: ParametricKimiCompiler,
    vocabulary: DecodedVocabIndex,
    token_ids: Sequence[int],
    *,
    start_state: ParametricKimiState,
    start_environment_id: int,
    eos_token_id: int,
    pad_token_id: int,
    hole_token_ids: Collection[int],
) -> ParametricSemanticPrefix:
    """Replay the certain native prefix and retain compiler provenance.

    A MASK or structural control is a ``HOLE``: it does not assert a grammar
    branch, and nothing to its right is treated as certain native intent.
    Likewise, a token that cannot advance the grammar ends the guide instead
    of asking grammar repair to invent a parse for it.  This makes the guide a
    conservative prefix of the native action tape.
    """

    state = start_state
    environment_id = start_environment_id
    controls = compiler.oracle.control_token_ids
    events: list[ParametricSemanticGuideEvent] = []
    documents: list[
        tuple[
            tuple[tuple[int, bytes, ParametricKimiState, int], ...],
            bool,
        ]
    ] = []
    argument_chunks: list[tuple[int, bytes, ParametricKimiState, int]] = []
    # A block may begin in the middle of a JSON argument.  Its unseen bytes
    # make scalar boundaries unknowable, so only arguments whose BEGIN marker
    # is observed in this block are eligible for value-leaf evidence.
    argument_owned = False

    def finish(position: int, reason: str) -> ParametricSemanticPrefix:
        if argument_owned and argument_chunks:
            documents.append((tuple(argument_chunks), False))
        normalized_events = tuple(events)
        return ParametricSemanticPrefix(
            normalized_events,
            position,
            reason,
            _semantic_value_spans(
                tuple(documents), token_ids, normalized_events, compiler
            ),
        )

    def record(
        position: int,
        source_state: ParametricKimiState,
        source_environment_id: int,
        alternatives: tuple[ParametricSemanticAlternative, ...],
    ) -> None:
        for alternative in alternatives:
            events.append(
                ParametricSemanticGuideEvent(
                    position=position,
                    source_state=source_state,
                    source_environment_id=source_environment_id,
                    alternative=alternative,
                )
            )

    for position, token_id in enumerate(token_ids):
        if token_id in hole_token_ids:
            return finish(position, "native_hole")
        if state == compiler.padding:
            if token_id != pad_token_id:
                return finish(position, "invalid_padding")
            continue
        if token_id == eos_token_id:
            if environment_id or not compiler.is_complete(state):
                return finish(position, "invalid_eos")
            state = compiler.padding
            continue
        if token_id in controls:
            source_state = state
            source_environment_id = environment_id
            transition = compiler.transition_control_effect(state, token_id)
            if transition is None:
                return finish(position, "invalid_control")
            target_environment = transition.choice_effect.apply(
                compiler.choice_environments,
                environment_id,
            )
            if target_environment is None:
                return finish(position, "invalid_control_guard")
            record(
                position,
                source_state,
                source_environment_id,
                normalize_parametric_semantic_occurrences(
                    transition.semantic_alternatives
                ),
            )
            state = transition.target
            environment_id = target_environment
            if token_id == KIMI_CONTROL_TOKEN_ID_BY_LITERAL[ARGUMENT_BEGIN]:
                argument_chunks = []
                argument_owned = True
            elif (
                token_id == KIMI_CONTROL_TOKEN_ID_BY_LITERAL[CALL_END]
                and argument_owned
            ):
                documents.append((tuple(argument_chunks), True))
                argument_chunks = []
                argument_owned = False
            continue
        try:
            piece = vocabulary.piece_bytes(token_id)
        except KeyError:
            return finish(position, "unknown_token")
        # The token-lifted packed edge is addressed by the grammar coordinate
        # before the first byte.  A single tokenizer token may cross several
        # nested productions, but all of their provenance events belong to
        # that one edge application/source cell.  Keeping byte-intermediate
        # states here would make the guide impossible to bind to the packed
        # token graph.
        token_source_state = state
        token_source_environment_id = environment_id
        token_source_phase = compiler.core(token_source_state).phase
        token_semantics: list[ParametricSemanticAlternative] = []
        for byte in piece:
            transition = compiler.transition_byte(state, byte)
            if transition is None:
                return finish(position, "invalid_bytes")
            target_environment = transition.choice_effect.apply(
                compiler.choice_environments,
                environment_id,
            )
            if target_environment is None:
                return finish(position, "invalid_byte_guard")
            token_semantics.extend(transition.semantic_alternatives)
            state = transition.target
            environment_id = target_environment
        if argument_owned and token_source_phase in {
            "schema_leading_whitespace",
            "schema",
            "schema_trailing_whitespace",
        }:
            argument_chunks.append(
                (
                    position,
                    piece,
                    token_source_state,
                    token_source_environment_id,
                )
            )
        record(
            position,
            token_source_state,
            token_source_environment_id,
            normalize_parametric_semantic_occurrences(
                tuple(token_semantics)
            ),
        )
    return finish(len(token_ids), "end_of_tape")


def replay_native_semantic_prefix(registry, vocabulary, token_ids, *, start_state,
                                  start_environment_id, eos_token_id, pad_token_id,
                                  hole_token_ids):
    """CPU fallback consumes native token edges and request registry only.

    The Python values below are ephemeral semantic-result wrappers, not a
    reconstructed compiler, state graph, spec table or schema cache.
    """
    import numpy as np

    snapshot = registry.snapshot
    columns = snapshot.replay_semantic_views()
    if columns is None:
        raise RuntimeError("native schema is missing exact replay semantic columns")
    offsets, choices, alternatives, occurrences, enum_flags = columns
    result = registry.replay(token_ids, start=start_state, environment=start_environment_id,
        eos_token_id=eos_token_id, pad_token_id=pad_token_id,
        non_emitting_token_ids=hole_token_ids, prefix=True)
    _core, _cont, _env, consumed, _ended, reason, trace = result
    events, documents, chunks = [], [], []
    owned = False
    controls = set(KIMI_CONTROL_TOKEN_ID_BY_LITERAL.values())
    for position, core, continuation, environment, edge in np.frombuffer(trace, dtype=np.uint32).reshape(-1, 5):
        position, core, continuation, environment, edge = map(int, (position, core, continuation, environment, edge))
        state = ParametricKimiState(core, continuation)
        token = int(token_ids[position])
        if edge != (1 << 32) - 1:
            for i in range(int(offsets[edge]), int(offsets[edge + 1])):
                events.append(ParametricSemanticGuideEvent(position, state, environment,
                    ParametricSemanticAlternative(int(choices[i]), int(alternatives[i]), int(occurrences[i]))))
        if token == KIMI_CONTROL_TOKEN_ID_BY_LITERAL[ARGUMENT_BEGIN]:
            chunks, owned = [], True
        elif token == KIMI_CONTROL_TOKEN_ID_BY_LITERAL[CALL_END] and owned:
            documents.append((tuple(chunks), True))
            chunks, owned = [], False
        elif token not in controls and token not in {eos_token_id, pad_token_id} and owned and snapshot.core_flags(core) & 2:
            chunks.append((position, vocabulary.piece_bytes(token), state, environment))
    if owned and chunks:
        documents.append((tuple(chunks), False))
    stopped = {0: "end_of_tape", 1: "native_hole", 2: "invalid_padding", 3: "invalid_eos"}.get(reason)
    if stopped is None:
        token = int(token_ids[consumed])
        if token in controls:
            stopped = "invalid_control_guard" if reason == 6 else "invalid_control"
        else:
            try:
                vocabulary.piece_bytes(token)
            except KeyError:
                stopped = "unknown_token"
            else:
                stopped = "invalid_byte_guard" if reason == 6 else "invalid_bytes"
    events = tuple(events)
    return ParametricSemanticPrefix(events, consumed, stopped,
        _semantic_value_spans(tuple(documents), token_ids, events, None, enum_flags=enum_flags))


def replay_parametric_tape(
    compiler: ParametricKimiCompiler,
    vocabulary: DecodedVocabIndex,
    token_ids: Sequence[int],
    *,
    start_state: ParametricKimiState,
    start_environment_id: int,
    length: int,
    final_block: bool,
    eos_token_id: int,
    pad_token_id: int,
    non_emitting_token_ids: Collection[int] = (),
) -> ParametricReplay | None:
    """Replay emitted tokens while structural actions advance only source time."""

    if len(token_ids) != length:
        return None
    state = start_state
    environment_id = start_environment_id
    controls = compiler.oracle.control_token_ids
    for token_id in token_ids:
        if token_id in non_emitting_token_ids:
            continue
        if state == compiler.padding:
            if token_id != pad_token_id:
                return None
            continue
        if token_id == eos_token_id:
            if environment_id or not compiler.is_complete(state):
                return None
            state = compiler.padding
            continue
        if token_id in controls:
            transition = compiler.transition_control_effect(state, token_id)
            if transition is None:
                return None
            target_environment = transition.choice_effect.apply(
                compiler.choice_environments,
                environment_id,
            )
            if target_environment is None:
                return None
            state = transition.target
            environment_id = target_environment
            continue
        try:
            piece = vocabulary.piece_bytes(token_id)
        except KeyError:
            return None
        advanced = compiler.transition_bytes(state, environment_id, piece)
        if advanced is None:
            return None
        state, environment_id = advanced
    ended = state == compiler.padding
    if final_block and not ended:
        return None
    if not final_block and not ended and not compiler.is_productive(
        state, environment_id
    ):
        return None
    return ParametricReplay(state, environment_id, ended)


__all__ = [
    "ParametricReplay",
    "ParametricSemanticPrefix",
    "ParametricSemanticValueSpan",
    "replay_parametric_semantic_prefix",
    "replay_parametric_tape",
]
