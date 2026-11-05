"""Exact JSON string, regex, format, and literal automata."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from typing import Any, Literal

from ...compiler.automata import (
    AutomatonStateLimitError,
    ByteDFA,
    ByteNFA,
    intersect_dfas,
)
from .lexical import (
    _byte_ranges,
    _choice,
    _literal,
    _sequence,
    json_string_automaton,
)
from .nfa import _repeat_nfa
from .formats import format_content
from .normalization import (
    _STANDARD_FORMAT_WITNESSES,
    SchemaCompileError,
    SyntaxProfile,
)


def _canonical_string_length_bounds(
    minimum: int,
    maximum: int | None,
    *,
    profile: SyntaxProfile,
    warn: Callable[[str], None] | None = None,
) -> tuple[int, int | None] | None:
    """Choose bounded canonical string lengths within the construction budget.

    A finite upper bound larger than the construction budget can be tightened
    to that budget because doing so only removes otherwise-valid instances.
    A lower bound cannot be tightened in the same direction: producing any
    non-empty language that satisfies it still requires reaching that many
    code points.  An already-impossible interval is empty independently of the
    construction budget and therefore short-circuits before the lower-bound
    check.
    """

    if maximum is not None and maximum < minimum:
        return None
    limit = profile.max_string_length_expansion
    if minimum > limit:
        raise SchemaCompileError(
            f"string length bound {minimum} exceeds "
            f"max_string_length_expansion={limit}"
        )
    if maximum is not None and maximum > limit:
        if warn is not None:
            warn(
                f"maxLength={maximum} exceeds "
                f"max_string_length_expansion={limit}; emitted strings are "
                f"canonically capped at length {limit} as a schema-sound subset"
            )
        maximum = limit
    return minimum, maximum


def _bounded_ascii_json_string(
    minimum: int,
    maximum: int | None,
    *,
    profile: SyntaxProfile,
    warn: Callable[[str], None] | None = None,
) -> ByteNFA:
    """Compile a sound ASCII-only subset for JSON Schema string lengths.

    JSON Schema counts Unicode code points, not UTF-8 bytes.  Restricting each
    content unit to one unescaped printable/DEL ASCII byte makes those counts
    identical while avoiding surrogate and escape-accounting ambiguities.  It
    is intentionally a serialization/instance subset, just like canonical key
    order, and therefore makes no completeness claim.
    """

    bounds = _canonical_string_length_bounds(
        minimum,
        maximum,
        profile=profile,
        warn=warn,
    )
    if bounds is None:
        return ByteNFA.empty()
    minimum, maximum = bounds
    unit = _safe_unescaped_ascii_unit()
    if maximum is None:
        content = _repeat_nfa(unit, minimum, None)
    else:
        content = _repeat_nfa(unit, minimum, maximum)
    return _sequence((_literal(b'"'), content, _literal(b'"')))


# ---------------------------------------------------------------------------
# Bounded regular-expression support for JSON strings
# ---------------------------------------------------------------------------

# JSON Schema ``pattern`` is a search assertion, not an implicit full match.
# The parser below recognizes only the documented regular subset and converts
# edge anchors/search semantics explicitly.  Unsupported constructs are
# rejected before automaton construction; they are never delegated to
# Python's regex engine with subtly different Unicode or backtracking
# semantics.

def _safe_unescaped_ascii_unit() -> ByteNFA:
    """One JSON-string code point whose byte spelling needs no escape."""

    return _byte_ranges((0x20, 0x21), (0x23, 0x5B), (0x5D, 0x7F))


_RegexBranchPiece = tuple[Literal["raw", "start", "end"], str]


def _regex_character_class_end(pattern: str, start: int) -> int:
    """Return the exclusive end of one character class, or the input end.

    The structural anchor pass must not mistake ``^``/``$`` inside a class
    for zero-width assertions.  Full class syntax validation remains the job
    of interegular; this scanner only observes escapes and the special literal
    ``]`` position at the beginning of a class.
    """

    index = start + 1
    if index < len(pattern) and pattern[index] == "^":
        index += 1
    if index < len(pattern) and pattern[index] == "]":
        index += 1
    while index < len(pattern):
        if pattern[index] == "\\" and index + 1 < len(pattern):
            index += 2
            continue
        if pattern[index] == "]":
            return index + 1
        index += 1
    return len(pattern)


def _regex_group_end(pattern: str, start: int) -> int:
    """Return the index of the ``)`` matching ``pattern[start]``."""

    depth = 1
    index = start + (3 if pattern.startswith("(?:", start) else 1)
    while index < len(pattern):
        character = pattern[index]
        if character == "\\" and index + 1 < len(pattern):
            index += 2
            continue
        if character == "[":
            index = _regex_character_class_end(pattern, index)
            continue
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    raise SchemaCompileError(
        "pattern is outside the supported regular ASCII dialect: "
        "unterminated group"
    )


def _regex_quantifier_end(pattern: str, start: int) -> int:
    """Return the end of a quantifier beginning at ``start``, if present."""

    if start >= len(pattern):
        return start
    if pattern[start] in "*+?":
        end = start + 1
    elif pattern[start] == "{":
        match = re.match(r"\{\d+(?:,\d*)?\}", pattern[start:])
        if match is None:
            return start
        end = start + match.end()
    else:
        return start
    # Preserve a lazy suffix for the parser below.  Greediness does not alter
    # the accepted language, but silently detaching it would change syntax.
    if end < len(pattern) and pattern[end] == "?":
        end += 1
    return end


def _regex_contains_anchor(pattern: str) -> bool:
    """Whether ``pattern`` has an unescaped anchor outside character classes."""

    index = 0
    while index < len(pattern):
        character = pattern[index]
        if character == "\\" and index + 1 < len(pattern):
            index += 2
            continue
        if character == "[":
            index = _regex_character_class_end(pattern, index)
            continue
        if character in "^$":
            return True
        index += 1
    return False


def _split_regex_alternatives(pattern: str) -> tuple[str, ...]:
    """Split only alternations at the current parenthesis depth."""

    alternatives: list[str] = []
    start = 0
    depth = 0
    index = 0
    while index < len(pattern):
        character = pattern[index]
        if character == "\\" and index + 1 < len(pattern):
            index += 2
            continue
        if character == "[":
            index = _regex_character_class_end(pattern, index)
            continue
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        elif character == "|" and depth == 0:
            alternatives.append(pattern[start:index])
            start = index + 1
        index += 1
    alternatives.append(pattern[start:])
    return tuple(alternatives)


def _expand_regex_anchor_branches(
    pattern: str,
    *,
    max_branches: int,
) -> tuple[tuple[_RegexBranchPiece, ...], ...]:
    """Expand structural alternations only where branch anchors require it."""

    alternatives = _split_regex_alternatives(pattern)
    if len(alternatives) > 1:
        expanded: list[tuple[_RegexBranchPiece, ...]] = []
        for alternative in alternatives:
            expanded.extend(
                _expand_regex_anchor_branches(
                    alternative,
                    max_branches=max_branches,
                )
            )
            if len(expanded) > max_branches:
                raise SchemaCompileError(
                    "pattern branch-anchor expansion exceeded "
                    f"max_pattern_length={max_branches} branches"
                )
        return tuple(expanded)

    branches: list[list[_RegexBranchPiece]] = [[]]
    raw: list[str] = []

    def flush_raw() -> None:
        if not raw:
            return
        piece: _RegexBranchPiece = ("raw", "".join(raw))
        for branch in branches:
            branch.append(piece)
        raw.clear()

    index = 0
    while index < len(pattern):
        character = pattern[index]
        if character == "\\" and index + 1 < len(pattern):
            raw.append(pattern[index : index + 2])
            index += 2
            continue
        if character == "[":
            end = _regex_character_class_end(pattern, index)
            raw.append(pattern[index:end])
            index = end
            continue
        if character in "^$":
            flush_raw()
            piece = ("start", "") if character == "^" else ("end", "")
            for branch in branches:
                branch.append(piece)
            index += 1
            continue
        if character != "(":
            raw.append(character)
            index += 1
            continue

        flush_raw()
        close = _regex_group_end(pattern, index)
        opener_length = 3 if pattern.startswith("(?:", index) else 1
        inner = pattern[index + opener_length : close]
        suffix_end = _regex_quantifier_end(pattern, close + 1)
        if not _regex_contains_anchor(inner):
            raw.append(pattern[index:suffix_end])
            index = suffix_end
            continue
        if suffix_end != close + 1:
            raise SchemaCompileError(
                "pattern is outside the supported regular ASCII dialect: "
                "anchors inside quantified groups are unsupported"
            )
        nested = _expand_regex_anchor_branches(
            inner,
            max_branches=max_branches,
        )
        combined = [
            [*branch, *nested_branch]
            for branch in branches
            for nested_branch in nested
        ]
        if len(combined) > max_branches:
            raise SchemaCompileError(
                "pattern branch-anchor expansion exceeded "
                f"max_pattern_length={max_branches} branches"
            )
        branches = combined
        index = close + 1

    flush_raw()
    return tuple(tuple(branch) for branch in branches)


def _edge_anchored_search_pattern(pattern: str, *, max_branches: int) -> str:
    """Translate branch-level JSON Schema anchors to interegular full match.

    Interegular intentionally does not implement zero-width anchors.  Each
    structural alternation branch is therefore expanded independently, an
    initial ``^`` suppresses its synthetic search prefix, and a terminal ``$``
    suppresses its search suffix.  Capturing/noncapturing groups containing
    such branches may be unwrapped because backreferences are rejected before
    this pass.  Anchors in the middle of a branch and anchors below a quantified
    group remain fail-closed.
    """

    branches = _expand_regex_anchor_branches(
        pattern,
        max_branches=max_branches,
    )
    rendered: list[str] = []
    for branch in branches:
        pieces = [piece for piece in branch if piece[0] != "raw" or piece[1]]
        anchored_start = False
        while pieces and pieces[0][0] == "start":
            anchored_start = True
            pieces.pop(0)
        anchored_end = False
        while pieces and pieces[-1][0] == "end":
            anchored_end = True
            pieces.pop()
        if any(kind != "raw" for kind, _ in pieces):
            raise SchemaCompileError(
                "pattern is outside the supported regular ASCII dialect: "
                "anchors are supported only at structural branch boundaries"
            )
        core = "".join(text for _, text in pieces)
        prefix = "" if anchored_start else ".*"
        suffix = "" if anchored_end else ".*"
        rendered.append(f"(?:{prefix}(?:{core}){suffix})")
    return "(?:" + "|".join(rendered) + ")"


def _regex_branch_literal_prefixes(
    pattern: str,
    *,
    max_branches: int,
) -> tuple[str, ...] | None:
    """Return non-empty literal prefixes guaranteed for every regex branch.

    This deliberately recognizes only structural branches beginning with
    ``^`` followed by ordinary literal characters (or escaped regex
    punctuation).  It is a proof helper, not another regex parser: returning
    ``None`` merely declines an optimization.  Two sets whose prefixes are
    pairwise incompatible prove that no string can satisfy both patterns,
    including non-ASCII strings beyond the compiler's canonical subset.
    """

    try:
        branches = _expand_regex_anchor_branches(
            pattern,
            max_branches=max_branches,
        )
    except SchemaCompileError:
        return None
    prefixes: list[str] = []
    metacharacters = frozenset(".^$*+?{}[]()|")
    escapable_literals = metacharacters.union(("\\", "/"))
    for branch in branches:
        pieces = list(branch)
        anchored = False
        while pieces and pieces[0][0] == "start":
            anchored = True
            pieces.pop(0)
        while pieces and pieces[-1][0] == "end":
            pieces.pop()
        if not anchored or any(kind != "raw" for kind, _ in pieces):
            return None
        raw = "".join(text for _, text in pieces)
        prefix: list[str] = []
        index = 0
        while index < len(raw):
            character = raw[index]
            if character == "\\":
                if (
                    index + 1 >= len(raw)
                    or raw[index + 1] not in escapable_literals
                ):
                    break
                prefix.append(raw[index + 1])
                index += 2
                continue
            if character in metacharacters:
                # A zero-minimum quantifier makes the preceding literal
                # optional; it cannot be part of a guaranteed prefix.
                optional = character in "*?"
                if character == "{":
                    quantifier = re.match(r"\{(\d+)(?:,\d*)?\}", raw[index:])
                    if quantifier is None:
                        return None
                    optional = int(quantifier.group(1)) == 0
                if optional and prefix:
                    prefix.pop()
                break
            prefix.append(character)
            index += 1
        if not prefix:
            return None
        prefixes.append("".join(prefix))
    return tuple(dict.fromkeys(prefixes))


def _ascii_pattern_content_dfa(
    pattern: str,
    *,
    max_states: int,
    max_length: int,
) -> ByteDFA:
    """Compile a regular JSON Schema pattern over a canonical ASCII subset.

    JSON Schema applies ``pattern`` as a search over Unicode code points.  By
    emitting only unescaped ASCII content, each byte is exactly one instance
    code point.  Regex constructs outside interegular's regular fragment fail
    closed; no Python backtracking engine is embedded in the automaton.
    """

    fsm = _regular_search_fsm(pattern, max_length=max_length)
    from interegular.fsm import anything_else

    safe_bytes = (*range(0x20, 0x22), *range(0x23, 0x5C), *range(0x5D, 0x80))
    start = fsm.initial
    states = [start]
    state_to_id = {start: 0}
    queue = [start]
    transitions: dict[tuple[int, int], int] = {}
    accepting: set[int] = set()

    while queue:
        state = queue.pop()
        source = state_to_id[state]
        if state in fsm.finals:
            accepting.add(source)
        state_map = fsm.map.get(state, {})
        for byte in safe_bytes:
            character = chr(byte)
            alphabet_symbol = (
                character if character in fsm.alphabet else anything_else
            )
            if alphabet_symbol not in fsm.alphabet:
                continue
            transition_class = fsm.alphabet[alphabet_symbol]
            target_state = state_map.get(transition_class)
            if target_state is None:
                continue
            target = state_to_id.get(target_state)
            if target is None:
                if len(states) >= max_states:
                    raise AutomatonStateLimitError(
                        f"pattern DFA exceeded max_pattern_states={max_states}"
                    )
                target = len(states)
                states.append(target_state)
                state_to_id[target_state] = target
                queue.append(target_state)
            transitions[(source, byte)] = target
    return ByteDFA(len(states), 0, accepting, transitions).trim()


def _regular_search_fsm(pattern: str, *, max_length: int) -> Any:
    """Parse the explicitly supported ECMA/Python common regular fragment."""

    if not isinstance(pattern, str):
        raise SchemaCompileError("pattern must be a string")
    if len(pattern) > max_length:
        raise SchemaCompileError(
            f"pattern length {len(pattern)} exceeds max_pattern_length={max_length}"
        )
    index = 0
    while index < len(pattern):
        character = pattern[index]
        if character == "\\" and index + 1 < len(pattern):
            escaped = pattern[index + 1]
            if escaped in "123456789bBpPAZzG":
                raise SchemaCompileError(
                    "pattern is outside the supported regular ASCII dialect: "
                    f"unsupported escape \\{escaped}"
                )
            index += 2
            continue
        if pattern.startswith("(?", index) and not pattern.startswith("(?:", index):
            raise SchemaCompileError(
                "pattern is outside the supported regular ASCII dialect: "
                "lookaround, inline flags, and named groups are unsupported"
            )
        index += 1
    try:
        import interegular
    except ImportError as exc:
        raise SchemaCompileError(
            "pattern support requires the interegular package"
        ) from exc
    try:
        return interegular.parse_pattern(
            _edge_anchored_search_pattern(
                pattern,
                max_branches=max(1, max_length),
            )
        ).to_fsm()
    except (interegular.InvalidSyntax, interegular.Unsupported, ValueError) as exc:
        raise SchemaCompileError(
            f"pattern is outside the supported regular ASCII dialect: {exc}"
        ) from exc


def _regular_pattern_matches_literal(
    pattern: str,
    value: str,
    *,
    profile: SyntaxProfile,
) -> bool:
    fsm = _regular_search_fsm(
        pattern,
        max_length=profile.max_pattern_length,
    )
    compiled_match = bool(fsm.accepts(value))
    try:
        reference_match = re.search(pattern, value) is not None
    except re.error as exc:
        raise SchemaCompileError(
            f"pattern is outside the supported Python reference dialect: {exc}"
        ) from exc
    if compiled_match != reference_match:
        # Character-class and Unicode behavior can differ across Python,
        # ECMAScript versions, and interegular.  A false-positive membership
        # decision is unsound for a synthetic required key under
        # additionalProperties or unevaluatedProperties=false: it would
        # incorrectly mark that key as evaluated.  Report uncertainty so the
        # object compiler's conservative path excludes such a key.  Declared
        # properties remain sound because `properties` evaluates them.
        raise SchemaCompileError(
            "patternProperties literal membership differs between the "
            "compiled regular dialect and the Python reference dialect"
        )
    return compiled_match


def _constrained_ascii_json_string(
    schema: Mapping[str, Any],
    *,
    profile: SyntaxProfile,
    warn: Callable[[str], None] | None = None,
) -> ByteNFA:
    bounds = _canonical_string_length_bounds(
        schema.get("minLength", 0),
        schema.get("maxLength"),
        profile=profile,
        warn=warn,
    )
    if bounds is None:
        return ByteNFA.empty()
    minimum, maximum = bounds

    components: list[ByteDFA] = []
    if "pattern" in schema:
        components.append(
            _ascii_pattern_content_dfa(
                schema["pattern"],
                max_states=profile.max_pattern_states,
                max_length=profile.max_pattern_length,
            )
        )
    if minimum or maximum is not None:
        unit = _safe_unescaped_ascii_unit()
        content = _repeat_nfa(unit, minimum, maximum)
        components.append(
            content.to_dfa(max_states=profile.max_pattern_states)
        )
    format_name = schema.get("format")
    expanded = format_content(format_name)
    if expanded is not None:
        components.append(expanded.to_dfa(max_states=profile.max_pattern_states))
    format_witnesses = _STANDARD_FORMAT_WITNESSES.get(format_name) if expanded is None else None
    if format_witnesses is not None:
        components.append(
            _choice(_literal(value) for value in format_witnesses).to_dfa(
                max_states=profile.max_pattern_states
            )
        )
    if not components:
        return json_string_automaton()
    content_dfa = (
        components[0]
        if len(components) == 1
        else intersect_dfas(
            *components,
            max_states=profile.max_pattern_states,
        ).trim()
    )
    return _sequence((_literal(b'"'), content_dfa.to_nfa(), _literal(b'"')))


def _json_string_literal(value: str) -> ByteNFA:
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return _literal(encoded)
