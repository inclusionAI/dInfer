"""Explicit process-wide cache policy for public compiler transactions.

The lock covers reset, construction and cleanup across GrammarCompiler instances.
Private compiler entry points and manual cache maintenance must not run concurrently
with these transactions. A/B can evict components retained by an earlier C caller;
already published grammars and their borrowed native views remain valid.
"""

from contextlib import contextmanager
import sys
from threading import RLock
from time import perf_counter


_COMPILATION_LOCK = RLock()

# Only these no-argument lexical constructors are schema-independent. In
# particular, literal, scalar, compact-scalar and native-NFA caches are NOT fixed
# fragments, even when a particular entry happens to represent a bare string.
_FIXED_LEXICAL_CACHES = (
    ("dconstrain._api.frontends.gemma_tools", "native_string"),
    ("dconstrain._core.grammars.json.lexical", "json_string_automaton"),
    ("dconstrain._core.grammars.json.lexical", "_valid_utf8_non_ascii"),
    ("dconstrain._core.grammars.json.numbers", "_json_integer_lexical"),
    ("dconstrain._core.grammars.json.numbers", "_json_number_lexical"),
    ("dconstrain._core.grammars.json.formats", "_calendar_date"),
    ("dconstrain._core.protocols.kimi.descriptor", "marker_avoiding_ordinary_dfa"),
)

_SCHEMA_FUNCTION_CACHES = (
    ("dconstrain._api.frontends.gemma_tools", "native_nfa"),
    ("dconstrain._core.grammars.json.rtn", "_compile_scalar_automaton"),
    ("dconstrain._core.grammars.json.rtn_builder", "_compact_scalar_automaton"),
    ("dconstrain._core.grammars.json.lexical", "_literal"),
    ("dconstrain._core.grammars.json.lexical", "_byte_ranges"),
    ("dconstrain._core.grammars.json.lexical", "_json_whitespace"),
    ("dconstrain._core.grammars.json.formats", "format_content"),
    ("dconstrain._core.grammars.json.decimal_numbers", "_fractional_suffix"),
)

# These contain only class bindings or fixed byte-alphabet maps. They are listed
# explicitly so A also resets the old cold harness's function-cache surface.
_FIXED_SUPPORT_CACHES = (
    ("dconstrain._core.compiler.tokenizer", "gpt2_byte_encoder"),
    ("dconstrain._core.compiler.tokenizer", "gpt2_byte_decoder"),
    ("dconstrain._core.native.symbolic_schema", "_projection_types"),
    ("dconstrain._core.native.symbolic_schema", "_effect_types"),
    ("dconstrain._core.native.symbolic_schema", "_selector_types"),
)

_ARTIFACT_CLEARERS = (
    ("dconstrain._core.grammars.json.pda", "clear_schema_pda_program_cache"),
    ("dconstrain._core.compiler.state_token_builders", "clear_state_token_precompile_caches"),
    ("dconstrain._core.compiler.token_effects", "clear_finite_token_transformation_cache"),
)


def _clear_components(*, fixed):
    # Exact lookups do not scan sys.modules or import unused compiler backends.
    # Resolve again after construction, since the build may load new modules.
    for module_name, name in _ARTIFACT_CLEARERS:
        module = sys.modules.get(module_name)
        if module is not None:
            getattr(module, name)()
    functions = _SCHEMA_FUNCTION_CACHES
    if fixed:
        functions += _FIXED_LEXICAL_CACHES + _FIXED_SUPPORT_CACHES
    for module_name, name in functions:
        module = sys.modules.get(module_name)
        if module is not None:
            getattr(module, name).cache_clear()


@contextmanager
def compilation_cache_policy(policy, timings):
    """Allow within-compile reuse, then discard what A/B cannot retain.

    Retention switches are deliberately untouched: disabling insertions would
    also disable useful reuse within this compilation and does not clear hits.
    C keeps successful components; a failed C build clears schema-dependent
    components, including any previously retained entries in those shared tiers.
    Native weak interning of dictionaries owned by live assets is not a cache
    owner and is unaffected, as are modules, worker pools and compiler vocabulary.
    """
    with _COMPILATION_LOCK:
        failed = True
        try:
            if policy != "C":
                started = perf_counter()
                try:
                    _clear_components(fixed=policy == "A")
                finally:
                    timings["last_prepare_seconds"] = perf_counter() - started
            yield
            failed = False
        finally:
            if policy != "C" or failed:
                started = perf_counter()
                try:
                    _clear_components(fixed=policy == "A")
                finally:
                    timings["last_cleanup_seconds"] = perf_counter() - started
