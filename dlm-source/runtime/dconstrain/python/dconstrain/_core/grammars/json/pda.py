"""Reference pushdown parser for a sound canonical JSON Schema subset.

The regular schema compiler intentionally bounds recursive expansion before it
builds one global byte automaton.  This module is a small, independent
reference backend for the complementary case.  The sibling :mod:`rtn` module
compiles schema references as calls in a recursive transition network; this
module executes that immutable network with parsing threads carrying a
persistent return stack.  A parser configuration is the canonical set of all
live RTN threads after an input byte prefix, so consuming a byte has one
deterministic target configuration even when the grammar contains alternatives.

This is deliberately an MVP rather than another general JSON Schema compiler.
It supports either schema-ordered declared object properties or bounded
arbitrary order with exact seen-key tracking, and fails closed for applicators
whose interaction is not implemented here.  ``SyntaxProfile`` controls the
property-order policy and whether JSON whitespace is forbidden or accepted at
the exact structural boundaries owned by objects and arrays.  Scalar leaves
remain whitespace-free lexical languages, so whitespace cannot leak into
strings or numbers.  Declared open objects still use the
declared-properties-only subset.  Profiles may lower a bare generic record to
one recursive RTN component, so nested generic JSON is not statically
truncated; bounded compatibility profiles remain available.
Recursive local JSON Pointer references are likewise represented without
static unrolling.

The word "deterministic" below refers to the externally visible parser oracle:
one canonical configuration and one byte have at most one target
configuration.  Internally, a configuration may contain several RTN threads.
Set canonicalization merges threads with identical program counter, return
stack, and JSON-container depth; it does not select a preferred alternative.

Two depths are intentionally tracked separately.  The persistent *return
stack* records recursive grammar calls and survives across diffusion blocks.
The *container depth* records unmatched ``{``/``[`` delimiters in the consumed
JSON bytes.  They often correlate, but neither is a valid substitute for the
other when enforcing a block-local nesting prior.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Mapping
from threading import RLock
from types import MappingProxyType
from typing import Any

from ...cache import ByteBoundedLRU, CacheLimits, CacheSnapshot, estimate_resident_bytes
from ...compiler.symbolic.coordinates import (
    ChoiceEnvironmentRegistry,
    ReturnStackRegistry,
)
from .effects import (
    LocalTokenEffect,
    LocalTokenEffectRequiresExactReplay,
    local_effect_program_fingerprint,
    local_program_fingerprint,
)
from .normalization import (
    SyntaxProfile,
    _normalize_json_schema_dialect,
)
from .pda_effects import _LocalTokenEffectsMixin
from .pda_execution import _PDAExecutionMixin
from .pda_types import (
    SchemaPDAConfiguration,
    SchemaPDAThread,
    _RelocatableFiniteComponent,
)
from .preflight import SchemaPDACompileError, _preflight_schema_document
from .rtn import (
    _RTNBuilder,
    _Rule,
    _SchemaRTNCompiler,
)


class SchemaPDA(_LocalTokenEffectsMixin, _PDAExecutionMixin):
    """Deterministic byte transitions over canonical sets of RTN threads.

    Runtime state is an interned epsilon-closed thread set.  For one byte, all
    matching RTN byte edges are followed, the closure/returns/calls are
    processed, and the resulting canonical tuple is interned.  Thus the public
    interface is a deterministic parser oracle even though the RTN contains
    alternatives.

    A configuration containing ``_COMPLETE_PC`` may emit EOS.  A merely
    productive configuration can still be used as an intermediate block
    endpoint, because a later block has some finite completion.  These notions
    must remain distinct in block diffusion.
    """

    _COMPLETE_PC = -1
    _RELOCATABLE_COMPONENT_DOMAIN = (
        b"fa_decode.schema_pda.relocatable_local_component.v3\0"
    )
    # Portable components trade one rooted-closure fingerprint for reuse of
    # the resulting local token artifact across different schemas.  Large
    # rooted closures overlap heavily (generic JSON is the common example),
    # so serializing one independently for every reachable PC costs more than
    # the sharing it exposes.  Keep those states on the authoritative full-
    # program namespace.  This is a cache-admission rule only: parsing and
    # token-transition semantics are unchanged.
    _MAX_RELOCATABLE_COMPONENT_STATES = 128

    def _prepare_relocatable_finite_components(
        self,
    ) -> tuple[
        tuple[tuple[int, ...], ...],
        tuple[bool, ...],
    ]:
        """Prepare lazy exact choice-free rooted component discovery.

        Rule-level discovery misses lexical subgraphs embedded in a rule that
        also contains an unrelated container call.  Decoder-token effects
        from a byte-ready PC only depend on its forward byte/epsilon closure,
        so that smaller rooted graph is the exact reusable unit.  Any closure
        containing a choice remains on the full-program namespace; no
        continuation or semantic action is erased.  Calls are internal to the
        component: both the callee and its return PC participate in the
        closure, and portable token effects relocate the exact local return
        stack together with their target PC.  The rooted component itself is
        built only when a reachable local PC requests its namespace.
        """

        successors = tuple(
            tuple(
                sorted(
                    {
                        target
                        for byte_targets in self._byte_edges[source].values()
                        for target, _delta in byte_targets
                    }
                    | set(self._epsilon_edges[source])
                    | {
                        target
                        for callee_start, return_pc in self._call_edges[source]
                        for target in (callee_start, return_pc)
                    }
                )
            )
            for source in range(len(self._byte_edges))
        )
        predecessors: list[list[int]] = [[] for _ in range(len(self._byte_edges))]
        for source, targets in enumerate(successors):
            for target in targets:
                predecessors[target].append(source)

        # A root is relocatable only when its complete local closure is
        # choice-free.  Mark that complement once by reverse reachability
        # instead of rediscovering the same unsafe suffix from every root.
        # This changes no component boundary or canonical fingerprint: roots
        # that remain candidates still use the authoritative forward closure
        # below, in the same deterministic order as before.
        unsafe = [bool(self._choice_edges[pc]) for pc in range(len(self._byte_edges))]
        unsafe_queue = deque(pc for pc, is_unsafe in enumerate(unsafe) if is_unsafe)
        while unsafe_queue:
            target = unsafe_queue.popleft()
            for source in predecessors[target]:
                if not unsafe[source]:
                    unsafe[source] = True
                    unsafe_queue.append(source)

        return successors, tuple(unsafe)

    def _relocatable_component(
        self,
        root_pc: int,
    ) -> _RelocatableFiniteComponent | None:
        if (
            self._relocatable_component_unsafe[root_pc]
            or self._relocatable_component_too_large[root_pc]
        ):
            return None
        known = self._relocatable_component_by_pc[root_pc]
        if known is not None:
            return known
        with self._relocatable_component_lock:
            if self._relocatable_component_too_large[root_pc]:
                return None
            known = self._relocatable_component_by_pc[root_pc]
            if known is not None:
                return known
            from ...native.local_effect import _compiler_handle, _native_module

            native = getattr(_native_module, "relocatable_component", None)
            if native is not None:
                result = native(
                    _compiler_handle(self._local_token_effect_compiler),
                    root_pc, self._MAX_RELOCATABLE_COMPONENT_STATES,
                )
                if result is None:
                    self._relocatable_component_too_large[root_pc] = True
                    return None
                raw_pcs, encoded = result
                component = _RelocatableFiniteComponent(
                    fingerprint=(self._RELOCATABLE_COMPONENT_DOMAIN + encoded).hex(),
                    raw_pcs=raw_pcs,
                    local_id_by_raw_pc=MappingProxyType(
                        {pc: index for index, pc in enumerate(raw_pcs)}
                    ),
                )
                self._relocatable_component_by_pc[root_pc] = component
                return component
            raw_pcs_list = [root_pc]
            local_id_by_raw_pc = {root_pc: 0}
            cursor = 0
            while cursor < len(raw_pcs_list):
                source = raw_pcs_list[cursor]
                cursor += 1
                for target in self._relocatable_component_successors[source]:
                    if target not in local_id_by_raw_pc:
                        local_id_by_raw_pc[target] = len(raw_pcs_list)
                        raw_pcs_list.append(target)
                        if (
                            len(raw_pcs_list)
                            > self._MAX_RELOCATABLE_COMPONENT_STATES
                        ):
                            self._relocatable_component_too_large[root_pc] = True
                            return None
            raw_pcs = tuple(raw_pcs_list)
            canonical = {
                "start": 0,
                "byte_edges": [
                    [
                        [
                            byte,
                            [
                                [local_id_by_raw_pc[target], delta]
                                for target, delta in targets
                            ],
                        ]
                        for byte, targets in sorted(self._byte_edges[raw_pc].items())
                    ]
                    for raw_pc in raw_pcs
                ],
                "epsilon_edges": [
                    [
                        local_id_by_raw_pc[target]
                        for target in self._epsilon_edges[raw_pc]
                    ]
                    for raw_pc in raw_pcs
                ],
                "call_edges": [
                    [
                        [
                            local_id_by_raw_pc[callee_start],
                            local_id_by_raw_pc[return_pc],
                        ]
                        for callee_start, return_pc in self._call_edges[raw_pc]
                    ]
                    for raw_pc in raw_pcs
                ],
                "rule_accepts": [
                    local_id_by_raw_pc[raw_pc]
                    for raw_pc in raw_pcs
                    if raw_pc in self._rule_accepts
                ],
            }
            encoded = json.dumps(
                canonical,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("ascii")
            component = _RelocatableFiniteComponent(
                fingerprint=(self._RELOCATABLE_COMPONENT_DOMAIN + encoded).hex(),
                raw_pcs=raw_pcs,
                local_id_by_raw_pc=MappingProxyType(local_id_by_raw_pc),
            )
            self._relocatable_component_by_pc[root_pc] = component
            return component

    def __init__(
        self,
        builder: _RTNBuilder,
        root_rule: _Rule,
        *,
        max_epsilon_threads: int = 100_000,
    ) -> None:
        if (
            isinstance(max_epsilon_threads, bool)
            or not isinstance(max_epsilon_threads, int)
            or max_epsilon_threads <= 0
        ):
            raise ValueError("max_epsilon_threads must be a positive integer")
        self._max_epsilon_threads = max_epsilon_threads
        self._byte_edges = tuple(
            MappingProxyType(
                {byte: tuple(sorted(targets)) for byte, targets in edges.items()}
            )
            for edges in builder.byte_edges
        )
        self._root_start_pc = root_rule.start
        self._epsilon_edges = tuple(
            tuple(sorted(targets)) for targets in builder.epsilon_edges
        )
        self._call_edges = tuple(tuple(sorted(edges)) for edges in builder.call_edges)
        self._choice_edges = tuple(
            tuple(sorted(edges)) for edges in builder.choice_edges
        )
        self._choice_specs = tuple(builder.choice_specs)
        self._semantic_choice_specs = tuple(builder.semantic_choice_specs)
        self._rule_accepts = frozenset(builder.rule_accepts)
        (
            self._relocatable_component_successors,
            self._relocatable_component_unsafe,
        ) = self._prepare_relocatable_finite_components()
        self._relocatable_component_by_pc: list[_RelocatableFiniteComponent | None] = [
            None
        ] * len(self._byte_edges)
        self._relocatable_component_too_large = [False] * len(self._byte_edges)
        self._relocatable_component_lock = RLock()
        self._local_program_fingerprint = local_program_fingerprint(
            self._byte_edges,
            self._epsilon_edges,
            self._call_edges,
            self._rule_accepts,
            self._choice_edges,
            self._choice_specs,
            self._semantic_choice_specs,
        )
        self._effect_projection_fingerprint = (
            self._local_program_fingerprint
            if not self._choice_specs
            else local_effect_program_fingerprint(
                self._byte_edges,
                self._epsilon_edges,
                self._call_edges,
                self._rule_accepts,
                self._choice_edges,
                self._choice_specs,
                self._semantic_choice_specs,
            )
        )
        self._min_bytes_to_return = self._compute_min_bytes_to_return()
        choice_member_minimums: dict[int, tuple[int | None, ...]] = {}
        has_empty_member = False
        for spec_id, starts in builder.choice_member_rule_starts.items():
            minimums = tuple(self._min_bytes_to_return[start] for start in starts)
            has_empty_member |= any(distance is None for distance in minimums)
            # Keep field indices stable: an empty optional member is simply
            # unavailable, while an empty required member kills its branch.
            choice_member_minimums[spec_id] = minimums
        self._choice_member_minimums = MappingProxyType(choice_member_minimums)
        self._initialize_runtime_state()
        if has_empty_member and not self.is_productive(self._start_configuration):
            raise SchemaPDACompileError("schema has no finite completion")

    def _initialize_runtime_state(self) -> None:
        """Create parser-instance state outside the cached immutable program."""

        self._stacks = ReturnStackRegistry()
        self._choice_frames = ChoiceEnvironmentRegistry(self._choice_specs)
        # The abstract transition kernel is a property of the immutable RTN,
        # not of one source PC or one vocabulary walk.  Retain one compiler
        # for the SchemaPDA lifetime so lexicographic artifact builds for
        # different local PCs can reuse
        #   (abstract_thread_set, byte) -> exact transition
        # without changing any continuation, residual, or ChoiceOp semantics.
        self._local_token_effect_compiler = self._make_local_token_effect_compiler()
        self._configurations: list[SchemaPDAConfiguration] = []
        self._configuration_ids: dict[tuple[SchemaPDAThread, ...], int] = {}
        self._transition_cache: dict[tuple[int, int], int | None] = {}
        self._local_token_effect_cache: dict[tuple[int, bytes], LocalTokenEffect] = {}
        self._materialized_portable_effect_cache: dict[
            tuple[int, LocalTokenEffect],
            LocalTokenEffect,
        ] = {}
        self._minimum_completion_bytes_cache: dict[int, int | None] = {}
        self._guarded_thread_minimum_cache: dict[SchemaPDAThread, int | None] = {}
        start_threads = self._epsilon_close(
            (SchemaPDAThread(self._root_start_pc, 0, 0),)
        )
        self._start_configuration = self._intern(start_threads)

    def _fork_runtime(self) -> SchemaPDA:
        """Share the immutable RTN while isolating every mutable parser cache."""

        fork = object.__new__(type(self))
        for name in (
            "_byte_edges",
            "_root_start_pc",
            "_epsilon_edges",
            "_call_edges",
            "_choice_edges",
            "_choice_specs",
            "_semantic_choice_specs",
            "_rule_accepts",
            "_relocatable_component_successors",
            "_relocatable_component_unsafe",
            "_relocatable_component_by_pc",
            "_relocatable_component_too_large",
            "_relocatable_component_lock",
            "_local_program_fingerprint",
            "_effect_projection_fingerprint",
            "_min_bytes_to_return",
            "_choice_member_minimums",
            "_max_epsilon_threads",
        ):
            setattr(fork, name, getattr(self, name))
        fork._initialize_runtime_state()
        fork._local_token_effect_compiler._closed_root_sources = (
            self._local_token_effect_compiler._closed_root_sources
        )
        return fork


_SCHEMA_PDA_PROGRAM_CACHE_MAXSIZE = 4096
_SCHEMA_PDA_PROGRAM_CACHE_MAX_BYTES = 256 << 20
_SchemaProgramCacheKey = tuple[
    str,
    SyntaxProfile,
    int,
    int,
    int,
    bool,
    int | None,
]
_SCHEMA_PDA_PROGRAM_CACHE: ByteBoundedLRU[
    _SchemaProgramCacheKey,
    SchemaPDA,
] = ByteBoundedLRU(
    CacheLimits(
        _SCHEMA_PDA_PROGRAM_CACHE_MAXSIZE,
        _SCHEMA_PDA_PROGRAM_CACHE_MAX_BYTES,
    ),
    size_of=estimate_resident_bytes,
    key_size_of=estimate_resident_bytes,
)


def _compile_schema_pda_template(
    canonical_schema_json: str,
    profile: SyntaxProfile,
    max_epsilon_threads: int,
    max_rtn_states: int,
    max_literal_bytes: int,
    parameterized_any_order: bool,
    max_parameterized_choice_depth: int | None,
) -> SchemaPDA:
    """Build one immutable RTN template for content-identical tool schemas."""

    key = (
        canonical_schema_json,
        profile,
        max_epsilon_threads,
        max_rtn_states,
        max_literal_bytes,
        parameterized_any_order,
        max_parameterized_choice_depth,
    )

    def build() -> SchemaPDA:
        schema = json.loads(canonical_schema_json)
        compiler = _SchemaRTNCompiler(
            schema,
            profile,
            max_rtn_states=max_rtn_states,
            max_literal_bytes=max_literal_bytes,
            parameterized_any_order=parameterized_any_order,
            max_parameterized_choice_depth=max_parameterized_choice_depth,
        )
        builder, root_rule = compiler.compile()
        return SchemaPDA(
            builder,
            root_rule,
            max_epsilon_threads=max_epsilon_threads,
        )

    return _SCHEMA_PDA_PROGRAM_CACHE.get_or_build(key, build)


def clear_schema_pda_program_cache() -> None:
    """Drop process-wide immutable RTN templates used by new schemas."""

    _SCHEMA_PDA_PROGRAM_CACHE.clear()


def set_schema_pda_program_cache_retention(enabled: bool) -> None:
    """Freeze or unfreeze immutable SchemaPDA template insertions."""

    _SCHEMA_PDA_PROGRAM_CACHE.set_retention(enabled)


def configure_schema_pda_program_cache_limits(limits: CacheLimits) -> None:
    """Resize the process-wide immutable SchemaPDA template cache."""

    _SCHEMA_PDA_PROGRAM_CACHE.resize(limits)


def schema_pda_program_cache_snapshot() -> CacheSnapshot:
    """Return immutable SchemaPDA template residency and reuse counters."""

    return _SCHEMA_PDA_PROGRAM_CACHE.snapshot()


def compile_schema_pda(
    schema: Mapping[str, Any] | bool,
    *,
    profile: SyntaxProfile | None = None,
    max_epsilon_threads: int = 100_000,
    max_rtn_states: int = 100_000,
    max_literal_bytes: int = 1_000_000,
    parameterized_any_order: bool = False,
    max_parameterized_choice_depth: int | None = None,
) -> SchemaPDA:
    """Compile a recursive schema to the reference canonical byte PDA.

    The resource limits are fail-closed construction guards.  They do not cap
    the runtime return-stack depth or silently truncate accepted JSON.  The
    preflight pass fixes the supported canonical subset first; only then is the
    finite RTN built and wrapped in its lazy configuration interner.

    ``parameterized_any_order=True`` enables an exact cost-selected hybrid:
    every arbitrary-order object independently uses either the enumerated
    seen-mask reference or the guarded persistent choice-frame representation,
    whichever has the smaller schema-shape RTN cost.  It never changes the
    accepted language or silently falls back after a construction failure.

    ``max_parameterized_choice_depth=1`` is an exact serving representation
    contract for runtimes with one symbolic seen-mask axis.  Along a nested
    call path the deepest cost-selected object retains its parameterized
    choice frame and enclosing objects use the independent enumerated
    reference encoding.  Sibling frames remain parameterized because they are
    never active simultaneously.  ``None`` preserves the authoritative
    parser's unrestricted nested choice stacks.  No other finite limit is
    currently implemented.
    """

    selected_profile = profile or SyntaxProfile()
    selected_profile.validate()
    if not isinstance(schema, (Mapping, bool)):
        raise SchemaPDACompileError(
            f"schema must be an object or boolean, got {type(schema).__name__}"
        )
    for name, value in (
        ("max_epsilon_threads", max_epsilon_threads),
        ("max_rtn_states", max_rtn_states),
        ("max_literal_bytes", max_literal_bytes),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if not isinstance(parameterized_any_order, bool):
        raise TypeError("parameterized_any_order must be a boolean")
    if max_parameterized_choice_depth is not None:
        if isinstance(max_parameterized_choice_depth, bool) or not isinstance(
            max_parameterized_choice_depth, int
        ):
            raise TypeError("max_parameterized_choice_depth must be an integer or None")
        if max_parameterized_choice_depth != 1:
            raise ValueError("max_parameterized_choice_depth currently supports only 1")
        if not parameterized_any_order:
            raise ValueError(
                "max_parameterized_choice_depth requires parameterized_any_order=True"
            )
    declared_dialect = schema.get("$schema") if isinstance(schema, Mapping) else None
    root_dialect = (
        _normalize_json_schema_dialect(declared_dialect)
        if isinstance(declared_dialect, str)
        else (
            _normalize_json_schema_dialect(selected_profile.default_dialect)
            if selected_profile.default_dialect is not None
            else None
        )
    )
    _preflight_schema_document(schema, root_dialect=root_dialect)
    try:
        canonical_schema_json = json.dumps(
            schema,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError, UnicodeEncodeError) as error:
        raise SchemaPDACompileError("schema must be an acyclic JSON value") from error
    template = _compile_schema_pda_template(
        canonical_schema_json,
        selected_profile,
        max_epsilon_threads,
        max_rtn_states,
        max_literal_bytes,
        parameterized_any_order,
        max_parameterized_choice_depth,
    )
    return template._fork_runtime()


__all__ = [
    "LocalTokenEffect",
    "LocalTokenEffectRequiresExactReplay",
    "SchemaPDA",
    "SchemaPDACompileError",
    "SchemaPDAConfiguration",
    "SchemaPDAThread",
    "clear_schema_pda_program_cache",
    "compile_schema_pda",
    "configure_schema_pda_program_cache_limits",
    "schema_pda_program_cache_snapshot",
    "set_schema_pda_program_cache_retention",
]
