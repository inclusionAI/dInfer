"""Exact local RTN/token-effect compiler.

The compiler is intentionally separate from the immutable effect value objects.
One compiler owns the byte-transition and active-thread caches for one immutable
RTN program; emitted effects remain portable values defined in ``effects``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from sys import getsizeof
from threading import Lock, RLock

from .actions import ChoiceOp, ChoiceSpec, SemanticChoiceSpec
from .effects import (
    ContextDependentTokenResidual,
    LocalTokenContinuation,
    LocalTokenEffect,
    LocalTokenEffectCursor,
    LocalTokenEffectKey,
    _AbstractThread,
)


class LocalTokenEffectCompiler:
    """Shared exact scalar/LCP compiler over one immutable local RTN."""

    __slots__ = (
        "_active_thread_set_ids",
        "_active_thread_sets",
        "_byte_edges",
        "_call_edges",
        "_choice_edges",
        "_choice_specs",
        "_closed_root_sources",
        "_complete_pc",
        "_epsilon_edges",
        "_max_local_threads",
        "_native_compiler_handle",
        "_native_compiler_handle_lock",
        "_rule_accepts",
        "_semantic_choice_specs",
        "_state_lock",
        "_transition_kernel_cache",
        "_transition_kernel_cache_row_bytes",
        "program_fingerprint",
    )

    def __init__(
        self,
        *,
        program_fingerprint: str,
        byte_edges: Sequence[Mapping[int, Sequence[tuple[int, int]]]],
        epsilon_edges: Sequence[Sequence[int]],
        call_edges: Sequence[Sequence[tuple[int, int]]],
        rule_accepts: frozenset[int] | set[int],
        choice_edges: Sequence[Sequence[tuple[int, ChoiceOp]]] | None = None,
        choice_specs: Sequence[ChoiceSpec] = (),
        semantic_choice_specs: Sequence[SemanticChoiceSpec] = (),
        complete_pc: int = -1,
        max_local_threads: int = 100_000,
    ) -> None:
        if not program_fingerprint:
            raise ValueError("program_fingerprint must be non-empty")
        count = len(byte_edges)
        if len(epsilon_edges) != count or len(call_edges) != count:
            raise ValueError("RTN edge tables must have equal lengths")
        if choice_edges is None:
            choice_edges = ((),) * count
        if len(choice_edges) != count:
            raise ValueError("choice-edge table must align with RTN states")
        if any(not isinstance(spec, ChoiceSpec) for spec in choice_specs):
            raise TypeError("choice_specs must contain ChoiceSpec values")
        if any(
            not isinstance(spec, SemanticChoiceSpec)
            for spec in semantic_choice_specs
        ):
            raise TypeError(
                "semantic_choice_specs must contain SemanticChoiceSpec values"
            )
        for edges in choice_edges:
            for target, op in edges:
                if not 0 <= target < count:
                    raise ValueError("choice edge target is outside the RTN")
                if not isinstance(op, ChoiceOp):
                    raise TypeError("choice edge operation must be ChoiceOp")
                spec_count = (
                    len(semantic_choice_specs)
                    if op.kind == "semantic"
                    else len(choice_specs)
                )
                if op.spec_id >= spec_count:
                    raise ValueError("choice edge references an unknown spec")
                if (
                    op.kind in {"select_first", "select_next"}
                    and op.field_index >= choice_specs[op.spec_id].field_count
                ):
                    raise ValueError("choice operation field is outside its spec")
        if (
            isinstance(complete_pc, bool)
            or not isinstance(complete_pc, int)
        ):
            raise TypeError("complete_pc must be an integer")
        if (
            isinstance(max_local_threads, bool)
            or not isinstance(max_local_threads, int)
            or max_local_threads <= 0
        ):
            raise ValueError("max_local_threads must be a positive integer")
        self.program_fingerprint = program_fingerprint
        self._byte_edges = byte_edges
        self._epsilon_edges = epsilon_edges
        self._call_edges = call_edges
        self._choice_edges = choice_edges
        self._choice_specs = tuple(choice_specs)
        self._closed_root_sources = frozenset()
        self._semantic_choice_specs = tuple(semantic_choice_specs)
        self._rule_accepts = frozenset(rule_accepts)
        self._complete_pc = complete_pc
        self._max_local_threads = max_local_threads
        self._native_compiler_handle: object | None = None
        self._native_compiler_handle_lock = Lock()
        self._state_lock = RLock()
        self._transition_kernel_cache: list[
            list[
                tuple[
                    int,
                    tuple[
                        tuple[int, int, tuple[ChoiceOp, ...], int, int], ...
                    ],
                ]
                | None
            ]
            | None
        ] = [None]
        self._transition_kernel_cache_row_bytes = 0
        self._active_thread_sets: list[tuple[_AbstractThread, ...]] = [()]
        self._active_thread_set_ids: dict[
            tuple[_AbstractThread, ...], int
        ] = {(): 0}

    def __getstate__(self) -> dict[str, object]:
        """Return the portable compiler state without process-native handles.

        ``_native_compiler_handle`` is a CPython capsule owned by the loaded
        extension and is valid only in the creating process.  Grammar programs
        are disk-portable, so serializing that capsule would be both impossible
        and semantically wrong.  The immutable RTN and exact Python memo tables
        are retained; the native handle and synchronization primitives are
        recreated lazily after hydrate.
        """

        return {
            "format_version": 2,
            "program_fingerprint": self.program_fingerprint,
            "byte_edges": self._byte_edges,
            "epsilon_edges": self._epsilon_edges,
            "call_edges": self._call_edges,
            "choice_edges": self._choice_edges,
            "choice_specs": self._choice_specs,
            "closed_root_sources": self._closed_root_sources,
            "semantic_choice_specs": self._semantic_choice_specs,
            "rule_accepts": self._rule_accepts,
            "complete_pc": self._complete_pc,
            "max_local_threads": self._max_local_threads,
            "transition_kernel_cache": self._transition_kernel_cache,
            "transition_kernel_cache_row_bytes": (
                self._transition_kernel_cache_row_bytes
            ),
            "active_thread_sets": self._active_thread_sets,
            "active_thread_set_ids": self._active_thread_set_ids,
        }

    def __setstate__(self, state: object) -> None:
        """Restore portable state and force a fresh native-handle bind."""

        if not isinstance(state, dict) or state.get("format_version") not in (1, 2):
            raise ValueError("unsupported local token-effect compiler state")
        expected = {
            "format_version",
            "program_fingerprint",
            "byte_edges",
            "epsilon_edges",
            "call_edges",
            "choice_edges",
            "choice_specs",
            "semantic_choice_specs",
            "rule_accepts",
            "complete_pc",
            "max_local_threads",
            "transition_kernel_cache",
            "transition_kernel_cache_row_bytes",
            "active_thread_sets",
            "active_thread_set_ids",
        }
        if state["format_version"] == 2:
            expected.add("closed_root_sources")
        if set(state) != expected:
            raise ValueError("local token-effect compiler state is incomplete")
        if (state["format_version"] == 1
                and ":map-closed-root-v1:" in state["program_fingerprint"]):
            raise ValueError("legacy closed-root token effects require recompilation")
        closed = state.get("closed_root_sources", frozenset())
        if (not isinstance(closed, frozenset)
                or any(isinstance(pc, bool) or not isinstance(pc, int)
                       or not 0 <= pc < len(state["byte_edges"]) for pc in closed)):
            raise ValueError("invalid closed-root source PCs")
        self._closed_root_sources = closed
        self.program_fingerprint = state["program_fingerprint"]  # type: ignore[assignment]
        self._byte_edges = state["byte_edges"]  # type: ignore[assignment]
        self._epsilon_edges = state["epsilon_edges"]  # type: ignore[assignment]
        self._call_edges = state["call_edges"]  # type: ignore[assignment]
        self._choice_edges = state["choice_edges"]  # type: ignore[assignment]
        self._choice_specs = state["choice_specs"]  # type: ignore[assignment]
        self._semantic_choice_specs = state["semantic_choice_specs"]  # type: ignore[assignment]
        self._rule_accepts = state["rule_accepts"]  # type: ignore[assignment]
        self._complete_pc = state["complete_pc"]  # type: ignore[assignment]
        self._max_local_threads = state["max_local_threads"]  # type: ignore[assignment]
        self._transition_kernel_cache = state["transition_kernel_cache"]  # type: ignore[assignment]
        self._transition_kernel_cache_row_bytes = state[  # type: ignore[assignment]
            "transition_kernel_cache_row_bytes"
        ]
        self._active_thread_sets = state["active_thread_sets"]  # type: ignore[assignment]
        self._active_thread_set_ids = state["active_thread_set_ids"]  # type: ignore[assignment]
        self._native_compiler_handle = None
        self._native_compiler_handle_lock = Lock()
        self._state_lock = RLock()

    def _intern_active_threads(
        self,
        active_threads: tuple[_AbstractThread, ...],
    ) -> tuple[int, tuple[_AbstractThread, ...]]:
        with self._state_lock:
            state_id = self._active_thread_set_ids.get(active_threads)
            if state_id is not None:
                return state_id, self._active_thread_sets[state_id]
            state_id = len(self._active_thread_sets)
            self._active_thread_set_ids[active_threads] = state_id
            self._active_thread_sets.append(active_threads)
            self._transition_kernel_cache.append(None)
            return state_id, active_threads

    def start(self, source_pc: int) -> LocalTokenEffectCursor:
        active_thread_state_id = self.start_trusted(source_pc)
        active = self._active_thread_sets[active_thread_state_id]
        return LocalTokenEffectCursor._from_compiler(
            program_fingerprint=self.program_fingerprint,
            source_pc=source_pc,
            bytes_consumed=0,
            active_threads=active,
            residuals=(),
            active_thread_state_id=active_thread_state_id,
        )

    def start_trusted(self, source_pc: int) -> int:
        """Return the canonical initial state for compiler-owned traversal."""

        count = len(self._byte_edges)
        if (
            isinstance(source_pc, bool)
            or not isinstance(source_pc, int)
            or (source_pc != self._complete_pc and not 0 <= source_pc < count)
        ):
            raise IndexError("source_pc is outside the local RTN")
        active = (
            ()
            if source_pc == self._complete_pc
            else (_AbstractThread(source_pc, (), 0, 0),)
        )
        active_thread_state_id, _active = self._intern_active_threads(active)
        return active_thread_state_id

    def _validate_cursor(self, cursor: LocalTokenEffectCursor) -> int:
        if not isinstance(cursor, LocalTokenEffectCursor):
            raise TypeError("cursor must be a LocalTokenEffectCursor")
        if cursor.program_fingerprint != self.program_fingerprint:
            raise ValueError("cursor belongs to a different local RTN")
        count = len(self._byte_edges)
        if cursor.source_pc != self._complete_pc and not (
            0 <= cursor.source_pc < count
        ):
            raise ValueError("cursor source_pc is outside the local RTN")
        state_id = cursor.active_thread_state_id
        if state_id is None:
            state_id, _canonical = self._intern_active_threads(
                cursor.active_threads
            )
            return state_id
        if isinstance(state_id, bool) or not isinstance(state_id, int):
            raise TypeError("cursor active-thread state ID is invalid")
        if not 0 <= state_id < len(self._active_thread_sets):
            raise ValueError(
                "cursor active-thread state does not belong to this compiler"
            )
        canonical_threads = self._active_thread_sets[state_id]
        if (
            canonical_threads is not cursor.active_threads
            and canonical_threads != cursor.active_threads
        ):
            raise ValueError(
                "cursor active-thread state does not belong to this compiler"
            )
        return state_id

    def advance(
        self,
        cursor: LocalTokenEffectCursor,
        byte: int,
    ) -> LocalTokenEffectCursor:
        """Consume one byte without mutating a retained prefix cursor."""

        source_state_id = self._validate_cursor(cursor)
        if isinstance(byte, bool) or not isinstance(byte, int) or not 0 <= byte <= 255:
            raise ValueError("byte must be an integer in [0, 255]")
        return self._advance_from_state(cursor, byte, source_state_id)

    def _advance_from_state(
        self,
        cursor: LocalTokenEffectCursor,
        byte: int,
        source_state_id: int,
    ) -> LocalTokenEffectCursor:
        target_state_id, residuals = self.advance_trusted_state(
            source_state_id,
            cursor.residuals,
            cursor.bytes_consumed,
            byte,
            closed_root=cursor.source_pc in self._closed_root_sources,
        )
        return LocalTokenEffectCursor._from_compiler(
            program_fingerprint=cursor.program_fingerprint,
            source_pc=cursor.source_pc,
            bytes_consumed=cursor.bytes_consumed + 1,
            active_threads=self._active_thread_sets[target_state_id],
            residuals=residuals,
            active_thread_state_id=target_state_id,
        )

    def advance_trusted_state(
        self,
        source_state_id: int,
        residuals: tuple[ContextDependentTokenResidual, ...],
        bytes_consumed: int,
        byte: int,
        *,
        closed_root: bool = False,
    ) -> tuple[int, tuple[ContextDependentTokenResidual, ...]]:
        """Advance the packed state used by certified vocabulary traversal.

        The state ID is canonical within this immutable compiler.  Keeping
        the LCP path as ``(state_id, residuals)`` avoids allocating a rich
        cursor and copying its invariant program/source metadata for every
        shared byte prefix.  This is an internal representation change only;
        public cursor validation and exact residual semantics are unchanged.
        """

        # Root-only sources cannot resume an external caller after an earlier
        # byte. Preserve residuals discovered at this byte, as native does.
        if closed_root:
            residuals = ()
        with self._state_lock:
            active_threads = self._active_thread_sets[source_state_id]
            cache_row = self._transition_kernel_cache[source_state_id]
            cached_kernel = None if cache_row is None else cache_row[byte]
        next_bytes_consumed = bytes_consumed + 1
        if not active_threads and not residuals:
            return 0, residuals

        if cached_kernel is None:
            seeds: list[_AbstractThread] = []
            for thread in active_threads:
                for target, container_delta in self._byte_edges[thread.pc].get(
                    byte, ()
                ):
                    net_delta = thread.net_container_delta + container_delta
                    total_pushes = (
                        thread.semantic_total_pushes
                        + int(container_delta > 0)
                    )
                    seeds.append(
                        _AbstractThread(
                            target,
                            thread.local_return_pcs,
                            net_delta,
                            min(
                                thread.minimum_prefix_container_delta,
                                net_delta,
                            ),
                            thread.choice_ops,
                            total_pushes,
                            max(thread.semantic_peak_excursion, net_delta),
                        )
                    )

            queue = deque(seeds)
            best_minimum: dict[
                tuple[
                    int,
                    tuple[int, ...],
                    int,
                    tuple[ChoiceOp, ...],
                    int,
                    int,
                ],
                int,
            ] = {}
            ready: dict[
                tuple[
                    int,
                    tuple[int, ...],
                    int,
                    tuple[ChoiceOp, ...],
                    int,
                    int,
                ],
                int,
            ] = {}
            new_residual_best: dict[
                tuple[int, tuple[ChoiceOp, ...], int, int], int
            ] = {}
            visits = 0

            def enqueue(thread: _AbstractThread) -> None:
                identity = (
                    thread.pc,
                    thread.local_return_pcs,
                    thread.net_container_delta,
                    thread.choice_ops,
                    thread.semantic_total_pushes,
                    thread.semantic_peak_excursion,
                )
                previous = best_minimum.get(identity)
                if (
                    previous is not None
                    and previous >= thread.minimum_prefix_container_delta
                ):
                    return
                best_minimum[identity] = thread.minimum_prefix_container_delta
                queue.append(thread)

            initial = tuple(queue)
            queue.clear()
            for seed in initial:
                enqueue(seed)

            while queue:
                thread = queue.popleft()
                identity = (
                    thread.pc,
                    thread.local_return_pcs,
                    thread.net_container_delta,
                    thread.choice_ops,
                    thread.semantic_total_pushes,
                    thread.semantic_peak_excursion,
                )
                if (
                    best_minimum.get(identity)
                    != thread.minimum_prefix_container_delta
                ):
                    continue
                visits += 1
                if visits > self._max_local_threads:
                    raise RuntimeError(
                        "local token-effect closure exceeded max_local_threads="
                        f"{self._max_local_threads}"
                    )

                pc = thread.pc
                for target in self._epsilon_edges[pc]:
                    enqueue(
                        _AbstractThread(
                            target,
                            thread.local_return_pcs,
                            thread.net_container_delta,
                            thread.minimum_prefix_container_delta,
                            thread.choice_ops,
                            thread.semantic_total_pushes,
                            thread.semantic_peak_excursion,
                        )
                    )
                for callee_start, return_pc in self._call_edges[pc]:
                    enqueue(
                        _AbstractThread(
                            callee_start,
                            thread.local_return_pcs + (return_pc,),
                            thread.net_container_delta,
                            thread.minimum_prefix_container_delta,
                            thread.choice_ops,
                            thread.semantic_total_pushes,
                            thread.semantic_peak_excursion,
                        )
                    )
                for target, op in self._choice_edges[pc]:
                    enqueue(
                        _AbstractThread(
                            target,
                            thread.local_return_pcs,
                            thread.net_container_delta,
                            thread.minimum_prefix_container_delta,
                            thread.choice_ops + (op,),
                            thread.semantic_total_pushes,
                            thread.semantic_peak_excursion,
                        )
                    )
                if pc in self._rule_accepts:
                    if thread.local_return_pcs:
                        enqueue(
                            _AbstractThread(
                                thread.local_return_pcs[-1],
                                thread.local_return_pcs[:-1],
                                thread.net_container_delta,
                                thread.minimum_prefix_container_delta,
                                thread.choice_ops,
                                thread.semantic_total_pushes,
                                thread.semantic_peak_excursion,
                            )
                        )
                    else:
                        residual_key = (
                            thread.net_container_delta,
                            thread.choice_ops,
                            thread.semantic_total_pushes,
                            thread.semantic_peak_excursion,
                        )
                        previous = new_residual_best.get(residual_key)
                        if (
                            previous is None
                            or thread.minimum_prefix_container_delta > previous
                        ):
                            new_residual_best[residual_key] = (
                                thread.minimum_prefix_container_delta
                            )
                if self._byte_edges[pc]:
                    previous = ready.get(identity)
                    if (
                        previous is None
                        or thread.minimum_prefix_container_delta > previous
                    ):
                        ready[identity] = thread.minimum_prefix_container_delta

            active_threads = tuple(
                _AbstractThread(
                    pc,
                    stack,
                    delta,
                    minimum,
                    choice_ops,
                    total_pushes,
                    peak_excursion,
                )
                for (
                    pc,
                    stack,
                    delta,
                    choice_ops,
                    total_pushes,
                    peak_excursion,
                ), minimum in sorted(
                    ready.items()
                )
            )
            new_residuals = tuple(
                sorted(
                    (delta, minimum, choice_ops, total_pushes, peak_excursion)
                    for (
                        delta,
                        choice_ops,
                        total_pushes,
                        peak_excursion,
                    ), minimum in new_residual_best.items()
                )
            )
            target_state_id, active_threads = self._intern_active_threads(
                active_threads
            )
            computed_kernel = (target_state_id, new_residuals)
            # Closure computation is intentionally outside the lock.  Admit one
            # canonical row/slot under the lock so concurrent scalar walks may
            # duplicate pure work but can neither double-charge the row nor
            # overwrite a previously published transition.
            with self._state_lock:
                cache_row = self._transition_kernel_cache[source_state_id]
                cached_kernel = None if cache_row is None else cache_row[byte]
                if cached_kernel is None:
                    if cache_row is None:
                        cache_row = [None] * 256
                        self._transition_kernel_cache[source_state_id] = cache_row
                        self._transition_kernel_cache_row_bytes += getsizeof(cache_row)
                    cache_row[byte] = computed_kernel
                    cached_kernel = computed_kernel
        target_state_id, new_residuals = cached_kernel
        if not new_residuals:
            # Existing residuals record the byte position at which an opaque
            # incoming return boundary was first crossed.  Consuming another
            # byte without discovering a new boundary cannot change them.
            # Reuse the immutable canonical tuple instead of rebuilding an
            # equal dict/sorted dataclass tuple on the overwhelmingly common
            # transition-kernel hit path.
            return target_state_id, residuals
        residual_best = {
            (
                item.bytes_consumed,
                item.net_container_delta,
                item.choice_ops,
                item.semantic_total_pushes,
                item.semantic_peak_excursion,
            ): (
                item.minimum_prefix_container_delta
            )
            for item in residuals
        }
        for (
            net_container_delta,
            minimum_prefix_container_delta,
            choice_ops,
            semantic_total_pushes,
            semantic_peak_excursion,
        ) in new_residuals:
            residual_key = (
                next_bytes_consumed,
                net_container_delta,
                choice_ops,
                semantic_total_pushes,
                semantic_peak_excursion,
            )
            previous = residual_best.get(residual_key)
            if (
                previous is None
                or minimum_prefix_container_delta > previous
            ):
                residual_best[residual_key] = minimum_prefix_container_delta
        updated_residuals = tuple(
            sorted(
                ContextDependentTokenResidual(
                    bytes_consumed=position,
                    net_container_delta=delta,
                    minimum_prefix_container_delta=minimum,
                    choice_ops=choice_ops,
                    semantic_total_pushes=total_pushes,
                    semantic_peak_excursion=peak_excursion,
                )
                for (
                    position,
                    delta,
                    choice_ops,
                    total_pushes,
                    peak_excursion,
                ), minimum in residual_best.items()
            )
        )
        return target_state_id, updated_residuals

    def transition_cache_index_resident_bytes(self) -> int:
        """Return the exact shallow storage used by the dense cache index.

        This accounts for the storage unique to the lazy dense index: the
        state-indexed outer list and each allocated 256-byte-key pointer row.
        The running row total keeps server-cache reaccounting independent of
        the number and richness of cached transition payloads.
        """

        with self._state_lock:
            return (
                getsizeof(self._transition_kernel_cache)
                + self._transition_kernel_cache_row_bytes
            )

    def trusted_state_is_dead(
        self,
        state_id: int,
        residuals: tuple[ContextDependentTokenResidual, ...],
    ) -> bool:
        """Return whether an internal packed traversal state can be pruned."""

        return not self._active_thread_sets[state_id] and not residuals

    def effect_trusted(
        self,
        source_pc: int,
        state_id: int,
        residuals: tuple[ContextDependentTokenResidual, ...],
        token_bytes: bytes,
    ) -> LocalTokenEffect:
        """Materialize one exact effect from a compiler-owned packed state."""

        key = LocalTokenEffectKey._from_compiler(
            self.program_fingerprint,
            source_pc,
            token_bytes,
        )
        if not token_bytes:
            return LocalTokenEffect(
                key=key,
                continuations=(
                    LocalTokenContinuation(source_pc, (), 0, 0),
                ),
            )
        continuations = tuple(
            LocalTokenContinuation._from_compiler(thread)
            for thread in self._active_thread_sets[state_id]
        )
        return LocalTokenEffect._from_compiler(key, continuations, residuals)

    def effect(
        self,
        cursor: LocalTokenEffectCursor,
        token_bytes: bytes,
    ) -> LocalTokenEffect:
        state_id = self._validate_cursor(cursor)
        if not isinstance(token_bytes, bytes):
            raise TypeError("token_bytes must be immutable bytes")
        if cursor.bytes_consumed != len(token_bytes):
            raise ValueError("cursor length does not match token_bytes")
        return self.effect_trusted(
            cursor.source_pc,
            state_id,
            cursor.residuals,
            token_bytes,
        )

    def compile(self, source_pc: int, token_bytes: bytes) -> LocalTokenEffect:
        if not isinstance(token_bytes, bytes):
            raise TypeError("token_bytes must be immutable bytes")
        cursor = self.start(source_pc)
        for byte in token_bytes:
            cursor = self.advance(cursor, byte)
        return self.effect(cursor, token_bytes)


__all__ = ["LocalTokenEffectCompiler"]
