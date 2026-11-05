"""JSON PDA execution responsibility mixin."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Any

from ...compiler.decoded_vocab import DecodedVocabIndex
from ...native.local_effect import (
    compile_local_effect_spans,
    native_local_effect_resident_bytes,
)
from .effect_compiler import LocalTokenEffectCompiler
from .effects import (
    LocalTokenContinuation,
    LocalTokenEffect,
    LocalTokenEffectKey,
    LocalTokenEffectRequiresExactReplay,
)
from .pda_types import SchemaPDAConfiguration, SchemaPDAThread


class _LocalTokenEffectsMixin:
    def _make_local_token_effect_compiler(
        self,
    ) -> LocalTokenEffectCompiler:
        return LocalTokenEffectCompiler(
            program_fingerprint=self._effect_projection_fingerprint,
            byte_edges=self._byte_edges,
            epsilon_edges=self._epsilon_edges,
            call_edges=self._call_edges,
            choice_edges=self._choice_edges,
            choice_specs=self._choice_specs,
            semantic_choice_specs=self._semantic_choice_specs,
            rule_accepts=self._rule_accepts,
            complete_pc=self._COMPLETE_PC,
            max_local_threads=self._max_epsilon_threads,
        )

    def _local_effect_transition_cache_index_bytes(self) -> int:
        """Return local-effect compiler storage owned by this PDA.

        The scalar backend contributes its lazy dense transition-row index.
        Once the native backend is used, its immutable RTN copy, interned
        states, transition rows and residual kernels are included as well.
        """

        compiler = self._local_token_effect_compiler
        return (
            compiler.transition_cache_index_resident_bytes()
            + native_local_effect_resident_bytes(compiler)
        )

    def start_configuration(self) -> int:
        """Return the interned parser configuration before any input bytes."""

        return self._start_configuration

    def configuration(self, configuration_id: int) -> SchemaPDAConfiguration:
        if (
            isinstance(configuration_id, bool)
            or not isinstance(configuration_id, int)
            or not 0 <= configuration_id < len(self._configurations)
        ):
            raise IndexError("unknown schema PDA configuration")
        return self._configurations[configuration_id]

    def configuration_key(
        self, configuration_id: int
    ) -> (
        tuple[tuple[int, tuple[int, ...], int], ...]
        | tuple[
            tuple[
                int,
                tuple[int, ...],
                int,
                tuple[tuple[int, int], ...],
            ],
            ...,
        ]
    ):
        """Stable structural key with both persistent stacks expanded."""

        configuration = self.configuration(configuration_id)
        if not self._choice_specs:
            # Preserve the long-standing public key shape for ordinary/reference
            # parsers.  Parameterized programs opt into the fourth semantic
            # frame field explicitly through their program fingerprint.
            return tuple(
                sorted(
                    (
                        thread.pc,
                        self._stacks.key(thread.return_stack_id),
                        thread.container_depth,
                    )
                    for thread in configuration.threads
                )
            )
        return tuple(
            sorted(
                (
                    thread.pc,
                    self._stacks.key(thread.return_stack_id),
                    thread.container_depth,
                    self._choice_frames.key(thread.choice_stack_id),
                )
                for thread in configuration.threads
            )
        )

    @property
    def local_program_fingerprint(self) -> str:
        """Stable fingerprint of the complete immutable RTN semantics.

        The fingerprint intentionally excludes interned runtime
        configurations, persistent-stack IDs, and object identity.  It keeps
        link-time choice guards such as ``required`` so grammars with distinct
        accepting languages never share their full semantic identity.
        """

        return self._local_program_fingerprint

    @property
    def effect_projection_fingerprint(self) -> str:
        """Stable token-effect identity with required guards left unbound."""

        return self._effect_projection_fingerprint

    def local_token_effect_namespace(
        self,
        source_pc: int,
    ) -> tuple[str, int]:
        """Return a relocatable namespace when the source rule proves safe."""

        if (
            isinstance(source_pc, bool)
            or not isinstance(source_pc, int)
            or (
                source_pc != self._COMPLETE_PC
                and not 0 <= source_pc < len(self._byte_edges)
            )
        ):
            raise IndexError("source_pc is outside the schema PDA RTN")
        if source_pc == self._COMPLETE_PC:
            return self._effect_projection_fingerprint, source_pc
        component = self._relocatable_component(source_pc)
        if component is None:
            return self._effect_projection_fingerprint, source_pc
        fingerprint = component.fingerprint
        if source_pc in self._local_token_effect_compiler._closed_root_sources:
            fingerprint += ":map-closed-root-v1"
        return (
            fingerprint,
            component.local_id_by_raw_pc[source_pc],
        )

    def _relocate_local_token_effect(
        self,
        source_pc: int,
        effect: LocalTokenEffect,
    ) -> LocalTokenEffect:
        """Rewrite one full-program effect into its portable component IDs."""

        namespace = self.local_token_effect_namespace(source_pc)
        if namespace[0] == self._effect_projection_fingerprint:
            return effect
        if (
            effect.key.program_fingerprint != self._effect_projection_fingerprint
            or effect.key.source_pc != source_pc
        ):
            raise ValueError("cannot relocate an effect from another RTN/source PC")
        component = self._relocatable_component(source_pc)
        assert component is not None
        continuations: list[LocalTokenContinuation] = []
        for continuation in effect.continuations:
            target_local_id = component.local_id_by_raw_pc.get(continuation.target_pc)
            local_return_pcs = tuple(
                component.local_id_by_raw_pc.get(return_pc)
                for return_pc in continuation.local_return_pcs
            )
            if (
                target_local_id is None
                or any(return_pc is None for return_pc in local_return_pcs)
                or continuation.choice_ops
            ):
                raise RuntimeError(
                    "relocatable local component produced an external continuation"
                )
            continuations.append(
                replace(
                    continuation,
                    target_pc=target_local_id,
                    local_return_pcs=tuple(
                        int(return_pc) for return_pc in local_return_pcs
                    ),
                )
            )
        if any(residual.choice_ops for residual in effect.residuals):
            raise RuntimeError(
                "relocatable finite component produced a choice residual"
            )
        return LocalTokenEffect(
            key=LocalTokenEffectKey(
                namespace[0],
                namespace[1],
                effect.key.token_bytes,
            ),
            continuations=tuple(sorted(continuations)),
            residuals=effect.residuals,
        )

    def materialize_local_token_effect(
        self,
        source_pc: int,
        effect: LocalTokenEffect,
    ) -> LocalTokenEffect:
        """Map a portable component effect back to this parser's raw PCs."""

        if not isinstance(effect, LocalTokenEffect):
            raise TypeError("effect must be a LocalTokenEffect")
        if effect.key.program_fingerprint == self._effect_projection_fingerprint:
            if effect.key.source_pc != source_pc:
                raise ValueError("local token effect source_pc does not match thread")
            return effect
        cache_key = source_pc, effect
        cached = self._materialized_portable_effect_cache.get(cache_key)
        if cached is not None:
            return cached
        namespace = self.local_token_effect_namespace(source_pc)
        if (
            effect.key.program_fingerprint != namespace[0]
            or effect.key.source_pc != namespace[1]
        ):
            raise ValueError(
                "portable local token effect belongs to a different RTN "
                "program/component"
            )
        component = self._relocatable_component(source_pc)
        if component is None:
            raise ValueError("source PC has no relocatable component")
        continuations: list[LocalTokenContinuation] = []
        for continuation in effect.continuations:
            target_local_id = continuation.target_pc
            if not 0 <= target_local_id < len(component.raw_pcs):
                raise ValueError(
                    "portable continuation target is outside its component"
                )
            if continuation.choice_ops:
                raise ValueError("portable local component contains a choice effect")
            local_return_pcs: list[int] = []
            for return_local_id in continuation.local_return_pcs:
                if not 0 <= return_local_id < len(component.raw_pcs):
                    raise ValueError(
                        "portable continuation return is outside its component"
                    )
                local_return_pcs.append(component.raw_pcs[return_local_id])
            continuations.append(
                replace(
                    continuation,
                    target_pc=component.raw_pcs[target_local_id],
                    local_return_pcs=tuple(local_return_pcs),
                )
            )
        if any(residual.choice_ops for residual in effect.residuals):
            raise ValueError("portable finite component contains a choice residual")
        materialized = LocalTokenEffect(
            key=LocalTokenEffectKey(
                self._effect_projection_fingerprint,
                source_pc,
                effect.key.token_bytes,
            ),
            continuations=tuple(sorted(continuations)),
            residuals=effect.residuals,
        )
        self._materialized_portable_effect_cache[cache_key] = materialized
        return materialized

    @staticmethod
    def _coerce_token_bytes(
        data: bytes | bytearray | memoryview,
    ) -> bytes:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("data must be bytes-like")
        return bytes(data)

    def precompile_local_token_effect(
        self,
        source_pc: int,
        data: bytes | bytearray | memoryview,
    ) -> LocalTokenEffect:
        """Return the immutable local-PC effect for one decoder token.

        This cache is over the small RTN program counter and token bytes, not
        over expanded parser configurations.  Effects that need to pop the
        opaque incoming return stack carry an explicit residual; applying such
        an effect raises :class:`LocalTokenEffectRequiresExactReplay`.
        """

        piece = self._coerce_token_bytes(data)
        if (
            isinstance(source_pc, bool)
            or not isinstance(source_pc, int)
            or (
                source_pc != self._COMPLETE_PC
                and not 0 <= source_pc < len(self._byte_edges)
            )
        ):
            raise IndexError("source_pc is outside the schema PDA RTN")
        cache_key = (source_pc, piece)
        cached = self._local_token_effect_cache.get(cache_key)
        if cached is not None:
            return cached
        effect = self._local_token_effect_compiler.compile(source_pc, piece)
        self._local_token_effect_cache[cache_key] = effect
        return effect

    def iter_local_token_effects_lexicographic(
        self,
        source_pc: int,
        entries: Sequence[tuple[bytes, int]],
        lcp_lengths: Sequence[int],
        *,
        validated_index: DecodedVocabIndex | None = None,
    ) -> Iterator[LocalTokenEffect]:
        """Stream exact effects while sharing lexicographic token prefixes.

        ``entries`` must be ordered by ``(piece_bytes, token_id)`` and each
        packed LCP must exactly match the preceding piece.  Only one cursor
        path up to the maximum token length is retained; callers can intern
        each yielded semantic effect immediately instead of keeping a
        vocabulary-sized Python object table.  The optional
        ``validated_index`` is an immutable ``DecodedVocabIndex`` identity
        certificate: both exposed tables must be the exact objects supplied
        in ``entries``/``lcp_lengths``.  This lets the production precompiler
        avoid revalidating the same tokenizer-global LCP metadata once per
        live parser PC.  Arbitrary callers retain the strict validation path.
        """

        if len(entries) != len(lcp_lengths):
            raise ValueError("entries and lcp_lengths must have equal length")
        trusted = validated_index is not None
        if validated_index is not None:
            if not isinstance(validated_index, DecodedVocabIndex):
                raise TypeError("validated_index must be a DecodedVocabIndex")
            if (
                validated_index.entries is not entries
                or validated_index.lcp_lengths is not lcp_lengths
            ):
                raise ValueError(
                    "validated_index does not certify the supplied entry/LCP objects"
                )
        compiler = self._local_token_effect_compiler

        def generate() -> Iterator[LocalTokenEffect]:
            initial_state_id = compiler.start_trusted(source_pc)
            previous_piece: bytes | None = None
            path = [(initial_state_id, (), 0)]
            interned_effects: dict[tuple[Any, ...], LocalTokenEffect] = {}
            for entry_index, ((piece, token_id), packed_lcp) in enumerate(
                zip(entries, lcp_lengths, strict=True)
            ):
                lcp = int(packed_lcp)
                if not trusted:
                    self._validate_vocab_entry(
                        entry_index,
                        piece,
                        token_id,
                        lcp,
                        previous_piece,
                    )
                assert 0 <= lcp < len(path)
                path = path[: lcp + 1]
                state_id, residuals, bytes_consumed = path[-1]
                for byte in piece[lcp:]:
                    if (
                        not compiler.trusted_state_is_dead(
                            state_id,
                            residuals,
                        )
                        or bytes_consumed == 0
                    ):
                        state_id, residuals = compiler.advance_trusted_state(
                            state_id,
                            residuals,
                            bytes_consumed,
                            byte,
                            closed_root=source_pc in compiler._closed_root_sources,
                        )
                        bytes_consumed += 1
                    path.append((state_id, residuals, bytes_consumed))
                previous_piece = piece
                representative_piece = piece[:bytes_consumed]
                effect_signature = (
                    not piece,
                    state_id,
                    residuals,
                    piece if residuals else None,
                )
                effect = interned_effects.get(effect_signature)
                if effect is None:
                    effect = compiler.effect_trusted(
                        source_pc,
                        state_id,
                        residuals,
                        representative_piece,
                    )
                    interned_effects[effect_signature] = effect
                yield effect

        stream = generate()
        if (
            source_pc == self._COMPLETE_PC
            or self._relocatable_component(source_pc) is None
        ):
            return stream

        def relocate() -> Iterator[LocalTokenEffect]:
            relocated: dict[LocalTokenEffect, LocalTokenEffect] = {}
            for effect in stream:
                portable = relocated.get(effect)
                if portable is None:
                    portable = self._relocate_local_token_effect(source_pc, effect)
                    relocated[effect] = portable
                yield portable

        return relocate()

    @staticmethod
    def _validate_vocab_entry(
        index: int,
        piece: bytes,
        token_id: int,
        lcp: int,
        previous_piece: bytes | None,
    ) -> None:
        """Validate the unsupported raw-table entrypoint once per entry."""

        if not isinstance(piece, bytes):
            raise TypeError(f"entries[{index}].piece must be bytes")
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise TypeError(f"entries[{index}].token_id must be an integer")
        actual_lcp = 0
        if previous_piece is not None:
            if piece < previous_piece:
                raise ValueError("entries must be lexicographically ordered")
            limit = min(len(previous_piece), len(piece))
            while (
                actual_lcp < limit and previous_piece[actual_lcp] == piece[actual_lcp]
            ):
                actual_lcp += 1
        if lcp != actual_lcp:
            raise ValueError(
                f"lcp_lengths[{index}]={lcp} does not match the exact LCP {actual_lcp}"
            )

    def iter_local_token_effect_spans_lexicographic(
        self,
        source_pc: int,
        entries: Sequence[tuple[bytes, int]],
        lcp_lengths: Sequence[int],
        *,
        validated_index: DecodedVocabIndex,
    ) -> Iterator[tuple[int, int, LocalTokenEffect]]:
        """Stream exact effect spans from a certified vocabulary trie."""

        if not isinstance(validated_index, DecodedVocabIndex):
            raise TypeError("validated_index must be a DecodedVocabIndex")
        if (
            validated_index.entries is not entries
            or validated_index.lcp_lengths is not lcp_lengths
        ):
            raise ValueError(
                "validated_index does not certify the supplied entry/LCP objects"
            )

        compiler = self._local_token_effect_compiler
        prefix_subtree_offsets = validated_index.prefix_subtree_offsets
        prefix_subtree_ends = validated_index.prefix_subtree_ends

        def generate() -> Iterator[tuple[int, int, LocalTokenEffect]]:
            initial_state_id = compiler.start_trusted(source_pc)
            entry_index = 0
            previous_piece: bytes | None = None
            # Keep the reusable vocabulary-trie path in parallel arrays.  LCP
            # rewind then changes only a logical length; it does not copy a
            # list of rich tuples for every visited vocabulary entry.
            path_states = [initial_state_id]
            path_residuals = [()]
            path_bytes_consumed = [0]
            path_dead = [compiler.trusted_state_is_dead(initial_state_id, ())]
            path_length = 1
            # State IDs are interned across source PCs.  A per-projection dense
            # array would inherit the largest global ID even when this trie
            # reaches only a handful of states; retain the cheap integer key
            # without importing that sparsity.
            effects_by_state: dict[int, LocalTokenEffect] = {}
            empty_effect: LocalTokenEffect | None = None
            residual_effects: dict[tuple[Any, ...], LocalTokenEffect] = {}
            pending_start = 0
            pending_end = 0
            pending_effect: LocalTokenEffect | None = None
            while entry_index < len(entries):
                piece, _token_id = entries[entry_index]
                lcp = 0 if previous_piece is None else int(lcp_lengths[entry_index])
                assert 0 <= lcp < path_length
                path_length = lcp + 1
                state_id = path_states[lcp]
                residuals = path_residuals[lcp]
                bytes_consumed = path_bytes_consumed[lcp]
                state_is_dead = path_dead[lcp]
                collapse_end: int | None = None
                for offset in range(lcp, len(piece)):
                    if not state_is_dead or bytes_consumed == 0:
                        state_id, residuals = compiler.advance_trusted_state(
                            state_id,
                            residuals,
                            bytes_consumed,
                            piece[offset],
                            closed_root=source_pc in compiler._closed_root_sources,
                        )
                        bytes_consumed += 1
                        state_is_dead = compiler.trusted_state_is_dead(
                            state_id,
                            residuals,
                        )
                    if path_length == len(path_states):
                        path_states.append(state_id)
                        path_residuals.append(residuals)
                        path_bytes_consumed.append(bytes_consumed)
                        path_dead.append(state_is_dead)
                    else:
                        path_states[path_length] = state_id
                        path_residuals[path_length] = residuals
                        path_bytes_consumed[path_length] = bytes_consumed
                        path_dead[path_length] = state_is_dead
                    path_length += 1
                    if state_is_dead and bytes_consumed > 0:
                        collapse_end = int(
                            prefix_subtree_ends[
                                int(prefix_subtree_offsets[entry_index]) + offset
                            ]
                        )
                        break

                if residuals:
                    effect_signature = (not piece, state_id, residuals, piece)
                    effect = residual_effects.get(effect_signature)
                    if effect is None:
                        effect = compiler.effect_trusted(
                            source_pc,
                            state_id,
                            residuals,
                            piece[:bytes_consumed],
                        )
                        residual_effects[effect_signature] = effect
                elif not piece:
                    effect = empty_effect
                    if effect is None:
                        effect = compiler.effect_trusted(
                            source_pc,
                            state_id,
                            (),
                            b"",
                        )
                        empty_effect = effect
                else:
                    effect = effects_by_state.get(state_id)
                    if effect is None:
                        effect = compiler.effect_trusted(
                            source_pc,
                            state_id,
                            (),
                            piece[:bytes_consumed],
                        )
                        effects_by_state[state_id] = effect

                end = entry_index + 1 if collapse_end is None else collapse_end
                current_start = entry_index
                if collapse_end is None:
                    previous_piece = piece
                    entry_index += 1
                else:
                    previous_piece = None
                    path_length = 1
                    entry_index = collapse_end

                if pending_effect is effect and pending_end == current_start:
                    pending_end = end
                    continue
                if pending_effect is not None:
                    yield pending_start, pending_end, pending_effect
                pending_start = current_start
                pending_end = end
                pending_effect = effect
            if pending_effect is not None:
                yield pending_start, pending_end, pending_effect

        component = (
            None if source_pc == self._COMPLETE_PC
            else self._relocatable_component(source_pc)
        )
        native_spans = compile_local_effect_spans(
            compiler,
            source_pc,
            validated_index,
            packed=True,
            relocation=None if component is None else (
                self.local_token_effect_namespace(source_pc)[0], component.raw_pcs),
        )
        if native_spans is not None:
            return native_spans  # Native publishes directly in the requested namespace.
        stream = generate()
        if component is None:
            return stream

        def relocate_spans() -> Iterator[tuple[int, int, LocalTokenEffect]]:
            relocated: dict[LocalTokenEffect, LocalTokenEffect] = {}
            for start, end, effect in stream:
                portable = relocated.get(effect)
                if portable is None:
                    portable = self._relocate_local_token_effect(
                        source_pc,
                        effect,
                    )
                    relocated[effect] = portable
                yield start, end, portable

        return relocate_spans()

    def _local_effect_seeds(
        self,
        thread: SchemaPDAThread,
        effect: LocalTokenEffect,
    ) -> tuple[SchemaPDAThread, ...]:
        effect = self._validate_local_effect_context(thread, effect)
        if self._local_effect_has_viable_residual(thread, effect):
            raise LocalTokenEffectRequiresExactReplay(
                "local token effect requires exact byte replay after popping "
                "the incoming parent/base return stack"
            )

        seeds: set[SchemaPDAThread] = set()
        for continuation in effect.continuations:
            if thread.container_depth + continuation.minimum_prefix_container_delta < 0:
                continue
            choice_stack_id = self._choice_frames.apply_all(
                thread.choice_stack_id,
                continuation.choice_ops,
            )
            if choice_stack_id is None:
                continue
            stack_id = thread.return_stack_id
            for return_pc in continuation.local_return_pcs:
                stack_id = self._stacks.push(stack_id, return_pc)
            container_depth = thread.container_depth + continuation.net_container_delta
            if container_depth < 0:
                # The per-path minimum check above should make this
                # unreachable.  Keep the invariant fail-closed.
                continue
            seeds.add(
                SchemaPDAThread(
                    continuation.target_pc,
                    stack_id,
                    container_depth,
                    choice_stack_id,
                )
            )
        return tuple(sorted(seeds))

    def _validate_local_effect_context(
        self,
        thread: SchemaPDAThread,
        effect: LocalTokenEffect,
    ) -> LocalTokenEffect:
        effect = self.materialize_local_token_effect(thread.pc, effect)
        if thread.container_depth < 0:
            raise ValueError("thread container_depth must be non-negative")
        if thread.return_stack_id:
            # Validate that this is a stack owned by the current parser before
            # appending reusable local frames to it.
            self._stacks.node(thread.return_stack_id)
        if thread.choice_stack_id:
            self._choice_frames.node(thread.choice_stack_id)
        return effect

    def _local_effect_has_viable_residual(
        self,
        thread: SchemaPDAThread,
        effect: LocalTokenEffect,
    ) -> bool:
        return any(
            (thread.container_depth + residual.minimum_prefix_container_delta >= 0)
            and self._choice_frames.apply_all(
                thread.choice_stack_id,
                residual.choice_ops,
            )
            is not None
            for residual in effect.residuals
        )

    def local_token_effects_require_exact_replay(
        self,
        configuration_id: int,
        effects_by_source_pc: Mapping[int, LocalTokenEffect],
    ) -> bool:
        """Check residual viability against concrete stacks without replay.

        A static local effect may contain an opaque-pop residual that is
        impossible for this concrete container depth or guarded choice-frame
        state.  State/token precompilers may defer such effects to this method
        instead of classifying every syntactic residual as a vocabulary-wide
        replay.  A ``True`` result is authoritative and must trigger exact byte
        replay; ``False`` only says that no residual path is viable.
        """

        configuration = self.configuration(configuration_id)
        if not isinstance(effects_by_source_pc, Mapping):
            raise TypeError("effects_by_source_pc must be a mapping")
        expected_pcs = {thread.pc for thread in configuration.threads}
        supplied_pcs = set(effects_by_source_pc)
        if supplied_pcs != expected_pcs:
            missing = sorted(expected_pcs.difference(supplied_pcs))
            extra = sorted(supplied_pcs.difference(expected_pcs))
            raise ValueError(
                "effects_by_source_pc must cover exactly the configuration's "
                f"live PCs; missing={missing}, extra={extra}"
            )
        for thread in configuration.threads:
            effect = effects_by_source_pc[thread.pc]
            if not isinstance(effect, LocalTokenEffect):
                raise TypeError("effects_by_source_pc values must be LocalTokenEffect")
            effect = self._validate_local_effect_context(thread, effect)
            if self._local_effect_has_viable_residual(thread, effect):
                return True
        return False

    def transition_local_token_effects(
        self,
        configuration_id: int,
        effects_by_source_pc: Mapping[int, LocalTokenEffect],
    ) -> int | None:
        """Apply one interned compact effect signature per live local PC.

        The mapping normally comes from a vocabulary-wide packed signature
        artifact.  Different concrete threads sharing a PC reuse the same
        effect, while their persistent stacks and container depths are applied
        independently.  Context-dependent residuals still raise
        :class:`LocalTokenEffectRequiresExactReplay`; callers must replay the
        original token bytes through :meth:`transition_bytes`.
        """

        configuration = self.configuration(configuration_id)
        if not isinstance(effects_by_source_pc, Mapping):
            raise TypeError("effects_by_source_pc must be a mapping")
        expected_pcs = {thread.pc for thread in configuration.threads}
        supplied_pcs = set(effects_by_source_pc)
        if supplied_pcs != expected_pcs:
            missing = sorted(expected_pcs.difference(supplied_pcs))
            extra = sorted(supplied_pcs.difference(expected_pcs))
            raise ValueError(
                "effects_by_source_pc must cover exactly the configuration's "
                f"live PCs; missing={missing}, extra={extra}"
            )
        seeds: set[SchemaPDAThread] = set()
        for thread in configuration.threads:
            effect = effects_by_source_pc[thread.pc]
            if not isinstance(effect, LocalTokenEffect):
                raise TypeError("effects_by_source_pc values must be LocalTokenEffect")
            seeds.update(self._local_effect_seeds(thread, effect))
        closed = self._epsilon_close(tuple(sorted(seeds)))
        return self._intern(closed) if closed else None


__all__ = ["_LocalTokenEffectsMixin"]
