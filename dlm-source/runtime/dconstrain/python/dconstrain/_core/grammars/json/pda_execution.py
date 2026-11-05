"""JSON PDA execution responsibility mixin."""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Sequence

from .pda_types import SchemaPDAConfiguration, SchemaPDAThread
from .preflight import SchemaPDACompileError


class _PDAExecutionMixin:
    def _compute_min_bytes_to_return(self) -> tuple[int | None, ...]:
        """Compute a conservative-exact shortest return distance per RTN PC.

        The reverse worklist solves the same monotone min-plus equations as a
        repeated whole-graph scan: epsilon/choice edges cost zero, byte edges
        cost one, and a call costs the sum of its callee and continuation.
        Updating only predecessors of a distance that actually improved keeps
        fixed-order schema compilation close to linear in RTN size while
        retaining exact recursive-call semantics.  ``None`` means no finite
        return is known and lets epsilon closure discard dead recursive threads
        before they inflate parser configurations.
        """

        count = len(self._byte_edges)
        distance: list[int | None] = [None] * count
        reverse_unary: list[list[tuple[int, int]]] = [[] for _ in range(count)]
        call_edges: list[tuple[int, int, int]] = []
        reverse_calls: list[list[int]] = [[] for _ in range(count)]
        for source in range(count):
            for target in self._epsilon_edges[source]:
                reverse_unary[target].append((source, 0))
            for target, _op in self._choice_edges[source]:
                reverse_unary[target].append((source, 0))
            for targets in self._byte_edges[source].values():
                for target, _container_delta in targets:
                    reverse_unary[target].append((source, 1))
            for callee_start, return_pc in self._call_edges[source]:
                call_id = len(call_edges)
                call_edges.append((source, callee_start, return_pc))
                reverse_calls[callee_start].append(call_id)
                if return_pc != callee_start:
                    reverse_calls[return_pc].append(call_id)

        queue = deque()

        def relax(source: int, candidate: int) -> None:
            known = distance[source]
            if known is None or candidate < known:
                distance[source] = candidate
                queue.append(source)

        for accept in self._rule_accepts:
            relax(accept, 0)
        while queue:
            target = queue.popleft()
            target_distance = distance[target]
            assert target_distance is not None
            for source, edge_cost in reverse_unary[target]:
                relax(source, target_distance + edge_cost)
            for call_id in reverse_calls[target]:
                source, callee_start, return_pc = call_edges[call_id]
                callee_distance = distance[callee_start]
                return_distance = distance[return_pc]
                if callee_distance is not None and return_distance is not None:
                    relax(source, callee_distance + return_distance)
        return tuple(distance)

    def _thread_minimum_bytes(self, thread: SchemaPDAThread) -> int | None:
        if self._choice_member_minimums:
            return self._guarded_thread_minimum_bytes(thread)
        return self._thread_static_minimum_bytes(thread)

    def _thread_static_minimum_bytes(
        self,
        thread: SchemaPDAThread,
    ) -> int | None:
        """Context-free lower bound used only for closure dead-code pruning."""

        if thread.pc == self._COMPLETE_PC:
            return 0
        distance = self._min_bytes_to_return[thread.pc]
        if distance is None:
            return None
        stack_id = thread.return_stack_id
        while stack_id:
            node = self._stacks.node(stack_id)
            continuation = self._min_bytes_to_return[node.return_pc]
            if continuation is None:
                return None
            distance += continuation
            stack_id = node.parent_id
        return distance

    def _guarded_thread_minimum_bytes(
        self,
        thread: SchemaPDAThread,
    ) -> int | None:
        """Return the exact shortest suffix with dynamic choice guards.

        A fully parameterized RTN deliberately exposes the same close/select
        arcs for every seen mask.  The old context-free fixpoint remains a
        valid productivity lower bound, but it can no longer be the public
        exact minimum.  This uniform-cost search executes the small immutable
        RTN together with the concrete persistent return/choice stacks.  It
        explores grammar paths, not decoder tokens or vocabulary entries, and
        is memoized per canonical thread.
        """

        cached = self._guarded_thread_minimum_cache.get(thread)
        if cached is not None or thread in self._guarded_thread_minimum_cache:
            return cached

        queue: list[tuple[int, int, int, int, SchemaPDAThread]] = []
        serial = 0
        initial_lower_bound = self._guarded_thread_lower_bound(thread)
        if initial_lower_bound is None:
            self._guarded_thread_minimum_cache[thread] = None
            return None
        heapq.heappush(
            queue,
            (initial_lower_bound, 0, serial, 0, thread),
        )
        best: dict[SchemaPDAThread, int] = {thread: 0}
        visited = 0
        while queue:
            (
                _priority,
                _negative_distance,
                _serial,
                distance,
                current,
            ) = heapq.heappop(queue)
            if best.get(current) != distance:
                continue
            visited += 1
            if visited > self._max_epsilon_threads:
                raise SchemaPDACompileError(
                    "guarded minimum-completion search exceeded "
                    "max_epsilon_threads="
                    f"{self._max_epsilon_threads}"
                )
            if current.pc == self._COMPLETE_PC:
                self._guarded_thread_minimum_cache[thread] = distance
                return distance
            if self._min_bytes_to_return[current.pc] is None:
                continue

            successors: dict[SchemaPDAThread, int] = {}

            def add_successor(
                successor: SchemaPDAThread,
                edge_cost: int,
                successors: dict[SchemaPDAThread, int] = successors,
            ) -> None:
                previous = successors.get(successor)
                if previous is None or edge_cost < previous:
                    successors[successor] = edge_cost

            for target in self._epsilon_edges[current.pc]:
                add_successor(
                    SchemaPDAThread(
                        target,
                        current.return_stack_id,
                        current.container_depth,
                        current.choice_stack_id,
                    ),
                    0,
                )
            for callee_start, return_pc in self._call_edges[current.pc]:
                add_successor(
                    SchemaPDAThread(
                        callee_start,
                        self._stacks.push(
                            current.return_stack_id,
                            return_pc,
                        ),
                        current.container_depth,
                        current.choice_stack_id,
                    ),
                    0,
                )
            for target, op in self._choice_edges[current.pc]:
                choice_stack_id = self._choice_frames.apply(
                    current.choice_stack_id,
                    op,
                )
                if choice_stack_id is None:
                    continue
                add_successor(
                    SchemaPDAThread(
                        target,
                        current.return_stack_id,
                        current.container_depth,
                        choice_stack_id,
                    ),
                    0,
                )
            if current.pc in self._rule_accepts:
                if current.return_stack_id == 0:
                    if current.container_depth == 0 and current.choice_stack_id == 0:
                        add_successor(
                            SchemaPDAThread(
                                self._COMPLETE_PC,
                                0,
                                0,
                            ),
                            0,
                        )
                else:
                    node = self._stacks.node(current.return_stack_id)
                    add_successor(
                        SchemaPDAThread(
                            node.return_pc,
                            node.parent_id,
                            current.container_depth,
                            current.choice_stack_id,
                        ),
                        0,
                    )
            for targets in self._byte_edges[current.pc].values():
                for target, container_delta in targets:
                    depth = current.container_depth + container_delta
                    if depth < 0:
                        continue
                    add_successor(
                        SchemaPDAThread(
                            target,
                            current.return_stack_id,
                            depth,
                            current.choice_stack_id,
                        ),
                        1,
                    )

            for successor, edge_cost in successors.items():
                candidate = distance + edge_cost
                previous = best.get(successor)
                if previous is not None and previous <= candidate:
                    continue
                lower_bound = self._guarded_thread_lower_bound(successor)
                if lower_bound is None:
                    continue
                best[successor] = candidate
                serial += 1
                heapq.heappush(
                    queue,
                    (
                        candidate + lower_bound,
                        -candidate,
                        serial,
                        candidate,
                        successor,
                    ),
                )

        self._guarded_thread_minimum_cache[thread] = None
        return None

    def _guarded_thread_lower_bound(
        self,
        thread: SchemaPDAThread,
    ) -> int | None:
        """Admissible A* lower bound including missing required members."""

        if thread.pc == self._COMPLETE_PC:
            return 0
        distance = self._min_bytes_to_return[thread.pc]
        if distance is None:
            return None
        return_stack_id = thread.return_stack_id
        while return_stack_id:
            return_node = self._stacks.node(return_stack_id)
            continuation = self._min_bytes_to_return[return_node.return_pc]
            if continuation is None:
                return None
            distance += continuation
            return_stack_id = return_node.parent_id

        choice_stack_id = thread.choice_stack_id
        while choice_stack_id:
            choice_node = self._choice_frames.node(choice_stack_id)
            member_minimums = self._choice_member_minimums.get(choice_node.spec_id)
            if member_minimums is not None:
                spec = self._choice_specs[choice_node.spec_id]
                missing = spec.required_mask & ~choice_node.seen_mask
                missing_count = missing.bit_count()
                while missing:
                    low = missing & -missing
                    field_index = low.bit_length() - 1
                    # The context-free lower bound already accounts for a
                    # close delimiter.  Every additional required member
                    # needs its own bytes and, after a prior member, a comma.
                    minimum = member_minimums[field_index]
                    if minimum is None:
                        return None
                    distance += minimum + 1
                    missing ^= low
                if missing_count and choice_node.seen_mask == 0:
                    # The first object member has no leading comma.
                    distance -= 1
            choice_stack_id = choice_node.parent_id
        return distance

    def _epsilon_close(
        self, seeds: Sequence[SchemaPDAThread]
    ) -> tuple[SchemaPDAThread, ...]:
        """Resolve local epsilon edges, calls, and returns to byte-ready threads.

        Calls push hash-consed return stacks.  Reaching a rule accept pops one
        frame; accepting the root with depth zero creates the synthetic complete
        thread.  ``visited`` is over the full thread triple, so the closure is
        finite whenever recursive epsilon calls are guarded by a consuming path;
        the explicit thread limit catches malformed unguarded recursion.
        """

        queue = deque(seeds)
        visited: set[SchemaPDAThread] = set()
        ready: set[SchemaPDAThread] = set()
        while queue:
            thread = queue.popleft()
            if thread in visited:
                continue
            visited.add(thread)
            if len(visited) > self._max_epsilon_threads:
                raise SchemaPDACompileError(
                    "schema PDA epsilon closure exceeded max_epsilon_threads="
                    f"{self._max_epsilon_threads}; an unguarded recursive "
                    "call is likely"
                )
            # Epsilon closure only needs a one-way dead-code test.  Dynamic
            # choice guards are applied below; invoking the exact guarded A*
            # query for every transient epsilon thread would put shortest-
            # suffix work back on the token-transition hot path.
            if self._thread_static_minimum_bytes(thread) is None:
                continue
            if thread.pc == self._COMPLETE_PC:
                ready.add(thread)
                continue

            for target in self._epsilon_edges[thread.pc]:
                queue.append(
                    SchemaPDAThread(
                        target,
                        thread.return_stack_id,
                        thread.container_depth,
                        thread.choice_stack_id,
                    )
                )
            for callee_start, return_pc in self._call_edges[thread.pc]:
                stack_id = self._stacks.push(thread.return_stack_id, return_pc)
                queue.append(
                    SchemaPDAThread(
                        callee_start,
                        stack_id,
                        thread.container_depth,
                        thread.choice_stack_id,
                    )
                )
            for target, op in self._choice_edges[thread.pc]:
                choice_stack_id = self._choice_frames.apply(
                    thread.choice_stack_id,
                    op,
                )
                if choice_stack_id is None:
                    continue
                queue.append(
                    SchemaPDAThread(
                        target,
                        thread.return_stack_id,
                        thread.container_depth,
                        choice_stack_id,
                    )
                )
            if thread.pc in self._rule_accepts:
                if thread.return_stack_id == 0:
                    if thread.container_depth == 0 and thread.choice_stack_id == 0:
                        queue.append(SchemaPDAThread(self._COMPLETE_PC, 0, 0))
                else:
                    node = self._stacks.node(thread.return_stack_id)
                    queue.append(
                        SchemaPDAThread(
                            node.return_pc,
                            node.parent_id,
                            thread.container_depth,
                            thread.choice_stack_id,
                        )
                    )
            if self._byte_edges[thread.pc]:
                ready.add(thread)
        return tuple(sorted(ready))

    def _intern(self, threads: tuple[SchemaPDAThread, ...]) -> int:
        cached = self._configuration_ids.get(threads)
        if cached is not None:
            return cached
        configuration_id = len(self._configurations)
        self._configuration_ids[threads] = configuration_id
        self._configurations.append(SchemaPDAConfiguration(threads))
        return configuration_id

    def transition_byte(self, configuration_id: int, byte: int) -> int | None:
        self.configuration(configuration_id)
        if isinstance(byte, bool) or not isinstance(byte, int) or not 0 <= byte <= 255:
            raise ValueError("byte must be an integer in [0, 255]")
        cache_key = (configuration_id, byte)
        if cache_key in self._transition_cache:
            return self._transition_cache[cache_key]
        # Container deltas are attached to the exact structural delimiter byte,
        # so token boundaries may split anywhere without losing depth.
        seeds: list[SchemaPDAThread] = []
        for thread in self._configurations[configuration_id].threads:
            if thread.pc == self._COMPLETE_PC:
                continue
            for target, container_delta in self._byte_edges[thread.pc].get(byte, ()):
                container_depth = thread.container_depth + container_delta
                if container_depth < 0:
                    continue
                seeds.append(
                    SchemaPDAThread(
                        target,
                        thread.return_stack_id,
                        container_depth,
                        thread.choice_stack_id,
                    )
                )
        closed = self._epsilon_close(seeds)
        target_id = self._intern(closed) if closed else None
        self._transition_cache[cache_key] = target_id
        return target_id

    def transition_bytes(
        self,
        configuration_id: int,
        data: bytes | bytearray | memoryview,
    ) -> int | None:
        piece = self._coerce_token_bytes(data)
        if not piece:
            self.configuration(configuration_id)
            return configuration_id
        current: int | None = configuration_id
        for byte in piece:
            assert current is not None
            current = self.transition_byte(current, byte)
            if current is None:
                break
        return current

    def is_complete(self, configuration_id: int) -> bool:
        complete = SchemaPDAThread(self._COMPLETE_PC, 0, 0)
        return complete in self.configuration(configuration_id).threads

    def is_productive(self, configuration_id: int) -> bool:
        # Keep the generic productivity contract independent of the optional
        # block-local completion-budget query. Full-window and factor-null
        # builders rely on this method but must not consult the optional API.
        return any(
            self._thread_minimum_bytes(thread) is not None
            for thread in self.configuration(configuration_id).threads
        )

    def minimum_completion_bytes(self, configuration_id: int) -> int | None:
        if configuration_id in self._minimum_completion_bytes_cache:
            return self._minimum_completion_bytes_cache[configuration_id]
        distances = [
            distance
            for thread in self.configuration(configuration_id).threads
            if (distance := self._thread_minimum_bytes(thread)) is not None
        ]
        result = min(distances) if distances else None
        self._minimum_completion_bytes_cache[configuration_id] = result
        return result

    def accepts(self, data: bytes | bytearray | memoryview) -> bool:
        target = self.transition_bytes(self.start_configuration(), data)
        return target is not None and self.is_complete(target)

    @property
    def num_rtn_states(self) -> int:
        """Number of immutable RTN program counters."""

        return len(self._byte_edges)


__all__ = ["_PDAExecutionMixin"]
