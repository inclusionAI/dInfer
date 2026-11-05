"""Request-owned constrained canvas operations over the shared compiler output.

The reusable runtime owns device services. Each request owns its current exact
context, reachable environments, block publication and solver storage. Frameworks
supply scores and normalized token tapes, and choose when to arm after forward.
"""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import torch

from dconstrain._core.errors import NoAcceptingPathError


class CanvasRuntime:
    """Reusable schema/device owner; permits one outstanding request."""

    def __init__(self, program, *, pad_token_id, horizon_capacity,
                 environment_capacity, device, timing=False, eos_token_ids=None,
                 semantic_loss=False, output_format="json", native_tool_names=()):
        self._program = program
        self._snapshot = program._native_planner_schema_snapshot
        self._device = torch.device(device)
        if self._device.type == "cuda" and self._device.index is None:
            self._device = torch.device("cuda", torch.cuda.current_device())
        self._timing = timing
        self._semantic_loss = semantic_loss
        self._output_format = output_format
        self._native_tool_names = tuple(native_tool_names)
        if self._device.type not in {"cpu", "cuda"}:
            raise ValueError("canvas runtime device must be cpu or cuda")
        if type(horizon_capacity) is not int or horizon_capacity <= 0:
            raise ValueError("horizon_capacity must be a positive integer")
        self._horizon_capacity = horizon_capacity
        self._pad_token_id = pad_token_id
        self._eos_token_ids = frozenset((pad_token_id,) if eos_token_ids is None else eos_token_ids)
        self._native = None
        self._request = None
        self._generation = 0
        self._closed = False
        if self._device.type == "cuda" and not semantic_loss:
            from dconstrain._core.native.packed_rows import create_native_planner_runtime

            with torch.cuda.device(self._device):
                self._native = create_native_planner_runtime(
                    program, horizon_capacity=horizon_capacity, ring_capacity=1,
                    extra_environment_capacity=environment_capacity,
                    membership_only=True,
                )

    def new_request(self):
        if self._closed:
            raise RuntimeError("Canvas runtime is closed")
        if self._request is not None:
            raise RuntimeError("Close the previous canvas request before starting another")
        self._generation += 1
        request = CanvasRequest(self, self._generation)
        self._request = request
        return request

    def close(self):
        if self._closed:
            return
        if self._request is not None:
            self._request.close()
        if self._native is not None:
            self._native.close()
        self._closed = True


class CanvasRequest:
    """Exact sequential canvas state, with implementation objects kept private.

    ``solve`` returns borrowed token storage: copy a witness before another solve
    if it must survive that solve. ``commit`` consumes a complete normalized tape,
    closes its block and returns whether the grammar reached its padding state.
    """

    def __init__(self, runtime, generation):
        self._runtime = runtime
        self._generation = generation
        self._block_index = 0
        self._closed = False
        self._block_open = False
        self._sampling_epoch = None
        self._complete = False
        self._semantic_history = b""
        self._registry_suffix = None
        coordinates = runtime._snapshot.protocol_coordinates()
        if coordinates is None:
            raise RuntimeError("Compiled schema has no protocol coordinates")
        self._start = (int(coordinates[0]), int(coordinates[1]), 0)
        self._padding = (int(coordinates[2]), int(coordinates[3]), 0)
        self._diagnostics = None
        self._ticket = self._workspace = None
        self._registry = self._compiler = self._executor = None
        if runtime._native is None:
            from dconstrain._core.native.schema_request import (
                NativeChoiceEnvironmentRegistry, NativeRuntimeCompiler,
            )

            self._registry = NativeChoiceEnvironmentRegistry(
                runtime._snapshot, guarded_eos=bool(getattr(runtime._program, "native_counter_proof", None)))
            self._compiler = NativeRuntimeCompiler(runtime._snapshot, self._registry)

    def prepare_block(self, horizon, require_complete):
        started = perf_counter()
        if self._closed or self._complete:
            raise RuntimeError("Canvas request is closed or complete")
        if self._block_open:
            raise RuntimeError("Commit the current canvas before preparing another")
        if type(horizon) is not int or not 0 < horizon <= self._runtime._horizon_capacity:
            raise ValueError("horizon exceeds the runtime capacity")
        if type(require_complete) is not bool:
            raise TypeError("require_complete must be bool")
        self._horizon = horizon
        self._require_complete = require_complete
        self._owner = (self, self._runtime._program, self._generation, self._block_index)
        self._sampling_epoch = object()
        self._armed = False
        self._solve_count = 0
        self._solve_spans = []
        self._diagnostics = None
        self._semantic_diagnostics = {}
        self._reserved_group_support = {}
        self._workspace = self._ticket = None
        self._map_reserved = None
        self._executor = None
        if self._runtime._native is not None:
            from dconstrain._core.native.packed_rows import PlannerDmaStatus

            native = self._runtime._native
            planner_ticket = native.planner.reserve_schema_ticket(
                request_identity=self._generation, generation=self._block_index + 1,
                start_core=self._start[0], start_continuation=self._start[1],
                start_environment=self._start[2], horizon=horizon,
                registry_suffix=self._registry_suffix,
                terminal_coordinate=self._padding if require_complete else None,
                require_semantic=False, require_sampling=False,
            )
            try:
                self._ticket = native.dma.stage(planner_ticket)
            except BaseException as error:
                # stage constructs the DMA owner; until it returns, this frame
                # still owns the unarmed raw reservation.
                for cleanup in (planner_ticket.cancel, planner_ticket.release):
                    try:
                        cleanup()
                    except BaseException as cleanup_error:
                        if hasattr(error, "add_note"):
                            error.add_note(f"Planner reservation cleanup failed: {cleanup_error!r}")
                raise
            try:
                if self._ticket.stage_for_serial() is not PlannerDmaStatus.STAGED:
                    raise RuntimeError("Native planner stage failed")
                self._bridge = self._ticket.native_boolean_bridge()
                self._tokens = torch.empty(horizon, device=self._runtime._device, dtype=torch.long)
                self._status = torch.empty((), device=self._runtime._device, dtype=torch.int32)
            except BaseException:
                native.retire(self._ticket)
                raise
        else:
            from dconstrain._core.protocols.kimi.parametric import ParametricKimiState
            from dconstrain._core.runtime.torch.symbolic.parametric_chain import ParametricKernelExecutor

            kernel = replace(
                self._runtime._program.base.materialize_horizon_view(
                    length=horizon, start_state=ParametricKimiState(*self._start[:2]),
                    start_environment_id=self._start[2], choice_environments=self._registry,
                ),
                native_schema_snapshot=self._runtime._snapshot,
            )
            self._executor = ParametricKernelExecutor(
                kernel, self._compiler, self._runtime._device,
                terminal_coordinates=(self._padding,) if require_complete else None,
                terminal_mode="complete" if require_complete else "productive",
                execution_plan="full" if self._runtime._semantic_loss else "viterbi",
            )
        self._prepare_seconds = perf_counter() - started
        self._block_open = True

    def _require_block(self):
        if self._closed or not self._block_open:
            raise RuntimeError("Canvas request has no active block")

    def arm(self):
        self._require_block()
        if self._armed:
            return
        if self._ticket is not None:
            from dconstrain._core.native.packed_rows import PlannerDmaStatus

            if self._ticket.arm_now() is not PlannerDmaStatus.ARMED:
                raise RuntimeError("Native planner arm failed")
        self._armed = True

    def solve(self, scores, reserved_token_ids=(), *, algorithm="map", generator=None,
              fixed_tokens=None, fixed_mask=None):
        self._require_block()
        if not self._armed:
            raise RuntimeError("Grammar consumer preceded model-forward overlap arm")
        if scores.device != self._runtime._device and not (
            self._runtime._device.type == "cuda" and self._runtime._device.index is None
            and scores.device == torch.device("cuda", torch.cuda.current_device())
        ):
            raise ValueError("scores and canvas runtime must share a device")
        if scores.shape[0] != self._horizon:
            raise ValueError("scores must contain one complete canvas")
        from dconstrain.algorithms import ALGORITHM_CATALOG

        if not isinstance(algorithm, str) or algorithm not in ALGORITHM_CATALOG:
            raise ValueError(f"unknown block algorithm: {algorithm!r}")
        if self._runtime._device.type not in ALGORITHM_CATALOG[algorithm].devices:
            raise NotImplementedError(
                f"{algorithm} is not implemented for {self._runtime._device.type} blocks"
            )
        if generator is not None:
            if not isinstance(generator, torch.Generator):
                raise TypeError("generator must be a torch.Generator or None")
            if algorithm == "posterior_sample" and generator.device != scores.device:
                raise ValueError("posterior generator and scores must share a device")
        reserved = () if reserved_token_ids is None else tuple(reserved_token_ids)
        if (len(reserved) > 3 or any(type(token) is not int or not 0 <= token < scores.shape[1]
                                     for token in reserved) or len(set(reserved)) != len(reserved)):
            raise ValueError("reserved_token_ids must contain at most three distinct in-vocabulary token IDs")
        reserved += (-1,) * (3 - len(reserved))
        scores = scores.contiguous()
        if self._executor is not None:
            if fixed_tokens is not None or fixed_mask is not None:
                from dconstrain.decoder import _condition_scores
                scores = _condition_scores(scores, fixed_tokens, fixed_mask)
            scores = scores.to(torch.float64 if scores.dtype == torch.float64 else torch.float32)
            if any(token >= 0 for token in reserved):
                scores = scores.clone()
                for token in reserved:
                    if token >= 0:
                        scores[:, token] = -torch.inf
            # The existing solver issues its log-score validation certificate.
            # With no controls, borrow the scores without another full scan/copy.
            self._solve_count += 1
            if algorithm == "posterior_sample":
                return self._sample_posterior(scores, generator)
            return self._executor.run_log_score_viterbi_chain(scores).viterbi_tokens
        previous_reserved = getattr(self, "_map_reserved", None)
        if previous_reserved is not None and reserved != previous_reserved:
            raise ValueError("reserved token IDs changed within a canvas")
        if self._workspace is not None:
            if scores.dtype != self._workspace.logits_dtype:
                # Per-call objectives may legitimately switch precision.
                # Keep the ticket, dictionary and output owner; only replace
                # dtype-bound score/DP storage after its consumers complete.
                torch.cuda.synchronize(self._runtime._device)
                self._workspace.release()
                self._workspace = None
        if self._workspace is None:
            from dconstrain._core.runtime.torch.symbolic.planner_viterbi import PlannerMapWorkspace
            from dconstrain._core.runtime.torch.symbolic.solver_plan import Confidence, solver_requirements

            self._workspace = PlannerMapWorkspace.prepare(
                owner=self._owner, bridge=self._bridge, logits=scores,
                tokens=self._tokens, status=self._status, reserved=reserved,
                requirements=replace(solver_requirements("block_viterbi"), confidence=Confidence.NONE),
            )
            if self._workspace is None:
                raise RuntimeError(f"Native Viterbi admission failed: {self._ticket.failure_diagnostics()}")
            self._map_reserved = reserved
        span = None
        if self._runtime._timing:
            span = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            span[0].record()
        fixed = ({"fixed_tokens": fixed_tokens, "fixed_mask": fixed_mask}
                 if fixed_tokens is not None or fixed_mask is not None else {})
        result, _, _ = self._workspace.run(
            owner=self._owner, logits=scores, tokens=self._tokens, status=self._status, **fixed,
        )
        if span is not None:
            span[1].record()
            self._solve_spans.append(span)
        self._solve_count += 1
        outcome = int(self._status.item())
        if outcome == -1:
            raise NoAcceptingPathError("parametric kernel has no finite Viterbi witness")
        if outcome == -3:
            raise ValueError("invalid Viterbi input or non-finite solver result")
        if outcome == 0:
            raise RuntimeError("parametric Viterbi backpointer is incomplete")
        if outcome != 1:
            raise RuntimeError(f"Native Viterbi failed with status {outcome}")
        return result.viterbi_tokens

    def _sample_posterior(self, scores, generator):
        from dconstrain._core.runtime.torch.symbolic.parametric_beta import (
            prepare_parametric_sampling,
        )
        from dconstrain._core.runtime.torch.symbolic.path_sampling import sample_parametric_path

        work = scores.to(torch.float64)
        if bool(torch.isnan(work).any()) or bool(torch.isposinf(work).any()):
            raise ValueError("log_scores must contain finite values or negative infinity")
        if bool(torch.isneginf(work).all(dim=1).any()):
            raise NoAcceptingPathError("a block row has no finite token score")
        self._full_sampling_executor()
        # The existing log-beta recurrence keeps legal tokens whose score is
        # far below an unrelated vocabulary maximum. The probability buffer is
        # only companion data for that existing sampling-context protocol.
        context = prepare_parametric_sampling(
            self._executor, work.softmax(dim=-1), log_probabilities=work, use_beta=True,
        )
        current = torch.zeros(work.shape[0], dtype=torch.long, device=work.device)
        return sample_parametric_path(
            self._executor, context, current_tokens=current, generator=generator,
        ).tokens

    def _partial_tape(self, tokens, holes, vocab_size, *, device_native=False):
        self._require_block()
        if not self._armed:
            raise RuntimeError("Grammar consumer preceded model-forward overlap arm")
        if torch.is_tensor(tokens):
            if tokens.ndim != 1 or tokens.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
                raise TypeError("native_tokens must be a one-dimensional integer tape")
            # The native Boolean consumer checks values in its existing
            # cooperative launch and returns errors with the scalar verdict.
            # Keep host mirrors for the legacy semantic/CPU consumers only.
            tokens = (tokens.detach().to(device=self._runtime._device, dtype=torch.long).contiguous()
                      if device_native and tokens.is_cuda else tokens.detach().cpu().tolist())
        else:
            tokens = list(tokens)
        if len(tokens) != self._horizon:
            raise ValueError("native tape must contain one complete canvas")
        if not torch.is_tensor(tokens) and any(
                type(token) is not int or not -1 <= token < vocab_size for token in tokens):
            raise ValueError("native tape contains an out-of-vocabulary token")
        holes = tuple(holes)
        if any(type(token) is not int or not 0 <= token < vocab_size for token in holes):
            raise ValueError("hole_token_ids must be in-vocabulary integer IDs")
        return tokens, frozenset((-1, *holes))

    @staticmethod
    def _semantic_reserved(reserved, vocab_size):
        reserved = tuple(reserved)
        if (len(reserved) > 3 or len(set(reserved)) != len(reserved)
                or any(type(token) is not int or not 0 <= token < vocab_size for token in reserved)):
            raise ValueError("reserved_token_ids must contain at most three distinct in-vocabulary IDs")
        return reserved

    def certify_partial(self, tokens, reserved_token_ids=(), *, hole_token_ids=(), vocab_size):
        """Two rolling Boolean rows; no witness, scores, or posterior recurrence."""
        from dconstrain._core.runtime.torch.symbolic.parametric_boolean import (
            _direct_group_support, _boolean_assignment_is_viable,
            unreserved_group_support, check_native_planner_partial_assignment,
        )

        started = perf_counter()
        tokens, holes = self._partial_tape(
            tokens, hole_token_ids, vocab_size, device_native=self._ticket is not None)
        reserved = self._semantic_reserved(reserved_token_ids, vocab_size)
        device_tape = torch.is_tensor(tokens)
        if device_tape:
            fixed = tokens
            wildcard = fixed == -1
            for token in holes - {-1}:
                wildcard.logical_or_(fixed == token)
        else:
            fixed = torch.tensor(tokens, dtype=torch.long, device=self._runtime._device)
            wildcard = torch.tensor([token in holes for token in tokens], dtype=torch.bool, device=fixed.device)
        with torch.no_grad():
            if self._ticket is not None:
                from bisect import bisect_left
                from dconstrain._core.native.packed_rows import PlannerDmaStatus

                # Controls already omitted at compilation cannot affect any
                # classifier row. Keep the common model path exclusion-free.
                ordinary = self._runtime._program.base.ordinary_token_ids
                special = self._runtime._program.reduction_base.special_token_ids_host
                def in_language_universe(token):
                    index = bisect_left(ordinary, token)
                    return token in special or (index < len(ordinary) and ordinary[index] == token)
                active_reserved = tuple(token for token in reserved if in_language_universe(token))
                status, proof = check_native_planner_partial_assignment(
                    self._bridge, fixed_tokens=fixed, wildcard_positions=wildcard,
                    reserved_token_ids=active_reserved,
                    **({"vocab_size": vocab_size} if device_tape else {}),
                )
                if status is not PlannerDmaStatus.CONSUMED or proof is None:
                    raise RuntimeError(f"Native planner Boolean failed with status {status.name}")
                viable, mode = proof.viable, "native_planner"
            else:
                reduction = self._executor.reduction
                if len(reduction.ordinary_label_keys) != reduction.ordinary_label_count:
                    # MAP plans intentionally omit host label keys. Project
                    # just the Boolean classifier columns on first use; keep
                    # the existing executor, weighted layout and cell owner.
                    from dconstrain._core.runtime.torch.symbolic.parametric_reduction import project_parametric_reduction_host_plan

                    boolean = project_parametric_reduction_host_plan(
                        self._executor.kernel, self._runtime._program.reduction_base,
                        execution_plan="boolean",
                    )
                    if (boolean.edge_label_ids_host != reduction.edge_label_ids_host
                            or boolean.ordinary_label_count != reduction.ordinary_label_count):
                        raise RuntimeError("Boolean projection changed the block label identity")
                    self._executor.reduction = replace(
                        reduction, ordinary_label_keys=boolean.ordinary_label_keys,
                    )
                groups = _direct_group_support(self._executor, fixed, wildcard, fixed_tokens_host=tuple(tokens))
                if reserved:
                    allowed = self._reserved_group_support.get(reserved)
                    if allowed is None:
                        allowed = unreserved_group_support(self._executor, reserved)
                        self._reserved_group_support[reserved] = allowed
                    groups &= allowed
                    for index, token in enumerate(tokens):
                        if token in reserved and token not in holes:
                            groups[index].zero_()
                viable, mode = _boolean_assignment_is_viable(self._executor, groups)
        self._semantic_diagnostics.update(
            semantic_boolean_count=self._semantic_diagnostics.get("semantic_boolean_count", 0) + 1,
            semantic_boolean_seconds=self._semantic_diagnostics.get("semantic_boolean_seconds", 0.0) + perf_counter() - started,
            semantic_boolean_last_viable=viable, semantic_boolean_mode=mode,
        )
        return viable

    def minimize_semantic_loss(self, scores, native_tokens, reserved_token_ids=(), *, hole_token_ids=()):
        from dconstrain.semantic import SemanticResult
        from dconstrain._api.semantic import semantic_prefix

        started = perf_counter()
        self._require_block()
        if not self._runtime._semantic_loss:
            raise ValueError("semantic operations require CompilerConfig(semantic_loss=True)")
        if scores.shape[0] != self._horizon:
            raise ValueError("scores must contain one complete canvas")
        if scores.device != self._executor.device:
            raise ValueError("scores must be on the decoder device")
        tokens, holes = self._partial_tape(native_tokens, hole_token_ids, scores.shape[1])
        reserved = self._semantic_reserved(reserved_token_ids, scores.shape[1])
        with torch.no_grad():
            work = scores.to(torch.float64 if scores.dtype == torch.float64 else torch.float32).contiguous()
            if reserved:
                work = work.clone()
                work[:, list(reserved)] = -torch.inf
            if bool(torch.isnan(work).any()) or bool(torch.isposinf(work).any()):
                raise ValueError("log_scores must contain finite values or negative infinity")
            prefix = semantic_prefix(self, tokens, holes)
            prefix_finished = perf_counter()
            span = None
            if self._runtime._timing and work.is_cuda:
                span = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                span[0].record()
            chain = self._executor.run_single_pass_semantic_loss_log_score_viterbi_chain(
                work, semantic_commitments=prefix.events, semantic_value_spans=prefix.value_spans,
                semantic_prefix_tokens=tuple(tokens[:prefix.consumed_positions]),
                native_branch_witness=not prefix.value_spans,
            )
            if span is not None:
                span[1].record()
                self._solve_spans.append(span)
            if chain.semantic_loss_fallback:
                raise RuntimeError("semantic atom mapping was incomplete; refusing an ordinary MAP fallback")
            output = chain.viterbi_tokens.clone()
        self._solve_count += 1
        diagnostics = {
            "algorithm": "semantic_loss_local", "objective": "min_subtree_cut_then_max_log_score",
            "computed_alpha": False, "computed_beta": False, "computed_marginals": False,
            "witness_pass_count": chain.semantic_loss_viterbi_pass_count,
            "semantic_branch_atoms": len(prefix.events), "semantic_scalar_atoms": len(prefix.value_spans),
            "prefix_consumed_positions": prefix.consumed_positions, "prefix_stopped_reason": prefix.stopped_reason,
            "semantic_prefix_seconds": prefix_finished - started,
            "semantic_witness_seconds": perf_counter() - prefix_finished,
            "semantic_runtime_path": "host_prefix_device_single_pass",
        }
        for name in ("semantic_prefix_seconds", "semantic_witness_seconds"):
            total = name.replace("_seconds", "_total_seconds")
            self._semantic_diagnostics[total] = self._semantic_diagnostics.get(total, 0.0) + diagnostics[name]
        self._semantic_diagnostics.update(diagnostics)
        return SemanticResult(output, chain.semantic_loss_minimum,
            chain.semantic_loss_requested_atom_count, chain.semantic_loss_mapped_atom_count,
            False, dict(diagnostics))

    def _full_sampling_executor(self):
        from dconstrain._core.runtime.torch.symbolic.parametric_chain import ParametricKernelExecutor

        if self._executor.execution_plan != "full":
            source = self._executor
            # Upgrade the one request executor only after successful admission.
            # Core/terminal/application geometry and the native registry stay
            # shared; only missing token-membership views are prepared.
            self._executor = ParametricKernelExecutor(
                source.kernel, self._compiler, source.device,
                terminal_coordinates=source.terminal_coordinates,
                terminal_mode=source.terminal_mode,
                semiring_runtime=source.semiring_runtime, execution_plan="full",
                shared_geometry_executor=source,
            )
        return self._executor

    def prepare_sampling(self, scores, reserved_token_ids=(), *, use_beta=True):
        self._require_block()
        if not self._armed:
            raise RuntimeError("Grammar consumer preceded model-forward overlap arm")
        if type(use_beta) is not bool:
            raise TypeError("use_beta must be bool")
        if self._runtime._device.type != "cpu":
            raise NotImplementedError("sampling primitives are implemented only for cpu blocks")
        if scores.device != self._runtime._device:
            raise ValueError("scores and canvas runtime must share a device")
        if scores.shape[0] != self._horizon:
            raise ValueError("scores must contain one complete canvas")
        reserved = () if reserved_token_ids is None else tuple(reserved_token_ids)
        if (len(reserved) > 3 or any(type(token) is not int or not 0 <= token < scores.shape[1]
                                     for token in reserved) or len(set(reserved)) != len(reserved)):
            raise ValueError("reserved_token_ids must contain at most three distinct in-vocabulary token IDs")
        from dconstrain.sampling import SamplingProblem
        from dconstrain._core.runtime.torch.symbolic.parametric_beta import (
            _terminal_viability, prepare_parametric_sampling,
        )
        from dconstrain._core.runtime.torch.symbolic.parametric_reduction import reduce_parametric_log_labels

        with torch.inference_mode(False), torch.no_grad():
            # A public plan survives caller buffer reuse and subsequent solves.
            work = scores.detach().to(dtype=torch.float64, copy=True)
            for token in reserved:
                work[:, token] = -torch.inf
            if bool(torch.isnan(work).any()) or bool(torch.isposinf(work).any()):
                raise ValueError("log_scores must contain finite values or negative infinity")
            if bool(torch.isneginf(work).all(dim=1).any()):
                raise NoAcceptingPathError("a block row has no finite token score")
            self._solve_count += 1
            executor = self._full_sampling_executor()
            if use_beta:
                context = prepare_parametric_sampling(
                    executor, work.softmax(dim=-1), log_probabilities=work, use_beta=True,
                )
                labels, beta, viability = context.label_log_sums, context.log_beta, None
            else:
                labels = reduce_parametric_log_labels(executor.reduction, work)
                # Boolean suffix support depends on finite log mass, not on
                # probability-domain exponentiation that can underflow to zero.
                viability = _terminal_viability(
                    executor, work, torch.isfinite(labels).to(dtype=torch.float64),
                )
                beta = None
            return SamplingProblem(self, work, labels, beta, viability)

    def _replay(self, token_ids):
        self._require_block()
        tokens = token_ids.detach().cpu().tolist() if torch.is_tensor(token_ids) else list(token_ids)
        if len(tokens) != self._horizon:
            return None
        if any(type(token) is not int for token in tokens):
            raise TypeError("token tape must contain integer IDs")
        if self._ticket is not None:
            return self._ticket.replay(
                tokens, padding_coordinate=self._padding[:2], pad_token_id=self._runtime._pad_token_id,
            )
        from dconstrain._core.protocols.kimi.parametric import ParametricKimiState

        # Schema-request replay takes one EOS control. The planner instead
        # recognizes the compiled EOS token classes; normalize only that first
        # control here and retain its strict canonical-padding suffix rule.
        for position, token in enumerate(tokens):
            if token in self._runtime._eos_token_ids:
                tokens[position] = self._runtime._pad_token_id
                break
        state = self._registry.replay(
            tokens, start=ParametricKimiState(*self._start[:2]), environment=self._start[2],
            pad_token_id=self._runtime._pad_token_id, eos_token_id=self._runtime._pad_token_id,
            final_block=self._require_complete,
        )
        return None if state is None else (*state[:3], bool(state[4]))

    def accepts(self, token_ids):
        state = self._replay(token_ids)
        return state is not None and (not self._require_complete or state[3])

    def commit(self, token_ids):
        state = self._replay(token_ids)
        if state is None or (self._require_complete and not state[3]):
            raise ValueError("Committed canvas has no grammar continuation")
        suffix = self._registry_suffix
        if not state[3] and self._ticket is not None:
            topology = self._ticket.topology_result()
            suffix = tuple(getattr(topology, key) for key in
                           ("appended_specs", "appended_masks", "appended_parents", "appended_depths"))
        if self._runtime._native is not None or self._runtime._device.type == "cuda":
            # Preserve collect-before-retirement and its existing device fence.
            torch.cuda.synchronize(self._runtime._device)
        diagnostics = self.diagnostics()
        diagnostics["end_coordinate"] = list(state)
        history = self._semantic_history
        if self._runtime._semantic_loss:
            tokens = token_ids.detach().cpu().tolist() if torch.is_tensor(token_ids) else list(token_ids)
            pieces = []
            for token in tokens:
                if token in self._runtime._eos_token_ids:
                    break
                pieces.append(self._runtime._program._service_vocabulary.piece_bytes(token))
            history += b"".join(pieces)
        self._close_block()
        self._semantic_history = history
        self._start = tuple(map(int, state[:3]))
        self._registry_suffix = suffix
        self._complete = bool(state[3])
        self._diagnostics = diagnostics
        self._block_index += 1
        return self._complete

    def diagnostics(self):
        if self._diagnostics is not None:
            return dict(self._diagnostics)
        self._require_block()
        result = {
            "solve_count": self._solve_count,
            "block_prepare_seconds": self._prepare_seconds,
            "requested_cpu_threads": getattr(self._runtime._program, "requested_cpu_threads", None),
        }
        result.update(self._semantic_diagnostics)
        if self._runtime._timing:
            result.update(solve_gpu_count=len(self._solve_spans),
                          solve_gpu_ms=sum(start.elapsed_time(end) for start, end in self._solve_spans))
        if self._ticket is not None:
            statuses = self._ticket.failure_diagnostics()
            # The shared native pool is fixed at first service admission and
            # may run inline. Config/env values are not observed worker counts.
            import os
            planner_info = self._runtime._native.planner.info

            result.update(planner_worker_seconds=statuses["planner"]["worker_nanoseconds"] / 1e9,
                          warm_compile_scope="native_planner_worker",
                          dma_slot_bytes=self._runtime._native.dma.info["slot_bytes"],
                          native_planner_threads_upper_bound=planner_info.get("parallel_threads_upper_bound", 4),
                          native_planner_team_width=planner_info.get("parallel_team_width"),
                          native_planner_threads_environment=os.environ.get("FA_DECODE_PLANNER_CPU_THREADS"))
            result.update(warm_compile_cpu_ms=statuses["planner"]["worker_nanoseconds"] / 1e6,
                          **statuses)
        else:
            result.update(warm_compile_cpu_ms=self._prepare_seconds * 1000 if self._runtime._semantic_loss else 0.0,
                          planner_worker_seconds=None,
                          warm_compile_scope="block_prepare" if self._runtime._semantic_loss else "not_measured",
                          device=str(self._runtime._device))
        return result

    def _close_block(self):
        if not self._block_open:
            return
        if self._runtime._native is not None:
            torch.cuda.synchronize(self._runtime._device)
            if self._workspace is not None:
                self._workspace.release()
            self._runtime._native.retire(self._ticket)
        elif self._runtime._device.type == "cuda":
            # Generic semantic geometry and Boolean capture buffers belong to
            # this block; fence the calling stream before releasing its owner.
            torch.cuda.current_stream(self._runtime._device).synchronize()
        self._workspace = self._ticket = self._executor = None
        self._bridge = self._tokens = self._status = None
        self._owner = None
        self._sampling_epoch = None
        self._reserved_group_support.clear()
        self._block_open = False

    def close(self):
        if self._closed:
            return
        self._close_block()
        self._registry = self._compiler = self._owner = None
        runtime = self._runtime
        self._runtime = None
        self._closed = True
        if runtime._request is self:
            runtime._request = None
