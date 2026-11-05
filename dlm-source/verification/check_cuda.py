"""CUDA regression with exhaustive tiny-language oracles and real DMA owners.

Run unchanged against baseline and candidate LIBRARIES.json in separate
processes. No model, tokenizer, JIT build, timing or global RNG is involved.
"""

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tensor(values, dtype=torch.int64):
    return torch.tensor(values, dtype=dtype, device="cuda")


def check_csr(module):
    records = []
    for h, semantic in itertools.product((1, 4, 8), (False, True)):
        cells = 2
        scores = torch.empty((h + 1, cells), dtype=torch.float64, device="cuda")
        back = [torch.empty_like(scores, dtype=torch.int64) for _ in range(2)]
        rank = torch.empty(cells, dtype=torch.int64, device="cuda")
        weights = torch.empty((h, 4), dtype=torch.float64, device="cuda")
        tokens = tensor([[2, 3, 2, 3]] * h)
        terminal, valid = tensor([True, True], torch.bool), tensor(True, torch.bool)
        status = tensor(0, torch.int32)
        output = torch.empty(h, dtype=torch.int64, device="cuda")
        # CSR is target-major; groups retain source/alternative identity.
        args = [
            scores,
            *back,
            rank,
            weights,
            tokens,
            tensor([0, 1, 0, 1], torch.int32),
            tensor([0, 0, 1, 1], torch.int32),
            tensor([0, 2, 1, 3], torch.int32),
            4,
            tensor([0, 2, 4], torch.int32),
            terminal,
            valid,
            status,
            output,
            0,
        ]
        minimum = tensor(-1, torch.int32)
        if semantic:
            args += [
                tensor([0] * h),
                tensor(list(range(h + 1))),
                tensor([[0, p % 2, 1] for p in range(h)]),
                tensor([[0, 0, 1], [0, 0, 1], [1, 0, 1], [1, 0, 1]]),
                tensor([0, 1, 2, 3, 4]),
                tensor([[0, 0], [0, 1], [0, 0], [0, 1]]),
                torch.empty((2, cells), dtype=torch.int32, device="cuda"),
                minimum,
            ]
        run = (
            module.run_persistent_semantic_viterbi_fused_csr
            if semantic
            else module.run_persistent_log_viterbi_fused_csr
        )

        def check(mode):
            if mode in ("invalid", "infinity"):
                assert status.item() == -3, (mode, status.item())
            elif mode == "dead":
                assert status.item() == -1
            else:
                # Enumerate the language, independently of the native recurrence.
                values = weights.cpu().tolist()
                candidates = []
                for word in itertools.product((0, 1), repeat=h):
                    state, loss, value = 0, 0, 0.0
                    for p, alternative in enumerate(word):
                        value += values[p][2 * state + alternative]
                        loss += int(semantic and state == 0 and alternative != p % 2)
                        state = alternative
                    candidates.append((loss, -value, tuple(t + 2 for t in word)))
                expected = min(candidates)
                assert status.item() == 1
                assert tuple(output.tolist()) == expected[2], (h, semantic, mode, output, expected)
                if semantic:
                    assert minimum.item() == expected[0]
            records.append(
                dict(
                    kind="csr",
                    horizon=h,
                    semantic=semantic,
                    mode=mode,
                    status=status.item(),
                    tokens=output.tolist(),
                )
            )

        for mode in ("binary", "ties", "dead", "invalid", "infinity"):
            weights.copy_(
                tensor([[(p * 7 + g * 11) % 17 / 16 - 1 for g in range(4)] for p in range(h)], torch.float64)
            )
            valid.fill_(mode != "invalid")
            if mode == "ties":
                weights.zero_()
            elif mode == "dead":
                weights.fill_(-torch.inf)
            elif mode == "infinity":
                weights.fill_(torch.inf)
            run(*args)
            check(mode)
        valid.fill_(True)
        weights.zero_()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                run(*args)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run(*args)
        graph.replay()
        check("capture_ties")
        weights.fill_(-torch.inf)
        graph.replay()
        check("dead")
    return records


def check_publications(module, bridge):
    records = []
    pool = bridge.PublicationPool(0)
    for h, ranged in itertools.product((1, 32, 128, 256), (False, True)):
        common = [
            np.array([0], np.uint32),
            np.array([0, 1], np.int64),
            np.array([0, 1], np.int64),
            2,
            1,
            h,
            4,
        ]
        if ranged:
            layout = bridge.pack_ranges(np.array([[0, 1, 0, 0, 0], [1, 1, 0, 0, 1]], np.uint32), *common, 2)
        else:
            layout = bridge.pack(np.array([[0, 0, 0], [0, 1, 0]], np.uint32), *common)
        publication = pool.publish(layout)
        scores = tensor([[0.0, -0.5, -math.inf, -math.inf]] * h, torch.float32)
        invalid, status = tensor([0] * h, torch.int32), tensor(0, torch.int32)
        output = torch.empty(h, dtype=torch.int64, device="cuda")
        context = module.make_planner_viterbi_context(
            publication.capsule, scores, None, invalid, output, status
        )
        assert context is not None
        for mode in ("finite", "ties", "dead", "invalid"):
            invalid.fill_(int(mode == "invalid"))
            if mode == "ties":
                scores[:, :2].zero_()
            elif mode == "dead":
                scores.fill_(-torch.inf)
            module.run_planner_viterbi_into(context)
            expected = -3 if mode == "invalid" else -1 if mode == "dead" else 1
            assert status.item() == expected, (mode, status.item())
            if expected == 1:
                assert output.tolist() == [0] * h
            records.append(
                dict(
                    kind="publication",
                    horizon=h,
                    ranged=ranged,
                    mode=mode,
                    status=status.item(),
                    tokens=output.tolist(),
                )
            )
        # Full mode exercises the same dictionary plus alpha/beta/marginals.
        probabilities = tensor([[0.25, 0.75, 0.0, 0.0]] * h, torch.float64)
        for mode in (7, 15):
            result = module.make_planner_full_context(publication.capsule, probabilities, mode)
            if h > 128 and mode == 15:
                # Existing witness limit; caller must use its real fallback.
                assert result is None
                records.append(dict(kind="capacity", horizon=h, ranged=ranged, mode=mode))
                continue
            full, outputs = result
            module.run_planner_full_into(full, probabilities, tensor([0] * h))
            assert outputs[8].item() == 1
            if mode & 8:
                assert outputs[7].tolist() == [1] * h
            assert outputs[5].item() == 1.0 and outputs[6].item() == 0.0
            for index in (2, 3):
                assert torch.equal(outputs[index], torch.ones_like(outputs[index]))
            records.append(
                dict(
                    kind="full",
                    horizon=h,
                    ranged=ranged,
                    mode=mode,
                    status=1,
                    tokens=outputs[7].tolist() if mode & 8 else None,
                    partition=outputs[5].item(),
                )
            )
            del full, outputs, result
        del context, publication
        torch.cuda.synchronize()
    return records


def check_metadata(module, snapshot):
    sys.path.insert(0, str(snapshot))
    from integration.source_tree import activate

    activate()
    from dconstrain import CompilerConfig, GrammarCompiler, TokenizerData
    from dconstrain._core.native.packed_rows import create_native_planner_runtime

    pieces = (b"true", b"false", b"<eos>", b"{", b"}", b'"a":', b'"b":', b",")
    schema = dict(
        type="object",
        properties={"a": {"type": "boolean"}, "b": {"type": "boolean"}},
        required=["a", "b"],
        additionalProperties=False,
    )
    records = []
    for order in ("schema", "any"):
        compiler = GrammarCompiler(
            TokenizerData(pieces, len(pieces), (2,)),
            config=CompilerConfig(property_order=order, semantic_loss=True),
        )
        grammar = compiler.compile_schema(schema)
        program = grammar._asset._program
        coordinates = program._native_planner_schema_snapshot.protocol_coordinates()
        for h, warm in itertools.product((8, 32), (False, True)):
            runtime = create_native_planner_runtime(
                program,
                horizon_capacity=h,
                ring_capacity=1,
                slot_bytes=16 << 20,
                extra_environment_capacity=64,
            )
            ticket = None
            try:
                reservation = runtime.planner.reserve_schema_ticket(
                    request_identity=1,
                    generation=1,
                    start_core=coordinates[0],
                    start_continuation=coordinates[1],
                    start_environment=0,
                    horizon=h,
                    require_semantic=warm,
                    require_sampling=True,
                )
                ticket = runtime.dma.stage(reservation)
                ticket.stage_for_serial()
                ticket.arm_now()
                bridge = ticket.native_boolean_bridge()
                anchor = torch.empty((h, len(pieces)), device="cuda")
                columns, cells, start, capacity, owner = module.make_planner_semantic_columns(
                    bridge, anchor, h, retain_owner=True
                )
                plain = module.make_planner_semantic_columns(bridge, anchor, h)
                assert plain[1:] == (cells, start, capacity)
                assert len(columns) == len(plain[0])
                assert all(torch.equal(a, b) for a, b in zip(columns, plain[0], strict=True))
                records.append(
                    dict(
                        kind="semantic_metadata",
                        order=order,
                        horizon=h,
                        warm=warm,
                        cells=cells,
                        start=start,
                        capacity=capacity,
                        columns=[c.cpu().tolist() for c in columns],
                    )
                )
                del owner, columns, plain
            finally:
                if ticket is not None:
                    torch.cuda.synchronize()
                    runtime.retire(ticket)
                runtime.close()
    return records


def check_workspaces(module, bridge):
    from dconstrain._core.runtime.torch.symbolic.planner_full import PlannerFullWorkspace
    from dconstrain._core.runtime.torch.symbolic.planner_viterbi import PlannerMapWorkspace
    from dconstrain._core.runtime.torch.symbolic.solver_plan import solver_requirements
    from dconstrain._core.runtime.torch.symbolic.solver_workspace import (
        BlockScoreWorkspace,
        PreparedWeightedRound,
    )
    from dconstrain.runtime import BlockScorePool

    records = []
    pool = bridge.PublicationPool(0)
    for h, dtype in itertools.product((4, 32), (torch.float16, torch.bfloat16, torch.float32, torch.float64)):
        owner = tuple(object() for _ in range(4))
        layout = bridge.pack(
            np.array([[0, 0, 0], [0, 1, 0]], np.uint32),
            np.array([0], np.uint32),
            np.array([0, 1], np.int64),
            np.array([0, 1], np.int64),
            2,
            1,
            h,
            5,
        )
        publication = pool.publish(layout)
        logits = tensor([[1.0, 0.0, -3.0, -4.0, -5.0]] * h, dtype)
        tokens, status = tensor([0] * h), tensor(0, torch.int32)
        work = PlannerMapWorkspace.prepare(
            owner=owner,
            bridge=publication.capsule,
            logits=logits,
            tokens=tokens,
            status=status,
            reserved=(2, 3, 4),
        )
        assert work is not None
        result, confidence, normalizers = work.run(owner=owner, logits=logits, tokens=tokens, status=status)
        assert status.item() == 1 and result.viterbi_tokens.tolist() == [0] * h
        records.append(
            dict(
                kind="workspace_map",
                horizon=h,
                dtype=str(dtype),
                tokens=tokens.tolist(),
                normalizers=normalizers.tolist(),
            )
        )
        step = SimpleNamespace(
            device_viability=status,
            outputs=(tokens, tokens.clone(), tensor([0] * 4)),
            source_canvas=SimpleNamespace(origin_mask=tensor([False] * h, torch.bool), prompt_tail_len=0),
        )
        guard = PreparedWeightedRound.allocate(owner, module, step)
        work.round_guard = guard
        for enabled in (1, 0, 1):
            guard.control.copy_(tensor([enabled, 0]))
            tokens.fill_(7)
            work.run_prepared(owner=owner, logits=logits, tokens=tokens, status=status, guard=guard)
            assert tokens.tolist() == [0 if enabled else 7] * h
        for wrong_owner, wrong_scores in (
            (tuple(object() for _ in owner), logits),
            (owner, torch.empty((h + 1, 5), device="cuda", dtype=dtype)),
        ):
            try:
                work.run(owner=wrong_owner, logits=wrong_scores, tokens=tokens, status=status)
            except RuntimeError:
                pass
            else:
                raise AssertionError("foreign request or changed logits geometry admitted")
        work.release()
        try:
            work.run(owner=owner, logits=logits, tokens=tokens, status=status)
        except RuntimeError:
            pass
        else:
            raise AssertionError("released MAP workspace reused")
        # Full consumes the same private backing owner without copied metadata.
        full = PlannerFullWorkspace.prepare_logits(
            owner=owner, bridge=publication.capsule, logits=logits, prompt_tail=0, reserved=(2, 3, 4)
        )
        assert full is not None
        chain, _, probabilities = full.run_logits(owner=owner, logits=logits, canvas=tensor([2] * h))
        assert full.status.item() == 1 and chain.viterbi_tokens.tolist() == [0] * h
        records.append(
            dict(
                kind="workspace_full",
                horizon=h,
                dtype=str(dtype),
                tokens=chain.viterbi_tokens.tolist(),
                log_z=chain.log_partition.item(),
                probabilities=probabilities.tolist(),
            )
        )
        full.release()
        del work, full, publication
        torch.cuda.synchronize()

    score_pool = BlockScorePool(max_entries=2)
    arguments = dict(
        owner=tuple(object() for _ in range(4)),
        requirements=solver_requirements("block_viterbi"),
        module=module,
        shape=(32, 5),
        dtype=torch.float32,
        device=torch.device("cuda:0"),
        prompt_tail=0,
        reserved=(2, 3, 4),
    )
    allocate = BlockScoreWorkspace.allocate_geometry.__func__
    first = score_pool.acquire(BlockScoreWorkspace, allocate, **arguments)
    second = score_pool.acquire(BlockScoreWorkspace, allocate, **arguments)
    assert first.buffers[0].data_ptr() != second.buffers[0].data_ptr()
    foreign = torch.cuda.Stream()
    with torch.cuda.stream(foreign):
        try:
            first.resource_lease.release()
        except RuntimeError:
            pass
        else:
            raise AssertionError("score lease released on foreign stream")
    torch.cuda._sleep(10_000_000)
    first.buffers[0].fill_(9)
    first.release()
    first.resource_lease.release()
    reused = score_pool.acquire(BlockScoreWorkspace, allocate, **arguments)
    assert reused.buffers[0] is first.buffers[0] and reused is not first
    observed = reused.buffers[0].clone()
    reused.buffers[0].zero_()
    assert observed.cpu().eq(9).all() and reused.buffers[0].eq(0).all().item()
    second.release()
    second.resource_lease.release()
    reused.release()
    reused.resource_lease.release()
    assert score_pool.info()["busy"] == 0
    records.append(
        dict(
            kind="score_pool",
            overlapping_owners_isolated=True,
            same_stream_order_preserved=True,
            foreign_stream_rejected=True,
        )
    )
    return records


def check_legacy_workspace():
    from copy import copy

    from dconstrain import GrammarCompiler, TokenizerData
    from dconstrain._core.runtime.torch.symbolic.parametric_chain import ParametricKernelExecutor

    grammar = GrammarCompiler(TokenizerData((b"true", b"false", b"<eos>"), 3, (2,))).compile_schema(
        {"type": "boolean"}
    )
    records = []
    for h in (4, 32):
        with grammar.new_decoder(horizon_capacity=h) as decoder:
            decoder.prepare_block(h)
            source = decoder._request._executor
            executor = ParametricKernelExecutor(
                source.kernel,
                decoder._request._compiler,
                torch.device("cuda:0"),
                terminal_coordinates=source.terminal_coordinates,
                terminal_mode=source.terminal_mode,
                semiring_runtime="torch",
                execution_plan="viterbi",
            )
            workspace = executor.allocate_log_score_viterbi_device_workspace(length=h, vocabulary_size=3)
            scores, tokens, status = (
                tensor([[1.0, 0.0, -1.0]] * h, torch.float32),
                tensor([0] * h),
                tensor(0, torch.int32),
            )
            for preferred in (0, 1):
                scores[:, preferred] = 2.0
                executor.run_log_score_viterbi_device(
                    scores, tokens=tokens, status=status, workspace=workspace
                )
                assert status.item() == 1 and tokens.tolist() == [preferred] + [2] * (h - 1)
                records.append(
                    dict(kind="legacy_workspace", horizon=h, preferred=preferred, tokens=tokens.tolist())
                )
                scores[:, preferred] = -1.0
            for target, output in ((executor, workspace.back_token.flatten()[:h]), (copy(executor), tokens)):
                try:
                    target.run_log_score_viterbi_device(
                        scores, tokens=output, status=status, workspace=workspace
                    )
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("aliased output or foreign executor admitted")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--libraries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, help="Also check native compiler semantic columns")
    args = parser.parse_args()
    libraries = json.loads(args.libraries.read_text())
    os.environ["FA_DECODE_COOPERATIVE_BETA_EXTENSION"] = libraries["weighted_transfer"]
    module = load("_cooperative_beta_cuda", libraries["weighted_transfer"])
    bridge = load("stack_bridge", libraries["stack_bridge"])
    torch.set_num_threads(1)
    cpu_rng, gpu_rng = torch.random.get_rng_state(), torch.cuda.get_rng_state()
    records = check_csr(module) + check_publications(module, bridge)
    if args.snapshot:
        records += check_metadata(module, args.snapshot.resolve())
        records += check_workspaces(module, bridge)
        records += check_legacy_workspace()
    assert torch.equal(cpu_rng, torch.random.get_rng_state())
    assert torch.equal(gpu_rng, torch.cuda.get_rng_state())
    result = dict(
        passed=True,
        records=records,
        cell_capacity=module.persistent_viterbi_cell_capacity(0),
        global_rng_unchanged=True,
        libraries={
            key: hashlib.sha256(Path(libraries[key]).read_bytes()).hexdigest()
            for key in ("weighted_transfer", "stack_bridge")
        },
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(passed=True, cases=len(records), cell_capacity=result["cell_capacity"])))


if __name__ == "__main__":
    main()
