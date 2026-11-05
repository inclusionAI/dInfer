"""Global DINGO candidates: FP64 probability / lexicographic MAP reference.

No model/local-confidence experiments. Graph replay tests run on one GPU;
the fixed model panel, not these isolated timings, determines deployment.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

P = argparse.ArgumentParser()
P.add_argument('--extension', required=True)
P.add_argument('--out', required=True)
P.add_argument('--fixture', action='append')
P.add_argument('--exclude-option', action='append', default=[])
A = P.parse_args()
spec = importlib.util.spec_from_file_location('dconstrain_strategy', A.extension)
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
torch.set_num_threads(1)
D, MASK, SPLIT, V = 3, 4, 5, 6
# Token 1 belongs to two classes. Both support group 1; class 3 also supports
# group 0. The probability oracle must retain membership multiplicity.
MEMBERS = [[(0, 1), (1, 1)], [(1, 2)], [(2, 1)]]
KEYS = ['PARALLEL_TERMINAL', 'BETA_PARTITION', 'SMALL_FUSED', 'PRUNE_BETA', 'QUERY_MODE',
        'JOINT_SCORES', 'JOINT_ALPHA', 'QUERY_DEDUP']
OPTIONS = {
    'reference': {},
    'query': dict(QUERY_DEDUP='1'),
    'scores': dict(JOINT_SCORES='1'),
    'alpha': dict(JOINT_ALPHA='1'),
    'combined': dict(JOINT_SCORES='1', JOINT_ALPHA='1', QUERY_DEDUP='1'),
    'production': dict(JOINT_ALPHA='1', QUERY_DEDUP='1'),
}



def fixtures():
    yield 'tiny', 1, 8, [(0, 0, g, 1) for g in range(3)], np.array([True])
    for name, c, h, live in [('small', 32, 32, 32), ('small_sparse', 128, 32, 5),
                             ('large', 8192, 8, 8192), ('large_sparse', 8192, 16, 7)]:
        edges = [(s, s, s % 3, 1) for s in range(c)]
        edges += [(s, (s + 1) % live, (s + 1) % 3, 1) for s in range(live)]
        if name == 'large':
            edges += [(0, s, s % 3, 1) for s in range(1, c)]
        terminal = np.arange(c) % 2 == 1
        yield name, c, h, edges, terminal
    c = 257
    edges = [(0, s, s % 3, 1) for s in range(1, c)]
    edges += [(s, 0, s % 3, 512) for s in range(1, c)]
    edges += [(s, s, 2, 1) for s in range(c)]
    yield 'skew', c, 8, edges, np.arange(c) % 31 == 7


def extra_fixtures():
    c = 32
    edges = [(0, s, s % 3, 1) for s in range(1, c)]
    edges += [(s, 0, s % 3, 128) for s in range(1, c)]
    edges += [(s, s, 2, 1) for s in range(c)]
    yield 'small_heavy', c, 32, edges, np.arange(c) % 3 == 1
    c = 64
    edges = [(s, (s + d) % c, d, 1) for s in range(c) for d in range(3)]
    yield 'small64', c, 32, edges, np.arange(c) % 3 == 1


def oracle(c, h, edges, terminal, scores, allowed):
    expanded = [(s, t, tok, n * multiplicity) for s, t, g, n in edges for tok, multiplicity in MEMBERS[g]]
    ss, tt, tok, multiplicity = np.array(expanded).T
    alpha = np.full((h + 1, c), -np.inf)
    alpha[0, 0] = 0
    best = {0: (0., ())}
    for p in range(h):
        np.logaddexp.at(alpha[p + 1], tt, alpha[p, ss] + scores[p, tok] + np.log(multiplicity))
        if allowed[p]:
            alpha[p + 1] = np.logaddexp(alpha[p + 1], alpha[p] + scores[p, D])
        nxt = {}

        def update(s, t, token):
            if s not in best:
                return
            candidate = (best[s][0] + scores[p, token], best[s][1] + (int(token),))
            old = nxt.get(t)
            if old is None or (-candidate[0], candidate[1]) < (-old[0], old[1]):
                nxt[t] = candidate
        for s, t, g, _ in edges:
            for token, _ in MEMBERS[g]:
                update(s, t, token)
        if allowed[p]:
            for s in best:
                update(s, s, D)
        best = nxt
    chosen = min((-value[0], value[1], s) for s, value in best.items() if terminal[s])[1]
    z = np.logaddexp.reduce(alpha[h, terminal])
    beta = np.full_like(alpha, -np.inf)
    beta[h, terminal] = 0
    for p in range(h - 1, -1, -1):
        np.logaddexp.at(beta[p], ss, scores[p, tok] + np.log(multiplicity) + beta[p + 1, tt])
        if allowed[p]:
            beta[p] = np.logaddexp(beta[p], scores[p, D] + beta[p + 1])
    q = np.zeros((h, V))
    for p in range(h):
        np.add.at(q[p], tok, np.exp(alpha[p, ss] + scores[p, tok] + np.log(multiplicity) + beta[p + 1, tt] - z))
        if allowed[p]:
            q[p, D] = np.exp(alpha[p] + scores[p, D] + beta[p + 1] - z).sum()
    norm = np.logaddexp.reduce(scores[:, :4], axis=1)
    return chosen, q, z - norm.sum()


def tensor(x, dtype=torch.int32):
    return torch.tensor(x, device='cuda', dtype=dtype)


def main():
    result = dict(passed=False, extension=A.extension, records=[], started=time.time())
    rng = np.random.default_rng(0)
    pool = native.WorkspacePool(1, 2 << 30)
    for name, c, h, edges, terminal in list(fixtures()) + list(extra_fixtures()):
        if A.fixture and name not in A.fixture:
            continue
        triples = np.repeat(np.array([e[:3] for e in edges], dtype=np.int32), [e[3] for e in edges], axis=0)
        for pattern in ['alternate', 'all']:
            allowed = np.array([pattern == 'all' or p % 2 == 0 for p in range(h)])
            for kind in ['ties', 'scores']:
                scores = np.zeros((h, V)) if kind == 'ties' else rng.integers(-5, 6, (h, V)) / 4
                chosen, marginal, partition = oracle(c, h, edges, terminal, scores, allowed)
                current = np.array(chosen) if pattern == 'all' else np.arange(h) % 4
                reference = None
                for option, flags in OPTIONS.items():
                    if option in A.exclude_option:
                        continue
                    for key in KEYS:
                        if option == 'production_default':
                            os.environ.pop('DCONSTRAIN_DINGO_' + key, None)
                        else:
                            os.environ['DCONSTRAIN_DINGO_' + key] = flags.get(key, 'reference' if key == 'QUERY_MODE' else '0')
                    os.environ['DCONSTRAIN_DINGO_EDGE_SCHEDULE'] = '1'
                    lease = native.testing_grouped(pool, tensor(triples[:, 0]), tensor(triples[:, 1]), tensor(triples[:, 2]),
                        tensor(terminal, torch.bool), tensor([0, 1, 2, 1]), tensor([0, 1, 2, 3]),
                        tensor([[1], [2], [4], [3]], torch.uint8), tensor([0, 1, 2]),
                        h, V, 0, MASK, [MASK, D, SPLIT], 'trial:g8:frozen:edge8:prepared')
                    ctx = native.DingoContext(lease, D, True)
                    ctx.allowed.copy_(tensor(allowed, torch.bool)); ctx.current.copy_(tensor(current, torch.int64))
                    raw = tensor(scores, torch.float32); buffer = torch.empty_like(raw)
                    invalid = torch.empty(h, device='cuda', dtype=torch.int32)
                    stream = torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        lease.capture_prepare(raw, buffer, invalid, [MASK, D, SPLIT])
                        tokens = ctx.capture(lease, raw)
                    torch.cuda.current_stream().wait_stream(stream)
                    graph.replay(); torch.cuda.synchronize()
                    assert lease.status.item() == 1, (name, kind, pattern, option, lease.status.item())
                    assert tuple(tokens.cpu().tolist()) == chosen, (name, kind, pattern, option, 'MAP')
                    actual = np.array([ctx.posterior.values.cpu().numpy(), ctx.other.cpu().numpy()])
                    expected = np.array([marginal[np.arange(h), chosen], marginal[np.arange(h), current]])
                    error = float(np.max(np.abs(actual - expected)))
                    zerror = abs(ctx.posterior.log_partition.item() - partition)
                    assert error < 2e-5, (name, kind, pattern, option, 'posterior', error)
                    assert zerror < 1e-4, (name, kind, pattern, option, 'partition', zerror)
                    if reference is None:
                        reference = actual.copy()
                    delta = float(np.max(np.abs(actual - reference)))
                    assert np.array_equal(actual, reference), (name, kind, pattern, option, 'changed FP32 probabilities', delta)
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(5):
                        graph.replay()
                    end.record(); end.synchronize()
                    gpu_ms = start.elapsed_time(end) / 5
                    raw[0, 0] = float('nan'); graph.replay(); assert invalid[0].item() != 0
                    raw[0, D] = float('nan'); graph.replay(); assert lease.status.item() == -3
                    raw.fill_(float('-inf')); raw[:, D] = 0
                    graph.replay()
                    assert lease.status.item() == (1 if terminal[0] and allowed.all() else -1)
                    raw.copy_(tensor(scores, torch.float32)); graph.replay()
                    assert lease.status.item() == 1 and tuple(tokens.cpu().tolist()) == chosen
                    record = dict(fixture=name, cells=c, edges=len(triples), h=h, pattern=pattern, scores=kind,
                        option=option, fp64_error=error, log_partition_error=zerror,
                        reference_probability_delta=delta, gpu_ms=gpu_ms, info=dict(ctx.info()))
                    result['records'].append(record)
                    print(json.dumps({k: v for k, v in record.items() if k != 'info'}), flush=True)
                    del graph
                    lease.release(); del ctx, lease
        Path(A.out).write_text(json.dumps(result, indent=2) + '\n')
    result.update(passed=True, finished=time.time(), cases=len(result['records']))
    Path(A.out).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}), flush=True)


if __name__ == '__main__':
    main()
