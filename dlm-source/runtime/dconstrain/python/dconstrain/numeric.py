"""Public selection of the native tiled FP32 numeric backend.

The compiler and grammar stay backend-owned. This module imports no XGrammar
code and never builds CUDA during compilation or decoding.
"""
from importlib import import_module
from pathlib import Path
import importlib.util
import os
import sys
from time import perf_counter

BACKEND = 'native_fp32_tiled'
GRAPH_BACKEND = 'native_fp32_graph'


def load_native_fp32():
    """Load a prebuilt extension before measuring cold compilation or runtime."""
    name = 'dconstrain_native_fp32'
    if name in sys.modules:
        return sys.modules[name]
    explicit = os.environ.get('DCONSTRAIN_FP32_EXTENSION')
    if not explicit:
        try:
            return import_module('dconstrain._core.native.' + name)
        except ModuleNotFoundError as error:
            if error.name != 'dconstrain._core.native.' + name:
                raise
            raise RuntimeError(
                'Native FP32 extension is not built. Run dconstrain-build-fp32 '
                'explicitly and set DCONSTRAIN_FP32_EXTENSION to its output path.'
            ) from error
    path = Path(explicit).expanduser().resolve(strict=True)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError('Cannot load DCONSTRAIN_FP32_EXTENSION: ' + str(path))
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    sys.modules[name] = loaded
    return loaded


class _TiledDecoder:
    def __init__(self, base, mask):
        self.base, self.mask = base, mask
        self.numeric = self.no_holes = self._reserved = None
        self.solve_count = 0
        self.first_prepare_seconds = 0.0

    def __getattr__(self, name):
        return getattr(self.base, name)

    def _close_numeric(self):
        if self.numeric is not None:
            # Keep the base lease alive if a stream fence fails.
            self.numeric.close()
            self.numeric = None
        self.no_holes = None

    def prepare_block(self, *args, **kwargs):
        self._close_numeric()
        self._reserved = None
        return self.base.prepare_block(*args, **kwargs)

    def solve(self, log_scores, reserved_token_ids=(), *, fixed_tokens=None,
              fixed_mask=None, algorithm='map', generator=None):
        if algorithm != 'map':
            return self.base.solve(log_scores, reserved_token_ids,
                                   fixed_tokens=fixed_tokens, fixed_mask=fixed_mask,
                                   algorithm=algorithm, generator=generator)
        import torch
        from .decoder import _condition_scores
        if generator is not None and not isinstance(generator, torch.Generator):
            raise TypeError('generator must be a torch.Generator or None')
        request = self.base._request
        request._require_block()
        if not request._armed:
            raise RuntimeError('Grammar consumer preceded model-forward overlap arm')
        if not isinstance(log_scores, torch.Tensor) or not log_scores.is_floating_point():
            raise TypeError('log_scores must be a floating torch.Tensor')
        if log_scores.shape != (request._horizon, self.base._vocab_size):
            raise ValueError('log_scores must have shape (horizon, vocab_size)')
        if log_scores.device != request._runtime._device:
            raise ValueError('scores and canvas runtime must share a device')
        reserved = () if reserved_token_ids is None else tuple(reserved_token_ids)
        if (len(reserved) > 3 or any(type(t) is not int for t in reserved)
                or len(set(reserved)) != len(reserved)
                or any(not 0 <= t < log_scores.shape[1] for t in reserved)):
            raise ValueError('reserved_token_ids requires up to three distinct in-vocabulary IDs')
        if self._reserved is not None and reserved != self._reserved:
            raise ValueError('reserved token IDs changed within a canvas')
        scores = _condition_scores(log_scores.float(), fixed_tokens, fixed_mask).contiguous()
        if reserved:
            scores = scores.clone()
            scores[:, list(reserved)] = -torch.inf
        if self.numeric is None:
            started = perf_counter()
            self.numeric = load_native_fp32().prepare_native(request._bridge, scores, self.mask, True)
            self.no_holes = torch.zeros(scores.shape[0], dtype=torch.bool, device=scores.device)
            self.first_prepare_seconds += perf_counter() - started
        self._reserved = reserved
        tokens = self.numeric.run(scores, self.no_holes)
        self.solve_count += 1
        outcome = int(self.numeric.status.item())
        if outcome < 0:
            raise ValueError('Native FP32 MAP received invalid scores or overflowed')
        if outcome != 1:
            from ._core.errors import NoAcceptingPathError
            raise NoAcceptingPathError('Native FP32 MAP has no finite accepting witness')
        return tokens

    def maximize(self, log_scores, reserved_token_ids=(), **kwargs):
        return self.solve(log_scores, reserved_token_ids, algorithm='map', **kwargs)

    def diagnostics(self):
        return dict(self.base.diagnostics(), numeric_backend=BACKEND,
                    native_fp32=self.numeric.info() if self.numeric is not None else None,
                    native_solve_count=self.solve_count,
                    native_first_prepare_seconds=self.first_prepare_seconds)

    def close(self):
        self._close_numeric()
        self.base.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, error, traceback):
        try:
            self.close()
        except BaseException as cleanup_error:
            if error is None:
                raise
            if hasattr(error, 'add_note'):
                error.add_note(f'Numeric decoder cleanup failed: {cleanup_error!r}')
        return False


class _TiledGrammar:
    numeric_backend = BACKEND

    def __init__(self, base, mask):
        self.base, self.mask = base, mask

    def __getattr__(self, name):
        return getattr(self.base, name)

    def new_decoder(self, **kwargs):
        import torch
        cuda = torch.device(kwargs.get('device', 'cpu')).type == 'cuda'
        if cuda and not self.base.semantic_loss:
            load_native_fp32()  # fail before allocating a request; no fallback
            return _TiledDecoder(self.base.new_decoder(**kwargs), self.mask)
        return self.base.new_decoder(**kwargs)


class _GraphDecoder(_TiledDecoder):
    """Current FP32 engine with captured preparation and native round staging."""
    native_graph_enabled = True
    def __init__(self, base, mask, runtime):
        super().__init__(base, mask)
        self.graph_runtime, self.lease = runtime, None
        self.native_counts = dict(rounds=0, eligible=0, passed=0, fallback=0)
        self._block_native_recorded = dict(self.native_counts)
        self._pending_native = False
        self._block_solve_start = 0
        self._native_prepared = {}
        self._bound_native = os.environ.get('DCONSTRAIN_BOUND_NATIVE','0') == '1'

    def prepare_block(self, *args, **kwargs):
        value = super().prepare_block(*args, **kwargs)
        self._block_solve_start = self.solve_count
        self._block_native_recorded = dict(rounds=0, eligible=0, passed=0, fallback=0)
        return value

    def _close_numeric(self):
        self._native_prepared.clear()
        if self.lease is not None:
            self.graph_runtime.release(self.lease)
            self.lease.release()
            self.lease = None
        self._pending_native = False
        super()._close_numeric()

    def _admit(self, scores, reserved):
        import torch
        request = self.base._request
        request._require_block()
        if not request._armed:
            raise RuntimeError('Grammar consumer preceded model-forward overlap arm')
        if (not isinstance(scores, torch.Tensor) or scores.dtype != torch.float32
                or scores.shape != (request._horizon, self.base._vocab_size)
                or scores.device != request._runtime._device):
            raise ValueError('graph scores require FP32 HxV on the current decoder device')
        reserved = tuple(reserved or ())
        if (len(reserved) > 3 or len(set(reserved)) != len(reserved)
                or any(type(t) is not int or not 0 <= t < scores.shape[1] for t in reserved)):
            raise ValueError('reserved IDs require up to three distinct vocabulary IDs')
        if self._reserved is not None and self._reserved != reserved:
            raise ValueError('reserved token IDs changed within a canvas')
        if self.lease is None:
            self.lease = self.graph_runtime.acquire(request._bridge, scores, self.mask, reserved)
        self._reserved = reserved

    def solve(self, log_scores, reserved_token_ids=(), *, fixed_tokens=None,
              fixed_mask=None, algorithm='map', generator=None):
        if algorithm != 'map':
            return self.base.solve(log_scores, reserved_token_ids,
                fixed_tokens=fixed_tokens, fixed_mask=fixed_mask,
                algorithm=algorithm, generator=generator)
        import torch
        from .decoder import _validate_fixed_tensors
        if generator is not None and not isinstance(generator, torch.Generator):
            raise TypeError('generator must be a torch.Generator or None')
        if not isinstance(log_scores, torch.Tensor) or not log_scores.is_floating_point():
            raise TypeError('scores must be a floating tensor')
        log_scores = log_scores.float()
        self._admit(log_scores, reserved_token_ids)
        _validate_fixed_tensors(log_scores, fixed_tokens, fixed_mask)
        if fixed_tokens is None:
            fixed_tokens = torch.zeros(log_scores.shape[0], device=log_scores.device, dtype=torch.long)
            fixed_mask = torch.zeros_like(fixed_tokens, dtype=torch.bool)
        elif fixed_tokens.dtype != torch.long:
            fixed_tokens = fixed_tokens.long()
        tokens = self.graph_runtime.maximize(self.lease, log_scores, fixed_tokens.contiguous(),
                                             fixed_mask.contiguous(), self._reserved)
        self.solve_count += 1
        return tokens

    def constrain_native(self, log_scores, canvas, frozen_mask, proposed_tokens,
                         candidate_mask, reserved_token_ids=(), *, strategy='map',
                         confidence='model', defer=False, prepared_scores=None):
        if strategy not in ('map', 'fast_map'):
            raise ValueError('unsupported native strategy')
        if confidence == 'posterior' and (self._posterior_precision() == 'fp64'
                or os.environ.get('DCONSTRAIN_POSTERIOR_PIPELINE', 'joint') == 'separate'
                or os.environ.get('DCONSTRAIN_POSTERIOR_NATIVE', '1') == '0'):
            return None
        log_scores = log_scores.float()
        checked = None
        if prepared_scores is not None:
            from .pipeline import PreparedScores
            if not isinstance(prepared_scores,PreparedScores):
                raise TypeError('score receipt must come from NativeScoreWorkspace')
            prepared_scores.validate(log_scores)
            if confidence == 'model':checked=prepared_scores.invalid
        self._admit(log_scores, reserved_token_ids)
        canvas, frozen_mask = canvas.contiguous(), frozen_mask.contiguous()
        proposed_tokens, candidate_mask = proposed_tokens.contiguous(), candidate_mask.contiguous()
        prepared = self._native_geometry(strategy, confidence) if self._bound_native else None
        tokens, accepted, witness, counts = self.graph_runtime.native_round(
            self.lease, log_scores, canvas, frozen_mask, proposed_tokens,
            candidate_mask, self._reserved, strategy, confidence=confidence, defer=defer, checked=checked, prepared=prepared)
        if defer:
            self._pending_native = True
            return tokens, accepted, witness, counts
        self.native_counts['rounds'] += 1
        self._block_native_recorded['rounds'] += 1
        for name in ('eligible', 'passed', 'fallback'):
            self.native_counts[name] += counts[name]
            self._block_native_recorded[name] += counts[name]
        self.solve_count += counts['fallback']
        return tokens, accepted, witness, counts

    def synchronize_native(self):
        if not self._pending_native:
            return None
        counts = self.graph_runtime.synchronize_native(self.lease)
        delta = {k:counts[k]-self._block_native_recorded[k] for k in counts}
        for name, value in delta.items():
            self.native_counts[name] += value
        self.solve_count += delta['fallback']
        self._block_native_recorded = counts
        self._pending_native = False
        return delta

    def commit(self, tokens):
        self.synchronize_native()
        return self.base.commit(tokens)

    @staticmethod
    def _posterior_precision():
        precision = os.environ.get('DCONSTRAIN_POSTERIOR_PRECISION', 'fp32')
        if precision not in ('fp32', 'fp64'):
            raise ValueError('DCONSTRAIN_POSTERIOR_PRECISION must be fp32 or fp64')
        return precision

    def prepare_posterior(self, log_scores):
        if self._posterior_precision() == 'fp64':
            return self.base.prepare_posterior(log_scores)
        if self.lease is None:
            # Normal public preparation binds MAP first with its reserved IDs.
            # With no MAP lease, retain the standalone reference primitive.
            return self.base.prepare_posterior(log_scores)
        self._admit(log_scores, self._reserved)
        self.graph_runtime.prepare_posterior(self.lease, self._reserved,
            joint=os.environ.get('DCONSTRAIN_POSTERIOR_PIPELINE', 'joint') == 'joint')
        return True

    def maximize_with_posterior(self, log_scores, reserved_token_ids=(), *,
                               fixed_tokens=None, fixed_mask=None):
        """Optional composition of existing MAP and FP32 posterior operators."""
        if self._posterior_precision() == 'fp64':
            return None
        pipeline = os.environ.get('DCONSTRAIN_POSTERIOR_PIPELINE', 'joint')
        if pipeline not in ('joint', 'separate'):
            raise ValueError('DCONSTRAIN_POSTERIOR_PIPELINE must be joint or separate')
        if pipeline == 'separate':
            return None
        import torch
        from .decoder import _validate_fixed_tensors
        log_scores = log_scores.float()
        self._admit(log_scores, reserved_token_ids)
        _validate_fixed_tensors(log_scores, fixed_tokens, fixed_mask)
        if fixed_tokens is None:
            fixed_tokens = torch.zeros(log_scores.shape[0], device=log_scores.device, dtype=torch.long)
            fixed_mask = torch.zeros_like(fixed_tokens, dtype=torch.bool)
        value = self.graph_runtime.maximize_with_posterior(self.lease, log_scores,
            fixed_tokens.long().contiguous(), fixed_mask.contiguous(), self._reserved)
        self.solve_count += 1
        self._record_posterior()
        return value

    def _record_posterior(self):
        request = self.base._request
        request._semantic_diagnostics.update(
            posterior_confidence_calls=request._semantic_diagnostics.get('posterior_confidence_calls', 0)+1,
            posterior_dtype='float32', posterior_map_operator=False,
            posterior_materialization='queried', posterior_domain='logsumexp',
            posterior_boundary='complete' if request._require_complete else 'productive')

    def posterior_confidence(self, log_scores, token_ids, reserved_token_ids=(), *,
                             fixed_tokens=None, fixed_mask=None):
        """FP32 log-domain queries sharing the current MAP lease and Graph pool.

        FP64 remains an explicit comparison/fallback. CPU and other numeric
        backends keep their retained reference implementation.
        """
        if self._posterior_precision() == 'fp64':
            return self.base.posterior_confidence(log_scores, token_ids, reserved_token_ids,
                fixed_tokens=fixed_tokens, fixed_mask=fixed_mask)
        import torch
        from .decoder import _validate_fixed_tensors
        log_scores = log_scores.float()
        self._admit(log_scores, reserved_token_ids)
        _validate_fixed_tensors(log_scores, fixed_tokens, fixed_mask)
        if (not isinstance(token_ids, torch.Tensor) or token_ids.dtype != torch.long
                or token_ids.device != log_scores.device or token_ids.shape != (log_scores.shape[0],)):
            raise ValueError('posterior token queries require an int64 block vector on the score device')
        if fixed_tokens is None:
            fixed_tokens = torch.zeros_like(token_ids)
            fixed_mask = torch.zeros_like(token_ids, dtype=torch.bool)
        result = self.graph_runtime.posterior(self.lease, log_scores, token_ids,
            fixed_tokens.long().contiguous(), fixed_mask.contiguous(), self._reserved)
        self._record_posterior()
        return result

    def prepare_numeric(self, log_scores, reserved_token_ids=(), *, strategy='map', confidence='model'):
        """Prepare storage and graphs after model enqueue, before proposal waits."""
        if strategy not in ('map', 'fast_map'):
            return False
        self._admit(log_scores, reserved_token_ids)
        if confidence == 'posterior' and (self._posterior_precision() == 'fp64'
                or os.environ.get('DCONSTRAIN_POSTERIOR_PIPELINE', 'joint') == 'separate'
                or os.environ.get('DCONSTRAIN_POSTERIOR_NATIVE', '1') == '0'):
            self.graph_runtime.geometry(self.lease, self._reserved, strategy, native=False)
            return self.prepare_posterior(log_scores)
        self._native_geometry(strategy, confidence)
        return True

    def _native_geometry(self, strategy, confidence):
        key = strategy, confidence
        prepared = self._native_prepared.get(key)
        if prepared is None:
            prepared = self.graph_runtime.native_geometry(self.lease,self._reserved,strategy,confidence)
            self._native_prepared[key] = prepared
        return prepared

    def diagnostics(self):
        return dict(self.base.diagnostics(), numeric_backend=GRAPH_BACKEND, solve_count=self.solve_count-self._block_solve_start, native_solve_count=self.solve_count,
                    native_counts=dict(self.native_counts),
                    graph_runtime=self.graph_runtime.diagnostics())


class _GraphGrammar(_TiledGrammar):
    numeric_backend = GRAPH_BACKEND

    def __init__(self, base, mask, runtimes, lock):
        super().__init__(base, mask)
        self.runtimes, self.lock = runtimes, lock

    def new_decoder(self, **kwargs):
        import torch
        device = torch.device(kwargs.get('device', 'cpu'))
        if device.type != 'cuda' or self.base.semantic_loss:
            return self.base.new_decoder(**kwargs)
        from .strategy_runtime import GraphRuntime
        # Each compiler caches execution storage by device and stream, with
        # distinct request/BLOCK leases for all consumers.
        key = (device.index if device.index is not None else torch.cuda.current_device(),
               torch.cuda.current_stream(device).cuda_stream)
        with self.lock:
            runtime = self.runtimes.get(key)
            if runtime is None:
                runtime = self.runtimes[key] = GraphRuntime(
                    witness_cache=os.environ.get('DCONSTRAIN_WITNESS_CACHE', '0') == '1')
        return _GraphDecoder(self.base.new_decoder(**kwargs), self.mask, runtime)


class _TiledCompiler:
    numeric_backend = BACKEND

    def __init__(self, base, mask, backend=BACKEND):
        self.base, self.mask = base, mask
        self.numeric_backend = backend
        from threading import RLock
        from weakref import WeakValueDictionary
        self._handles = WeakValueDictionary()
        self._lock = RLock()
        self._runtimes = {}

    def __getattr__(self, name):
        return getattr(self.base, name)

    def compile_json_schema(self, *args, **kwargs):
        return self._wrap(self.base.compile_json_schema(*args, **kwargs))

    def compile_schema(self, *args, **kwargs):
        return self._wrap(self.base.compile_schema(*args, **kwargs))

    def _wrap(self, base):
        if self.mask >= base.vocab_size or self.mask not in base.control_token_ids:
            raise ValueError('mask_token_id must be an excluded, in-vocabulary control token')
        with self._lock:
            result = self._handles.get(id(base))
            if result is None:
                result = (_GraphGrammar(base, self.mask, self._runtimes, self._lock)
                          if self.numeric_backend == GRAPH_BACKEND else _TiledGrammar(base, self.mask))
                self._handles[id(base)] = result
            return result


def with_numeric_backend(compiler, *, mask_token_id, backend=BACKEND):
    """Select numeric execution without changing schema language or host caches.

    CUDA membership MAP uses native FP32. CPU, semantic loss, and other explicit
    objectives retain their respective implementations. ``reference`` selects
    the prior backend explicitly. Tiled errors never silently fall back.
    """
    from .compiler import GrammarCompiler
    if not isinstance(compiler, GrammarCompiler):
        raise TypeError('compiler must be a dconstrain.GrammarCompiler')
    if backend not in (BACKEND, GRAPH_BACKEND, 'reference'):
        raise ValueError('numeric backend must be native_fp32_tiled, native_fp32_graph or reference')
    if type(mask_token_id) is not int or mask_token_id < 0:
        raise ValueError('mask_token_id must be a non-negative integer')
    if backend == 'reference':
        return compiler
    return _TiledCompiler(compiler, mask_token_id, backend)
