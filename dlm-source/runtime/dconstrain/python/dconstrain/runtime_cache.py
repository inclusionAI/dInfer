"""Bounded reuse of schema/device services, with a fresh request lease each time."""
from collections import OrderedDict
from threading import RLock
from time import perf_counter
import os
import atexit


class _RuntimeLease:
    def __init__(self, pool, key, runtime, reused, setup_ms):
        self._pool, self._key, self._runtime = pool, key, runtime
        self._closed = False
        self.cache_hit, self.setup_ms = reused, setup_ms

    def __getattr__(self, name):
        return getattr(self._runtime, name)

    def new_request(self):
        if self._closed:
            raise RuntimeError('runtime lease is closed')
        return self._runtime.new_request()

    def close(self):
        if self._closed:
            return
        if self._runtime._request is not None:
            self._runtime._request.close()
        self._pool.release(self._key, self._runtime)
        self._closed = True


class RuntimeCache:
    """Idle services only. Concurrent requests always acquire different owners."""
    def __init__(self, capacity=8):
        if capacity < 1:
            raise ValueError('runtime cache capacity must be positive')
        self.capacity = capacity
        self._idle = OrderedDict()
        self._lock = RLock()
        self.hits = self.misses = self.evictions = 0
        self._serial = 0

    def acquire(self, asset, options, factory):
        import torch
        started = perf_counter()
        device = torch.device(options['device'])
        stream = torch.cuda.current_stream(device)
        # Holding the asset in the key prevents identity reuse after eviction
        # from the separate schema compilation cache.
        key = (asset, stream.device_index, stream.cuda_stream,
               options['horizon_capacity'], options['environment_capacity'], options['timing'])
        with self._lock:
            match = next((k for k,(saved,_) in self._idle.items() if saved==key), None)
            runtime = self._idle.pop(match)[1] if match is not None else None
            if runtime is None:self.misses += 1
            else:self.hits += 1
        reused = runtime is not None
        if runtime is None:
            runtime = factory()
        return _RuntimeLease(self,key,runtime,reused,(perf_counter()-started)*1000)

    @staticmethod
    def _close(runtime):
        import torch
        with torch.cuda.device(runtime._device):
            runtime.close()

    def release(self, key, runtime):
        with self._lock:
            if len(self._idle)>=self.capacity:
                oldest,(old_key,old_runtime)=next(iter(self._idle.items()))
                self._close(old_runtime)
                del self._idle[oldest];self.evictions += 1
            self._serial += 1
            self._idle[self._serial] = (key,runtime)

    def clear(self):
        with self._lock:
            while self._idle:
                oldest,(_,runtime)=next(iter(self._idle.items()))
                self._close(runtime)
                del self._idle[oldest]

    def info(self):
        with self._lock:
            return dict(capacity=self.capacity,idle=len(self._idle),hits=self.hits,
                        misses=self.misses,evictions=self.evictions)


_CACHE = RuntimeCache()


def lease_runtime(asset, options, factory):
    import torch
    if (os.environ.get('DCONSTRAIN_RUNTIME_CACHE','1')=='0'
            or torch.device(options['device']).type!='cuda' or asset.semantic_loss):
        started=perf_counter();runtime=factory()
        runtime.cache_hit=False;runtime.setup_ms=(perf_counter()-started)*1000
        return runtime
    return _CACHE.acquire(asset,options,factory)


def clear_runtime_cache():
    """Release idle native services; live decoders and their leases stay valid."""
    _CACHE.clear()


def runtime_cache_info():
    return _CACHE.info()


atexit.register(clear_runtime_cache)
