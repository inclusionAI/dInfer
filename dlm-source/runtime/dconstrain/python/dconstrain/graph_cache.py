"""Byte-bounded retained graph storage with explicit live-owner protection."""
from collections import OrderedDict
import itertools
import os
import threading
import weakref


def tensor_resources(tensors):
    """Views retain their entire storage; identical storages count only once."""
    resources={}
    for tensor in tensors:
        storage=tensor.untyped_storage()
        resources[('tensor',str(tensor.device),storage.data_ptr())]=storage.nbytes()
    return resources


class SharedGraphBudget:
    """One payload budget per GPU, plus real free-memory admission checks.

    Tensor and native-owner identities are deduplicated across graph caches and
    workspace pools. Only retired owners may be reclaimed. Driver/allocator
    storage is covered by the device headroom check, not guessed as payload.
    """
    def __init__(self, max_bytes, headroom_bytes=512 << 20):
        self.max_bytes = max_bytes
        self.headroom_bytes = headroom_bytes
        self.caches = []
        self.pools = []
        self.lock = threading.RLock()
        self.clock = itertools.count()
        self.evictions = self.pressure_checks = self.pressure_reclaims = 0
        self.generation = 0
        self.checked = {}
        self.last_sizes = {}

    def changed(self):
        self.generation += 1

    def register(self, cache):
        self.caches.append(weakref.ref(cache))

    def register_pool(self, owner):
        self.pools.append(weakref.ref(owner))
        self.changed()

    def _live_caches(self):
        self.caches[:] = [ref for ref in self.caches if ref() is not None]
        return [ref() for ref in self.caches]

    def _live_pools(self):
        self.pools[:] = [ref for ref in self.pools if ref() is not None]
        return [ref().pool for ref in self.pools]

    def resources(self, device):
        unique = {}
        for cache in self._live_caches():
            for key, (resources, _) in cache.metadata.items():
                if cache.devices[key] == device:
                    for resource, size in resources.items():
                        unique[resource] = max(size, unique.get(resource, 0))
        for pool in self._live_pools():
            for identity, gpu, size in pool.memory_resources():
                if f'cuda:{gpu}' == device:
                    key = ('map_owner', identity)
                    unique[key] = max(size, unique.get(key, 0))
        return unique

    def _evict_one(self, device):
        choices = [(cache.stamps[key], cache, key) for cache in self._live_caches()
                   for key in cache if cache.devices[key] == device and cache._idle(key)]
        if not choices:
            return False
        _, cache, key = min(choices, key=lambda item: item[0])
        cache._evict(key)
        self.evictions += 1
        return True

    def _trim_pools(self, device, wanted):
        protected = {key[1] for cache in self._live_caches()
                     for item, (resources, _) in cache.metadata.items() if cache.devices[item] == device
                     for key in resources if isinstance(key, tuple) and key[0] == 'map_owner'}
        released = 0
        if device.startswith('cuda:'):
            for pool in self._live_pools():
                released += pool.trim_idle(int(device.split(':')[1]), max(0, wanted-released), list(protected))
                if released >= wanted:
                    break
        return released

    def trim(self, device):
        with self.lock:
            if not self.max_bytes:
                return
            if self.checked.get(device) == self.generation and self.last_sizes.get(device, 0) <= self.max_bytes:
                return
            size = sum(self.resources(device).values())
            while size > self.max_bytes:
                released = self._trim_pools(device, size-self.max_bytes)
                if not released and not self._evict_one(device):
                    break  # Live leases may exceed the idle-cache budget.
                size = sum(self.resources(device).values())
            self.checked[device] = self.generation
            self.last_sizes[device] = size

    def admit(self, device, additional_bytes=0):
        """Called on allocation/capture misses only; never on graph replay."""
        import torch
        name = str(device)
        if name == 'cuda':
            name = f'cuda:{torch.cuda.current_device()}'
        with self.lock:
            self.trim(name)
            self.pressure_checks += 1
            free, _ = torch.cuda.mem_get_info(device)
            required = max(0, int(additional_bytes)) + self.headroom_bytes
            if free >= required:
                return True
            self.pressure_reclaims += 1
            # Release only idle payload, then return unused allocator blocks to
            # the driver. A global flush is reserved for actual memory pressure.
            while free < required:
                needed = required-free
                released = self._trim_pools(name, needed)
                evicted = False
                while released < needed:
                    before = sum(self.resources(name).values())
                    if not self._evict_one(name):
                        break
                    evicted = True
                    self._trim_pools(name, needed-released)
                    released += max(0, before-sum(self.resources(name).values()))
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
                free, _ = torch.cuda.mem_get_info(device)
                if not released and not evicted:
                    break
            return free >= required

    def info(self, device):
        with self.lock:
            return dict(shared_retained_bytes=sum(self.resources(device).values()),
                        shared_max_bytes=self.max_bytes, shared_evictions=self.evictions,
                        headroom_bytes=self.headroom_bytes, pressure_checks=self.pressure_checks,
                        pressure_reclaims=self.pressure_reclaims)


_BUDGET = None


def shared_graph_budget():
    global _BUDGET
    if os.environ.get('DCONSTRAIN_SHARED_GRAPH_BUDGET', '1') == '0':
        return None
    if _BUDGET is None:
        _BUDGET = SharedGraphBudget(int(os.environ.get('DCONSTRAIN_GRAPH_CACHE_BYTES', str(8 << 30))),
                                   int(os.environ.get('DCONSTRAIN_GPU_HEADROOM_BYTES', str(512 << 20))))
    return _BUDGET


class RetainedGraphCache(OrderedDict):
    def __init__(self,max_entries,max_bytes,on_evict=None, *, shared=True, budget=None):
        super().__init__();self.max_entries=max_entries;self.max_bytes=max_bytes
        self.metadata={};self.on_evict=on_evict;self.evictions=0;self.high_water_bytes=0
        self.devices={};self.stamps={}
        self.budget = (shared_graph_budget() if budget is None else budget) if shared else None
        if self.budget is not None:self.budget.register(self)

    def put(self,key,value,resources,context):
        if key in self:self._evict(key)
        self[key]=value;self.metadata[key]=(dict(resources),weakref.ref(context))
        self.devices[key]=str(context.device)
        self.stamps[key]=next(self.budget.clock) if self.budget is not None else 0
        if self.budget is not None:self.budget.changed()
        self.trim()

    def touch(self,key,context):
        resources,_=self.metadata[key];self.metadata[key]=(resources,weakref.ref(context))
        self.move_to_end(key)
        if self.budget is not None:self.stamps[key]=next(self.budget.clock)

    def _idle(self, key):
        owner=self.metadata[key][1]()
        return owner is None or owner.closed

    def _evict(self, key):
        value=super().pop(key);del self.metadata[key];self.devices.pop(key);self.stamps.pop(key);self.evictions+=1
        if self.budget is not None:self.budget.changed()
        if self.on_evict is not None:self.on_evict(key,value)

    def retained_bytes(self):
        unique={}
        for resources,_ in self.metadata.values():
            for key,size in resources.items():unique[key]=max(size,unique.get(key,0))
        return sum(unique.values())

    def trim(self):
        while len(self)>self.max_entries or (self.max_bytes and self.retained_bytes()>self.max_bytes):
            key=next((k for k in self if self._idle(k)),None)
            if key is None:break  # A live BLOCK may exceed the idle-cache budget.
            self._evict(key)
        self.high_water_bytes=max(self.high_water_bytes,self.retained_bytes())
        if self.budget is not None:
            for device in set(self.devices.values()):self.budget.trim(device)

    def clear(self):
        for key in list(self):self._evict(key)

    def info(self):
        size=self.retained_bytes()
        result=dict(entries=len(self),retained_bytes=size,max_bytes=self.max_bytes,
                    max_entries=self.max_entries,evictions=self.evictions,
                    high_water_bytes=self.high_water_bytes,over_budget=bool(self.max_bytes and size>self.max_bytes),
                    budget_scope='Retained workspace/operator payload and unique tensor storage; excludes CUDA driver and allocator overhead.')
        if self.budget is not None:
            result['shared']={device:self.budget.info(device) for device in set(self.devices.values())}
        return result
