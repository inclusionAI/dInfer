"""Trusted service registration for the existing DiffusionGemma sampler ABI.

Immutable schemas/vocabulary are shared. Concrete sessions may be retained
only for the same explicit request/slot/admission identity across blocks.
Idle retention is bounded; identities are never inferred from matching text.
"""
from collections import OrderedDict
from dataclasses import dataclass
import json
from threading import RLock
from types import MappingProxyType

from .kimi import compile_json_runtime, compile_kimi, prepare_json_vocabulary
from .runtime import StackRequest


@dataclass
class _RequestEntry:
    request: object
    schema_key: str
    device: str
    prefix: tuple = ()
    block_index: int = -1
    busy: bool = False


class StackBackendFactory:
    def __init__(self, pieces, *, vocabulary_size, eos_token_id,
                 protocol="json", control_token_ids=None, schema_capacity=8,
                 request_capacity=8, profile=None, compile_options=None):
        if protocol not in ("json", "kimi", "kimi-counter"):
            raise ValueError("unknown stack protocol")
        if profile is not None:profile.validate()
        options=dict(compile_options or {})
        common={'lazy_windows','template_graph','cache_first_canvas','first_canvas_horizon','first_canvas_final','first_canvas_limits'}
        allowed=(common|{'share_schema_graph','shared_graph_limits','template_limits'} if protocol=='json'
                 else common|{'start_index','max_new_tokens'} if protocol=='kimi-counter' else set())
        if set(options)-allowed:raise ValueError('unsupported stack compile option')
        self.profile,self.compile_options=profile,MappingProxyType(options)
        if type(schema_capacity) is not int or schema_capacity <= 0:
            raise ValueError("schema capacity must be positive")
        if type(request_capacity) is not int or request_capacity < 0:
            raise ValueError("request capacity must be nonnegative")
        self.pieces = dict(pieces)
        self.vocabulary_size = vocabulary_size
        self.eos_token_id = eos_token_id
        self.protocol, self.controls = protocol, control_token_ids
        self.capacity = schema_capacity
        self.schemas = OrderedDict()
        self.lock = RLock()
        self.request_capacity = request_capacity
        self._requests = OrderedDict()
        self._active = {}
        self._json_vocabulary = None
        self._counter_vocabulary = None
        self._closed = False

    def __call__(self, context):
        return self._admit(context, cpu_only=False, final=True)

    def prepare_cpu(self, context, *, final=True):
        """Prepare the same CPU canvas used by bind, without creating device tensors."""
        return self._admit(context, cpu_only=True, final=final)

    @staticmethod
    def _identity(context):
        names = ('request_id', 'request_slot', 'admission_generation', 'block_index')
        if not all(hasattr(context, n) for n in names):
            return None
        request, slot, generation, block = (getattr(context, n) for n in names)
        if (not isinstance(request, str) or not request or type(slot) is not int or slot < 0
                or type(generation) is not int or generation <= 0
                or type(block) is not int or block < 0):
            raise ValueError("invalid stack request identity")
        return slot, request, generation

    def _admit(self, context, *, cpu_only, final):
        from diffusiongemma_constrained.algorithms.api import thaw_json
        config = thaw_json(context.backend_config)
        allowed = {"schema"} if self.protocol == "json" else {"tools", "require_tool_call"}
        if set(config) != allowed or context.vocabulary_size != self.vocabulary_size:
            raise ValueError("stack backend config/vocabulary mismatch")
        # Preserve declaration order: it affects schema-order language.
        key = json.dumps(config, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        with self.lock:
            if self._closed:
                raise RuntimeError("closed stack backend factory")
            identity = self._identity(context)
            if identity is not None and identity in self._active:
                raise RuntimeError("previous stack canvas is still leased")
            entry = self._requests.get(identity) if identity is not None else None
            prefix = tuple(context.committed_prefix)
            block = getattr(context, 'block_index', 0)
            if entry is not None:
                if entry.schema_key != key or entry.device != str(context.device):
                    raise ValueError("request schema/device changed within one admission")
                if (block < entry.block_index or prefix[:len(entry.prefix)] != entry.prefix
                        or (block == entry.block_index and prefix != entry.prefix)):
                    raise ValueError("committed stack prefix/block regressed or changed")
                entry.request._check()
                self._requests.move_to_end(identity)
            # A retained request pins its schema even after schema-LRU eviction.
            schema = entry.request.schema if entry is not None else self.schemas.get(key)
            if schema is None:
                if self.protocol == "json":
                    if self._json_vocabulary is None:
                        self._json_vocabulary = prepare_json_vocabulary(
                            self.pieces, eos_token_id=self.eos_token_id)
                    schema = compile_json_runtime(config["schema"],
                        prepared_vocabulary=self._json_vocabulary,profile=self.profile,**self.compile_options)
                else:
                    from dconstrain._core.protocols.kimi.descriptor import (
                        build_kimi_structural_tag_descriptor, validate_protocol_descriptor,
                    )
                    structures, _ = validate_protocol_descriptor(
                        build_kimi_structural_tag_descriptor(config["tools"]))
                    if self.protocol=='kimi-counter':
                        if config['require_tool_call'] is not True:
                            raise ValueError('counter protocol requires at least one tool call')
                        from .kimi_counter import compile_kimi_counter, prepare_counter_vocabulary
                        if self._counter_vocabulary is None:
                            self._counter_vocabulary=prepare_counter_vocabulary(self.pieces,
                                pad_token_id=self.eos_token_id,control_token_ids=self.controls)
                        schema=compile_kimi_counter([(s.name,s.schema) for s in structures],
                            prepared_vocabulary=self._counter_vocabulary,profile=self.profile,**self.compile_options)
                    else:
                        schema = compile_kimi([(s.name, s.schema) for s in structures], self.pieces,
                            pad_token_id=self.eos_token_id,profile=self.profile,
                            require_tool_call=config["require_tool_call"],control_token_ids=self.controls)
            self.schemas[key] = schema
            if len(self.schemas) > self.capacity:
                self.schemas.popitem(last=False)
            self.schemas.move_to_end(key)
            if entry is None:
                entry = _RequestEntry(StackRequest(schema), key, str(context.device))
                if identity is not None and self.request_capacity:
                    while len(self._requests) >= self.request_capacity:
                        idle = next((k for k, v in self._requests.items() if not v.busy), None)
                        if idle is None:
                            break
                        self._requests.pop(idle).request.close()
                    if len(self._requests) < self.request_capacity:
                        self._requests[identity] = entry
            retained = identity is not None and self._requests.get(identity) is entry
            lease_key = identity if identity is not None else object()
            try:
                entry.request.advance(prefix[len(entry.prefix):])
                entry.prefix, entry.block_index = prefix, block
                entry.busy = True
                if cpu_only:
                    canvas = entry.request.prepare_cpu(context.canvas_length, final=final)
                else:
                    canvas = entry.request.bind(context.canvas_length, vocabulary_size=self.vocabulary_size,
                                                device=context.device, final=final)
                self._active[lease_key] = entry
                canvas._on_close = lambda: self._release_canvas(identity, lease_key, entry, retained)
                return canvas
            except BaseException:
                entry.busy = False
                if not retained:
                    entry.request.close()
                raise

    def _release_canvas(self, identity, lease_key, entry, retained):
        with self.lock:
            entry.busy = False
            if self._active.get(lease_key) is entry:
                del self._active[lease_key]
            if not retained or self._requests.get(identity) is not entry:
                entry.request.close()

    def release_request(self, *, request_id, request_slot, admission_generation):
        """Explicit cancellation/completion hook; invalidates outstanding bindings."""
        with self.lock:
            identity = (request_slot, request_id, admission_generation)
            active = self._active.pop(identity, None)
            entry = self._requests.pop(identity, None)
            if entry is not None:
                entry.request.close()
            if active is not None and active is not entry:
                active.request.close()

    def close(self):
        with self.lock:
            self._closed = True
            for entry in self._requests.values():
                entry.request.close()
            for entry in self._active.values():
                if not entry.request.closed:
                    entry.request.close()
            self._requests.clear()
            self._active.clear()
            self.schemas.clear()
            self._json_vocabulary = None


def make_gemma_stack_factory(tokenizer):
    from diffusiongemma_constrained.gemma_token_bytes import (
        gemma_bpe_token_to_bytes, gemma_end_of_turn_token_id,
        validate_gemma_decoder_homomorphism,
    )
    if not validate_gemma_decoder_homomorphism(tokenizer).ok:
        raise ValueError("Gemma byte decoder contract failed")
    specials = set(tokenizer.all_special_ids)
    pieces = {t: gemma_bpe_token_to_bytes(tokenizer.convert_ids_to_tokens(t))
              for t in range(len(tokenizer)) if t not in specials}
    return StackBackendFactory(pieces, vocabulary_size=len(tokenizer),
                               eos_token_id=gemma_end_of_turn_token_id(tokenizer))


def register_kimi_stack_factory(pieces, *, vocabulary_size, pad_token_id, control_token_ids):
    """Register full Kimi for a tokenizer with verified atomic marker IDs."""
    from diffusiongemma_constrained.vllm_bridge import register_backend_factory
    factory = StackBackendFactory(pieces, vocabulary_size=vocabulary_size,
                                  eos_token_id=pad_token_id, protocol="kimi",
                                  control_token_ids=control_token_ids)
    register_backend_factory("stack_kimi", factory)
    return factory
