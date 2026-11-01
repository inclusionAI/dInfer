import torch
import gc
from contextlib import contextmanager
from typing import Optional, Dict, Any, List, Callable
import tqdm
import time
from sglang.srt.utils import (
    get_available_gpu_memory,
    get_bool_env_var,
    is_hip,
)
import bisect
try:
    from sglang.srt.layers.torchao_utils import save_gemlite_cache
except ImportError:
    # Recent SGLang removed this optional quantization-cache writer.
    # The missing helper only persists optional GemLite compilation caches.
    def save_gemlite_cache():
        return None

from sglang.srt.distributed import (
    get_tensor_model_parallel_rank,
    get_tp_group,
    set_custom_all_reduce,
)
from sglang.srt.distributed.parallel_state import GroupCoordinator, graph_capture
import logging
from .utils import KVCache
import os
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    set_graph_pool_id,
)
from sglang.srt.layers.dp_attention import (
    DpPaddingMode,
    get_attention_tp_rank,
    get_attention_tp_size,
    set_dp_buffer_len,
)
import math
from sglang.srt.custom_op import CustomOp
from sglang.srt.model_executor.cuda_graph_runner import model_capture_mode
from sglang.srt.utils.patch_torch import monkey_patch_torch_compile

# SGLang-specific imports for SGLangKV classes
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool, MHATokenToKVPool
from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    ForwardMode,
    CaptureHiddenMode,
)

_is_hip = is_hip()

logger = logging.getLogger(__name__)

# 假设的上下文管理器，用于在捕获期间冻结垃圾回收
@contextmanager
def freeze_gc(enable_cudagraph_gc: bool):
    """
    Optimize garbage collection during CUDA graph capture.
    Clean up, then freeze all remaining objects from being included
    in future collections if GC is disabled during capture.
    """
    gc.collect()
    should_freeze = not enable_cudagraph_gc
    if should_freeze:
        gc.freeze()
    try:
        yield
    finally:
        if should_freeze:
            gc.unfreeze()
            gc.collect()

def _to_torch(model: torch.nn.Module, reverse: bool, num_tokens: int):
    for sub in model._modules.values():
        if isinstance(sub, CustomOp):
            if reverse:
                sub.leave_torch_compile()
            else:
                sub.enter_torch_compile(num_tokens=num_tokens)
        if isinstance(sub, torch.nn.Module):
            _to_torch(sub, reverse, num_tokens)

def set_torch_compile_config():
    import torch._dynamo.config
    import torch._inductor.config
    torch._inductor.config.coordinate_descent_tuning = True
    torch._inductor.config.triton.unique_kernel_names = True
    torch._inductor.config.fx_graph_cache = True  # Experimental feature to reduce compilation times, will be on by default in future
    # FIXME: tmp workaround
    torch._dynamo.config.accumulated_cache_size_limit = 1024
    if hasattr(torch._dynamo.config, "cache_size_limit"):
        torch._dynamo.config.cache_size_limit = 1024
    monkey_patch_torch_compile()

@contextmanager
def patch_model(
    model: torch.nn.Module,
    enable_compile: bool,
    num_tokens: int,
    tp_group: GroupCoordinator,
):
    """Patch the model to make it compatible with with torch.compile"""
    backup_ca_comm = None

    try:
        if enable_compile:
            _to_torch(model, reverse=False, num_tokens=num_tokens)
            backup_ca_comm = tp_group.ca_comm
            # Use custom-allreduce here.
            # We found the custom allreduce is much faster than the built-in allreduce in torch,
            # even with ENABLE_INTRA_NODE_COMM=1.
            # tp_group.ca_comm = None
            yield torch.compile(
                torch.no_grad()(model.forward),
                mode=os.environ.get(
                    "SGLANG_TORCH_COMPILE_MODE", "default"
                ),
                dynamic=_is_hip and get_bool_env_var("SGLANG_TORCH_DYNAMIC_SHAPE"),
            )
        else:
            yield model.forward
    finally:
        if enable_compile:
            _to_torch(model, reverse=True, num_tokens=num_tokens)
            tp_group.ca_comm = backup_ca_comm
            


# Reuse this memory pool across all cuda graph runners.
global_graph_memory_pool = None


def get_global_graph_memory_pool():
    return global_graph_memory_pool


def set_global_graph_memory_pool(val):
    global global_graph_memory_pool
    global_graph_memory_pool = val


# ============================================================================
# Original ModelRunner and CudaGraphRunner rely on the naive KV-cache management
# ============================================================================

class ModelRunner:
    """ModelRunner with naive KV-cache management."""
    
    def __init__(self, model: torch.nn.Module, device: str = "cuda", enable_cuda_graph: bool = True, supported_batch_sizes: Optional[list] = None, server_args=None,
            max_length=2048, block_length=32, prefill_lengths=[64, 96, 128], decoding_lengths=[32], enable_compile=True, cache_lengths=None, use_cross_block=True):
        self.model = model.to(device)
        device = str(device)
        self.server_args = server_args
        if device.startswith("cuda:"):
            self.device = "cuda"
            self.gpu_id = int(device.split(":")[1])
        else:
            self.device = device
            self.gpu_id = torch.cuda.current_device()
        self.enable_compile = enable_compile
        self.enable_cuda_graph = enable_cuda_graph and (device != "cpu") # disable when device is CPU 
        self.supported_batch_sizes = supported_batch_sizes or [1, ] 
        if cache_lengths is None:
            # we need to make sure the maximum length of buffer >= max_length and align to power of 2
            # we capture cache lengths ranging from 128 to 128 * 2**n, where n ensures that 128 * 2**n >= max_length
            self.max_length = max_length
            n = int(math.log2((self.max_length-1) // 128)) + 1
            cache_lengths = [128 * 2**i for i in range(n+1)]
        self.max_length = max(max_length, max(cache_lengths))

        self.block_length = block_length
        self.prefill_lengths=prefill_lengths
        self.decoding_lengths = decoding_lengths
        self.cache_lengths = cache_lengths
        self.use_cross_block = use_cross_block
        if block_length not in decoding_lengths:
            self.decoding_lengths.append(block_length)
        # 设置模型为评估模式
        self.model.eval()
        self.tp_group = get_tp_group()
        set_custom_all_reduce(True)
        self.initialize()

    def initialize(self):
        x = torch.arange(self.block_length, dtype=torch.long, device=self.device).unsqueeze(0)
        self.forward_normal(x, use_cache=True)
        self.init_device_graphs()
        

    def init_device_graphs(self):
        """Capture device graphs."""
        self.graph_runner = None
        self.graph_mem_usage = 0

        tic = time.perf_counter()
        before_mem = get_available_gpu_memory(self.device, self.gpu_id)
        logger.info(
            f"Capture {'cpu graph' if self.device == 'cpu' else 'cuda graph'} begin. This can take up to several minutes. avail mem={before_mem:.2f} GB"
        )
        self.graph_runner = CudaGraphRunner(self)

        after_mem = get_available_gpu_memory(self.device, self.gpu_id)
        self.graph_mem_usage = before_mem - after_mem
        logger.info(
            f"Capture {'cpu graph' if self.device == 'cpu' else 'cuda graph'} end. Time elapsed: {time.perf_counter() - tic:.2f} s. "
            f"mem usage={self.graph_mem_usage:.2f} GB. avail mem={after_mem:.2f} GB."
        )

    def forward_normal(
        self,
        input_ids: torch.Tensor = None,
        position_ids: torch.Tensor = None,
        inputs_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[torch.Tensor] = None,
        past_key_values=None,
        replace_position: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        backup_ca_comm = self.tp_group.ca_comm
        if attention_mask is not None and past_key_values is not None:
            attention_mask_partial = torch.zeros((attention_mask.shape[0], attention_mask.shape[1], 
                        past_key_values.shape[4]), dtype=torch.bool, device=attention_mask.device)
            attention_mask_partial[:, :, :attention_mask.shape[2]] = attention_mask
            attention_mask = attention_mask_partial
        ret = self.model.forward(
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
            past_key_values=past_key_values,
            replace_position=replace_position,
            use_cache=use_cache,
            attention_mask=attention_mask,
        )
        self.tp_group.ca_comm = backup_ca_comm

        return ret
    
    def forward(
        self,
        input_ids: torch.Tensor = None,
        position_ids: torch.Tensor = None,
        inputs_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[torch.Tensor] = None,
        past_key_values=None,
        replace_position: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = False,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        if attention_mask is not None:
            attention_mask = attention_mask.bool()
        if isinstance(past_key_values, KVCache):
            past_key_values = past_key_values._data
        
        is_decode_phase = input_ids is not None and use_cache==True and past_key_values is not None
        length = input_ids.shape[1]
        if past_key_values is not None:
            cache_length = past_key_values.shape[4]
        else:
            cache_length = 0

        can_run_graph = bool(
            self.graph_runner
            and self.graph_runner.can_run(input_ids, position_ids, past_key_values, is_decode_phase, length, cache_length)
        )
        if can_run_graph and self.enable_cuda_graph:
            logger.debug('run cuda graph')
            ret = self.graph_runner.replay(
                input_ids=input_ids,
                position_ids=position_ids,
                past_key_values=past_key_values,
                is_decode_phase=is_decode_phase,
                length=length,
                attention_mask=attention_mask,
                cache_length=cache_length,
            )
            return ret

        logger.debug('run normal')
        ret = self.forward_normal(input_ids, position_ids, inputs_embeds, pp_proxy_tensors, past_key_values, replace_position, use_cache, attention_mask)
        return ret
    
    def __call__(self, *args, **kwds):
        return self.forward(*args, **kwds)
        
        
        
class CudaGraphRunner:
    """CudaGraphRunner with naive KV-cache management."""
    
    def __init__(self, model_runner: ModelRunner):
        self.model_runner = model_runner
        self.capture_bs, self.compile_bs = model_runner.supported_batch_sizes, model_runner.supported_batch_sizes
        self.device = model_runner.device
        self.device_module = torch.get_device_module(self.device)
        self.graphs = {}
        self.output_buffers = {}
        self.disable_padding = False

        self.max_bs = max(self.capture_bs)
        self.seq_len_fill_value = 0
        self.num_tokens_per_bs = self.model_runner.block_length
        self.prefill_lengths = model_runner.prefill_lengths
        self.cache_lengths = model_runner.cache_lengths
        self.decoding_lengths = model_runner.decoding_lengths
        self.max_num_token = self.max_bs * max(self.num_tokens_per_bs*2, max(self.prefill_lengths))
        self.tp_size = get_attention_tp_size()
        self.enable_compile = model_runner.enable_compile
        if self.enable_compile:
            set_torch_compile_config()
        with torch.device(self.device):
            self.input_ids = torch.zeros((self.max_num_token,), dtype=torch.int64)
            self.position_ids = torch.zeros((self.max_num_token,), dtype=torch.int64)
            num_layers = self.model_runner.model.config.num_hidden_layers
            num_kv_heads = self.model_runner.model.config.num_key_value_heads
            num_heads = self.model_runner.model.config.num_attention_heads
            head_dim = self.model_runner.model.config.hidden_size // num_heads
            self.past_key_values = torch.zeros((num_layers, 2, self.max_bs, max(1, num_kv_heads//self.tp_size), self.model_runner.max_length, head_dim), dtype=torch.bfloat16)
            self.attention_mask = torch.ones((self.max_bs, self.model_runner.max_length, self.model_runner.max_length), dtype=torch.bool)
            self.attention_mask[0, 0, 0] = False # make sure self.attention_mask is not all False or all True to avoid potential op select problem
        # Capture
        if self.model_runner.enable_cuda_graph:
            try:
                with model_capture_mode():
                    self.capture()
            except RuntimeError as e:
                raise Exception(
                    f"Capture cuda graph failed: {e}\n"
                )
            
    def _capture_graph(self, graph, pool, stream, run_once_fn):
        with self.device_module.graph(graph, pool=pool, stream=stream):
            out = run_once_fn()
        return out

    def _create_device_graph(self):
        return torch.cuda.CUDAGraph()
    
    def capture(self) -> None:
        # Trigger CUDA graph capture for specific shapes.
        # Capture the large shapes first so that the smaller shapes
        # can reuse the memory pool allocated for the large shapes.
        with freeze_gc(
            self.model_runner.server_args.enable_cudagraph_gc
        ), graph_capture() as graph_capture_context:
            self.stream = graph_capture_context.stream
            avail_mem = get_available_gpu_memory(
                self.model_runner.device,
                self.model_runner.gpu_id,
                empty_cache=False,
            )
            # Reverse the order to enable better memory sharing across cuda graphs.
            logger.info('capture batch sizes', self.capture_bs)
            for bs in reversed(self.capture_bs):
                capture_cache_length_range = (
                    tqdm.tqdm(list(reversed(self.cache_lengths)))
                    if get_tensor_model_parallel_rank() == 0
                    else reversed(self.cache_lengths)
                )
                for cache_length in capture_cache_length_range:
                    length = self.model_runner.block_length
                    if get_tensor_model_parallel_rank() == 0:
                        avail_mem = get_available_gpu_memory(
                            self.model_runner.device,
                            self.model_runner.gpu_id,
                            empty_cache=False,
                        )
                        capture_cache_length_range.set_description(
                            f"Capturing batches ({bs=} {length=} {cache_length=} {avail_mem=:.2f} GB)"
                        )

                    with patch_model(
                        self.model_runner.model,
                        bs in self.compile_bs and self.enable_compile,
                        num_tokens=bs * length,
                        tp_group=self.model_runner.tp_group,
                    ) as forward:
                        (
                            graph,
                            output_buffers,
                        ) = self.capture_one_batch_size(bs, forward, True, length, cache_length)
                        self.graphs[(bs, True, length, cache_length)] = graph
                        self.output_buffers[(bs, True, length, cache_length)] = output_buffers

                    # Save gemlite cache after each capture
                    save_gemlite_cache()

                    if self.model_runner.use_cross_block:
                        length = self.model_runner.block_length*2
                        if get_tensor_model_parallel_rank() == 0:
                            avail_mem = get_available_gpu_memory(
                                self.model_runner.device,
                                self.model_runner.gpu_id,
                                empty_cache=False,
                            )
                            capture_cache_length_range.set_description(
                                f"Capturing batches ({bs=} {length=} {cache_length=} {avail_mem=:.2f} GB)"
                            )

                        with patch_model(
                            self.model_runner.model,
                            bs in self.compile_bs and self.enable_compile,
                            num_tokens=bs * length,
                            tp_group=self.model_runner.tp_group,
                        ) as forward:
                            (
                                graph,
                                output_buffers,
                            ) = self.capture_one_batch_size(bs, forward, True, length, cache_length, use_mask = True)
                            self.graphs[(bs, True, length, cache_length)] = graph
                            self.output_buffers[(bs, True, length, cache_length)] = output_buffers

                        # Save gemlite cache after each capture
                        save_gemlite_cache()
            print('finished capturing decode')

            capture_prefilling_range = (
                tqdm.tqdm(list(self.prefill_lengths))
                if get_tensor_model_parallel_rank() == 0
                else self.prefill_lengths
            )
            # we only need to capture the max (mini) batch size for prefilling, only the last batch may contain one
            # other number of sequences and need a different prefilling batch size, we don't need to capture it
            bs = max(self.capture_bs)
            for length in capture_prefilling_range:
                if get_tensor_model_parallel_rank() == 0:
                    avail_mem = get_available_gpu_memory(
                        self.model_runner.device,
                        self.model_runner.gpu_id,
                        empty_cache=False,
                    )
                    capture_prefilling_range.set_description(
                        f"Capturing prefilling batches ({bs=} {length=} {avail_mem=:.2f} GB)"
                        )
                with patch_model(
                    self.model_runner.model,
                    False,
                    num_tokens=bs * length,
                    tp_group=self.model_runner.tp_group,
                ) as forward:
                    (
                        graph,
                        output_buffers,
                    ) = self.capture_one_batch_size(bs, forward, False, length, use_mask=True)
                    self.graphs[(bs, False, length, 0)] = graph
                    self.output_buffers[(bs, False, length, 0)] = output_buffers

                # Save gemlite cache after each capture
                save_gemlite_cache()

    def capture_one_batch_size(self, bs: int, forward: Callable, is_decode_phase:bool=True, length:int=0, cache_length:int=0, use_mask:bool=False):
        graph = self._create_device_graph()
        stream = self.stream
        num_tokens_per_bs = length
        num_tokens = bs * num_tokens_per_bs

        # Graph inputs
        input_ids = self.input_ids[:num_tokens].view(bs, num_tokens_per_bs)
        position_ids = self.position_ids[:num_tokens].view(bs, num_tokens_per_bs)
        # print(input_ids.shape)
        if is_decode_phase:
            past_key_values = self.past_key_values[:, :, :bs, :, :cache_length]
        else:
            past_key_values=None
        
        attn_mask=None
        if use_mask:
            if not is_decode_phase:
                attn_mask = self.attention_mask[:bs, :num_tokens_per_bs, :num_tokens_per_bs]
            else:
                attn_mask = self.attention_mask[:bs, :num_tokens_per_bs, :cache_length]

        # Run and capture
        def run_once():
            # print('run once', input_ids.shape, position_ids.shape, past_key_values.shape)
            logits_output = forward(
                input_ids=input_ids,
                position_ids=position_ids,
                inputs_embeds=None,
                pp_proxy_tensors=None,
                past_key_values=past_key_values,
                replace_position=(0, 0),
                use_cache=True,
                attention_mask=attn_mask,
            )
            return logits_output

        for _ in range(2):
            self.device_module.synchronize()
            self.model_runner.tp_group.barrier()
            run_once()

        if get_global_graph_memory_pool() is None:
            set_global_graph_memory_pool(self.device_module.graph_pool_handle())
        # Set graph pool id globally to be able to use symmetric memory
        set_graph_pool_id(get_global_graph_memory_pool())
        out = self._capture_graph(
            graph, get_global_graph_memory_pool(), stream, run_once
        )

        return graph, out

    def can_run(self, input_ids, position_ids, past_key_values, is_decode_phase=True, length=0, cache_length=0):
        cuda_graph_bs = input_ids.shape[0]
        is_bs_supported = (cuda_graph_bs, is_decode_phase, length, cache_length) in self.graphs.keys()
        if not self.disable_padding and is_decode_phase:
            is_bs_supported = is_bs_supported or (self.max_bs, is_decode_phase, length, cache_length) in self.graphs.keys()
        if is_bs_supported == False:
            logger.debug('not supported', cuda_graph_bs, is_decode_phase, length, cache_length, self.graphs.keys())
        return is_bs_supported


    def replay_prepare(self, input_ids, position_ids, past_key_values, is_decode_phase, length, attention_mask, cache_length):
        raw_bs = input_ids.shape[0]
        raw_num_token = raw_bs * length

        # 查找最接近的支持的 bs
        index = bisect.bisect_left(self.capture_bs, raw_bs)
        bs = self.capture_bs[index]

        # 拷贝真实数据到静态 buffer
        self.input_ids[:raw_num_token].copy_(input_ids.flatten())
        self.position_ids[:raw_num_token].copy_(position_ids.flatten())
        if is_decode_phase:
            minimal_length = min(self.past_key_values.shape[4], past_key_values.shape[4], cache_length)
            self.past_key_values[:, :, :, :, minimal_length:].fill_(0)
            self.past_key_values[:, :, :raw_bs, :, :minimal_length].copy_(past_key_values[:, :, :, :, :minimal_length])
        if attention_mask is not None:
            minimal_length = min(self.attention_mask.shape[2], attention_mask.shape[2])
            self.attention_mask[:raw_bs, :length, :minimal_length].copy_(attention_mask[:, :, :minimal_length])
        self.raw_bs = raw_bs
        self.raw_num_token = raw_num_token
        self.bs = bs
        self.is_decode_phase = is_decode_phase
        self.length = length


    def replay(
        self, input_ids, position_ids, past_key_values, is_decode_phase, length, attention_mask, cache_length
    ):
        self.replay_prepare(input_ids, position_ids, past_key_values, is_decode_phase, length, attention_mask, cache_length)

        # Replay
        self.graphs[(self.bs, is_decode_phase, length, cache_length)].replay()

        output = self.output_buffers[(self.bs, is_decode_phase, length, cache_length)]
        return output


###############################################################################
# SGLang KV-cache Management Classes (inherit from original classes)
# These classes extend the original implementation to use SGLang's FlashInfer
# attention backend for KV-cache management
###############################################################################

class ModelRunnerSGLangKV(ModelRunner):
    """
    ModelRunner with SGLang KV-cache management.
    
    Extends the original ModelRunner to use SGLang's FlashInfer attention backend
    for KV-cache management instead of the naive approach.
    """
    
    def __init__(self, model: torch.nn.Module, device: str = "cuda", enable_cuda_graph: bool = True, 
                 supported_batch_sizes: Optional[list] = None, enable_compile: bool = True, 
                 server_args=None, max_length=2048, block_length=32):
        self.model = model.to(device)
        device = str(device)
        self.server_args = server_args
        if device.startswith("cuda:"):
            self.device = "cuda"
            self.gpu_id = int(device.split(":")[1])
        else:
            self.device = device
            self.gpu_id = torch.cuda.current_device()
        self.enable_compile = enable_compile
        self.enable_cuda_graph = enable_cuda_graph and (device != "cpu") # CPU 模式下禁用
        self.supported_batch_sizes = supported_batch_sizes or [1, ] # 默认支持的 batch sizes
        self.max_length = max_length
        self.block_length = block_length
        # 设置模型为评估模式        
        self.model.eval()
        self.tp_group = get_tp_group()
        # self.cuda_graph_runners = {}
        set_custom_all_reduce(True)
        self.initialize()
        
    def initialize(self):
        # SGLang-specific attributes
        self.page_size = getattr(self.server_args, "page_size", 16)  # Use paged KV cache with default page_size=16 for FlashInfer
        assert self.block_length % self.page_size == 0, "Now we require block_length to be multiple of page_size for paged KV cache"
        
        # Store model config
        self.model_config = getattr(self.model, "config", None)
        
        # Set dtype from model_config (FlashInferAttnBackend requires this)
        self.dtype = getattr(
            self.model_config, "torch_dtype", 
            getattr(self.model_config, "dtype", torch.bfloat16)
        )
        
        # Initialize SGLang memory pool and attention backend
        self.init_memory_pool()
        self.init_attention_backend()

        # Warmup forward with a dummy ForwardBatch
        self._warmup_forward()
        
        # Initialize CUDA graphs
        self.init_device_graphs()

    def _warmup_forward(self):
        """Warmup forward pass with a dummy ForwardBatch."""
        bs = 1
        num_tokens = self.block_length
        
        with torch.device(self.device):
            input_ids = torch.randint(0, 100, (num_tokens,), dtype=torch.int64).unsqueeze(0)  # [1, block_length]
            positions = torch.arange(num_tokens, dtype=torch.int64).unsqueeze(0)  # [1, block_length]
            req_pool_indices = torch.arange(bs, dtype=torch.int32)
            seq_lens = torch.full((bs,), num_tokens, dtype=torch.int32)
            seq_lens_cpu = torch.full((bs,), num_tokens, dtype=torch.int32)
            out_cache_loc = torch.randint(0, self.max_total_tokens, (num_tokens,), dtype=torch.int64)
        
        # Create ForwardBatch for warmup
        forward_batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=bs,
            input_ids=input_ids,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool=self.token_to_kv_pool,
            attn_backend=self.attn_backend,
            out_cache_loc=out_cache_loc,
            seq_lens_sum=num_tokens,
            positions=positions,
            global_num_tokens_gpu=None,
            dp_padding_mode=DpPaddingMode.get_default_mode_in_cuda_graph(),
            capture_hidden_mode=CaptureHiddenMode.NULL,
            global_forward_mode=ForwardMode.EXTEND,
        )
        
        # Set extend lens for diffusion (prefix=0 for first block)
        prefix = torch.zeros(bs, dtype=torch.int32, device=self.device)
        extend = torch.full((bs,), num_tokens, dtype=torch.int32, device=self.device)
        forward_batch.extend_prefix_lens = prefix
        forward_batch.extend_prefix_lens_cpu = prefix.detach().to("cpu").tolist()
        forward_batch.extend_seq_lens = extend
        forward_batch.extend_seq_lens_cpu = extend.detach().to("cpu").tolist()
        forward_batch.is_diffusion = True
        
        # Warmup forward
        self.forward_normal(
            input_ids=input_ids,
            position_ids=positions,
            use_cache=True,
            forward_batch=forward_batch,
        )

    def init_memory_pool(self):
        """Initialize SGLang memory pools for KV-cache with GPU memory awareness.
        
        This method profiles available GPU memory and calculates the appropriate
        KV cache size to avoid OOM errors. Similar to SGLang's profile_max_num_token approach.
        """
        kv_dtype_str = getattr(self.server_args, "kv_cache_dtype", "auto")
        self.kv_cache_dtype = self._parse_kv_dtype(kv_dtype_str)
        enable_memory_saver = getattr(self.server_args, "enable_memory_saver", False)
        self.max_batch_size = max(self.supported_batch_sizes)
        
        # Get model config values for KV cache size calculation
        head_dim = self.model.config.hidden_size // self.model.config.num_attention_heads
        num_kv_heads = max(1, self.model.config.num_key_value_heads // get_attention_tp_size())
        num_layers = self.model.config.num_hidden_layers
        
        # Calculate KV cache memory per token (similar to SGLang's cell_size calculation)
        # For MHA: num_kv_heads * head_dim * num_layers * 2 (K and V) * dtype_size
        kv_cache_dtype_size = torch._utils._element_size(self.kv_cache_dtype)
        cell_size = num_kv_heads * head_dim * num_layers * 2 * kv_cache_dtype_size
        
        # Calculate requested max_total_tokens
        requested_max_total_tokens = self.max_batch_size * self.max_length
        requested_kv_memory_gb = (requested_max_total_tokens * cell_size) / (1 << 30)
        
        # Get available GPU memory
        available_gpu_memory = get_available_gpu_memory(self.device, self.gpu_id)
        
        # Get mem_fraction_static from server_args (default 0.8, similar to SGLang)
        mem_fraction_static = getattr(self.server_args, "mem_fraction_static", 0.8)
        
        # Calculate maximum tokens that can fit in available memory
        # Leave some headroom for CUDA graphs and other allocations
        usable_memory_gb = available_gpu_memory * mem_fraction_static
        max_tokens_by_memory = int(usable_memory_gb * (1 << 30) // cell_size)
        
        # Align to page_size
        max_tokens_by_memory = (max_tokens_by_memory // self.page_size) * self.page_size
        
        # Determine final max_total_tokens
        if requested_max_total_tokens > max_tokens_by_memory:
            logger.warning(
                f"Requested KV cache size ({requested_max_total_tokens} tokens, {requested_kv_memory_gb:.2f} GB) "
                f"exceeds available GPU memory ({available_gpu_memory:.2f} GB * {mem_fraction_static} = {usable_memory_gb:.2f} GB). "
                f"Reducing to {max_tokens_by_memory} tokens."
            )
            self.max_total_tokens = max_tokens_by_memory
        else:
            self.max_total_tokens = requested_max_total_tokens
        
        # Validate max_total_tokens
        if self.max_total_tokens <= 0:
            raise RuntimeError(
                f"Not enough GPU memory for KV cache allocation. "
                f"Available: {available_gpu_memory:.2f} GB, "
                f"Usable (mem_fraction_static={mem_fraction_static}): {usable_memory_gb:.2f} GB, "
                f"Required per token: {cell_size} bytes. "
                f"Please try: 1) Reduce max_batch_size or max_length, "
                f"2) Increase mem_fraction_static, "
                f"3) Free up GPU memory."
            )
        
        # Ensure max_total_tokens is at least enough for one batch
        min_required_tokens = self.max_batch_size * self.block_length
        if self.max_total_tokens < min_required_tokens:
            raise RuntimeError(
                f"Allocated KV cache size ({self.max_total_tokens} tokens) is smaller than "
                f"minimum required ({min_required_tokens} tokens = max_batch_size * block_length). "
                f"Please reduce max_batch_size ({self.max_batch_size}) or block_length ({self.block_length}), "
                f"or free up GPU memory."
            )
        
        actual_kv_memory_gb = (self.max_total_tokens * cell_size) / (1 << 30)
        logger.info(
            f"KV cache memory pool initialized: max_total_tokens={self.max_total_tokens}, "
            f"KV cache memory={actual_kv_memory_gb:.2f} GB, "
            f"available GPU memory={available_gpu_memory:.2f} GB"
        )
        
        self.req_to_token_pool = ReqToTokenPool(
            size=self.max_batch_size,
            max_context_len=self.max_length,
            device=self.device,
            enable_memory_saver=enable_memory_saver,
        )
        
        self.token_to_kv_pool = MHATokenToKVPool(
            size=self.max_total_tokens,
            page_size=self.page_size,
            dtype=self.kv_cache_dtype,
            head_num=num_kv_heads,
            head_dim=head_dim,
            layer_num=num_layers,
            device=self.device,
            enable_memory_saver=enable_memory_saver,
        )
        
        self.token_to_kv_pool_allocator = PagedTokenToKVPoolAllocator(
            self.max_total_tokens,
            page_size=self.page_size,
            dtype=self.kv_cache_dtype,
            device=self.device,
            kvcache=self.token_to_kv_pool,
            need_sort=False,
        )

    def init_attention_backend(self):
        """Initialize FlashInfer attention backend."""
        if self.server_args is None:
            return

        # Ensure context_len is set (FlashInferAttnBackend requires this)
        if not hasattr(self.model_config, "context_len") or self.model_config.context_len is None:
            self.model_config.context_len = getattr(
                self.server_args, "max_model_len", self.max_length
            )

        # Set attention architecture (FlashInferAttnBackend checks this)
        if not hasattr(self.model_config, "attention_arch"):
            self.model_config.attention_arch = AttentionArch.MHA

        # Set encoder_decoder flag (FlashInferAttnBackend checks this)
        if not hasattr(self.model_config, "is_encoder_decoder"):
            self.model_config.is_encoder_decoder = getattr(
                self.model_config, "is_encoder_decoder", False
            )

        # Set multimodal flag (FlashInferAttnBackend requires this)
        if not hasattr(self.model_config, "is_multimodal"):
            self.model_config.is_multimodal = False

        # Set hf_config reference (FlashInferAttnBackend accesses this for architecture checks)
        # Use the original config saved before modifications to avoid circular reference
        # and prevent pollution of the original config with our added attributes
        if not hasattr(self.model_config, "hf_config"):
            self.model_config.hf_config = self.model.config

        # Set head_dim (FlashInferAttnBackend requires this)
        if not hasattr(self.model_config, "head_dim"):
            self.model_config.head_dim = (
                self.model_config.hidden_size // self.model_config.num_attention_heads
            )

        # Add get_num_kv_heads method if not present (FlashInferAttnBackend calls this)
        if not hasattr(self.model_config, "get_num_kv_heads"):
            def get_num_kv_heads(tensor_parallel_size):
                total_num_kv_heads = getattr(
                    self.model_config, "num_key_value_heads",
                    self.model_config.num_attention_heads
                )
                return max(1, total_num_kv_heads // tensor_parallel_size)
            self.model_config.get_num_kv_heads = get_num_kv_heads

        self.sliding_window_size = getattr(self.model_config, "sliding_window_size", None)
        self.is_hybrid = getattr(self.model_config, "is_hybrid", False)
        self.attention_chunk_size = getattr(self.model_config, "attention_chunk_size", None)
        
        self.attn_backend = FlashInferAttnBackend(self)

    def _parse_kv_dtype(self, dtype_str: str):
        """Parse KV cache dtype string to torch dtype."""
        mapping = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "auto": torch.bfloat16,
        }
        return mapping.get(dtype_str.lower(), torch.bfloat16)

    def init_device_graphs(self):
        """Override to use CudaGraphRunnerSGLangKV."""
        self.graph_runner = None
        self.graph_mem_usage = 0

        tic = time.perf_counter()
        before_mem = get_available_gpu_memory(self.device, self.gpu_id)
        logger.info(
            f"Capture {'cpu graph' if self.device == 'cpu' else 'cuda graph'} begin. This can take up to several minutes. avail mem={before_mem:.2f} GB"
        )
        self.graph_runner = CudaGraphRunnerSGLangKV(self)

        after_mem = get_available_gpu_memory(self.device, self.gpu_id)
        self.graph_mem_usage = before_mem - after_mem
        logger.info(
            f"Capture {'cpu graph' if self.device == 'cpu' else 'cuda graph'} end. Time elapsed: {time.perf_counter() - tic:.2f} s. "
            f"mem usage={self.graph_mem_usage:.2f} GB. avail mem={after_mem:.2f} GB."
        )

    def forward_normal(
        self,
        input_ids: torch.Tensor = None,
        position_ids: torch.Tensor = None,
        inputs_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[torch.Tensor] = None,
        past_key_values=None,  # Ignored in SGLang mode
        replace_position: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        attention_mask: Optional[torch.Tensor] = None,
        forward_batch: Optional[ForwardBatch] = None,
    ):
        """Forward pass with SGLang KV-cache management."""
        backup_ca_comm = self.tp_group.ca_comm
        # Only enter torch compile mode if enable_compile is True
        # Note: _to_torch switches CustomOp to forward_native which doesn't support fused_set_kv_buffer
        if self.enable_compile:
            _to_torch(self.model, reverse=False, num_tokens=input_ids.numel())
        
        assert self.attn_backend is not None, "Attention backend is not initialized."
        assert forward_batch is not None, "ForwardBatch must be provided using SGLang KV-cache management."
        forward_batch.attn_backend = self.attn_backend
        self.attn_backend.init_forward_metadata(forward_batch)
        ret = self.model.forward(
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
            past_key_values=past_key_values,
            replace_position=replace_position,
            use_cache=use_cache,
            attention_mask=attention_mask,            forward_batch=forward_batch,
        )
        
        self.tp_group.ca_comm = backup_ca_comm
        return ret

    def forward(
        self,
        input_ids: torch.Tensor = None,
        position_ids: torch.Tensor = None,
        inputs_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[torch.Tensor] = None,
        past_key_values=None,  # Ignored in SGLang mode
        replace_position: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        attention_mask: Optional[torch.Tensor] = None,
        forward_batch: Optional[ForwardBatch] = None,
    ):
        """Forward pass with SGLang KV-cache management."""
        # Check if we can use CUDA graph
        is_decode_phase = (
            input_ids is not None
            and input_ids.shape[1] == self.block_length
        )
        
        if (
            is_decode_phase
            and self.graph_runner
            and self.enable_cuda_graph
            and forward_batch is not None
        ):
            if self.graph_runner.can_run(forward_batch):
                # Check if we can skip attention backend init (for diffusion iterations within same block)
                skip_attn_backend_init = getattr(forward_batch, 'skip_attn_backend_init', False)
                return self.graph_runner.replay(forward_batch, skip_attn_backend_init=skip_attn_backend_init)
        
        # Normal forward
        return self.forward_normal(
            input_ids=input_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
            past_key_values=past_key_values,
            replace_position=replace_position,
            use_cache=use_cache,
            attention_mask=attention_mask,
            forward_batch=forward_batch,
        )

    def __call__(self, *args, **kwds):
        return self.forward(*args, **kwds)


class CudaGraphRunnerSGLangKV(CudaGraphRunner):
    """
    CudaGraphRunner with SGLang KV-cache management.
    
    Extends the original CudaGraphRunner to use ForwardBatch for CUDA graph
    capture and replay with SGLang's FlashInfer attention backend.
    """
    
    def __init__(self, model_runner: ModelRunnerSGLangKV):
        # Store model_runner reference first
        self.model_runner = model_runner
        self.device = model_runner.device
        self.device_module = torch.get_device_module(self.device)
        self.graphs = {}
        self.output_buffers = {}
        self.disable_padding = getattr(model_runner.server_args, "disable_cuda_graph_padding", False)

        # Batch sizes to capture
        self.capture_bs = sorted(set(model_runner.supported_batch_sizes))
        self.compile_bs = sorted(set(model_runner.supported_batch_sizes))

        # SGLang-specific attributes
        self.capture_forward_mode = ForwardMode.EXTEND
        self.capture_hidden_mode = CaptureHiddenMode.NULL
        
        # Attention backend
        self.max_bs = max(self.capture_bs)
        self.num_tokens_per_bs = self.model_runner.block_length
        self.max_num_token = self.max_bs * self.num_tokens_per_bs
        if self.model_runner.attn_backend is not None:
            self.model_runner.attn_backend.init_cuda_graph_state(
                self.max_bs, self.max_num_token
            )
        # self.seq_len_fill_value = (
        #     self.model_runner.attn_backend.get_cuda_graph_seq_len_fill_value()
        # )
        self.seq_len_fill_value = self.num_tokens_per_bs

        self.seq_lens_cpu = torch.full(
            (self.max_bs,), self.seq_len_fill_value, dtype=torch.int32
        )
        
        self.enable_compile = model_runner.enable_compile
        if self.enable_compile:
            set_torch_compile_config()

        with torch.device(self.device):
            self.input_ids = torch.zeros(self.max_num_token, dtype=torch.int64)
            self.positions = torch.zeros(self.max_num_token, dtype=torch.int64)
            self.req_pool_indices = torch.zeros(self.max_bs, dtype=torch.int32)
            self.seq_lens = torch.full(
                (self.max_bs,), self.seq_len_fill_value, dtype=torch.int32
            )
            self.out_cache_loc = torch.zeros(self.max_num_token, dtype=torch.int64)
            # prefix_lens for diffusion padding support
            self.prefix_lens = torch.zeros(self.max_bs, dtype=torch.int32)
        
        # Capture CUDA graphs
        try:
            with model_capture_mode():
                self.capture()
        except RuntimeError as e:
            raise Exception(f"Capture cuda graph failed: {e}\n")
    
    def capture(self) -> None:
        # Trigger CUDA graph capture for specific shapes.
        # Capture the large shapes first so that the smaller shapes
        # can reuse the memory pool allocated for the large shapes.
        with freeze_gc(
            self.model_runner.server_args.enable_cudagraph_gc
        ), graph_capture() as graph_capture_context:
            self.stream = graph_capture_context.stream
            avail_mem = get_available_gpu_memory(
                self.model_runner.device,
                self.model_runner.gpu_id,
                empty_cache=False,
            )
            # Reverse the order to enable better memory sharing across cuda graphs.
            capture_range = (
                tqdm.tqdm(list(reversed(self.capture_bs)))
                if get_tensor_model_parallel_rank() == 0
                else reversed(self.capture_bs)
            )
            for i, bs in enumerate(capture_range):
                if get_tensor_model_parallel_rank() == 0:
                    avail_mem = get_available_gpu_memory(
                        self.model_runner.device,
                        self.model_runner.gpu_id,
                        empty_cache=False,
                    )
                    capture_range.set_description(
                        f"Capturing batches ({bs=} {avail_mem=:.2f} GB)"
                    )

                with patch_model(
                    self.model_runner.model,
                    bs in self.compile_bs and self.enable_compile,
                    num_tokens=bs * self.num_tokens_per_bs,
                    tp_group=self.model_runner.tp_group,
                ) as forward:
                    (
                        graph,
                        output_buffers,
                    ) = self.capture_one_batch_size(bs, forward)
                    self.graphs[bs] = graph
                    self.output_buffers[bs] = output_buffers

                # Save gemlite cache after each capture
                save_gemlite_cache()

    def capture_one_batch_size(self, bs: int, forward: Callable):
        """Capture CUDA graph for one batch size using ForwardBatch."""
        graph = self._create_device_graph()
        stream = self.stream
        num_tokens = bs * self.num_tokens_per_bs

        # Create ForwardBatch for capture
        forward_batch = ForwardBatch(
            forward_mode=self.capture_forward_mode,
            batch_size=bs,
            input_ids=self.input_ids[:num_tokens].view(bs, self.num_tokens_per_bs),
            req_pool_indices=self.req_pool_indices[:bs],
            seq_lens=self.seq_lens[:bs],
            seq_lens_cpu=self.seq_lens_cpu[:bs],
            req_to_token_pool=self.model_runner.req_to_token_pool,
            token_to_kv_pool=self.model_runner.token_to_kv_pool,
            attn_backend=self.model_runner.attn_backend,
            out_cache_loc=self.out_cache_loc[:num_tokens],
            seq_lens_sum=self.seq_lens[:bs].sum().item(),
            positions=self.positions[:num_tokens].view(bs, self.num_tokens_per_bs),
            global_num_tokens_gpu=None,
            dp_padding_mode=DpPaddingMode.get_default_mode_in_cuda_graph(),
            capture_hidden_mode=self.capture_hidden_mode,
            global_forward_mode=self.capture_forward_mode,
        )

        # Setup forward batch
        self.req_pool_indices[:bs].copy_(
            torch.arange(bs, dtype=torch.int32, device=self.device)
        )
        self.positions[:num_tokens] = torch.arange(
            self.num_tokens_per_bs, dtype=torch.int64, device=self.device
        ).repeat(bs)
        
        prefix = torch.zeros(bs, dtype=torch.int32, device=self.device)
        extend = torch.full((bs,), self.num_tokens_per_bs, dtype=torch.int32, device=self.device)
        forward_batch.extend_prefix_lens = prefix
        forward_batch.extend_prefix_lens_cpu = prefix.detach().to("cpu").tolist()
        forward_batch.extend_seq_lens = extend
        forward_batch.extend_seq_lens_cpu = extend.detach().to("cpu").tolist()
        forward_batch.is_diffusion = True

        # Initialize attention backend metadata for capture
        self.model_runner.attn_backend.init_forward_metadata_capture_cuda_graph(
            bs, num_tokens, self.req_pool_indices[:bs], self.seq_lens[:bs],
            None, self.capture_forward_mode, None, prefix,
        )

        def run_once():
            logits_output = forward(
                input_ids=forward_batch.input_ids,
                position_ids=forward_batch.positions,
                inputs_embeds=None,
                pp_proxy_tensors=None,
                past_key_values=None,
                replace_position=(0, 0),
                use_cache=True,
                attention_mask=None,
                forward_batch=forward_batch,
            )
            return logits_output

        # Warmup runs
        for _ in range(2):
            self.device_module.synchronize()
            self.model_runner.tp_group.barrier()
            run_once()

        # Capture graph
        if get_global_graph_memory_pool() is None:
            set_global_graph_memory_pool(self.device_module.graph_pool_handle())
        set_graph_pool_id(get_global_graph_memory_pool())
        
        out = self._capture_graph(graph, get_global_graph_memory_pool(), stream, run_once)
        return graph, out

    def can_run(self, forward_batch: ForwardBatch) -> bool:
        """Check if CUDA graph can run for the given ForwardBatch."""
        cuda_graph_bs = forward_batch.batch_size
        is_bs_supported = (
            cuda_graph_bs in self.graphs  # disable_padding 模式 → 必须 exact match
            if self.disable_padding
            else cuda_graph_bs <= self.max_bs  # padding 模式 → 可填充至最近更大的 graph
        )
        return (
            forward_batch.forward_mode == self.capture_forward_mode
            and is_bs_supported
        )
    
    def replay_prepare(self, forward_batch: ForwardBatch):
        """Prepare CUDA graph replay with the given ForwardBatch."""
        raw_bs = forward_batch.batch_size
        raw_num_token = raw_bs * self.num_tokens_per_bs

        # 查找最接近的支持的 bs (使用 bisect 找到 >= raw_bs 的最小值)
        index = bisect.bisect_left(self.capture_bs, raw_bs)
        bs = self.capture_bs[index]
        num_tokens = bs * self.num_tokens_per_bs

        # 如果需要 padding，先填充默认值
        if bs != raw_bs:
            self.seq_lens.fill_(self.seq_len_fill_value)
            self.out_cache_loc.zero_()
            self.seq_lens_cpu.fill_(self.seq_len_fill_value)

        # Copy data to static buffers (只拷贝实际数据部分)
        self.input_ids[:raw_num_token].copy_(forward_batch.input_ids.reshape(-1))
        self.positions[:raw_num_token].copy_(forward_batch.positions.reshape(-1))
        self.req_pool_indices[:raw_bs].copy_(forward_batch.req_pool_indices)
        self.seq_lens[:raw_bs].copy_(forward_batch.seq_lens)
        self.seq_lens_cpu[:raw_bs].copy_(forward_batch.seq_lens_cpu)
        self.out_cache_loc[:raw_num_token].copy_(forward_batch.out_cache_loc.reshape(-1))

        # Compute prefix_lens for diffusion: seq_lens - num_tokens_per_bs
        # 需要对整个 bs 范围计算 (包括 padding 部分)
        self.prefix_lens[:bs].copy_(self.seq_lens[:bs])
        self.prefix_lens[:bs] -= self.num_tokens_per_bs

        # Initialize attention backend metadata for replay
        # 注意：seq_lens_sum 需要加上 padding 部分
        seq_lens_sum = int(forward_batch.seq_lens_sum) + (bs - raw_bs) * self.seq_len_fill_value
        self.model_runner.attn_backend.init_forward_metadata_replay_cuda_graph(
            bs, self.req_pool_indices[:bs], self.seq_lens[:bs], seq_lens_sum,
            None, self.capture_forward_mode, None,
            seq_lens_cpu=self.seq_lens_cpu[:bs], prefix_lens=self.prefix_lens[:bs],
        )

        self.raw_bs = raw_bs
        self.raw_num_token = raw_num_token
        self.bs = bs

    def replay(self, forward_batch: ForwardBatch, skip_attn_backend_init: bool = False):
        """Replay CUDA graph with the given ForwardBatch.
        
        Args:
            forward_batch: The forward batch to replay with.
            skip_attn_backend_init: If True, skip attention backend metadata initialization.
                This is useful when only input_ids changed but seq_lens, out_cache_loc etc.
                remain the same (e.g., within the same diffusion block iterations).
        """
        if skip_attn_backend_init:
            # Only update input_ids, skip positions since they don't change within a block
            raw_num_token = forward_batch.batch_size * self.num_tokens_per_bs
            self.input_ids[:raw_num_token].copy_(forward_batch.input_ids.reshape(-1))
        else:
            self.replay_prepare(forward_batch)
        self.graphs[self.bs].replay()
        
        output = self.output_buffers[self.bs]
        
        # 如果有 padding，需要裁剪输出到实际的 batch size
        if self.bs != self.raw_bs:
            # 假设输出有 .logits 属性 (HuggingFace 风格)
            # logits shape: [bs, seq_len, vocab_size] -> [raw_bs, seq_len, vocab_size]
            if hasattr(output, 'logits') and output.logits is not None:
                # 创建新的输出对象，只包含实际数据
                # 使用切片视图避免拷贝
                from dataclasses import dataclass, fields
                from copy import copy
                
                # 浅拷贝输出对象，然后替换 logits
                new_output = copy(output)
                new_output.logits = output.logits[:self.raw_bs]
                
                # 如果有 hidden_states，也需要裁剪
                if hasattr(output, 'hidden_states') and output.hidden_states is not None:
                    new_output.hidden_states = output.hidden_states[:self.raw_bs]
                
                return new_output
        
        return output