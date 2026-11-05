"""DiffusionGemma vLLM lifecycle, without experiment paths or launch scripts."""

from __future__ import annotations

import logging
import os
import time

from ..config import CompilerConfig

DEFAULTS = {
    "policy": "max_legal_commit",
    "cpu_threads": 4,
    "cache_policy": "B",
    "schema_cache_capacity": 300,
    "canvas_length": 256,
    "max_denoising_steps": 48,
    "max_tokens": 2048,
    "max_model_len": 65536,
    "gpu_memory_utilization": 0.65,
    "seed": 0,
    "property_order": "any",
    "depth": 8,
    "environment_capacity": 65536,
    "stop_token_ids": (1, 106, 50),
    "reserved_token_ids": (0, 2, 3),
    "timing": False,
    "audit": False,
    "attention_backend": "TRITON_ATTN",
}


class GemmaRunner:
    """One model service and one outstanding request; usable as a context manager.

    Pass schema rows with model-rendered ``prompt_token_ids``. The caller owns
    dataset loading, prompt instructions and chat-template rendering.
    Cold compilation and persistent-runtime creation happen before request timing.
    Configure the dedicated model process before constructing this runner; it
    never overrides the caller's environment or enables vLLM serialization.
    """

    def __init__(self, model_path, settings=None):
        self.settings = {
            **DEFAULTS,
            **dict(settings or {}),
            "model_path": str(model_path),
        }
        self.model_path = str(model_path)
        config = self.settings
        if config.get("confidence", "model") not in ("model", "posterior"):
            raise ValueError("Gemma confidence must be model or posterior")
        if config.get("confidence") == "posterior" and config["policy"] == "max_legal_commit":
            raise ValueError("posterior confidence uses the MAP templates")
        for setting in ("timing", "audit"):
            if type(config[setting]) is not bool:
                raise TypeError(f"{setting} must be bool")
        if config["policy"] not in ("max_legal_commit", "map", "fast_map"):
            raise ValueError("Gemma policy must be max_legal_commit, map or fast_map")
        if config["policy"] in ("map", "fast_map"):
            if not config["reserved_token_ids"]:
                raise ValueError("Gemma MAP templates need an excluded numeric hole sentinel")
            numeric_mask = config.get("numeric_mask_token_id", config["reserved_token_ids"][0])
            if numeric_mask not in config["reserved_token_ids"]:
                raise ValueError(
                    "numeric_mask_token_id must be an excluded control; Gemma has no persistent holes"
                )
        if config["cache_policy"] not in ("A", "B", "C"):
            raise ValueError("cache_policy must be A, B or C")
        if type(config["schema_cache_capacity"]) is not int or config["schema_cache_capacity"] < 1:
            raise ValueError("schema_cache_capacity must be a positive integer")
        compiler_config = CompilerConfig(
            property_order=config["property_order"],
            depth=config["depth"],
            cpu_threads=config["cpu_threads"],
            semantic_loss=False,
        )
        config.update(compiler_config.settings())
        if type(config["canvas_length"]) is not int or config["canvas_length"] != 256:
            raise ValueError("The packaged native DiffusionGemma wiring uses a 256-token canvas")
        if (
            type(config["max_tokens"]) is not int
            or config["max_tokens"] <= 0
            or config["max_tokens"] % config["canvas_length"]
        ):
            raise ValueError("max_tokens must be a positive whole number of canvases")
        if config["cpu_threads"] != 4:
            raise ValueError("The measured optimized planner configuration requires four CPU threads")
        required_environment = {
            "FA_DECODE_PLANNER_CPU_THREADS": str(config["cpu_threads"]),
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",
        }
        missing = [
            f"{key}={value}" for key, value in required_environment.items() if os.environ.get(key) != value
        ]
        if missing:
            raise RuntimeError(
                "GemmaRunner requires explicit configuration of its dedicated "
                "model process: " + ", ".join(missing) + ". "
                "No environment values have been changed. Use GemmaAdapter "
                "to connect an existing caller-owned model service."
            )
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        # Validate sampling arguments before creating a model service.
        self.params = SamplingParams(
            max_tokens=config["max_tokens"],
            ignore_eos=False,
            stop_token_ids=list(config["stop_token_ids"]),
            skip_special_tokens=False,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model_started = time.perf_counter()
        self.llm = LLM(
            model=str(model_path),
            tensor_parallel_size=1,
            dtype="bfloat16",
            max_model_len=config["max_model_len"],
            max_num_seqs=1,
            gpu_memory_utilization=config["gpu_memory_utilization"],
            limit_mm_per_prompt={"image": 0, "audio": 0, "video": 0},
            enforce_eager=False,
            compilation_config={
                "mode": 0,
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [256],
                "max_cudagraph_capture_size": 256,
            },
            attention_config={"backend": config["attention_backend"]},
            diffusion_config={
                "canvas_length": 256,
                "max_denoising_steps": config["max_denoising_steps"],
            },
            override_generation_config={"max_new_tokens": None},
            enable_prefix_caching=False,
            seed=config["seed"],
        )
        self.model_load_seconds = time.perf_counter() - model_started
        self.closed = False
        try:
            actual_attention = self.llm.llm_engine.vllm_config.attention_config.backend.name
            if actual_attention != config["attention_backend"]:
                raise RuntimeError("Requested Gemma attention backend was not applied")
            from .gemma_worker import install

            self.runtime_info = self.llm.collective_rpc(install, args=(config,))[0]
        except BaseException as error:
            self._close_preserving(error)
            raise

    def _prompt(self, row):
        tokens = row.get("prompt_token_ids")
        if (
            not isinstance(tokens, (list, tuple))
            or not tokens
            or any(type(token) is not int or token < 0 for token in tokens)
        ):
            raise ValueError("GemmaRunner requires nonempty rendered integer prompt_token_ids")
        return list(tokens)

    def generate(self, row):
        if self.closed:
            raise RuntimeError("GemmaRunner is closed")
        tokens = self._prompt(row)
        if len(tokens) + self.settings["max_tokens"] > self.settings["max_model_len"]:
            raise ValueError("Prompt plus output budget exceeds max_model_len")
        prep = None
        try:
            from .gemma_worker import collect_request, prepare_case

            prep = self.llm.collective_rpc(prepare_case, args=(row,))[0]
            if prep.get("status") == "compiled_language_empty":
                return {
                    "case_id": row["case_id"],
                    "status": "compiled_language_empty",
                    "runtime_success": False,
                    "model_executed": False,
                    "token_ids": None,
                    "generation_seconds": None,
                    "actual_generation_forwards": 0,
                    "preparation": prep,
                }
            self.llm.collective_rpc(reset_seed, args=(self.settings["seed"],))
            self.llm.collective_rpc(synchronize)
            from .gemma_forward_counter import begin as counter_begin
            from .gemma_forward_counter import collect as counter_collect

            self.llm.collective_rpc(counter_begin)
            generation_start = time.perf_counter_ns()
            output = self.llm.generate([{"prompt_token_ids": tokens}], self.params, use_tqdm=False)[
                0
            ].outputs[0]
            self.llm.collective_rpc(synchronize)
            generation_end = time.perf_counter_ns()
            elapsed = (generation_end - generation_start) / 1e9
            from .gemma_lifecycle import require_engine_idle

            require_engine_idle(self.llm)
            counts = self.llm.collective_rpc(counter_collect)[0]
            collect_started = time.perf_counter()
            audit = self.llm.collective_rpc(collect_request)[0]
            collect_seconds = time.perf_counter() - collect_started
        except BaseException as error:
            # A partially accepted canvas cannot be silently reused by another case.
            self._close_preserving(error)
            raise
        return {
            "case_id": row["case_id"],
            "dataset": row.get("dataset"),
            "model": "gemma",
            "policy": self.settings["policy"],
            "cache_policy": self.settings["cache_policy"],
            "schema_cache_capacity": self.settings["schema_cache_capacity"],
            "output_format": prep.get("output_format", row.get("output_format", "json")),
            "status": "failed" if audit.get("request_failure") else "ok",
            "runtime_success": audit.get("request_failure") is None,
            "request_failure": audit.get("request_failure"),
            "model_executed": True,
            "generation_seconds": elapsed,
            "generation_timestamps_ns": {"start": generation_start, "end": generation_end},
            "actual_forward_counts": counts,
            "pure_prefill_forwards": counts["pure_prefill_forwards"],
            "actual_generation_forwards": counts["actual_generation_forwards"],
            "token_ids": list(output.token_ids),
            "text": self.tokenizer.decode(output.token_ids, skip_special_tokens=False),
            "request_seconds": elapsed,
            "collection_seconds": collect_seconds,
            "timing_scope": "LLM.generate plus existing trailing CUDA fence; includes prefill; cold/setup and collection separate",
            "timing_mode": "events" if self.settings["timing"] else "disabled",
            "audit_enabled": self.settings["audit"],
            "generated_tokens": len(output.token_ids),
            "finish_reason": output.finish_reason,
            "stop_reason": output.stop_reason,
            "preparation": prep,
            "audit": audit,
        }

    def close(self):
        if getattr(self, "closed", True):
            return
        self.closed = True
        try:
            if hasattr(self, "runtime_info"):
                from .gemma_worker import release

                self.llm.collective_rpc(release)
        finally:
            self.llm.llm_engine.engine_core.shutdown()

    def _close_preserving(self, error):
        """Keep the primary failure even if a dead worker refuses cleanup RPC."""
        try:
            self.close()
        except BaseException as cleanup_error:
            note = f"Gemma cleanup also failed: {cleanup_error!r}"
            if hasattr(error, "add_note"):
                error.add_note(note)
            else:  # The pinned serving environment uses Python 3.10.
                logging.getLogger(__name__).warning(note)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, error, traceback):
        if error is None:
            self.close()
        else:
            self._close_preserving(error)


def reset_seed(worker, seed):
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return seed


def synchronize(worker):
    import torch

    torch.cuda.synchronize()
    return True
