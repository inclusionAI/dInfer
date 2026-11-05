"""DiffusionGemma vLLM lifecycle, without experiment paths or launch scripts."""

from __future__ import annotations

import os
import time
import logging

from dconstrain._api.config import CompilerConfig
from dconstrain._api.policies.registry import require_policy


DEFAULTS = {
    "policy": "map",
    "cpu_threads": 4,
    "canvas_length": 256,
    "max_denoising_steps": 48,
    "max_tokens": 2048,
    "max_model_len": 8192,
    "gpu_memory_utilization": 0.65,
    "seed": 0,
    "property_order": "any",
    "depth": 8,
    "environment_capacity": 65536,
    "stop_token_ids": (1, 106, 50),
    "reserved_token_ids": (0, 2, 3),
    "timing": False,
}


class GemmaRunner:
    """One model service and one outstanding request; usable as a context manager.

    Pass normalized rows from ``dconstrain.datasets``. ``prompt_token_ids``
    bypasses rendering only when the caller intentionally provides that field.
    Cold compilation and persistent-runtime creation happen before request timing.
    """

    def __init__(self, model_path, settings=None):
        self.settings = {
            **DEFAULTS,
            **dict(settings or {}),
            "model_path": str(model_path),
        }
        self.model_path = str(model_path)
        config = self.settings
        config["policy"] = require_policy(config["policy"], "gemma").name
        compiler_config = CompilerConfig(
            property_order=config["property_order"],
            depth=config["depth"],
            cpu_threads=config["cpu_threads"],
        )
        config.update(compiler_config.settings())
        if type(config["canvas_length"]) is not int or config["canvas_length"] != 256:
            raise ValueError(
                "The packaged native DiffusionGemma wiring uses a 256-token canvas"
            )
        if (
            type(config["max_tokens"]) is not int
            or config["max_tokens"] <= 0
            or config["max_tokens"] % config["canvas_length"]
        ):
            raise ValueError("max_tokens must be a positive whole number of canvases")
        if config["cpu_threads"] != 4:
            raise ValueError(
                "The measured optimized planner configuration requires four CPU threads"
            )
        os.environ["FA_DECODE_PLANNER_CPU_THREADS"] = str(config["cpu_threads"])
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        # Validate sampling arguments before creating a model service.
        self.params = SamplingParams(
            max_tokens=config["max_tokens"],
            ignore_eos=False,
            stop_token_ids=list(config["stop_token_ids"]),
            skip_special_tokens=False,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True
        )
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
            diffusion_config={
                "canvas_length": 256,
                "max_denoising_steps": config["max_denoising_steps"],
            },
            override_generation_config={"max_new_tokens": None},
            enable_prefix_caching=False,
            seed=config["seed"],
        )
        self.closed = False
        try:
            if config["policy"] == "native":
                self.runtime_info = {
                    "policy": "native",
                    "constraint_hooks": False,
                    "cuda_graph_requested": True,
                }
            else:
                from .runtime import install

                self.runtime_info = self.llm.collective_rpc(install, args=(config,))[0]
        except BaseException as error:
            self._close_preserving(error)
            raise

    def _prompt(self, row):
        if "prompt_token_ids" in row:
            return list(map(int, row["prompt_token_ids"]))
        from dconstrain._api.datasets import render_prompt

        _, token_ids = render_prompt(
            row,
            self.tokenizer,
            model="gemma",
            output_format=row.get("output_format", "json"),
        )
        return list(map(int, token_ids))

    def generate(self, row):
        if self.closed:
            raise RuntimeError("GemmaRunner is closed")
        tokens = self._prompt(row)
        if len(tokens) + self.settings["max_tokens"] > self.settings["max_model_len"]:
            raise ValueError("Prompt plus output budget exceeds max_model_len")
        prep = None
        try:
            if self.settings["policy"] != "native":
                from .runtime import collect_request, prepare_case

                prep = self.llm.collective_rpc(prepare_case, args=(row,))[0]
            self.llm.collective_rpc(reset_seed, args=(self.settings["seed"],))
            started = time.perf_counter()
            output = self.llm.generate(
                [{"prompt_token_ids": tokens}], self.params, use_tqdm=False
            )[0].outputs[0]
            elapsed = time.perf_counter() - started
            audit = (
                None
                if self.settings["policy"] == "native"
                else self.llm.collective_rpc(collect_request)[0]
            )
        except BaseException as error:
            # A partially accepted canvas cannot be silently reused by another case.
            self._close_preserving(error)
            raise
        return {
            "case_id": row["case_id"],
            "dataset": row.get("dataset"),
            "model": "gemma",
            "policy": self.settings["policy"],
            "output_format": row.get("output_format", "json"),
            "status": "ok",
            "token_ids": list(output.token_ids),
            "text": self.tokenizer.decode(output.token_ids, skip_special_tokens=False),
            "request_seconds": elapsed,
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
            if self.settings["policy"] != "native" and hasattr(self, "runtime_info"):
                from .runtime import release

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
