import argparse
import json
import os
import random
import socket
import time
from multiprocessing import Process
from pathlib import Path

import numpy as np
import torch
import tqdm
from transformers import AutoConfig, AutoTokenizer

from sglang.srt.server_args import ServerArgs
from sglang.srt.layers.moe import initialize_moe_config
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp8Config

from dinfer.model.modeling_llada2_moe_sglang import LLaDA2SGLangLM
from dinfer.decoding.diffusion_runner import ModelRunner, ModelRunnerSGLangKV
from dinfer import (
    BlockDiffusionLLM,
    BlockDiffusionLLMSGLangKV,
    BlockIteratorFactory,
    BlockWiseDiffusionLLM,
    CreditThresholdParallelDecoder,
    EditBlockDiffusionLLM,
    EditingParallelDecoder,
    HierarchyDecoder,
    IterSmoothDiffusionLLM,
    IterSmoothWithVicinityCacheDiffusionLLM,
    KVCacheFactory,
    MBEBlockDiffusionLLM,
    ThresholdParallelDecoder,
    VicinityCacheDiffusionLLM,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"


BUCKET_SIZE = 32


def get_bucket_length(length):
    """Round the combined prompt/output length down to the block boundary."""
    return BUCKET_SIZE * (length // BUCKET_SIZE)


def load_inputs(dataset, tokenizer):
    with open(dataset, "r", encoding="utf-8") as f:
        data = json.load(f)
    prompts = []
    questions = []
    ids = []
    all_input_ids = []
    for id, judge_detail in enumerate(data):
        ids.append(id)
        prompt = judge_detail["prompt"]
        questions.append(prompt)
        prompts.append(prompt)

        input_ids = tokenizer(prompt)["input_ids"]
        input_ids = torch.tensor(input_ids).unsqueeze(0)
        all_input_ids.append(input_ids)
    return all_input_ids, prompts, questions, ids


def cal_bucket_len(args, all_input_ids):
    return [
        get_bucket_length(input_ids.shape[1] + args.gen_len) - input_ids.shape[1]
        for input_ids in all_input_ids
    ]


def cut_eos(data, eos_id=156892):
    eos_indices = (data[0] == eos_id).nonzero(as_tuple=True)[0]
    if eos_indices.numel() > 0:
        first_eos_idx = eos_indices[0].item()
        return data[:, :first_eos_idx]
    else:
        return data


def load_quant_config(config, path):
    """
    read hf_quant_config.json from model path
    if exist, set attribute config.quant_config
    else, treat as a non-quantized model
    """
    quant_config_path = os.path.join(path, "hf_quant_config.json")
    if os.path.exists(quant_config_path):
        with open(quant_config_path, "r", encoding="utf-8") as f:
            quant_config_json = json.load(f)
        quant_config = ModelOptFp8Config.from_config(quant_config_json)
        setattr(config, "quant_config", quant_config)
    else:
        print(
            f"[Info] {quant_config_path} not found. Treating as a non-quantized model."
        )


@torch.no_grad()
def main(world_size, rank, gpu_id, args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print("started", world_size, rank, gpu_id, args)
    torch.cuda.set_device(gpu_id)
    device = torch.device(gpu_id)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    all_input_ids, prompts, questions, ids = load_inputs(args.dataset, tokenizer)
    padded_gen_lens = cal_bucket_len(args, all_input_ids)

    block_length = args.block_length
    dataset_name = Path(args.dataset).stem
    os.makedirs(args.output_dir, exist_ok=True)

    from sglang.srt import distributed

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = args.port
    distributed.init_distributed_environment(world_size, rank, "env://", rank, "nccl")
    distributed.initialize_model_parallel(args.tp_size, args.ep_size, 1, backend="nccl")
    print("[Loading model]")

    from sglang.srt.layers.dp_attention import initialize_dp_attention

    model_config = AutoConfig.from_pretrained(args.model_name, trust_remote_code=True)
    if args.use_quant:
        load_quant_config(model_config, args.model_name)
        server_args = ServerArgs(
            model_path=args.model_name,
            quantization="modelopt_fp8",
            modelopt_quant="fp8",
            enable_dp_attention=True,
            trust_remote_code=True,
            tp_size=args.tp_size,
            dp_size=1,
            pp_size=1,
        )
    else:
        server_args = ServerArgs(
            model_path=args.model_name,
            enable_dp_attention=True,
            trust_remote_code=True,
            tp_size=args.tp_size,
            dp_size=1,
            pp_size=1,
        )
    try:
        from sglang.srt.server_args import set_global_server_args_for_scheduler
    except ImportError:
        pass
    else:
        set_global_server_args_for_scheduler(server_args)
    initialize_dp_attention(
        server_args=server_args,
        model_config=model_config,
    )
    initialize_moe_config(server_args)
    if args.use_quant:
        model = LLaDA2SGLangLM(
            config=model_config,
            quant_config=model_config.quant_config,
            expert_map_path=".",
        ).eval()
    elif args.cache == "sglang":
        model = LLaDA2SGLangLM(
            config=model_config, cache_mode="sglang", expert_map_path="."
        ).eval()
    else:
        model = LLaDA2SGLangLM(config=model_config, expert_map_path=".").eval()
    torch.set_default_dtype(torch.bfloat16)
    model.load_weights(args.model_name, device=device)
    initialize_moe_config(server_args)

    model = model.to(device)
    model.after_processing()  # if model is quantized, use quant_method.process_weights_after_loading
    input_lengths = [inp.size(-1) for inp in all_input_ids]
    max_length = max(input_lengths) + args.gen_len
    aligned_lengths = np.unique(
        [
            max(
                args.block_length,
                min(
                    length // args.block_length * args.block_length,
                    args.prefilling_limit,
                ),
            )
            for length in input_lengths
        ]
    )
    aligned_lengths = [int(length) for length in aligned_lengths]
    # Choose ModelRunner based on args.cache
    if args.cache == "sglang":
        # Use SGLang KV-cache management (ModelRunnerSGLangKV)
        model = ModelRunnerSGLangKV(
            model,
            device,
            server_args=server_args,
            max_length=max_length,
            block_length=args.block_length,
            supported_batch_sizes=[args.batch_size],
            enable_compile=False,  # Disable torch.compile to support fused_set_kv_buffer
        )
    else:
        # Use naive KV-cache management (ModelRunner)
        supported_batch_sizes = [
            2**i for i in range(int(np.log2(args.mini_batch_size)) + 1)
        ]
        model = ModelRunner(
            model,
            device,
            server_args=server_args,
            max_length=max_length,
            prefill_lengths=aligned_lengths,
            enable_cuda_graph=True,
            supported_batch_sizes=supported_batch_sizes,
            use_cross_block=args.batch_size == 1,
        )

    if args.parallel_decoding == "threshold":
        if args.use_credit:
            decoder = CreditThresholdParallelDecoder(
                temperature=0, threshold=args.threshold, mask_id=156895, eos_id=156892
            )
        else:
            decoder = ThresholdParallelDecoder(
                temperature=0, threshold=args.threshold, mask_id=156895, eos_id=156892
            )
    elif args.parallel_decoding == "joint_edit":
        decoder = EditingParallelDecoder(
            temperature=0,
            unmask_threshold=args.threshold,
            editing_threshold=args.edit_threshold,
            mask_id=156895,
            eos_id=156892,
        )
    elif args.parallel_decoding == "mbe":
        decoder = EditingParallelDecoder(
            temperature=0,
            unmask_threshold=args.threshold,
            editing_threshold=args.edit_threshold,
            mask_id=156895,
            eos_id=156892,
        )
    else:
        decoder = HierarchyDecoder(
            temperature=0,
            threshold=args.threshold,
            low_threshold=args.low_threshold,
            mask_id=156895,
            eos_id=156892,
        )
    use_sw = args.prefix_look > 0 or args.after_look > 0 or args.warmup_times > 0
    if args.cache in ["sglang", "prefix", "dual"]:
        # Use SGLang's KV-cache management via KVCacheFactory with cache_type='sglang'
        cache_factory = KVCacheFactory(
            args.cache, is_bd_model=args.use_bd, backend="sglang", max_length=max_length
        )
    else:
        cache_factory = None

    # Choose the appropriate DLLM implementation
    if args.cache == "sglang":
        # Use SGLang-based implementation with SGLang KV-cache management
        dllm = BlockDiffusionLLMSGLangKV(
            model,
            decoder,
            BlockIteratorFactory(start_block_align=True, use_block_diffusion=True),
            cache_factory=cache_factory,
            early_stop=True,
            maximum_unroll=4,
            expected_tpf=4,
        )
    elif not args.use_bd:
        if args.cont_weight > 0:
            if use_sw:
                dllm = IterSmoothWithVicinityCacheDiffusionLLM(
                    model,
                    decoder,
                    BlockIteratorFactory(start_block_align=True),
                    cache_factory=cache_factory,
                    early_stop=True,
                    cont_weight=args.cont_weight,
                    prefix_look=args.prefix_look,
                    after_look=args.after_look,
                    warmup_steps=args.warmup_times,
                )
            else:
                dllm = IterSmoothDiffusionLLM(
                    model,
                    decoder,
                    BlockIteratorFactory(start_block_align=True),
                    cache_factory=cache_factory,
                    early_stop=True,
                    cont_weight=args.cont_weight,
                )
        else:
            if use_sw:
                dllm = VicinityCacheDiffusionLLM(
                    model,
                    decoder,
                    BlockIteratorFactory(start_block_align=True),
                    cache_factory=cache_factory,
                    early_stop=True,
                    prefix_look=args.prefix_look,
                    after_look=args.after_look,
                    warmup_steps=args.warmup_times,
                )
            else:
                dllm = BlockWiseDiffusionLLM(
                    model,
                    decoder,
                    BlockIteratorFactory(start_block_align=True),
                    cache_factory=cache_factory,
                    early_stop=True,
                    use_shift=args.use_shift,
                )
    elif args.parallel_decoding == "joint_edit":
        dllm = EditBlockDiffusionLLM(
            model,
            decoder,
            BlockIteratorFactory(start_block_align=True, use_block_diffusion=True),
            cache_factory=cache_factory,
            early_stop=True,
            maximum_unroll=1,
            expected_tpf=15,
            backend="sglang",
            mini_batch_size=args.mini_batch_size,
            prefilling_limit=args.prefilling_limit,
            use_naive_batching=args.use_naive_batching,
        )
    elif args.parallel_decoding == "mbe":
        dllm = MBEBlockDiffusionLLM(
            model,
            decoder,
            BlockIteratorFactory(start_block_align=True, use_block_diffusion=True),
            cache_factory=cache_factory,
            early_stop=True,
            maximum_unroll=1,
            expected_tpf=15,
            backend="sglang",
            mini_batch_size=args.mini_batch_size,
            prefilling_limit=args.prefilling_limit,
            use_naive_batching=args.use_naive_batching,
            max_post_edit_steps=args.post_edit_steps,
        )
    else:
        dllm = BlockDiffusionLLM(
            model,
            decoder,
            BlockIteratorFactory(start_block_align=True, use_block_diffusion=True),
            cache_factory=cache_factory,
            early_stop=True,
            maximum_unroll=1,
            expected_tpf=15,
            backend="sglang",
            mini_batch_size=args.mini_batch_size,
            prefilling_limit=args.prefilling_limit,
            use_naive_batching=args.use_naive_batching,
        )

    # Count actual ModelRunner invocations, including every prefill/refresh.
    model_calls = [0]
    original_forward = model.forward

    def counted_forward(*a, **kw):
        model_calls[0] += 1
        return original_forward(*a, **kw)

    model.forward = counted_forward
    stream = (
        open(os.path.join(args.output_dir, "records.jsonl"), "x")
        if rank == 0 and args.record_tokens
        else None
    )
    # warmup for decoding algorithms
    input_ids = torch.randint(
        0, 100000, (args.mini_batch_size, 64), dtype=torch.long, device=device
    )
    dllm.generate(input_ids, gen_length=args.gen_len, block_length=args.block_length)
    batch_size = args.batch_size

    input_lengths = [inp.size(-1) for inp in all_input_ids]
    sorted_indices = sorted(range(len(input_lengths)), key=lambda i: input_lengths[i])

    sorted_input_ids = [all_input_ids[i] for i in sorted_indices]
    sorted_padded_gen_lens = [padded_gen_lens[i] for i in sorted_indices]

    generation_calls_start = model_calls[0]
    for wi in range(1):
        outputs = []
        total_forward = 0
        if rank == 0:
            iterator = tqdm.trange(0, len(sorted_input_ids), batch_size)
        else:
            iterator = range(0, len(sorted_input_ids), batch_size)
        start = time.time()
        tpfs = []
        tpss = []
        fpss = []
        total_token = 0
        token_numbers = []
        total_time = 0
        for i in iterator:
            input_ids = sorted_input_ids[i : i + batch_size]

            max_length = input_ids[-1].shape[1]
            min_padded_length = sorted_padded_gen_lens[i + len(input_ids) - 1]
            batch_input_ids = torch.zeros(
                (len(input_ids), max_length), dtype=torch.long, device=device
            ).fill_(156895)
            for j in range(len(input_ids)):
                batch_input_ids[j, : input_ids[j].shape[1]] = input_ids[j].to(device)
            input_ids = batch_input_ids
            torch.cuda.synchronize()
            prev_model_calls = model_calls[0]
            inner_start = time.time()
            before_refresh = [
                getattr(dllm.block_runner, n, 0)
                for n in [
                    "window_refresh_count",
                    "window_refresh_left_forwards",
                    "window_refresh_right_forwards",
                ]
            ]
            before_prune = dict(getattr(dllm.block_runner, "prune_stats", {}))
            prev_forwards = dllm.num_forwards
            out = dllm.generate(
                input_ids, gen_length=min_padded_length, block_length=block_length
            )
            nfe = dllm.num_forwards - prev_forwards
            torch.cuda.synchronize()
            inner_stop = time.time()
            sample_time = inner_stop - inner_start
            for j in range(input_ids.shape[0]):
                outputs.append(out[j].unsqueeze(0))
            total_forward += nfe
            total_time += sample_time
            batch_token_number = 0
            for j in range(input_ids.shape[0]):
                generated = out[j, sorted_input_ids[i + j].shape[1] :]
                token_number = int(
                    ((generated != 156892) & (generated != 156895)).sum()
                )
                batch_token_number += token_number
                token_numbers.append(token_number)

            for j in range(input_ids.shape[0]):
                tpf = token_number / nfe
                tps = batch_token_number / sample_time
                fps = nfe / sample_time
                tpfs.append(tpf)
                tpss.append(tps)
                fpss.append(fps)
            if rank == 0:
                print(
                    f"[iter {i:4d}]nfe={nfe:4d}, token number={batch_token_number:4d}, sample_time={sample_time:2.4f}, fps={fps:4.2f}({np.mean(fpss):4.2f}),tpf={tpf:2.2f}({np.mean(tpfs):4.2f}), tps={tps:4.2f}({np.mean(tpss):4.2f})"
                )
                if wi == 0 and i < 5:
                    for j in range(min(input_ids.shape[0], 4)):
                        answer = cut_eos(
                            out[j, sorted_input_ids[i + j].shape[1] :].unsqueeze(0)
                        )[0]
                        print(
                            f"generated text {j}, length: {len(answer)}, content: {tokenizer.decode(answer, skip_special_tokens=False)}"
                        )
            if stream is not None:
                original_idx = sorted_indices[i]
                trace = dllm.last_generation_trace
                unfiltered = trace["raw_output_token_ids"][0].tolist()
                current_refresh = [
                    getattr(dllm.block_runner, n, 0)
                    for n in [
                        "window_refresh_count",
                        "window_refresh_left_forwards",
                        "window_refresh_right_forwards",
                    ]
                ]
                raw_tokens = out[0].tolist()
                record = {
                    "id": ids[original_idx],
                    "prompt": prompts[original_idx],
                    "answer": tokenizer.decode(
                        out[0, sorted_input_ids[i].shape[1] :], skip_special_tokens=True
                    ),
                    "raw_output_token_ids": unfiltered,
                    "decoded_end": trace["decoded_end"],
                    "stop_reason": trace["stop_reason"],
                    "window_refresh_counts": [
                        a - b for a, b in zip(current_refresh, before_refresh)
                    ],
                    "output_token_ids": raw_tokens,
                    "prompt_token_ids": sorted_input_ids[i][0].tolist(),
                    "prompt_length": sorted_input_ids[i].shape[1],
                    "generated_length": token_number,
                    "padded_generation_limit": min_padded_length,
                    "nfe_original": nfe,
                    "model_calls": model_calls[0] - prev_model_calls,
                    "seconds": sample_time,
                    "tpf_original": tpf,
                    "tpf_model_calls": token_number
                    / (model_calls[0] - prev_model_calls),
                    "tps": tps,
                    "post_edit_steps": args.post_edit_steps,
                    "seed": args.seed,
                    "prune_stats": {
                        k: v - before_prune.get(k, 0)
                        for k, v in getattr(
                            dllm.block_runner, "prune_stats", {}
                        ).items()
                    },
                    "config": args.config,
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            total_token += batch_token_number

        stop = time.time()

    original_order_outputs = [None] * len(all_input_ids)
    original_order_tpfs = [None] * len(all_input_ids)
    original_order_tpss = [None] * len(all_input_ids)
    original_order_fpss = [None] * len(all_input_ids)
    original_order_token_numbers = [None] * len(all_input_ids)

    for i, original_idx in enumerate(sorted_indices):
        original_order_outputs[original_idx] = outputs[i]
        original_order_tpfs[original_idx] = tpfs[i]
        original_order_tpss[original_idx] = tpss[i]
        original_order_fpss[original_idx] = fpss[i]
        original_order_token_numbers[original_idx] = token_numbers[i]

    outputs = original_order_outputs
    tpfs = original_order_tpfs
    tpss = original_order_tpss
    fpss = original_order_fpss
    token_numbers = original_order_token_numbers

    if rank == 0:
        answers = []
        for i in tqdm.trange(len(outputs)):
            out = outputs[i]
            answer = tokenizer.decode(
                out[0, all_input_ids[i].shape[1] :], skip_special_tokens=True
            )
            answers.append(answer)
        print(
            f"Forward: {total_forward}, Time: {stop-start}, FPS: {total_forward/total_time}({np.mean(fpss)}), TPS: {total_token/total_time}({np.mean(tpss)}), TPF: {total_token/total_forward}({np.mean(tpfs)})"
        )
        actual_calls = model_calls[0] - generation_calls_start
        metrics = {
            "generated_tokens": total_token,
            "model_calls": actual_calls,
            "nfe_original": total_forward,
            "generation_seconds": total_time,
            "TPF_all_model_calls": total_token / actual_calls,
            "TPF_original": total_token / total_forward,
            "TPS": total_token / total_time,
            "post_edit_steps": args.post_edit_steps,
            "seed": args.seed,
            "config": args.config,
        }
        print("Generation metrics:", json.dumps(metrics))
        with open(
            os.path.join(args.output_dir, args.exp_name + "_metrics.json"), "w"
        ) as metric_file:
            json.dump(metrics, metric_file, indent=2)
        if stream is not None:
            stream.close()
        filename = Path(args.output_dir) / (
            "_".join(
                str(item)
                for item in (
                    args.exp_name,
                    dataset_name,
                    args.config,
                    args.parallel_decoding,
                    args.threshold,
                    args.prefix_look,
                )
            )
            + ".jsonl"
        )
        with open(filename, "w", encoding="utf-8") as f:
            for i in range(len(answers)):
                question = questions[i]
                prompt = prompts[i]
                answer = answers[i]
                id = ids[i]
                json.dump(
                    {
                        "id": id,
                        "question": question,
                        "prompt": prompt,
                        "answer": answer,
                        "generated_length": token_numbers[i],
                        "tpf": tpfs[i // batch_size],
                        "tps": tpss[i // batch_size],
                        "fps": fpss[i // batch_size],
                    },
                    f,
                    ensure_ascii=False,
                )
                f.write("\n")
        with open(
            os.path.join(args.output_dir, "results.txt"), "a", encoding="utf-8"
        ) as f:
            print(
                args.exp_name,
                args.config,
                args.parallel_decoding,
                args.threshold,
                args.prefix_look,
                args.batch_size,
                args.block_length,
                args.gpu,
                total_forward,
                stop - start,
                total_token / len(all_input_ids),
                total_forward / total_time,
                total_token / total_time,
                total_token / total_forward,
                sum(padded_gen_lens) / total_forward,
                np.mean(fpss),
                np.mean(tpss),
                np.mean(tpfs),
                args.dataset,
                file=f,
            )


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name", type=str, required=True, help="Local model directory"
    )
    parser.add_argument(
        "--dataset", type=str, required=True, help="Input dataset JSON file"
    )
    parser.add_argument("--gpu", type=str, default="0,1,2,3")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gen_len", type=int, default=1024)
    parser.add_argument("--prefix_look", type=int, default=0)
    parser.add_argument("--after_look", type=int, default=0)
    parser.add_argument("--block_length", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=0.9)
    parser.add_argument("--edit_threshold", type=float, default=0)
    parser.add_argument("--warmup_times", type=int, default=0)
    parser.add_argument("--low_threshold", type=float, default=0.3)
    parser.add_argument("--cont_weight", type=float, default=0)
    parser.add_argument("--parallel_decoding", type=str, default="hierarchy_faster")
    parser.add_argument("--use_credit", action="store_true")
    parser.add_argument("--exp_name", type=str, default="exp")
    parser.add_argument("--cache", type=str, default="")
    parser.add_argument("--use_tp", action="store_true")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs",
        help="Directory for predictions and metrics",
    )
    parser.add_argument("--use_shift", action="store_true")
    parser.add_argument("--use_bd", action="store_true")
    parser.add_argument("--model_type", type=str, default="mini")
    parser.add_argument("--ep_size", type=int, default=1)
    parser.add_argument("--mini_batch_size", type=int, default=4)
    parser.add_argument("--use_quant", action="store_true")
    parser.add_argument("--prefilling_limit", type=int, default=128)
    parser.add_argument(
        "--post_edit_steps",
        type=int,
        default=16,
        help="MBE single-block post-edit limit; 0 disables only these extra steps",
    )
    parser.add_argument(
        "--record_tokens",
        action="store_true",
        help="Write token/EOS/KV-call diagnostics for single-request config47/48 runs",
    )
    parser.add_argument("--seed", type=int, default=20261101)
    parser.add_argument("--config", type=int, default=0)
    parser.add_argument("--use_naive_batching", action="store_true")

    args = parser.parse_args(argv)
    if args.post_edit_steps < 0:
        parser.error("--post_edit_steps must be nonnegative")
    if args.record_tokens and (args.batch_size != 1 or args.config not in (47, 48)):
        parser.error("--record_tokens requires batch_size=1 and config47 or48")
    return args


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("spawn")
    args = parse_args()
    # A kernel-assigned rendezvous port avoids reusing an occupied random port
    # across serialized TP jobs. This does not consume the decoding RNG stream.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as rendezvous_socket:
        rendezvous_socket.bind(("127.0.0.1", 0))
        port = rendezvous_socket.getsockname()[1]
    args.port = str(port)
    if args.batch_size == 1:
        args.use_naive_batching = True
    if args.use_naive_batching:
        args.mini_batch_size = args.batch_size

    if args.config == 1:
        args.cache = ""
        args.parallel_decoding = "threshold"
        args.prefix_look = 0
        args.after_look = 0
        args.threshold = 0.95
        args.warmup_times = 0
    elif args.config == 2:
        args.cache = "dual"
        args.parallel_decoding = "threshold"
        args.prefix_look = 0
        args.after_look = 0
        args.threshold = 0.95
        args.warmup_times = 0
    elif args.config == 3:
        args.cache = "dual"
        args.parallel_decoding = "threshold"
        args.prefix_look = 16
        args.after_look = 16
        args.threshold = 0.95
        args.warmup_times = 4
    elif args.config == 4:
        args.cache = ""
        args.parallel_decoding = "threshold"
        args.prefix_look = 0
        args.after_look = 0
        args.threshold = 0.8
        args.warmup_times = 0
    elif args.config == 5:
        args.cache = ""
        args.parallel_decoding = "hierarchy_faster"
        args.prefix_look = 0
        args.after_look = 0
        args.threshold = 0.8
        args.low_threshold = 0.5
        args.warmup_times = 0
    elif args.config == 6:
        args.cache = "dual"
        args.parallel_decoding = "hierarchy_faster"
        args.prefix_look = 16
        args.after_look = 16
        args.threshold = 0.8
        args.low_threshold = 0.5
        args.warmup_times = 4
    elif args.config == 9:
        args.cache = "dual"
        args.parallel_decoding = "threshold"
        args.prefix_look = 16
        args.after_look = 16
        args.threshold = 0.9
        args.low_threshold = 0.7
        args.warmup_times = 4

    elif args.config == 10:
        args.cache = "dual"
        args.parallel_decoding = "threshold"
        args.prefix_look = 16
        args.after_look = 16
        args.threshold = 0.85
        args.warmup_times = 4
    elif args.config == 11:
        args.cache = "dual"
        args.parallel_decoding = "threshold"
        args.prefix_look = 16
        args.after_look = 16
        args.threshold = 0.8
        args.low_threshold = 0.75
        args.warmup_times = 4

    elif args.config == 12:
        args.cache = "dual"
        args.parallel_decoding = "threshold"
        args.prefix_look = 16
        args.after_look = 16
        args.threshold = 0.85
        args.low_threshold = 0.5
        args.warmup_times = 4

    elif args.config == 13:
        args.cache = "dual"
        args.parallel_decoding = "threshold"
        args.prefix_look = 16
        args.after_look = 16
        args.threshold = 0.8
        args.warmup_times = 4

    elif args.config == 14:
        args.cache = "dual"
        args.parallel_decoding = "hierarchy_faster"
        args.prefix_look = 16
        args.after_look = 16
        args.threshold = 0.9
        args.low_threshold = 0.7
        args.warmup_times = 4

    elif args.config == 15:
        args.cache = "dual"
        args.parallel_decoding = "hierarchy_faster"
        args.prefix_look = 16
        args.after_look = 16
        args.threshold = 0.85
        args.low_threshold = 0.75
        args.warmup_times = 4
    elif args.config == 40:
        args.cache = "prefix"
        args.parallel_decoding = "threshold"
        args.prefix_look = 0
        args.after_look = 0
        args.threshold = 0.95
        args.warmup_times = 0
        args.use_bd = True
        args.block_length = 32
    elif args.config == 41:
        args.cache = "prefix"
        args.parallel_decoding = "threshold"
        args.prefix_look = 0
        args.after_look = 0
        args.threshold = 0.95
        args.warmup_times = 0
        args.use_bd = True
    elif args.config == 42:
        args.cache = "prefix"
        args.parallel_decoding = "threshold"
        args.prefix_look = 0
        args.after_look = 0
        args.threshold = 0.9
        args.warmup_times = 0
        args.use_bd = True
        args.block_length = 32
    elif args.config == 43:
        args.cache = "prefix"
        args.parallel_decoding = "threshold"
        args.prefix_look = 0
        args.after_look = 0
        args.threshold = 0.95
        args.warmup_times = 0
        args.use_bd = True
        args.block_length = 32
    elif args.config == 44:
        args.cache = "prefix"
        args.parallel_decoding = "threshold"
        args.prefix_look = 0
        args.after_look = 0
        args.threshold = 0.9
        args.warmup_times = 0
        args.use_bd = True
        args.block_length = 32
    elif args.config == 45:
        args.cache = "prefix"
        args.parallel_decoding = "threshold"
        args.prefix_look = 0
        args.after_look = 0
        args.threshold = 0.95
        args.warmup_times = 0
        args.use_bd = True
        args.block_length = 32
    elif args.config == 46:
        args.cache = "prefix"
        args.parallel_decoding = "threshold"
        args.prefix_look = 0
        args.after_look = 0
        args.threshold = 0.95
        args.warmup_times = 0
        args.use_bd = True
        args.block_length = 32
    elif args.config == 47:
        args.cache = "prefix"
        args.parallel_decoding = "joint_edit"
        args.prefix_look = 0
        args.after_look = 0
        args.threshold = 0.5
        args.edit_threshold = 0
        args.warmup_times = 0
        args.use_bd = True
        args.block_length = 32
    elif args.config == 48:
        args.cache = "prefix"
        args.parallel_decoding = "mbe"  # multiple block edit
        args.prefix_look = 0
        args.after_look = 0
        args.threshold = 0.5
        args.edit_threshold = 0
        args.warmup_times = 0
        args.use_bd = True
        args.block_length = 32
    procs = []
    print(args)

    gpus = [int(gpu) for gpu in args.gpu.split(",")]
    args.tp_size = len(gpus)
    args.use_tp = args.tp_size > 1
    args.port_offset = gpus[0]

    if len(gpus) == 1:
        main(1, 0, gpus[0], args)
    else:
        for i, gpu in enumerate(gpus):
            p = Process(target=main, args=(len(gpus), i, gpu, args))
            p.daemon = True
            procs.append(p)
            p.start()
        for p in procs:
            p.join()
        with open(
            os.path.join(args.output_dir, args.exp_name + "_rank_exits.json"), "w"
        ) as f:
            json.dump(
                [
                    {"rank": i, "pid": p.pid, "exit": p.exitcode}
                    for i, p in enumerate(procs)
                ],
                f,
                indent=2,
            )
        if any(p.exitcode != 0 for p in procs):
            raise SystemExit("Rank failure: " + str([p.exitcode for p in procs]))
