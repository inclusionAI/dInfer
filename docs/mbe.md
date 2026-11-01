# MBE decoding and KV refresh

MBE always uses dependency-based KV refresh pruning. There is no pruning mode,
extra config, or unpruned control switch. The existing MBE entry point
(`--config 48` in the dataset benchmark) directly uses this implementation.

Blocks are32 tokens. Each block is decoded individually, then the preceding and
current blocks are jointly edited, up to five rounds. `--post_edit_steps`
controls only the extra single-block editing after unmasking; it defaults to16.
Setting it to0 retains token editing during unmasking and all joint editing.

After joint editing:

- If generation has stopped and no caller consumes a continuation cache, skip
  the refresh.
- If the left block is unchanged and the final right block equals the input to
  its last single-block forward, reuse both valid single-block caches.
- If only the left cache is valid, refresh the right block once.
- If the left block changed, restore the pre-window prefix, encode the final
  left block, then encode the final right block. Both forwards are necessary.

The candidate right cache is copied before joint CUDA graph replay. Compare its
actual forward input against the final tokens: a last pass that fills masks can
leave stale KV even when the subsequent joint edit changes no tokens. Never
commit the joint forward's bidirectional KV as the continuation cache.

The implementation is supported for the SGLang backend; the validated generation
path uses one request at a time. EOS in the prompt is preserved. Returned output
ends before the first generated EOS, including EOS inserted into a previous
block by joint editing. Encoding-only refreshes cannot edit tokens.

## Dataset benchmark

Use the ordinary command; pruning needs no additional option:

```bash
python benchmarks/benchmark_dataset_sglang.py \
  --model_name /home/admin/LLaDA2.1-mini \
  --model_type llada2.1 \
  --dataset /mnt/dllm/zhaohui/datasets0130/humaneval_plus.json \
  --gen_len 16384 --gpu 0,1,2,3,4,5,6,7 --use_tp --config 48 \
  --post_edit_steps 16 --output_dir runs/mbe16_humaneval
```

For the second setting, use `--post_edit_steps 0` and a separate output directory.
Use the MBPP+ dataset file for the other dataset. Model and dataset paths are
examples; use the actual paths on your machine.

`<exp_name>_metrics.json` reports `TPF_all_model_calls` as total returned generated
tokens / actual ModelRunner calls, including every prefill and KV refresh. The
original NFE-based metric is retained as `TPF_original`. TPS uses synchronized
generation time, excluding loading, graph capture and warmup. Counts represent
logical tensor-parallel calls, not the number of physical GPUs.

For optional raw token/EOS/KV-counter records, add `--record_tokens` to a fresh
output directory. This diagnostic output supports batch_size=1 and config47/48.
It writes `records.jsonl`; it does not add oracle forwards or change decoding.

## CPU regressions

With dInfer and its backend dependencies installed:

```bash
PYTHONPATH=python CUDA_VISIBLE_DEVICES='' python tests/test_mbe_kv_pruning.py
```

The tests cover0/1/2-refresh dependencies, stale last-unmask KV, full padded cache
contents, prompt/current/left-edited EOS, length termination, and CLI post-step
wiring. They use deterministic CPU encoders and scripted decoding, not model
quality evaluation.
