# MBE decoding

MBE applies dependency-based KV refresh pruning directly. No additional pruning
config or switch is needed. The existing MBE benchmark entry point is
`--config 48`.

## Usage

Pass the model directory and dataset explicitly. Relative and absolute paths
are both accepted; no preset replaces the model supplied on the command line.

```bash
python benchmarks/benchmark_dataset_sglang.py \
  --model_name models/llada2.1-mini \
  --model_type llada2.1 \
  --dataset datasets/humaneval_plus.json \
  --gen_len 16384 \
  --gpu 0,1,2,3,4,5,6,7 \
  --use_tp \
  --config 48 \
  --post_edit_steps 16 \
  --output_dir outputs/mbe16/humaneval_plus
```

Replace the example paths with your local files. For MBPP+, pass its dataset
file. For the second post-edit setting, use `--post_edit_steps 0` and a separate
output directory. Outputs default to the relative directory `outputs`.

## Decoding and cache dependencies

Each 32-token block is decoded independently. MBE then jointly edits the previous
and current blocks, for up to five rounds. `--post_edit_steps` controls only the
extra single-block editing after unmasking and defaults to 16. Setting it to 0
retains editing during unmasking and all joint editing.

After joint editing:

- **Generation finished:** skip refreshes when no continuation cache is consumed.
- **Both cached blocks remain valid:** reuse both single-block caches.
- **Only the left cache remains valid:** encode the right block once.
- **Left block changed:** restore the pre-window prefix, encode the final left
  block, then encode the final right block. Both forwards are necessary.

Right-cache validity requires the final right tokens to match the **input** to
its last single-block forward. A pass that fills the last masks can leave stale
KV even when joint editing changes no tokens. Snapshot this candidate cache
before joint CUDA graph replay, and never commit joint-pass KV for continuation.

The supported backend is SGLang; the validated generation path processes one
request at a time. Prompt EOS tokens are preserved. Returned output ends before
the first generated EOS, including EOS inserted into the previous block by joint
editing. Encoding-only cache refreshes do not edit tokens.

## Metrics and diagnostics

Predictions, metrics, worker exit codes and the text summary are written under
`--output_dir`.

`<exp_name>_metrics.json` includes:

| Field | Meaning |
|---|---|
| `TPF_all_model_calls` | Total returned generated tokens / actual ModelRunner calls, including prefill and KV refreshes |
| `TPF_original` | The original NFE-based TPF |
| `TPS` | Total generated tokens / synchronized generation time |

Loading, graph capture and warmup are excluded from these generation metrics.
Forward counts are logical tensor-parallel calls, not physical GPU counts.

For optional token, EOS and cache-counter records, add `--record_tokens` and use
a fresh output directory. This supports single-request config 47/48 runs and
writes `records.jsonl`. It adds no oracle forwards and does not change decoding.
Prediction files use one JSON object per line.

## CPU regressions

With dInfer and its backend dependencies installed:

```bash
PYTHONPATH=python CUDA_VISIBLE_DEVICES='' python tests/test_mbe_kv_pruning.py
```

The regressions cover cache dependencies, stale last-unmask KV, padded cache
contents, prompt/current/left-edited EOS, length termination, and CLI arguments.
They use deterministic CPU encoders and scripted decoding, not model quality
scores.
