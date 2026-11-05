"""CPU contract demo: real grammar/native HF loops, deliberately synthetic logits.

Run from the snapshot root: python -m examples.platform_cpu_demo --output /tmp/platform-demo
This checks adapter reuse; its timings are not checkpoint performance evidence.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

from integration.source_tree import activate

activate(xgrammar=True)

import torch
from xgrammar import TokenizerInfo, VocabType
from xgrammar.dlm import GenerationConfig, ModelOutput, TokenizerCodec
from xgrammar.dlm.algorithm import AlgorithmInfo
from xgrammar.dlm.models import NativeGenerationConfig, create_compiler

from constrain_platform import ExperimentRunner, Strategy
from constrain_platform.datasets import JsonlDataset
from constrain_platform.io import JsonlSink, write_json
from constrain_platform.models.xgrammar import NativeHFDriver, XGrammarDriver


class ExampleSampler:
    """Minimal public Sampler extension; production algorithms belong in XGrammar."""

    info = AlgorithmInfo("example_map", False, ("cpu",))

    def __init__(self):
        self.calls = 0

    def solve(
        self,
        decoder,
        log_scores,
        reserved_token_ids=(),
        *,
        fixed_tokens=None,
        fixed_mask=None,
        generator=None,
        proposed_tokens=None,
        candidate_mask=None,
    ):
        self.calls += 1
        return decoder.maximize(
            log_scores, reserved_token_ids, fixed_tokens=fixed_tokens, fixed_mask=fixed_mask
        )


class SyntheticHFModel:
    def __call__(self, input_ids, *args, **kwargs):
        scores = torch.full((*input_ids.shape, 5), -25.0)
        scores[..., 2] = 10.0  # Prefer false, even for the const:true case.
        return SimpleNamespace(logits=scores)


class SyntheticAdapter:
    def forward(self, canvas, prefix, step, block_index):
        scores = torch.full((canvas.numel(), 5), -25.0)
        scores[:, 2] = 10.0
        return ModelOutput(scores)


def make_driver(name):
    info = TokenizerInfo(
        [b"true", b"<eos>", b"false", b"<mask>", b"P"], VocabType.RAW, vocab_size=5, stop_token_ids=[1]
    )
    codec = TokenizerCodec.from_tokenizer(info, control_token_ids=(3,))
    compiler = create_compiler("llada8b" if name == "generic" else name, info, mask_token_id=3)
    if name == "generic":
        return XGrammarDriver(
            "synthetic-callback",
            SyntheticAdapter(),
            compiler,
            codec,
            GenerationConfig(block_size=4, max_blocks=1, max_steps=4, mask_token_id=3),
        )
    return NativeHFDriver(
        name,
        SyntheticHFModel(),
        compiler,
        codec,
        NativeGenerationConfig(max_new_tokens=4, block_length=4, steps=4, temperature=0),
        mask_token_id=3,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory to preserve earlier evidence")
    args.output.mkdir(parents=True)
    dataset = JsonlDataset.load(Path(__file__).with_name("platform_boolean.jsonl"), name="boolean-demo")
    summaries = []
    for name in ("llada8b", "dream7b", "generic"):
        sampler = ExampleSampler()
        report = ExperimentRunner(
            dataset,
            make_driver(name),
            [Strategy("map"), Strategy("extension", algorithm=sampler)],
            emit=JsonlSink(args.output / (name + ".jsonl")),
            identity={
                "model_adapter": name,
                "latency_scope": "generation only; schema preparation excluded",
                "synthetic_logits": True,
            },
        ).run()
        summary = dict(
            model_adapter=name,
            passed=report.passed,
            timed_records=len(report.records),
            compared_traces=report.compared_traces,
            extension_calls=sampler.calls,
            semantic_correct=sum(row["quality"]["semantic_correct"] is True for row in report.records),
        )
        if not report.passed or not sampler.calls:
            raise RuntimeError(summary)
        summaries.append(summary)
    result = dict(
        scope="CPU adapter contracts with synthetic logits; no checkpoint/GPU/E2E validation",
        models=summaries,
    )
    write_json(args.output / "SUMMARY.json", result)
    print(result)


if __name__ == "__main__":
    main()
