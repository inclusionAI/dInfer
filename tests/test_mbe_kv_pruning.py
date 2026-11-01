"""CPU regressions for cache dependency pruning, EOS, and the ordinary CLI."""

import argparse
import ast
import contextlib
import io
import inspect
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from dinfer.decoding.generate_uniform import (
    BlockDiffusionIteration,
    EditBlockDiffusionLLM,
    MBEBlockDiffusionLLM,
    MBEBlockDiffusionRunner,
    generated_eos_seen,
)
from dinfer.decoding.utils import (
    BlockDiffusionPrefixCacheManager,
    BlockIteratorFactory,
    KVCacheFactory,
    TokenArray,
)

EOS, MASK, B = 156892, 156895, 32
ROOT = Path(__file__).resolve().parents[1]


def as_list(t):
    return [t[l, k] for l in range(t.shape[0]) for k in range(2)]


def compact(past):
    return torch.stack(past).reshape(len(past) // 2, 2, *past[0].shape)


class ContextModel:
    """Deterministic block encoder: every layer depends on the preceding cache."""

    device = "cpu"

    def __init__(self):
        self.calls = 0

    def __call__(self, tokens, **kw):
        self.calls += 1
        start = int(kw["position_ids"][0, 0])
        past = kw.get("past_key_values")
        prefix = (
            torch.zeros(2, 2, 1, 1, 0, 1)
            if past is None
            else past._data[:, :, :, :, :start].clone()
        )
        tail = torch.empty(2, 2, 1, 1, tokens.shape[1], 1)
        for layer in range(2):
            for kind in range(2):
                context = prefix[layer, kind].float().sum().remainder(13)
                tail[layer, kind, 0, 0, :, 0] = (
                    tokens[0].float() / 16 + context + layer + kind
                )
        values = torch.cat([prefix.float(), tail], dim=4).to(torch.bfloat16)
        return SimpleNamespace(
            logits=torch.zeros(1, tokens.shape[1], 1), past_key_values=as_list(values)
        )


def append(model, prefix, tokens, start):
    cache = BlockDiffusionPrefixCacheManager(backend="sglang", max_length=512)
    cache.range_update(as_list(prefix), 0, start, 0)
    return compact(
        model(
            tokens,
            position_ids=torch.arange(start, start + B).unsqueeze(0),
            past_key_values=cache.past_key_values,
        ).past_key_values
    )


class ScriptedDecoder:
    mask_id, eos_id = MASK, EOS

    def __init__(self, mode, prompt_length):
        self.mode, self.prompt_length = mode, prompt_length

    def block_init(self, *args):
        pass

    def decode(self, logits, start, end, x, prompt_len=0):
        suffix = x.data[:, max(self.prompt_length, start) : end]
        suffix[suffix == MASK] = 11
        if self.mode == "current":
            x.data[0, self.prompt_length + 3] = EOS
        if self.mode == "backedit" and end - start == 2 * B:
            x.data[0, start + 3] = EOS


class MBEPruningTest(unittest.TestCase):
    def check_window(
        self, P, change_A, change_B, terminal, masked_last_input=False, post=16
    ):
        model = ContextModel()
        initial = torch.arange(P + 2 * B).view(1, -1) % 11 + 1
        prefix = (
            torch.arange(2 * 2 * P)
            .reshape(2, 2, 1, 1, P, 1)
            .remainder(7)
            .to(torch.bfloat16)
        )
        A, last_B = initial[:, P : P + B].clone(), initial[:, P + B :].clone()
        if masked_last_input:
            last_B[0, 0] = MASK
        prefix_A = append(model, prefix, A, P)
        last_B_KV = append(model, prefix_A, last_B, P + B)[:, :, :, :, -B:].clone()
        final = initial.clone()
        if change_A:
            final[0, P] += 2
        if change_B:
            final[0, P + B] += 3
        expected_A = append(model, prefix, final[:, P : P + B], P)
        expected = append(model, expected_A, final[:, P + B :], P + B)
        cache = BlockDiffusionPrefixCacheManager(backend="sglang", max_length=512)
        cache.range_update(as_list(prefix_A), 0, P + B, 0)
        old_cache = cache.past_key_values._data.clone()
        x = TokenArray(final.clone(), 0, MASK, EOS, "cpu")
        runner = MBEBlockDiffusionRunner(
            BlockDiffusionIteration(edit_mode=True), True, 1, 15, "sglang", post
        )
        before = model.calls
        runner.refresh_or_reuse(
            model,
            SimpleNamespace(mask_id=MASK, eos_id=EOS),
            x,
            cache,
            P,
            P + 2 * B,
            prefix_A.clone(),
            A,
            last_B,
            last_B_KV,
            terminal,
            torch.arange(P + 2 * B).unsqueeze(0),
            None,
            B,
        )
        needed = (
            0
            if terminal
            else 2 if change_A else 1 if change_B or masked_last_input else 0
        )
        self.assertEqual(model.calls - before, needed)
        self.assertEqual(runner.diff_iteration.num_forwards, needed)
        self.assertEqual(runner.prune_stats["saved_forwards"], 2 - needed)
        self.assertTrue(torch.equal(x.data, final))
        if terminal:
            self.assertTrue(torch.equal(cache.past_key_values._data, old_cache))
        else:
            oracle = BlockDiffusionPrefixCacheManager(backend="sglang", max_length=512)
            oracle.range_update(as_list(expected), 0, P + 2 * B, 0)
            self.assertTrue(
                torch.equal(cache.past_key_values._data, oracle.past_key_values._data)
            )

    def test_zero_one_two_refreshes_and_terminal(self):
        for post in (0, 16):
            for P in (32, 64, 96, 128):
                for a, b, terminal in [
                    (False, False, False),
                    (False, True, False),
                    (True, False, False),
                    (True, True, False),
                    (True, True, True),
                ]:
                    with self.subTest(
                        post=post, prefix=P, left=a, right=b, terminal=terminal
                    ):
                        self.check_window(P, a, b, terminal, post=post)

    def test_last_forward_input_must_match_final_right_block(self):
        # No joint token change does not make the final unmask pass's KV valid.
        for P in (32, 64, 96, 128):
            with self.subTest(prefix=P):
                self.check_window(
                    P, False, False, False, masked_last_input=True, post=0
                )

    def test_real_generate_loop_eos_and_length(self):
        for cls in (EditBlockDiffusionLLM, MBEBlockDiffusionLLM):
            for mode in ("current", "none", "backedit"):
                if cls is EditBlockDiffusionLLM and mode == "backedit":
                    continue
                for post in (0, 16) if cls is MBEBlockDiffusionLLM else (16,):
                    with self.subTest(method=cls.__name__, mode=mode, post=post):
                        P = 64
                        prompt = torch.full((1, P), 7)
                        prompt[0, 1] = EOS
                        kwargs = (
                            {"max_post_edit_steps": post}
                            if cls is MBEBlockDiffusionLLM
                            else {}
                        )
                        dllm = cls(
                            ContextModel(),
                            ScriptedDecoder(mode, P),
                            BlockIteratorFactory(use_block_diffusion=True),
                            KVCacheFactory(
                                "prefix",
                                is_bd_model=True,
                                backend="sglang",
                                max_length=256,
                            ),
                            backend="sglang",
                            use_naive_batching=True,
                            **kwargs
                        )
                        out = dllm.generate(prompt, gen_length=96, block_length=B)
                        trace = dllm.last_generation_trace
                        self.assertTrue(torch.equal(out[:, :P], prompt))
                        self.assertEqual(
                            trace["stop_reason"], "length" if mode == "none" else "eos"
                        )
                        self.assertEqual(
                            out.shape[1], P + 96 if mode == "none" else P + 3
                        )
                        if mode == "backedit":
                            self.assertEqual(trace["decoded_end"], P + 2 * B)
                            self.assertEqual(
                                dllm.block_runner.prune_stats["terminal_windows"], 1
                            )

    def test_eos_cut_preserves_prompt_for_single_and_batch(self):
        for batch in (1, 2):
            x = TokenArray(
                torch.tensor([[EOS, 7]]).repeat(batch, 1), 4, MASK, EOS, "cpu"
            )
            x.data[:, 2:] = torch.tensor([11, EOS, 12, 13])
            out = x.get_generated_tokens()
            self.assertEqual(out[0, :3].tolist(), [EOS, 7, 11])
            self.assertEqual(out.shape[1], 3 if batch == 1 else 6)
            if batch > 1:
                self.assertTrue(torch.all(out[:, 3:] == EOS))
            self.assertTrue(torch.all(generated_eos_seen(x, 6, EOS)))

    def parse_cli(self, arguments, include_paths=True):
        tree = ast.parse((ROOT / "benchmarks/benchmark_dataset_sglang.py").read_text())
        function = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "parse_args"
        )
        code = compile(
            ast.Module(body=[function], type_ignores=[]), "benchmark CLI", "exec"
        )
        scope = {"argparse": argparse}
        exec(code, scope)
        paths = (
            ["--model_name", "models/test", "--dataset", "datasets/test.json"]
            if include_paths
            else []
        )
        with contextlib.redirect_stderr(io.StringIO()):
            return scope["parse_args"](paths + arguments)

    def test_cli_paths_are_explicit_and_presets_preserve_model(self):
        for arguments in ([], ["--model_name", "models/test"]):
            with self.subTest(arguments=arguments), self.assertRaises(SystemExit):
                self.parse_cli(arguments, include_paths=False)
        parsed = self.parse_cli([])
        self.assertFalse(Path(parsed.output_dir).is_absolute())
        self.assertEqual(parsed.output_dir, "outputs")
        tree = ast.parse((ROOT / "benchmarks/benchmark_dataset_sglang.py").read_text())
        preset = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.If)
            and isinstance(n.test, ast.Compare)
            and isinstance(n.test.left, ast.Attribute)
            and n.test.left.attr == "config"
            and isinstance(n.test.comparators[0], ast.Constant)
            and n.test.comparators[0].value == 1
        )
        code = compile(
            ast.Module(body=[preset], type_ignores=[]), "algorithm presets", "exec"
        )
        for config in (43, 44, 45, 46, 47, 48):
            with self.subTest(config=config):
                parsed = self.parse_cli(
                    ["--config", str(config), "--model_name", "models/custom"]
                )
                exec(code, {"args": parsed})
                self.assertEqual(parsed.model_name, "models/custom")

    def test_cli_post_steps_and_no_pruning_switch(self):
        self.assertEqual(self.parse_cli(["--config", "48"]).post_edit_steps, 16)
        self.assertEqual(
            self.parse_cli(
                ["--config", "48", "--post_edit_steps", "0"]
            ).post_edit_steps,
            0,
        )
        self.assertEqual(
            self.parse_cli(
                ["--config", "48", "--post_edit_steps", "4"]
            ).post_edit_steps,
            4,
        )
        for bad in [
            ["--post_edit_steps", "-1"],
            ["--mbe_refresh_policy", "full"],
            ["--record_tokens", "--batch_size", "2"],
        ]:
            with self.subTest(arguments=bad), self.assertRaises(SystemExit):
                self.parse_cli(bad)
        self.assertNotIn(
            "refresh_policy",
            (ROOT / "python/dinfer/decoding/generate_uniform.py").read_text(),
        )
        tree = ast.parse((ROOT / "benchmarks/benchmark_dataset_sglang.py").read_text())
        ctor = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "MBEBlockDiffusionLLM"
        )
        post = next(k.value for k in ctor.keywords if k.arg == "max_post_edit_steps")
        self.assertEqual(
            ast.dump(post),
            ast.dump(ast.parse("args.post_edit_steps", mode="eval").body),
        )

    def test_layer_scatter_api_compatibility(self):
        tree = ast.parse(
            (ROOT / "python/dinfer/model/modeling_llada2_moe_sglang.py").read_text()
        )
        body = next(
            n.body
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef)
            and n.name == "__init__"
            and any(
                isinstance(x, ast.Assign)
                and any(
                    isinstance(t, ast.Name) and t.id == "scatter_kwargs"
                    for t in x.targets
                )
                for x in n.body
            )
        )
        start = next(
            i
            for i, n in enumerate(body)
            if isinstance(n, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "scatter_kwargs" for t in n.targets
            )
        )
        code = compile(
            ast.Module(body=body[start : start + 3], type_ignores=[]),
            "scatter compatibility",
            "exec",
        )

        class Old:
            @staticmethod
            def init_new(
                layer_id, num_layers, is_layer_sparse, is_previous_layer_sparse
            ):
                return {"layer_id": layer_id, "layers": num_layers}

        class New:
            @staticmethod
            def init_new(
                layer_id,
                num_layers,
                is_layer_sparse,
                is_previous_layer_sparse,
                is_next_layer_sparse,
            ):
                return {
                    "layer_id": layer_id,
                    "layers": num_layers,
                    "next": is_next_layer_sparse,
                }

        for factory in (Old, New):
            for layer in (2, 3):
                obj = SimpleNamespace(
                    is_layer_sparse=False, _is_layer_sparse=lambda *a, **kw: False
                )
                scope = {
                    "inspect": inspect,
                    "LayerScatterModes": factory,
                    "self": obj,
                    "layer_id": layer,
                    "config": SimpleNamespace(num_hidden_layers=4),
                    "is_previous_layer_sparse": False,
                }
                exec(code, scope)
                self.assertEqual(obj.layer_scatter_modes["layer_id"], layer)
                if factory is New:
                    self.assertIs(
                        obj.layer_scatter_modes["next"], False if layer == 2 else None
                    )

    def test_invalid_post_limit(self):
        with self.assertRaises(ValueError):
            MBEBlockDiffusionRunner(
                BlockDiffusionIteration(), True, 1, 15, "sglang", -1
            )


if __name__ == "__main__":
    unittest.main()
