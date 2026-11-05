import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from xgrammar import TokenizerInfo, VocabType
from xgrammar.dlm.models import (BACKBONES, NativeGenerationConfig, create_compiler,
                                generate_dream, generate_llada, get_backbone)


def test_registry_is_explicit_and_lazy():
    code = '''
import sys, xgrammar
assert not any(n == 'dconstrain' or n.startswith('dconstrain.') for n in sys.modules)
from xgrammar.dlm.models import BACKBONES, get_backbone
assert len(BACKBONES) == 4
assert not any(n == 'dconstrain' or n.startswith(('dconstrain.', 'sglang', 'vllm')) for n in sys.modules)
'''
    from integration.configuration import ROOT
    bootstrap = 'import sys;sys.path.insert(0,' + repr(str(ROOT)) + ');from integration.source_tree import activate;activate(xgrammar=True)\n'
    subprocess.run([sys.executable, '-I', '-c', bootstrap + code], check=True, timeout=30)
    assert tuple(BACKBONES) == ('diffusiongemma', 'llada2', 'llada8b', 'dream7b')
    for name, profile in BACKBONES.items():
        assert get_backbone(name) is profile
        module = 'xgrammar.dlm.models' + profile.entry_module
        assert importlib.util.find_spec(module)
    assert get_backbone('llada2.2').name == 'llada2'
    assert get_backbone('dream').name == 'dream7b'
    with pytest.raises(ValueError):
        get_backbone('automatic')


@pytest.fixture
def compiler():
    vocab = TokenizerInfo([b'true', b'<eos>', b'false', b'<mask>', b'P'],
                          VocabType.RAW, vocab_size=5, stop_token_ids=[1])
    return create_compiler('llada8b', vocab, mask_token_id=3)


def test_four_profiles_share_real_compiler_contract(compiler):
    assert compiler.numeric_backend == 'native_fp32_tiled'
    assert compiler.config.depth == 4
    first = compiler.compile_json_schema({'const': True})
    assert first is compiler.compile_json_schema({'const': True})
    for name in BACKBONES:
        c = create_compiler(name, first.tokenizer_info, mask_token_id=3)
        g = c.compile_json_schema({'const': True})
        with g.new_decoder(horizon_capacity=2, device='cpu') as decoder:
            decoder.prepare_block(2)
            decoder.arm()
            scores = torch.tensor([[0., -20., 10., -20., -20.], [-20., 10., 0., -20., -20.]])
            tokens = decoder.solve(scores).clone()
            assert tokens.tolist() == [0, 1]
            assert decoder.commit(tokens)


class ToyModel:
    def __init__(self, target=None):
        self.inputs = []
        self.target = target

    def __call__(self, input_ids, *args, **kwargs):
        self.inputs.append(input_ids.clone())
        logits = torch.full((*input_ids.shape, 5), -25.)
        for i in range(input_ids.shape[1]):
            token = self.target[i] if self.target is not None else 2
            logits[0, i, token] = 10. + i
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize('run', [generate_llada, generate_dream])
def test_real_cpu_grammar_filters_native_proposals(run, compiler):
    grammar = compiler.compile_json_schema({'const': True})
    model = ToyModel()
    result = run(model, [4], compiled_grammar=grammar, mask_token_id=3,
                 stop_token_ids=(1,), device='cpu',
                 config=NativeGenerationConfig(max_new_tokens=4, block_length=4, steps=4, temperature=0))
    assert result.completed and result.forwards == 4 and result.blocks == 1
    assert result.token_ids == (0, 1, 1, 1)
    assert all(x.shape == (1, 5) for x in model.inputs)
    for before, after in zip(model.inputs, model.inputs[1:]):
        frozen = before != 3
        assert torch.equal(before[frozen], after[frozen])


def test_llada_draws_only_active_block_and_keeps_full_model_input(monkeypatch):
    shapes = []
    original = torch.rand
    def record(shape, *args, **kwargs):
        shapes.append(shape)
        return original(shape, *args, **kwargs)
    monkeypatch.setattr(torch, 'rand', record)
    model = ToyModel()
    state = torch.random.get_rng_state().clone()
    result = generate_llada(model, [4], mask_token_id=3, stop_token_ids=(1,), device='cpu',
        config=NativeGenerationConfig(max_new_tokens=8, block_length=4, steps=4),
        generator=torch.Generator().manual_seed(0))
    assert result.forwards == 4 and len(result.token_ids) == 8
    assert shapes == [torch.Size([4, 5])] * 4
    assert all(x.shape == (1, 9) for x in model.inputs)
    assert torch.equal(state, torch.random.get_rng_state())


def test_dream_preserves_one_position_logit_shift():
    model = ToyModel(target=[0, 2, 1, 1, 2])
    result = generate_dream(model, [4], mask_token_id=3, stop_token_ids=(1,), device='cpu',
        config=NativeGenerationConfig(max_new_tokens=4, block_length=4, steps=2, temperature=0))
    assert result.token_ids == (0, 2, 1, 1)
    assert result.completed and result.forwards == 2


def test_dream_sampler_owns_its_rng_and_receives_fp32():
    calls = []
    def native_sample(scores, temperature, *, neg_entropy):
        calls.append((scores.shape, scores.dtype, neg_entropy))
        return torch.arange(scores.shape[0], dtype=torch.float32), scores.argmax(-1)
    result = generate_dream(ToyModel(), [4], mask_token_id=3, stop_token_ids=(1,), device='cpu',
        sample_tokens=native_sample,
        config=NativeGenerationConfig(max_new_tokens=4, block_length=4, steps=2))
    assert result.forwards == 2
    assert calls == [(torch.Size([4, 5]), torch.float32, True),
                     (torch.Size([3, 5]), torch.float32, True)]


def test_lossless_byte_fragments_and_padded_vocabulary():
    from xgrammar.dlm.models.hf_tokenizer import tokenizer_info
    class ByteTokenizer:
        byte_decoder = {'A': 0xe4, 'B': 0xb8, 'C': 0xad}
        def __len__(self): return 5
        def get_vocab(self): return {'A': 0, 'B': 1, 'C': 2, '<eos>': 3, '<mask>': 4}
        def get_added_vocab(self): return {'<eos>': 3, '<mask>': 4}
    info = tokenizer_info(ByteTokenizer(), vocab_size=8, stop_token_ids=(3,))
    assert info.vocab_size == 8
    assert info.decoded_vocab[:3] == [b'\xe4', b'\xb8', b'\xad']
    assert b''.join(info.decoded_vocab[:3]).decode() == '中'


def test_numeric_close_failure_keeps_base_retryable():
    from dconstrain.numeric import _TiledDecoder
    closed = []
    decoder = _TiledDecoder(SimpleNamespace(close=lambda: closed.append('base')), 3)
    class Numeric:
        fails = True
        def close(self):
            if self.fails:
                self.fails = False
                raise RuntimeError('fence failed')
            closed.append('numeric')
    decoder.numeric = Numeric()
    with pytest.raises(RuntimeError, match='fence failed'):
        decoder.close()
    assert not closed and decoder.numeric is not None
    decoder.close()
    assert closed == ['numeric', 'base']


def test_numeric_runtime_does_not_import_frontend():
    import ast
    import dconstrain.numeric
    source = Path(dconstrain.numeric.__file__).read_text()
    tree = ast.parse(source)
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend(n.name for n in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or '')
    assert not any(n.startswith(('xgrammar', 'transformers', 'sglang', 'vllm')) for n in imports)


@pytest.mark.parametrize('settings', [dict(steps=0), dict(steps=3), dict(temperature=float('nan')),
                                    dict(max_new_tokens=5), dict(algorithm='unknown')])
def test_invalid_generation_settings_fail(settings):
    with pytest.raises(ValueError):
        NativeGenerationConfig(**settings)
