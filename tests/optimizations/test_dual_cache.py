import unittest
from types import SimpleNamespace

import torch

from dinfer.decoding.generate_uniform import BlockWiseDiffusionLLM
from dinfer.decoding.parallel_strategy import ThresholdParallelDecoder
from dinfer.decoding.utils import (
    BlockIteratorFactory,
    BlockWorkingKV,
    KVCache,
    KVCacheFactory,
    WorkingDualCacheManager,
)


EOS, MASK = 0, 7


class ToyModel:
    device = torch.device('cpu')
    supports_independent_blocks = True

    def __init__(self):
        self.cached_forwards = []

    def __call__(self, tokens, past_key_values=None, replace_position=None,
                 position_ids=None, use_cache=True):
        states = tokens[:, None, :, None].float()
        if past_key_values is None:
            request_tokens = tokens[:, 0]
            cache = KVCache([states, states + 10])
        else:
            request_tokens = past_key_values.get_keys(0)[:, 0, 0, 0].long()
            positions = position_ids.tolist() if position_ids is not None else replace_position
            self.cached_forwards.append((request_tokens.tolist(), positions))
            keys, values = past_key_values.update(states, states + 10, 0, replace_position)
            torch.testing.assert_close(keys[:, 0, 0, 0], request_tokens.float())
            torch.testing.assert_close(values[:, 0, 0, 0], request_tokens.float() + 10)
            cache = past_key_values

        logits = torch.zeros((*tokens.shape, 8))
        for i, request_token in enumerate(request_tokens.tolist()):
            # Request 1 finishes immediately, while the others use threshold fallback.
            if request_token == 1:
                logits[i, :, EOS] = 20
            else:
                logits[i, :, request_token + 2] = 1 + torch.arange(tokens.shape[1]) / 32
        return SimpleNamespace(logits=logits, past_key_values=cache)


class SharedBlockModel(ToyModel):
    supports_independent_blocks = False


def generator(model=None, **options):
    return BlockWiseDiffusionLLM(
        model if model is not None else ToyModel(),
        ThresholdParallelDecoder(0.0, 0.8, mask_id=MASK, eos_id=EOS),
        BlockIteratorFactory(), cache_factory=KVCacheFactory('dual'),
        maximum_unroll=1, **options,
    )


class DualCacheTests(unittest.TestCase):
    def test_model_capability_checked_before_forward(self):
        model = SharedBlockModel()
        with self.assertRaisesRegex(ValueError, 'per-request position_ids'):
            generator(model, independent_blocks=True)
        gen = generator(model, reuse_working_kv=True)
        with self.assertRaisesRegex(ValueError, 'per-request position_ids'):
            gen.create_scheduler()
        self.assertEqual(model.cached_forwards, [])
        self.assertEqual(gen.generate(torch.tensor([[2]]), 4, 4).tolist(), [[2, 4, 4, 4, 4]])

    def test_compaction_writes_back_to_original_row(self):
        prompt = torch.tensor([[1], [2], [1]])
        expected = generator().generate(prompt, 8, 4)
        self.assertEqual(expected.tolist(), [[1] + [EOS] * 8, [2] + [4] * 8, [1] + [EOS] * 8])
        for reuse in (False, True):
            with self.subTest(reuse_working_kv=reuse):
                model = ToyModel()
                gen = generator(model, compact_finished_rows=True, reuse_working_kv=reuse)
                torch.testing.assert_close(gen.generate(prompt, 8, 4), expected)
                self.assertIn(([2], (1, 5)), model.cached_forwards)
                self.assertTrue(all(ids == [2] for ids, window in model.cached_forwards if window == (5, 9)))

    def test_working_buffer_reused_and_rebuilt(self):
        manager = WorkingDualCacheManager()
        snapshot = KVCache(torch.zeros(2, 2, 1, 1, 5, 1))
        manager.update(snapshot)
        work, window = manager.get_key_values(1, 3)
        self.assertIs(manager.get_key_values(1, 3)[0], work)
        data = torch.ones(1, 1, 2, 1)
        keys, values = work.update(data, -data, 0, window)
        self.assertEqual(keys.flatten().tolist(), [0, 1, 1, 0, 0])
        self.assertEqual(values.flatten().tolist(), [0, -1, -1, 0, 0])
        self.assertEqual(snapshot._data.count_nonzero().item(), 0)
        moved, _ = manager.get_key_values(2, 4)
        self.assertIsNot(moved, work)
        manager.update(snapshot)
        self.assertIsNot(manager.get_key_values(2, 4)[0], moved)

    def test_scatter_only_changes_per_row_positions(self):
        data = torch.zeros(1, 2, 2, 1, 5, 1)
        positions = torch.tensor([[1, 2], [3, 4]])
        updates = torch.tensor([[[[1.], [2.]]], [[[3.], [4.]]]])
        expected = torch.tensor([[0., 1., 2., 0., 0.], [0., 0., 0., 3., 4.]])
        for inplace in (False, True):
            with self.subTest(inplace=inplace):
                work = BlockWorkingKV(data.clone(), positions, inplace=inplace)
                keys, values = work.update(updates, -updates, 0)
                torch.testing.assert_close(keys[:, 0, :, 0], expected)
                torch.testing.assert_close(values[:, 0, :, 0], -expected)
                torch.testing.assert_close(work.get_keys(0), keys if inplace else data[0, 0])

    def test_scheduler_validates_request_shape_and_id(self):
        scheduler = generator().create_scheduler()
        prompt = torch.tensor([[2]])
        scheduler.submit('first', prompt, 8, 4)
        with self.assertRaisesRegex(ValueError, 'unique'):
            scheduler.submit('first', prompt, 8, 4)
        for args in ((torch.tensor([[2, 3]]), 8, 4), (prompt, 4, 4), (prompt, 8, 2)):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, 'share'):
                scheduler.submit('bad_shape', *args)
        with self.assertRaisesRegex(ValueError, 'whole number'):
            scheduler.submit('partial_block', prompt, 7, 4)

    def test_scheduler_reuses_slot_and_resets_after_drain(self):
        model = ToyModel()
        scheduler = generator(model, reuse_working_kv=True).create_scheduler(2)
        scheduler.submit('fast', torch.tensor([[1]]), 8, 4)
        scheduler.submit('slow', torch.tensor([[2]]), 8, 4)
        self.assertTrue(scheduler.step())
        self.assertEqual(scheduler.pop_results()['fast'].tolist(), [[1] + [EOS] * 8])
        for _ in range(4):
            if scheduler.running['slow'].start == 5:
                break
            self.assertTrue(scheduler.step())
        self.assertEqual(scheduler.running['slow'].start, 5)
        scheduler.submit('late', torch.tensor([[3]]), 8, 4)
        self.assertTrue(scheduler.step())
        self.assertEqual(scheduler.running['late'].slot, 0)
        self.assertEqual(model.cached_forwards[-1], ([2, 3], [[5, 6, 7, 8], [1, 2, 3, 4]]))
        for _ in range(16):
            if not scheduler.step():
                break
        result = scheduler.pop_results()
        self.assertEqual(result['slow'].tolist(), [[2] + [4] * 8])
        self.assertEqual(result['late'].tolist(), [[3] + [5] * 8])
        self.assertEqual(scheduler.pop_results(), {})
        self.assertIsNone(scheduler.shape)
        self.assertIsNone(scheduler.snapshot)
        scheduler.submit('fast', torch.tensor([[1, 1]]), 2, 2)
        self.assertTrue(scheduler.step())
        self.assertFalse(scheduler.step())
        self.assertEqual(scheduler.pop_results()['fast'].tolist(), [[1, 1, EOS, EOS]])


if __name__ == '__main__':
    unittest.main()
