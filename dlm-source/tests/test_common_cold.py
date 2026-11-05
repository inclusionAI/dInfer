import random
import unittest
from pathlib import Path

from dconstrain._core.compiler.decoded_vocab import DecodedVocabIndex
from dconstrain._core.compiler.tokenizer import FixedPieceBytesAdapter, VocabularyByteTrie

from constrain_platform.selection import select_items
from integration.selection import resolve

ROOT = Path(__file__).resolve().parent.parent


class VocabularyTests(unittest.TestCase):
    def test_model_adapter_filters_preserve_ordinary_vocabulary(self):
        adapter = FixedPieceBytesAdapter(
            {1: b"", 2: b"ab", 3: b"ab", 4: b"<special>", 8: b"\0"}, special_token_ids=(4,)
        )
        old = DecodedVocabIndex.from_trie(VocabularyByteTrie.from_adapter(adapter))
        new = DecodedVocabIndex.from_pieces(
            (i, piece)
            for i, piece in adapter.piece_bytes_by_id.items()
            if i not in adapter.special_token_ids and piece
        )
        self.assertEqual(old.entries, new.entries)
        self.assertEqual(old.fingerprint_sha256, new.fingerprint_sha256)
        self.assertEqual(new.ordinary_token_ids, (2, 3, 8))

    def test_packed_index_matches_historical_trie(self):
        rng = random.Random(12)
        for size in (1, 32, 4096):
            pieces = {i * 13: rng.randbytes(rng.randrange(0, 20)) for i in range(size)}
            pieces[2**32 - 1] = b"alias"
            pieces[11] = b"alias"
            old = DecodedVocabIndex.from_trie(VocabularyByteTrie(pieces))
            new = DecodedVocabIndex.from_pieces(reversed(list(pieces.items())))
            self.assertEqual(old.entries, new.entries)
            self.assertEqual(old.fingerprint_sha256, new.fingerprint_sha256)
            for field in (
                "ordinary_token_ids",
                "token_ids",
                "numeric_token_ids",
                "lcp_lengths",
                "piece_offsets",
                "packed_piece_bytes",
                "prefix_subtree_offsets",
                "prefix_subtree_ends",
            ):
                self.assertEqual(getattr(old, field), getattr(new, field), field)
            self.assertEqual(old._piece_bytes_by_id, new._piece_bytes_by_id)

    def test_invalid_inputs_keep_historical_rejections(self):
        for pieces in (
            {},
            {True: b"x"},
            {-1: b"x"},
            {2**32: b"x"},
            {0: "not bytes"},
            [(0, b"a"), (0, b"a")],
            [(0, b"a"), (0, b"b")],
        ):
            errors = []
            for build in (
                lambda: DecodedVocabIndex.from_trie(VocabularyByteTrie(pieces)),
                lambda: DecodedVocabIndex.from_pieces(pieces),
            ):
                try:
                    build()
                except (TypeError, ValueError) as error:
                    errors.append(type(error))
            self.assertEqual(len(errors), 2, pieces)
            self.assertEqual(*errors)

    def test_external_mutation_cannot_change_index(self):
        content = bytearray(b"ab")
        pieces = {3: content}
        index = DecodedVocabIndex.from_pieces(pieces)
        content[0] = 120
        pieces[3] = b"other"
        self.assertEqual(index.piece_bytes(3), b"ab")
        with self.assertRaises(TypeError):
            index._piece_bytes_by_id[3] = b"changed"


class SelectionTests(unittest.TestCase):
    def test_dry_plan_and_explicit_selection_need_no_bundled_corpus(self):
        values, record = resolve()
        self.assertEqual(values, [])
        self.assertEqual(record["suite"], "all")
        self.assertEqual(resolve("3500,19")[0], [3500, 19])

    def test_order_is_exact_and_missing_cases_fail(self):
        cases = [dict(case=dict(index=i)) for i in range(3)]

        def key(row):
            return row["case"]["index"]

        self.assertEqual([key(row) for row in select_items(cases, [2, 0, 1], key=key)], [2, 0, 1])
        for values in ([3], [1, 1]):
            with self.assertRaises(ValueError):
                select_items(cases, values, key=key)
        for values in ("", "1,1", "-1", "invalid"):
            with self.assertRaises(ValueError):
                resolve(indices=values)


if __name__ == "__main__":
    unittest.main()
