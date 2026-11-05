"""Dependency-free behavioral gate over the actual two production functions.

GPU/model reproduction remains a separate required gate. The score adapter
models only clone/indexing; the oracle accepts a fixed two-action language.
"""

import ast
import copy
import dataclasses
import math
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class NoAcceptingPathError(RuntimeError):
    pass


class Scores:
    def __init__(self, rows):
        self.rows = copy.deepcopy(rows)
        self.shape = len(rows), len(rows[0])

    def clone(self):
        return Scores(self.rows)

    def __setitem__(self, key, value):
        row, columns = key
        for column in columns:
            self.rows[row][column] = value


@dataclasses.dataclass
class Result:
    tokens: list
    audit: dict


def load_functions():
    base = ROOT / "runtime/dconstrain/python/dconstrain/_core/models/llada"
    functions = []
    for filename, name in [
        ("edits.py", "apply_native_anti_loop_exclusions"),
        ("decoder.py", "_solve_with_soft_anti_loop"),
    ]:
        tree = ast.parse((base / filename).read_text())
        functions.append(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name))
    tree = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            *functions,
        ],
        type_ignores=[],
    )
    scope = dict(
        torch=types.SimpleNamespace(inf=math.inf),
        replace=dataclasses.replace,
        NoAcceptingPathError=NoAcceptingPathError,
    )
    exec(compile(ast.fix_missing_locations(tree), "<production-functions>", "exec"), scope)
    return scope["_solve_with_soft_anti_loop"]


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.run_recovery = load_functions()
        self.source = Scores([[100, 4, 200, 3]])
        self.calls = []
        self.borrowed = [-1]

    def solve(self, scores):
        self.calls.append(copy.deepcopy(scores.rows))
        # Only IDs 1 and 3 are grammar-legal. IDs 0 and 2 stay illegal even
        # though the model assigns them larger scores.
        legal = [t for t in (1, 3) if math.isfinite(scores.rows[0][t])]
        if not legal:
            self.borrowed[0] = -999
            raise NoAcceptingPathError("no grammar-legal finite action")
        self.borrowed[0] = max(legal, key=lambda t: scores.rows[0][t])
        return Result(self.borrowed, {"weighted_delete": True})

    def run_case(self, excluded, solve=None, position=0, tail=0):
        return self.run_recovery(
            solve or self.solve,
            self.source,
            directive=types.SimpleNamespace(position=position, excluded_tokens=excluded),
            prompt_tail_len=tail,
        )

    def test_legal_exclusion_keeps_original_policy(self):
        result = self.run_case([1])
        self.assertEqual(result.tokens, [3])
        self.assertEqual(len(self.calls), 1)
        self.assertNotIn("anti_loop_exclusions_exhausted", result.audit)

    def test_exhausted_exclusions_recover_only_legal_actions(self):
        result = self.run_case([1, 3])
        self.assertEqual(result.tokens, [1])
        self.assertEqual(len(self.calls), 2)
        self.assertTrue(result.audit["anti_loop_exclusions_exhausted"])
        self.assertEqual(self.source.rows, [[100, 4, 200, 3]])

    def test_failed_attempt_can_overwrite_borrowed_result(self):
        before = self.solve(self.source)
        result = self.run_case([1, 3])
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(result.tokens, [1])
        self.assertEqual(before.tokens, [1])

    def test_originally_empty_language_still_fails(self):
        self.source = Scores([[100, -math.inf, 200, -math.inf]])
        with self.assertRaises(NoAcceptingPathError):
            self.run_case([1, 3])
        self.assertEqual(len(self.calls), 2)

    def test_unrelated_error_is_not_retried(self):
        calls = []

        def broken(scores):
            calls.append(scores)
            raise ValueError("bad tensor ownership")

        with self.assertRaises(ValueError):
            self.run_case([1, 3], solve=broken)
        self.assertEqual(len(calls), 1)

    def test_prompt_tail_coordinates_and_no_exclusions(self):
        self.assertEqual(self.run_case([1], position=4, tail=4).tokens, [3])
        self.assertEqual(self.run_case([]).tokens, [1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
