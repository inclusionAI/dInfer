"""BFCL coordinates, original tool schemas and official category scoring."""

import hashlib
import json
from pathlib import Path

from ..contracts import Case
from ..selection import select_items
from .validation import schema_valid, scoring_failure


class BFCLDataset:
    def __init__(self, cases, *, scorer=None):
        if scorer is None:
            from .bfcl_scoring import score

            scorer = score
        self._cases = tuple(cases)
        self._score = scorer

    @classmethod
    def load(cls, inputs, corpus, indices, *, corpus_sha256=None, expected_count=2495, scorer=None):
        corpus = Path(corpus)
        if corpus_sha256 and hashlib.sha256(corpus.read_bytes()).hexdigest() != corpus_sha256:
            raise ValueError("BFCL corpus changed")
        raw = [json.loads(line) for line in corpus.read_text().splitlines()]
        if len(raw) != expected_count or len({row["case_id"] for row in raw}) != expected_count:
            raise ValueError("BFCL corpus size/identity mismatch")
        prepared = json.loads(Path(inputs).read_text())["inputs"]
        selected = select_items(
            [row for row in prepared if row["case"]["dataset"] == "bfcl"],
            indices,
            key=lambda row: row["case"]["index"],
        )
        cases = []
        for row in selected:
            label = row["case"]
            index = label["index"]
            if not 0 <= index < len(raw) or raw[index]["case_id"] != label["case_id"]:
                raise ValueError("BFCL prepared prompt/corpus identity mismatch")
            cases.append(
                Case(
                    "bfcl",
                    label["case_id"],
                    index,
                    tuple(row["input_ids"]),
                    row["schema"],
                    output_format="tool_calls",
                    reference=raw[index],
                    has_reference=True,
                    metadata={k: v for k, v in label.items() if k not in {"dataset", "case_id", "index"}},
                )
            )
        return cls(cases, scorer=scorer)

    def cases(self):
        return self._cases

    def score(self, case, generation):
        if generation.parse_error is not None:
            return dict(
                schema_valid=False, semantic_correct=False, error=repr(ValueError(generation.parse_error))
            )
        valid = schema_valid(case, generation)
        try:
            result = dict(self._score(json.dumps(generation.value, ensure_ascii=False), case.reference))
            result["schema_valid"] = valid and result["schema_valid"]
            result["joint_correct"] = result["schema_valid"] and result["semantic_correct"]
            return result
        except Exception as error:
            return scoring_failure(valid, error)
