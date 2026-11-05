"""Minimal portable schema dataset: id, prompt, schema, optional expected value."""

import json
from pathlib import Path

from ..contracts import Case
from ..selection import select_items
from .validation import schema_valid, scoring_failure


class JsonlDataset:
    def __init__(self, cases, *, scorer=None):
        self._cases = tuple(cases)
        self._score = scorer

    @classmethod
    def load(cls, path, *, name, indices=None, scorer=None):
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        cases = []
        allowed = {"id", "prompt", "schema", "expected", "metadata", "output_format"}
        for index, row in enumerate(rows):
            if (
                not isinstance(row, dict)
                or not {"id", "prompt", "schema"} <= row.keys()
                or row.keys() - allowed
            ):
                raise ValueError("JSONL rows require id/prompt/schema and only documented optional fields")
            cases.append(
                Case(
                    name,
                    row["id"],
                    index,
                    row["prompt"],
                    row["schema"],
                    output_format=row.get("output_format", "json"),
                    reference=row.get("expected"),
                    has_reference="expected" in row,
                    metadata=row.get("metadata", {}),
                )
            )
        if len({case.case_id for case in cases}) != len(cases):
            raise ValueError("duplicate JSONL case id")
        if indices is not None:
            cases = select_items(cases, indices, key=lambda case: case.index)
        return cls(cases, scorer=scorer)

    def cases(self):
        return self._cases

    def score(self, case, generation):
        valid = schema_valid(case, generation)
        try:
            if self._score is not None:
                semantic = bool(self._score(case, generation))
            elif case.has_reference:
                # JSON boolean values must not compare equal to integer 0/1.
                def canonical(value):
                    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

                semantic = generation.parse_error is None and canonical(generation.value) == canonical(
                    case.reference
                )
            else:
                semantic = None
            return dict(
                schema_valid=valid,
                semantic_correct=semantic,
                joint_correct=None if semantic is None else valid and semantic,
            )
        except Exception as error:
            return scoring_failure(valid, error)
