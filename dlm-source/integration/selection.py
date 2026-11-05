"""Select BFCL coordinates from caller-provided inputs."""

import json
from pathlib import Path


def resolve(indices=None, *, inputs=None):
    if indices is not None:
        if not indices:
            raise ValueError("indices cannot be empty")
        values = [int(value) for value in indices.split(",")]
    elif inputs is not None:
        rows = json.loads(Path(inputs).read_text())["inputs"]
        values = [row["case"]["index"] for row in rows if row["case"]["dataset"] == "bfcl"]
        if not values:
            raise ValueError("input file contains no BFCL cases")
    else:
        values = []  # A configuration-only dry run does not need a dataset.
    if len(values) != len(set(values)) or any(type(value) is not int or value < 0 for value in values):
        raise ValueError("indices must be distinct nonnegative input coordinates")
    return values, dict(suite="explicit" if indices is not None else "all", count=len(values), indices=values)
