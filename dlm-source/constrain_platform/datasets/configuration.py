"""Explicit built-in dataset recipes; data files never name executable imports."""

import re


def dataset_spec(deployment):
    value = (deployment or {}).get("dataset", {"kind": "bfcl", "name": "bfcl"})
    if not isinstance(value, dict) or set(value) != {"kind", "name"}:
        raise ValueError("dataset must contain exactly kind and name")
    if value["kind"] not in {"bfcl", "jsonl"}:
        raise ValueError("dataset kind must be bfcl or jsonl")
    if not isinstance(value["name"], str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", value["name"]):
        raise ValueError("dataset name must be a simple identifier")
    if value["kind"] == "bfcl" and value["name"] != "bfcl":
        raise ValueError("the frozen BFCL recipe keeps its original identity")
    return dict(value)


def load_run_dataset(plan):
    deployment = plan["identity"]["deployment"]
    selection = plan["identity"]["selection"]
    specification = dataset_spec(deployment)
    if specification["kind"] == "bfcl":
        from .bfcl import BFCLDataset

        return BFCLDataset.load(
            deployment["inputs"],
            deployment["corpus"],
            selection["indices"],
            corpus_sha256=selection.get("corpus_sha256"),
        )
    from .jsonl import JsonlDataset

    return JsonlDataset.load(deployment["inputs"], name=specification["name"], indices=selection["indices"])
