"""Create prompt-aligned fixed-order inputs without changing any prompt IDs.

This adapter supports LLaDA's CustomFastTokenizer deep_sort_dict renderer.
It checks the actual tokenizer implementation and rerenders every prepared
prompt. It never infers order from a benchmark answer or a generated result.
"""

import argparse
import hashlib
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def align_inputs(document, tokenizer, normalize):
    from constrain_platform.ordering import align_tool_parameter_order

    output = dict(document, inputs=[])
    changed = []
    for row in document["inputs"]:

        def render(tools):
            text = tokenizer.apply_chat_template(
                row["messages"], tools=tools, tokenize=False, add_generation_prompt=True
            )
            return tokenizer.encode(text, add_special_tokens=False)

        original = render(row["tools"])
        if original != row["input_ids"]:
            raise ValueError("prepared prompt does not match this tokenizer: " + row["case"]["case_id"])
        displayed = normalize(row["tools"])
        if render(displayed) != original:
            raise ValueError("renderer normalization changed prompt IDs")
        schema = align_tool_parameter_order(row["schema"], displayed)
        if json.dumps(schema) != json.dumps(row["schema"]):
            changed.append(row["case"]["case_id"])
        output["inputs"].append(
            dict(row, schema=schema, case=dict(row["case"], schema_order_source="tokenizer_displayed"))
        )
    return output, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True, local_files_only=True)
    implementation = inspect.getmodule(type(tokenizer))
    if type(tokenizer).__name__ != "CustomFastTokenizer" or not hasattr(implementation, "deep_sort_dict"):
        parser.error("unsupported renderer; add a model adapter with an explicit displayed tool schema")
    document = json.loads(args.inputs.read_text())
    aligned, changed = align_inputs(document, tokenizer, implementation.deep_sort_dict)
    aligned["order_contract"] = dict(
        schema_order_source="tokenizer_displayed",
        prompts_unchanged=True,
        cases=len(document["inputs"]),
        changed_cases=changed,
        original_inputs_sha256=hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
        renderer_sha256=hashlib.sha256(Path(implementation.__file__).read_bytes()).hexdigest(),
    )
    with args.output.open("x") as stream:
        json.dump(aligned, stream, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps(aligned["order_contract"]))


if __name__ == "__main__":
    main()
