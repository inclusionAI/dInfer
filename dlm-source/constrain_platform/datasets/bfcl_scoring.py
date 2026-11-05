"""BFCL category dispatch; keep the frozen AST and schema scoring unchanged."""

from functools import lru_cache

import protocol


class _JsonCallHandler:
    def decode_ast(self, text, language=None, has_tool_call_tag=False):
        calls = protocol.parse(text)
        if not isinstance(calls, list) or any(
            not isinstance(call, dict)
            or not isinstance(call.get("name"), str)
            or not isinstance(call.get("parameters"), dict)
            for call in calls
        ):
            raise ValueError("Expected a JSON array of function calls")
        return [{call["name"]: call["parameters"]} for call in calls]


@lru_cache(maxsize=1)
def _relevance_checker():
    # Reuse the same vendored BFCL version and model-name registration as AST.
    protocol.official_scorer()
    from bfcl_eval.eval_checker.eval_runner import _evaluate_single_relevance_entry

    return _evaluate_single_relevance_entry


def score(text, row):
    result = protocol.score(text, row)
    original = row.get("_bfcl", row)
    category = original["category"]
    if "relevance" not in category:
        return result
    # Relevance is a call-presence task. It has no AST answer list to match.
    # Retain the existing, separately computed experiment-schema validity.
    checked = _relevance_checker()(
        _JsonCallHandler(),
        original["case_id"],
        text,
        original["scoring_entry"],
        "bfcl-json",
        category,
    )
    result.pop("score_error", None)
    result["semantic_correct"] = bool(checked["valid"])
    result["joint_correct"] = result["semantic_correct"] and result["schema_valid"]
    result["official_checker_error"] = None if checked["valid"] else checked.get("error_type")
    return result
