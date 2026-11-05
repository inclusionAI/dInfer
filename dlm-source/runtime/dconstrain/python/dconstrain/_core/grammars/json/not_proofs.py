"""Conservative complement proofs for supported regular ``not`` forms."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .normalization import (
    _NON_ASSERTION_KEYWORDS,
    SchemaCompileError,
    _json_pointer_part,
    _json_type_names,
    _validate_json_literal,
)


class _NotProofMixin:
    """Prove exact or schema-sound regular subsets of complements."""

    def _not_required_forbidden_sets(
        self,
        condition: Any,
        *,
        path: str,
    ) -> tuple[frozenset[str], ...] | None:
        """Return absent-key sets that are sufficient to falsify ``condition``.

        A schema containing ``required`` can only succeed when every named key
        is present, irrespective of its other assertions.  Consequently,
        forbidding any one required key is a sound (possibly incomplete)
        subset of the schema's complement.  The same reasoning composes over
        applicators: falsifying one ``allOf`` branch is sufficient, while
        every ``anyOf``/``oneOf`` branch must be falsified.
        """

        if condition is False:
            return (frozenset(),)
        if not isinstance(condition, Mapping):
            return None

        alternatives: list[frozenset[str]] = []
        if "required" in condition:
            required = condition["required"]
            if not isinstance(required, Sequence) or isinstance(
                required, (str, bytes)
            ):
                raise SchemaCompileError(f"{path}/required must be an array")
            if not all(isinstance(name, str) for name in required):
                raise SchemaCompileError(
                    f"{path}/required entries must be strings"
                )
            if len(set(required)) != len(required):
                raise SchemaCompileError(
                    f"{path}/required entries must be unique"
                )
            alternatives.extend(frozenset((name,)) for name in required)

        if "allOf" in condition:
            branches = condition["allOf"]
            if (
                not isinstance(branches, Sequence)
                or isinstance(branches, (str, bytes))
                or not branches
            ):
                raise SchemaCompileError(
                    f"{path}/allOf must be a non-empty array"
                )
            for index, branch in enumerate(branches):
                child_sets = self._not_required_forbidden_sets(
                    branch,
                    path=f"{path}/allOf/{index}",
                )
                if child_sets is not None:
                    alternatives.extend(child_sets)

        for union_keyword in ("anyOf", "oneOf"):
            if union_keyword not in condition:
                continue
            branches = condition[union_keyword]
            if (
                not isinstance(branches, Sequence)
                or isinstance(branches, (str, bytes))
                or not branches
            ):
                raise SchemaCompileError(
                    f"{path}/{union_keyword} must be a non-empty array"
                )
            branch_choices: list[tuple[frozenset[str], ...]] = []
            for index, branch in enumerate(branches):
                child_sets = self._not_required_forbidden_sets(
                    branch,
                    path=f"{path}/{union_keyword}/{index}",
                )
                if child_sets is None:
                    branch_choices = []
                    break
                branch_choices.append(child_sets)
            if branch_choices:
                products: set[frozenset[str]] = {frozenset()}
                for choices in branch_choices:
                    products = {
                        accumulated.union(choice)
                        for accumulated in products
                        for choice in choices
                    }
                    ordered = sorted(
                        products, key=lambda item: (len(item), sorted(item))
                    )
                    minimal: list[frozenset[str]] = []
                    for candidate in ordered:
                        if not any(
                            existing.issubset(candidate)
                            for existing in minimal
                        ):
                            minimal.append(candidate)
                    products = set(minimal)
                alternatives.extend(products)

        if not alternatives:
            return None
        ordered = sorted(
            set(alternatives),
            key=lambda item: (len(item), sorted(item)),
        )
        minimal: list[frozenset[str]] = []
        for candidate in ordered:
            if not any(existing.issubset(candidate) for existing in minimal):
                minimal.append(candidate)
        return tuple(minimal)

    def _supported_not_kind(
        self,
        condition: Any,
        *,
        path: str,
        ref_seen: frozenset[str] = frozenset(),
    ) -> str | None:
        """Classify the exact/sound-subset ``not`` forms implemented below."""

        if isinstance(condition, bool):
            return "boolean"
        if not isinstance(condition, Mapping):
            raise SchemaCompileError(f"{path} must be a schema object or boolean")
        if "type" in condition and condition["type"] is None:
            raise SchemaCompileError(f"{path}/type must be a string or non-empty array")
        semantic = set(condition).difference(_NON_ASSERTION_KEYWORDS)
        if not semantic:
            return "always"
        if semantic == {"$ref"}:
            ref = condition["$ref"]
            if not isinstance(ref, str):
                raise SchemaCompileError(f"{path}/$ref must be a string")
            if ref in ref_seen:
                return None
            target_kind = self._supported_not_kind(
                self._resolve_ref(ref),
                path=f"{path}/$ref({ref})",
                ref_seen=ref_seen.union((ref,)),
            )
            return "ref" if target_kind is not None else None
        if semantic == {"type"}:
            _json_type_names(condition.get("type"), path=path)
            return "type"
        if self._not_required_forbidden_sets(condition, path=path) is not None:
            return "required"
        if "pattern" in semantic:
            if not isinstance(condition["pattern"], str):
                raise SchemaCompileError(f"{path}/pattern must be a string")
            return "pattern"
        if semantic.issubset({"const", "enum", "type"}) and semantic.intersection(
            {"const", "enum"}
        ):
            if "const" in condition:
                _validate_json_literal(condition["const"], path=f"{path}/const")
            if "enum" in condition:
                values = condition["enum"]
                if not isinstance(values, Sequence) or isinstance(
                    values, (str, bytes)
                ):
                    raise SchemaCompileError(f"{path}/enum must be an array")
                if not values:
                    raise SchemaCompileError(f"{path}/enum must be non-empty")
                for index, value in enumerate(values):
                    _validate_json_literal(value, path=f"{path}/enum/{index}")
            if "type" in condition:
                _json_type_names(condition["type"], path=path)
            return "finite"
        if "minItems" in condition or "maxItems" in condition:
            for keyword_name in ("minItems", "maxItems"):
                if keyword_name not in condition:
                    continue
                count = condition[keyword_name]
                if (
                    not isinstance(count, int)
                    or isinstance(count, bool)
                    or count < 0
                ):
                    raise SchemaCompileError(
                        f"{path}/{keyword_name} must be a non-negative integer"
                    )
            minimum = condition.get("minItems", 0)
            maximum = condition.get("maxItems")
            if minimum > 0 or maximum is not None:
                return "array_count"
        properties = condition.get("properties")
        if isinstance(properties, Mapping):
            for name, subschema in properties.items():
                if not isinstance(name, str):
                    raise SchemaCompileError(
                        f"{path}/properties has a non-string property name"
                    )
                if (
                    self._supported_not_kind(
                        subschema,
                        path=f"{path}/properties/{_json_pointer_part(name)}",
                        ref_seen=ref_seen,
                    )
                    is not None
                ):
                    return "property"
        if "type" in semantic:
            _json_type_names(condition["type"], path=path)
            return "type"
        return None


__all__ = ["_NotProofMixin"]
