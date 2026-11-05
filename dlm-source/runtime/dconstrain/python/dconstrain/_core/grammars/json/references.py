"""Local JSON Schema resource indexing and reference resolution."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .normalization import (
    _DIALECT_KEYWORDS,
    SchemaCompileError,
    _is_fragment_only_identifier,
    _json_pointer_part,
    _normalize_json_schema_dialect,
    _scope_identifier_keyword,
    normalize_tool_schema,
)


class _SchemaReferenceMixin:
    """Resolve exact in-document JSON Pointers and named references."""

    def _index_local_named_references(
        self,
        schema: Any,
        *,
        dialect: str | None,
    ) -> dict[str, tuple[Any, str]]:
        """Index inline plain-name targets in the root schema resource.

        Drafts 4, 6, and 7 define a location-independent identifier with a
        fragment-only ``id``/``$id``.  Draft 2019-09 and 2020-12 use
        ``$anchor`` instead; a 2020-12 ``$dynamicAnchor`` is also a valid
        static target for ordinary ``$ref``.  This compiler does not fetch
        external resources, so the index deliberately stops below any nested
        identifier which changes the resource URI.  The fragment-only
        identifiers defined by Drafts 4--7 remain in the root resource and
        are safe to index.

        ``schema`` is the raw reference document.  Validation-inert schema
        locations (for example a ``definitions`` sibling of Draft-7 ``$ref``)
        remain addressable, while an identifier directly next to that legacy
        ``$ref`` is itself ignored and must not define a target.
        """

        targets: dict[str, tuple[Any, str]] = {}

        def register(reference: str, target: Any, path: str) -> None:
            previous = targets.get(reference)
            if previous is not None and previous[1] != path:
                raise SchemaCompileError(
                    f"duplicate in-resource schema identifier {reference!r} at "
                    f"{previous[1]} and {path}"
                )
            targets[reference] = (target, path)

        def visit(
            node: Any,
            *,
            path: str,
            in_root_resource: bool,
            inherited_dialect: str | None,
            resource_scope_changed: bool,
        ) -> None:
            if isinstance(node, bool):
                self._schema_dialect_by_path[path] = inherited_dialect
                self._schema_resource_scope_changed_by_path[path] = (
                    resource_scope_changed
                )
                return
            if not isinstance(node, Mapping):
                return

            local_dialect = inherited_dialect
            dialect_uri = node.get("$schema")
            if isinstance(dialect_uri, str):
                declared_dialect = _normalize_json_schema_dialect(dialect_uri)
                # Active locations are validated by the preparation/audit
                # passes.  Do not make an otherwise inert raw location fail
                # merely while indexing it; if referenced, preparation will
                # report the unsupported declaration at its precise path.
                if declared_dialect is not None:
                    local_dialect = declared_dialect
            self._schema_dialect_by_path[path] = local_dialect

            identifier_key = _scope_identifier_keyword(local_dialect)
            identifier = node.get(identifier_key) if identifier_key else None
            legacy_ref_object = local_dialect in {"04", "06", "07"} and "$ref" in node
            if legacy_ref_object:
                identifier = None
            current_in_root = in_root_resource
            if path != "$" and identifier is not None:
                current_in_root = (
                    in_root_resource
                    and local_dialect in {"04", "06", "07"}
                    and _is_fragment_only_identifier(identifier)
                )
            current_resource_scope_changed = resource_scope_changed or (
                path != "$"
                and identifier is not None
                and not (
                    local_dialect in {"04", "06", "07"}
                    and _is_fragment_only_identifier(identifier)
                )
            )
            self._schema_resource_scope_changed_by_path[path] = (
                current_resource_scope_changed
            )

            if current_in_root:
                if (
                    local_dialect in {"04", "06", "07"}
                    and isinstance(identifier, str)
                    and identifier.startswith("#")
                    and len(identifier) > 1
                    and not identifier.startswith("#/")
                ):
                    register(identifier, node, path)
                anchor_keywords = (
                    ("$anchor", "$dynamicAnchor")
                    if local_dialect == "2020-12"
                    else ("$anchor",)
                    if local_dialect == "2019-09"
                    else ()
                )
                for anchor_keyword in anchor_keywords:
                    anchor = node.get(anchor_keyword)
                    if isinstance(anchor, str):
                        register(f"#{anchor}", node, path)

            defined_keywords = _DIALECT_KEYWORDS.get(local_dialect)
            for container_key in (
                "properties",
                "patternProperties",
                "definitions",
                "$defs",
                "dependentSchemas",
            ):
                if (
                    defined_keywords is not None
                    and container_key not in defined_keywords
                ):
                    continue
                values = node.get(container_key)
                if not isinstance(values, Mapping):
                    continue
                for name, child in values.items():
                    visit(
                        child,
                        path=(f"{path}/{container_key}/{_json_pointer_part(name)}"),
                        in_root_resource=current_in_root,
                        inherited_dialect=local_dialect,
                        resource_scope_changed=current_resource_scope_changed,
                    )

            dependencies = (
                node.get("dependencies")
                if defined_keywords is None or "dependencies" in defined_keywords
                else None
            )
            if isinstance(dependencies, Mapping):
                for name, child in dependencies.items():
                    if isinstance(child, (Mapping, bool)):
                        visit(
                            child,
                            path=(f"{path}/dependencies/{_json_pointer_part(name)}"),
                            in_root_resource=current_in_root,
                            inherited_dialect=local_dialect,
                            resource_scope_changed=current_resource_scope_changed,
                        )

            for alternatives_key in ("allOf", "anyOf", "oneOf"):
                if (
                    defined_keywords is not None
                    and alternatives_key not in defined_keywords
                ):
                    continue
                alternatives = node.get(alternatives_key)
                if not isinstance(alternatives, Sequence) or isinstance(
                    alternatives, (str, bytes)
                ):
                    continue
                for index, child in enumerate(alternatives):
                    visit(
                        child,
                        path=f"{path}/{alternatives_key}/{index}",
                        in_root_resource=current_in_root,
                        inherited_dialect=local_dialect,
                        resource_scope_changed=current_resource_scope_changed,
                    )

            for positional_key in ("items", "prefixItems"):
                if (
                    defined_keywords is not None
                    and positional_key not in defined_keywords
                ):
                    continue
                positional = node.get(positional_key)
                if not isinstance(positional, Sequence) or isinstance(
                    positional,
                    (str, bytes),
                ):
                    continue
                for index, child in enumerate(positional):
                    visit(
                        child,
                        path=f"{path}/{positional_key}/{index}",
                        in_root_resource=current_in_root,
                        inherited_dialect=local_dialect,
                        resource_scope_changed=current_resource_scope_changed,
                    )

            for child_key in (
                "items",
                "additionalItems",
                "additionalProperties",
                "propertyNames",
                "not",
                "if",
                "then",
                "else",
                "contains",
                "unevaluatedProperties",
            ):
                if defined_keywords is not None and child_key not in defined_keywords:
                    continue
                child = node.get(child_key)
                if isinstance(child, (Mapping, bool)):
                    visit(
                        child,
                        path=f"{path}/{child_key}",
                        in_root_resource=current_in_root,
                        inherited_dialect=local_dialect,
                        resource_scope_changed=current_resource_scope_changed,
                    )

        visit(
            schema,
            path="$",
            in_root_resource=True,
            inherited_dialect=dialect,
            resource_scope_changed=False,
        )
        return targets

        # Applicability-only assertions without an explicit type are lowered
        # later to a type-specific schema-sound subset.  For example, an
        # untyped numeric bound emits only satisfying integers, omitting the
        # non-numeric instances for which the assertion is validation-inert.

    def _prepare_and_audit_ref_target(
        self,
        ref: str,
        target: Any,
        *,
        target_path: str,
    ) -> Any:
        """Prepare one raw reference target under its own dialect and scope.

        The raw reference tree deliberately retains contextually inert schema
        locations.  Such a target was not necessarily visited by the root
        capability audit, so resolving it must audit the prepared target
        before compilation can use an early-return branch such as ``const``
        or ``$ref``.  A provisional cache entry breaks finite reference cycles
        while the outer audit still visits every concrete schema object; it is
        removed if any member of that audit fails.
        """

        if not isinstance(target, (Mapping, bool)):
            raise SchemaCompileError(
                f"reference target {ref!r} at {target_path} must be a schema "
                f"object or boolean, got {type(target).__name__}"
            )

        # Applicator-aware indexing deliberately does not descend into values
        # of unknown keywords: those values are annotations unless a $ref
        # explicitly identifies one of them.  For such an explicit raw
        # target, inherit context from the nearest enclosing *schema*
        # location, then let the target's own $schema/$id update that context
        # during preparation and audit.  Arbitrary intermediate annotation
        # objects are not treated as schema resources merely because they
        # happen to contain $schema or $id-shaped members.
        context_path = target_path
        while not (
            context_path in self._schema_dialect_by_path
            and context_path in self._schema_resource_scope_changed_by_path
        ):
            if context_path == "$":
                raise SchemaCompileError(
                    f"reference target {ref!r} at {target_path} has no "
                    "enclosing schema context"
                )
            context_path = context_path.rsplit("/", 1)[0]

        target_dialect = self._schema_dialect_by_path[context_path]
        inherited_resource_scope_changed = self._schema_resource_scope_changed_by_path[
            context_path
        ]
        self._schema_dialect_by_path[target_path] = target_dialect
        self._schema_resource_scope_changed_by_path[target_path] = (
            inherited_resource_scope_changed
        )
        prepared = self._prepare_schema_for_dialect(
            target,
            path=target_path,
            dialect=target_dialect,
        )
        # A declaration on the raw target may select a different supported
        # dialect.  _prepare_schema_for_dialect stores the effective value.
        target_dialect = self._schema_dialect_by_path[target_path]
        if self._normalize_tool_refs:
            prepared = normalize_tool_schema(
                prepared,
                bfcl_dialect=self._tool_bfcl_dialect,
            )

        self._resolved_ref_cache[ref] = prepared
        try:
            self._audit_schema(
                prepared,
                path=target_path,
                resource_scope_changed=inherited_resource_scope_changed,
                dialect=target_dialect,
            )
        except BaseException:
            if self._resolved_ref_cache.get(ref) is prepared:
                self._resolved_ref_cache.pop(ref, None)
            raise
        return prepared

    # ------------------------------------------------------------------
    # Local references and automaton intersection
    # ------------------------------------------------------------------

    # Reference caching stores the prepared/audited target, not merely the raw
    # mapping.  That preserves the target location's effective dialect.  The
    # explicit ``ref_stack`` used during emission is what turns static cycles
    # into a closed failure instead of accidental unbounded Python recursion.
    def _resolve_ref(self, ref: str) -> Any:
        if self._root_schema is None:
            raise SchemaCompileError(
                f"only in-document schema references are supported: {ref!r}"
            )
        cached = self._resolved_ref_cache.get(ref)
        if cached is not None:
            return cached

        # Keep the empty fragment distinct from ordinary plain-name targets.
        # It identifies the resource root and is commonly recursive; compiling
        # it as if it were an inert reference would be unsound.  Bounded root
        # recursion needs an explicit position/depth-aware lowering and is not
        # implemented here.
        if ref == "#":
            raise SchemaCompileError(
                "root schema reference '#' requires bounded recursive lowering"
            )

        named_target = self._local_named_ref_targets.get(ref)
        if named_target is not None:
            target_path = named_target[1]
            return self._prepare_and_audit_ref_target(
                ref,
                named_target[0],
                target_path=target_path,
            )

        if not ref.startswith("#/"):
            raise SchemaCompileError(
                "only local JSON pointers and declared in-resource plain-name "
                f"identifiers are supported: {ref!r}"
            )
        value: Any = self._root_schema
        for raw in ref[2:].split("/"):
            part = raw.replace("~1", "/").replace("~0", "~")
            if isinstance(value, Mapping) and part in value:
                value = value[part]
                continue
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                # RFC 6901 array indices are canonical non-negative decimal
                # spellings.  JSON Pointer's '-' append marker never denotes
                # an existing schema location.
                is_index = part == "0" or (
                    part.isascii() and part.isdigit() and not part.startswith("0")
                )
                if is_index and int(part) < len(value):
                    value = value[int(part)]
                    continue
                raise SchemaCompileError(
                    f"unresolvable local schema reference: {ref!r}"
                )
            raise SchemaCompileError(f"unresolvable local schema reference: {ref!r}")
        target_path = "$" + ref[1:]
        return self._prepare_and_audit_ref_target(
            ref,
            value,
            target_path=target_path,
        )
