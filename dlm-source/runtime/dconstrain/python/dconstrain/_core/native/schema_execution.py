"""Borrowed reduction/classifier/program interfaces over one C++ schema owner.

No retained membership rows, reducer tuples, classifier byte payload or NumPy
allocation lives here. Legacy fallback recipes are short-lived views. The GPU
planner consumes the same owner without constructing these adapters.
"""

from __future__ import annotations

from collections.abc import Sequence

from dataclasses import dataclass, replace

import numpy as np

from ..compiler.identity import structural_key
from . import packed_rows

def publish_native_execution(program, snapshot):
    """Replace cold recipes before the program becomes visible to requests."""
    from .schema_kernel import native_kernel_recipes
    from ..protocols.kimi.parametric_kernel import (
        PackedRerootableStateRows,
        PackedStateCoordinates,
    )

    recipes = native_kernel_recipes(snapshot)
    if recipes is None:
        raise RuntimeError(
            "schema bundle predates native kernel recipes; rebuild the schema cache"
        )
    entries, partitions, specs, depths, choices, packed_choices = recipes
    graph = replace(
        program.base.packed_graph,
        **dict(zip(
            (
                "row_offsets",
                "transition_target_rows",
                "transition_choice_effect_ids",
                "productivity_modes",
                "productivity_choice_effect_ids",
                "state_local_core_ids",
                "state_continuation_ids",
            ),
            snapshot.graph_views(),
            strict=True,
        )),
    )
    base = replace(
        program.base,
        entries=entries,
        partitions=partitions,
        semantic_choice_specs=specs,
        semantic_choice_depths=depths,
        choice_effects=choices,
        packed_choice_effects=packed_choices,
        packed_graph=graph,
        state_coordinates=PackedStateCoordinates(graph),
        state_rows=PackedRerootableStateRows(graph, choices),
    )
    reduction, program_base, classifier = native_execution_assets(
        snapshot, base.tokenizer_fingerprint
    )
    program.base = base
    program.reduction_base = reduction
    program.program_base = program_base
    program.classifier_pack = classifier
    return program


# Fixed ABI: only columns not already present in the planner snapshot are
# lowered here. Existing token, label, marginal and continuation columns are
# borrowed by the C++ exporter, never copied into this bank.
EXTRA_NAMES = (
    "ordinary_label_source_indices",
    "source_global_label_ids",
    "ordinary_label_membership_ids",
    "default_global_label_by_partition",
    "partition_override_marginal_offsets",
    "partition_override_marginal_values",
    "reducer_exclusion_membership_ids_array",
    "reducer_override_token_counts",
    "reduction_membership_blocks_by_id",
    "exclusion_membership_blocks_by_id",
    "marginal_membership_blocks_by_id",
    "semantic_edge_counts_by_core",
    "semantic_event_counts_by_core",
    "semantic_maximum_events_by_core",
    "semantic_occurrence_counts_by_core",
    "semantic_alternative_counts_by_core",
    "reducer_offsets",
    "reducer_defaults",
    "reducer_memberships",
    "exclusion_offsets",
    "exclusion_tokens",
    "marginal_term_offsets",
    "cancellation_pairs",
    "controls",
    "control_offsets",
    "control_default_groups",
    "control_default_partitions",
    "control_error_bits",
    "reduction_buckets",
    "exclusion_buckets",
    "marginal_buckets",
    "scalars",
    "choice_op_offsets",
    "choice_op_kind",
    "choice_op_spec",
    "choice_op_field",
    "choice_op_alternative_end",
    "choice_op_step_end",
    "choice_op_step_commit",
    "ordinary_offsets",
)


def lower_execution_columns(execution):
    """Cold transaction only; temporary Python recipes die after publication."""
    r, p = execution.reduction_base, execution.program_base
    full, controls = r.full_partition_plan, r.full_partition_plan.device_controls
    values = {name: getattr(r, name) for name in EXTRA_NAMES[:16]}
    values.update(
        reducer_offsets=full.reducer_offsets,
        reducer_defaults=full.reducer_defaults,
        reducer_memberships=full.reducer_memberships,
        exclusion_offsets=full.exclusion_memberships.offsets,
        exclusion_tokens=full.exclusion_memberships.packed_token_ids(),
        marginal_term_offsets=full.marginal_term_offsets,
        cancellation_pairs=full.cancellation_memberships,
        controls=controls.packed_int64,
        control_offsets=controls.vector_offsets,
        control_default_groups=controls.source_default_group_indices_host,
        control_default_partitions=controls.source_default_partition_ids,
        control_error_bits=controls.source_default_error_multipliers.view(np.int64),
        reduction_buckets=controls.reduction_membership_buckets,
        exclusion_buckets=controls.exclusion_membership_buckets,
        marginal_buckets=controls.marginal_membership_buckets,
        scalars=(
            r.ordinary_token_count,
            full.maximum_default_exclusions,
            controls.source_default_maximum_marginal_terms,
            p.core_count,
            p.edge_count,
            p.continuation_program_count,
            p.choice_effect_count,
            execution.classifier_pack.source_encoded_membership_bytes,
        ),
    )
    values.update((name, getattr(p, name)) for name in EXTRA_NAMES[32:39])
    values["ordinary_offsets"] = (0, r.ordinary_token_count)
    return tuple(
        np.ascontiguousarray(values[name], dtype=_extra_dtype(name)).reshape(-1)
        for name in EXTRA_NAMES
    )


def _extra_dtype(name):
    if name in ("exclusion_tokens", "exclusion_row_ids"):
        return np.uint32
    if name in (
        "choice_op_kind",
        "choice_op_alternative_end",
        "choice_op_step_end",
        "choice_op_step_commit",
    ):
        return np.int8
    if name in ("choice_op_offsets", "choice_op_spec", "choice_op_field"):
        return np.int32
    return np.int64


class _Rows(Sequence):
    def __init__(self, values, *, width=1, optional=False):
        self.values, self.width, self.optional = values, width, optional

    def __len__(self):
        return len(self.values) // self.width

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self.width != 1:
            return tuple(
                map(int, self.values[index * self.width : (index + 1) * self.width])
            )
        value = int(self.values[index])
        return None if self.optional and value < 0 else value


class _Lengths(Sequence):
    def __init__(self, offsets):
        self.offsets = offsets

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return int(self.offsets[index + 1]) - int(self.offsets[index])


@dataclass(frozen=True)
class _MembershipKey:
    # Owner + role, not per-row content hashes or retained encoded bytes.
    schema_identity: object
    role: str
    tokenizer_fingerprint: str

    @property
    def cache_key(self):
        return structural_key("native-membership", self.schema_identity, self.role)


class NativeMemberships:
    __slots__ = ("owner", "role")

    def __init__(self, owner, role):
        self.owner, self.role = owner, role

    @property
    def key(self):
        return _MembershipKey(self.owner.identity, self.role, self.owner.tokenizer)

    @property
    def offsets(self):
        return _Rows(self.owner.c[self.role + "_offsets"])

    @property
    def control_offsets(self):
        return self.owner.c[self.role + "_offsets"]

    @property
    def lengths(self):
        return _Lengths(self.owner.c[self.role + "_offsets"])

    def array(self, row):
        offsets = self.owner.c[self.role + "_offsets"]
        row = _checked_index(row, len(offsets) - 1)
        if self.role == "exclusion":
            raw = packed_rows._native_module.schema_exclusion_tokens(
                self.owner.snapshot._capsule, row
            )
            return np.frombuffer(raw, dtype=np.uint32)
        return self.owner.c[self.role + "_tokens"][offsets[row] : offsets[row + 1]]

    def packed_token_ids(self):
        if self.role == "exclusion":
            # Explicit legacy bulk export only; never retained or consumed by
            # the native planner/GPU sampler. Row consumers use array(row).
            return np.frombuffer(
                packed_rows._native_module.schema_exclusion_tokens(
                    self.owner.snapshot._capsule, -1
                ), dtype=np.uint32,
            )
        return self.owner.c[self.role + "_tokens"]

    @property
    def resident_bytes(self):
        return 48  # Contents belong to the native schema, not this view.


def _checked_index(index, count):
    if index < 0:
        index += count
    if not 0 <= index < count:
        raise IndexError(index)
    return index


def _native_partition_plan(owner):
    """Bind the canonical recipe directly to schema-owned buffers."""
    from ..runtime.torch.symbolic.partition_plan import (
        PackedPartitionRuntimePlan,
        PackedReductionControlPlan,
        _REDUCTION_RECIPE_COLUMNS,
    )

    c = owner.c
    aliases = {
        "reduction_label_source_index": "ordinary_label_source_indices",
        "reduction_label_membership_ids": "ordinary_label_membership_ids",
        "reducer_exclusion_membership_ids": "reducer_exclusion_membership_ids_array",
        "marginal_term_override_labels": "marginal_term_override_global_ids",
        "marginal_term_default_labels": "marginal_term_default_global_ids",
        "cancellation_memberships": "cancellation_pairs",
    }
    columns = {name: c[aliases.get(name, name)] for name in _REDUCTION_RECIPE_COLUMNS}
    columns["cancellation_memberships"] = columns["cancellation_memberships"].reshape(-1, 2)
    controls = PackedReductionControlPlan(
        packed_int64=c["controls"],
        vector_offsets=_Rows(c["control_offsets"], width=2),
        source_default_group_indices_host=_Rows(c["control_default_groups"]),
        source_default_partition_ids=_Rows(c["control_default_partitions"]),
        source_default_error_multipliers=c["control_error_bits"].view(np.float64),
        source_default_maximum_marginal_terms=int(c["scalars"][2]),
        reduction_membership_buckets=_Rows(c["reduction_buckets"], width=3),
        exclusion_membership_buckets=_Rows(c["exclusion_buckets"], width=3),
        marginal_membership_buckets=_Rows(c["marginal_buckets"], width=3),
        cache_key=owner.identity,
    )
    return PackedPartitionRuntimePlan(
        **columns,
        **{
            f"{kind}_memberships": NativeMemberships(owner, kind)
            for kind in ("ordinary", "reduction", "marginal", "exclusion")
        },
        maximum_default_exclusions=int(c["scalars"][1]),
        device_controls=controls,
        _validate=False,
    )


class NativeReductionBase:
    def __init__(self, owner):
        self.owner = owner
        self.full_partition_plan = _native_partition_plan(owner)

    def __getattr__(self, name):
        from ..runtime.torch.symbolic.parametric_reduction import (
            PackedOrdinaryLabelKeys,
        )

        c = self.owner.c
        if name == "native_schema_snapshot":
            return self.owner.snapshot
        if name == "partition_fingerprints":
            return ()
        if name == "ordinary_label_keys":
            return PackedOrdinaryLabelKeys(c["ordinary_label_codes"])
        if name == "ordinary_token_count":
            return int(c["scalars"][0])
        if name == "ordinary_exclusion_content_identity":
            return self.owner.identity
        if name == "ordinary_label_exclusion_membership_ids":
            return _Rows(c["ordinary_label_exclusion_membership_ids_array"])
        if name in ("ordinary_exclusion_membership_offsets", "special_token_ids_host"):
            return _Rows(c[name])
        if name == "resident_bytes":
            return self.owner.wrapper_bytes
        if name in c:
            return c[name]
        raise AttributeError(name)


class NativeProgramBase:
    def __init__(self, owner):
        self.owner = owner

    def __getattr__(self, name):
        if name == "identity":
            return self.owner.identity
        if name == "resident_bytes":
            return 48
        counts = (
            "core_count",
            "edge_count",
            "continuation_program_count",
            "choice_effect_count",
        )
        if name in counts:
            return int(self.owner.c["scalars"][3 + counts.index(name)])
        if name in self.owner.c:
            return self.owner.c[name]
        raise AttributeError(name)


class NativeClassifierPack:
    def __init__(self, owner):
        self.owner = owner

    @property
    def native_schema_snapshot(self):
        return self.owner.snapshot

    def __getattr__(self, name):
        from ..protocols.kimi.parametric_kernel import (
            CANONICAL_CLASSIFIER_PACK_LAYOUT_VERSION,
        )

        if name == "layout_version":
            return CANONICAL_CLASSIFIER_PACK_LAYOUT_VERSION
        if name == "tokenizer_fingerprint":
            return self.owner.tokenizer
        if name == "partition_fingerprints":
            return ()
        if name == "full_partition_plan_identity":
            return self.owner.identity
        if name == "source_encoded_membership_bytes":
            return int(self.owner.c["scalars"][7])
        if name == "resident_bytes":
            return 48
        if name in (
            "ordinary_token_ids",
            "partition_defaults",
            "partition_override_offsets",
            "override_outcomes",
        ):
            return self.owner.c[name]
        # Membership payload is deliberately absent. Classification must use
        # the C++ signature dictionary rather than restore the discarded bytes.
        raise AttributeError(name)


class NativeSchemaExecution:
    def __init__(self, snapshot, tokenizer):
        self.snapshot, self.tokenizer = snapshot, tokenizer
        raw = packed_rows._native_module.schema_execution_columns(snapshot._capsule)
        if raw is None:
            raise RuntimeError(
                "schema bundle predates native reduction ownership; rebuild cache"
            )
        u32 = {
            "ordinary_token_ids",
            "partition_defaults",
            "partition_override_offsets",
            "override_outcomes",
            "ordinary_tokens",
            "reduction_tokens",
            "ordinary_exclusion_membership_values",
            "exclusion_row_ids",
            "special_token_ids_host",
        }
        self.c = {
            name: np.frombuffer(
                value,
                dtype=np.uint64
                if name == "ordinary_label_codes"
                else np.uint32
                if name in u32
                else _extra_dtype(name)
                if name in EXTRA_NAMES
                else np.int8
                if name == "continuation_kind"
                else np.int64,
            )
            for name, value in raw.items()
        }
        # GPU cache keys retain this tiny token, not the entire native schema.
        # A live token is never recycled, unlike id(snapshot) after eviction.
        self.identity = structural_key("native-execution", object())
        self.wrapper_bytes = 512 + 192 * len(self.c)


def native_execution_assets(snapshot, tokenizer):
    owner = NativeSchemaExecution(snapshot, tokenizer)
    return (
        NativeReductionBase(owner),
        NativeProgramBase(owner),
        NativeClassifierPack(owner),
    )
