"""Schema-universal native-ready assets and sample-owned runtime views."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from threading import RLock
from time import perf_counter
from typing import Any, Literal

from ..cache import ByteBoundedLRU, CacheLimits, CacheSnapshot
from ..compiler.decoded_vocab import DecodedVocabIndex
from ..compiler.state_token import (
    StateTokenPrecompileCacheSnapshot,
    clear_state_token_precompile_caches,
    configure_state_token_precompile_cache_limits,
    set_state_token_precompile_cache_retention,
    state_token_precompile_cache_snapshot,
)
from ..compiler.symbolic.packed_assets import (
    PackedPartitionAssetCache,
    PackedPartitionAssetCacheSnapshot,
)
from ..grammars.json.compiler import SyntaxProfile
from ..grammars.json.pda import (
    clear_schema_pda_program_cache,
    configure_schema_pda_program_cache_limits,
    schema_pda_program_cache_snapshot,
    set_schema_pda_program_cache_retention,
)
from ..native.choice_frontier import (
    PackedEnvironmentBitRows,
    PackedUInt32Rows,
)
from ..native.schema_execution import publish_native_execution
from ..protocols.kimi.compositional_compile import compile_kimi_compositional_oracle
from ..protocols.kimi.descriptor import (
    ADAPTIVE_KIMI_SCHEMA_PROFILE,
    KIMI_CONTROL_TOKEN_MAP_VERSION,
    build_kimi_structural_tag_descriptor,
    validate_protocol_descriptor,
)
from ..protocols.kimi.parametric import (
    PARAMETRIC_KIMI_VERSION,
    ParametricKimiCompiler,
    ParametricKimiState,
)
from ..protocols.kimi.parametric_kernel import (
    CanonicalClassifierPack,
    PackedParametricKimiEntries,
    ParametricKimiKernel,
    ParametricKimiKernelBuilder,
    ParametricRerootableTransitionBase,
    build_canonical_classifier_pack,
)
from ..protocols.kimi.parametric_token_assets import (
    ParametricKimiTokenizerAssets,
    build_parametric_kimi_tokenizer_assets,
)
from ..protocols.kimi.parametric_token_resolution import (
    ParametricKimiTokenOracle,
)
from ..runtime.torch.symbolic.parametric_boolean import (
    CanonicalClassifierBlockPlan,
    prepare_canonical_classifier_block_plan,
)
from ..runtime.torch.symbolic.parametric_chain import (
    ParametricExecutorDeviceBindings,
    ParametricExecutorHostPlan,
    ParametricKernelExecutor,
    prepare_parametric_executor_host_plan,
    resolve_parametric_semiring_runtime,
    shares_parametric_kernel_geometry,
)
from ..runtime.torch.symbolic.parametric_program import (
    PackedParametricProgramBaseHostPlan,
    prepare_packed_parametric_program_base_host_plan,
)
from ..runtime.torch.symbolic.parametric_reduction import (
    ParametricReductionBaseHostPlan,
    prepare_parametric_reduction_base_host_plan,
)
from ..runtime.torch.symbolic.reduction_assets import (
    ReductionAssetCache,
    ReductionAssetCacheSnapshot,
    device_storage_key,
)
from ..runtime.torch.symbolic.semantic_marginal_viterbi import (
    estimate_semantic_choice_layout_bytes,
)
from ..tools.canonical import (
    CANONICAL_TOOL_SPEC_VERSION,
    CanonicalToolSpec,
    ToolSchemaDialect,
    canonicalize_openai_tools,
    _canonical_json,
)

SERVER_CACHE_VERSION = "fa_decode.server-kimi-cache.v19-schema-only"
_MIB = 1 << 20
_GIB = 1 << 30


def _probation_limits(limits: CacheLimits) -> CacheLimits:
    return CacheLimits(
        max(1, limits.max_entries // 2),
        # Any schema fitting the whole cache must fit the probation segment.
        # The entry cap still bounds one-hit scans; the global byte cap applies.
        limits.max_bytes,
    )


@dataclass(frozen=True, slots=True)
class KimiServerCacheConfig:
    profile_name: str = "performance"
    canonical_tools: CacheLimits = field(
        default_factory=lambda: CacheLimits(4096, 128 * _MIB)
    )
    descriptor: CacheLimits = field(
        default_factory=lambda: CacheLimits(4096, 128 * _MIB)
    )
    program: CacheLimits = field(
        default_factory=lambda: CacheLimits(768, 512 * _MIB + 4 * _GIB)
    )
    tokenizer: CacheLimits = field(default_factory=lambda: CacheLimits(4, 512 * _MIB))
    membership_cpu: CacheLimits = field(
        default_factory=lambda: CacheLimits(4096, 512 * _MIB)
    )
    membership_device: CacheLimits = field(
        default_factory=lambda: CacheLimits(1024, 512 * _MIB)
    )
    partition_geometry_cpu: CacheLimits = field(
        default_factory=lambda: CacheLimits(256, 256 * _MIB)
    )
    compact_token_set_cpu: CacheLimits = field(
        default_factory=lambda: CacheLimits(65536, 256 * _MIB)
    )
    compact_token_set_union_cpu: CacheLimits = field(
        default_factory=lambda: CacheLimits(65536, 128 * _MIB)
    )
    membership_row_cpu: CacheLimits = field(
        default_factory=lambda: CacheLimits(65536, 512 * _MIB)
    )
    packed_membership_cpu: CacheLimits = field(
        default_factory=lambda: CacheLimits(65536, 512 * _MIB)
    )
    packed_partition_cpu: CacheLimits = field(
        default_factory=lambda: CacheLimits(65536, 128 * _MIB)
    )
    cancellation_cpu: CacheLimits = field(
        default_factory=lambda: CacheLimits(1024, 256 * _MIB)
    )
    cancellation_device: CacheLimits = field(
        default_factory=lambda: CacheLimits(256, 256 * _MIB)
    )
    request_kernel: CacheLimits = field(
        default_factory=lambda: CacheLimits(8, 512 * _MIB)
    )
    request_executor: CacheLimits = field(
        default_factory=lambda: CacheLimits(4, 512 * _MIB)
    )
    schema_template: CacheLimits = field(
        default_factory=lambda: CacheLimits(4096, 256 * _MIB)
    )
    state_token_local_effect: CacheLimits = field(
        default_factory=lambda: CacheLimits(65_536, 384 * _MIB)
    )
    state_token_signature_vector: CacheLimits = field(
        default_factory=lambda: CacheLimits(8192, 256 * _MIB)
    )
    state_token_effect_projection: CacheLimits = field(
        default_factory=lambda: CacheLimits(16_384, 128 * _MIB)
    )
    program_two_hit_admission: bool = True
    retain_reduction_assets: bool = True
    retain_packed_assets: bool = True
    retain_shared_compile_assets: bool = True
    release_transient_token_artifacts: bool = False
    arbitrary_start_max_states: int = 1_000_000
    arbitrary_start_max_transitions: int = 8_000_000

    @classmethod
    def compact(cls) -> KimiServerCacheConfig:
        """Return a bounded schema-native-ready profile, without exact tiers."""

        return cls(
            profile_name="compact_schema_native_ready_v1",
            canonical_tools=CacheLimits(1024, _MIB),
            descriptor=CacheLimits(1024, _MIB),
            program=CacheLimits(384, 103 * _MIB + 4 * _GIB),
            membership_cpu=CacheLimits(1, 1),
            membership_device=CacheLimits(1, 1),
            partition_geometry_cpu=CacheLimits(1, 1),
            compact_token_set_cpu=CacheLimits(1, 1),
            compact_token_set_union_cpu=CacheLimits(1, 1),
            membership_row_cpu=CacheLimits(1, 1),
            packed_membership_cpu=CacheLimits(1024, _MIB),
            packed_partition_cpu=CacheLimits(1024, 8 * _MIB),
            cancellation_cpu=CacheLimits(1, 1),
            cancellation_device=CacheLimits(1, 1),
            schema_template=CacheLimits(1, _MIB),
            state_token_local_effect=CacheLimits(1, _MIB),
            state_token_signature_vector=CacheLimits(1, _MIB),
            state_token_effect_projection=CacheLimits(1, _MIB),
            program_two_hit_admission=False,
            retain_reduction_assets=False,
            retain_packed_assets=False,
            retain_shared_compile_assets=False,
            release_transient_token_artifacts=True,
        )

    @property
    def schema_persistent_budget_bytes(self) -> int:
        """Return the configured process budget excluding tokenizer/request tiers."""

        limits = [
            self.canonical_tools,
            self.descriptor,
            self.program,
        ]
        if self.retain_shared_compile_assets:
            limits.extend(
                (
                    self.schema_template,
                    self.state_token_local_effect,
                    self.state_token_signature_vector,
                    self.state_token_effect_projection,
                )
            )
        if self.retain_packed_assets:
            limits.extend((self.packed_membership_cpu, self.packed_partition_cpu))
        if self.retain_reduction_assets:
            limits.extend(
                (
                    self.membership_cpu,
                    self.membership_device,
                    self.partition_geometry_cpu,
                    self.compact_token_set_cpu,
                    self.compact_token_set_union_cpu,
                    self.membership_row_cpu,
                    self.cancellation_cpu,
                    self.cancellation_device,
                )
            )
        return sum(limit.max_bytes for limit in limits)


@dataclass(frozen=True, slots=True)
class KimiProgramSettings:
    """Grammar options that define one horizon-independent Kimi program."""

    eos_token_id: int
    pad_token_id: int
    schema_profile: SyntaxProfile = ADAPTIVE_KIMI_SCHEMA_PROFILE
    max_fields: int = 30
    max_parameterized_choice_depth: int | None = None
    require_tool_call: bool = False


@dataclass(frozen=True, slots=True)
class KimiProgramKey:
    canonical_descriptor_json: str
    profile: tuple[tuple[str, object], ...]
    tokenizer_fingerprint: str
    eos_token_id: int
    pad_token_id: int
    max_fields: int
    max_parameterized_choice_depth: int | None
    require_tool_call: bool
    cache_version: str = SERVER_CACHE_VERSION
    compiler_version: str = PARAMETRIC_KIMI_VERSION
    control_map_version: str = KIMI_CONTROL_TOKEN_MAP_VERSION


@dataclass(frozen=True, slots=True)
class KimiKernelKey:
    program: KimiProgramKey
    horizon: int
    start_core_id: int
    start_continuation_id: int
    start_environment_id: int


@dataclass(slots=True)
class ParametricKimiProgram:
    key: KimiProgramKey
    compiler: ParametricKimiCompiler
    builder: ParametricKimiKernelBuilder
    lock: RLock
    # SERVICE owner lent directly to warm consumers, not via the cold builder.
    _service_vocabulary: DecodedVocabIndex | None = field(
        default=None, repr=False, compare=False
    )
    # Published once after the full cold build; requests retain this owner
    # independently of process-cache admission or eviction.
    base: ParametricRerootableTransitionBase = field(init=False, repr=False, compare=False)
    reduction_base: ParametricReductionBaseHostPlan = field(init=False, repr=False, compare=False)
    program_base: PackedParametricProgramBaseHostPlan = field(init=False, repr=False, compare=False)
    classifier_pack: CanonicalClassifierPack = field(init=False, repr=False, compare=False)
    # Native-ready immutable CPU columns; independent of device, start and H.
    _native_planner_schema_snapshot: object | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    # Process-local SERVICE runtimes keyed by CUDA device; immutable schema
    # snapshots survive across samples while tickets remain request-owned.
    _native_planner_runtimes: dict[str, object] = field(
        default_factory=dict,
        repr=False,
        compare=False,
    )


@dataclass(frozen=True, slots=True)
class CompiledParametricKimiKernel:
    key: KimiKernelKey
    program: ParametricKimiProgram
    kernel: ParametricKimiKernel
    resident_bytes: int = field(repr=False, compare=False)
    topology_key: KimiKernelKey = field(repr=False, compare=False)
    runtime_compiler: object | None = field(default=None, repr=False, compare=False)
    # Exact object generation for sample-local geometry/lease ownership.
    geometry_generation: object = field(
        default_factory=object,
        repr=False,
        compare=False,
    )

    @property
    def compiler(self) -> ParametricKimiCompiler:
        return (
            self.program.compiler
            if self.runtime_compiler is None
            else self.runtime_compiler
        )


@dataclass(frozen=True, slots=True)
class KimiProgramCacheOutcome:
    """One schema program lookup and its source."""

    value: ParametricKimiProgram
    program_source: Literal["process", "disk", "compiled"]


@dataclass(frozen=True, slots=True)
class KimiCompileCacheOutcome:
    """One synchronous descriptor-to-H-kernel lookup/build decision."""

    value: CompiledParametricKimiKernel
    program_source: Literal["process", "disk", "compiled"]
    kernel_source: Literal["materialized"]


@dataclass(frozen=True, slots=True)
class KimiServerCacheSnapshot:
    profile_name: str
    schema_persistent_budget_bytes: int
    canonical_tools: CacheSnapshot
    descriptors: CacheSnapshot
    programs: CacheSnapshot
    tokenizers: CacheSnapshot
    reduction_assets: ReductionAssetCacheSnapshot
    packed_assets: PackedPartitionAssetCacheSnapshot
    shared_components: SharedComponentCacheSnapshot


@dataclass(frozen=True, slots=True)
class SharedComponentCacheSnapshot:
    schema_templates: CacheSnapshot
    state_token: StateTokenPrecompileCacheSnapshot

    @property
    def resident_bytes(self) -> int:
        return self.schema_templates.resident_bytes + self.state_token.resident_bytes

    @property
    def max_bytes(self) -> int:
        return self.schema_templates.max_bytes + self.state_token.max_bytes


@dataclass(frozen=True, slots=True)
class KimiRequestCacheSnapshot:
    """Request-history-dependent acceleration residency."""

    kernels: CacheSnapshot
    executors: CacheSnapshot


@dataclass(frozen=True, slots=True)
class KimiExecutorBindAudit:
    """One request-to-device executor lookup, without content hashing."""

    start_coordinate: tuple[int, int, int]
    terminal_mode: str
    execution_plan: str
    semiring_runtime: str
    device: str
    host_plan_bytes: int
    layout_bytes: int
    edge_count: int
    cell_count: int
    cache_scope: str
    cache_hit: bool
    cache_retained: bool
    cache_miss_reason: str | None
    evicted_count: int
    coordinate_host_plan_seconds: float
    coordinate_host_sort_seconds: float
    coordinate_device_bind_seconds: float
    reduction_bind_seconds: float
    edge_program_bind_seconds: float
    terminal_bind_seconds: float
    other_device_bind_seconds: float
    edge_program_host_plan_seconds: float = 0.0
    edge_program_device_bind_seconds: float = 0.0
    compact_topology_host_index_seconds: float = 0.0
    reduction_host_plan_seconds: float = 0.0
    reduction_device_bind_seconds: float = 0.0
    semantic_layout_estimate_seconds: float = 0.0
    shared_geometry: bool = False
    shared_geometry_source_plan: str | None = None
    active_slab_storage_id: int | None = None
    active_slab_logical_bytes: int = 0


@dataclass(frozen=True, slots=True)
class KimiExecutorHostPreparation:
    """Device-independent executor plan prepared beside model forward."""

    topology_key: KimiKernelKey
    execution_plan: str
    host_plan: ParametricExecutorHostPlan = field(repr=False)
    geometry_generation: object = field(repr=False, compare=False)
    host_plan_sha256: str | None
    total_seconds: float
    coordinate_host_plan_seconds: float
    coordinate_host_sort_seconds: float
    compact_topology_host_index_seconds: float
    reduction_host_plan_seconds: float
    semiring_runtime: str | None = None
    edge_program_host_plan_seconds: float = 0.0
    semantic_choice_layout_bytes: int | None = None
    semantic_layout_estimate_seconds: float = 0.0
    boolean_classifier_block_plan: CanonicalClassifierBlockPlan | None = field(
        default=None,
        repr=False,
        compare=False,
    )


@dataclass(frozen=True, slots=True)
class _ExecutorBuildStats:
    """Serving-boundary timings for one immutable executor construction."""

    total_seconds: float
    coordinate_layout_seconds: float
    coordinate_host_plan_seconds: float
    coordinate_host_sort_seconds: float
    coordinate_device_bind_seconds: float
    compact_topology_host_index_seconds: float
    reduction_bind_seconds: float
    reduction_host_plan_seconds: float
    reduction_device_bind_seconds: float
    edge_program_bind_seconds: float
    edge_program_host_plan_seconds: float
    edge_program_device_bind_seconds: float
    terminal_bind_seconds: float
    semantic_layout_estimate_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class _CachedExecutor:
    executor: ParametricKernelExecutor
    build_stats: _ExecutorBuildStats


def _canonical_descriptor_json(descriptor: dict[str, Any]) -> str:
    _structures, canonical = validate_protocol_descriptor(descriptor)
    encoded = json.dumps(
        canonical,
        ensure_ascii=False,
        allow_nan=False,
        # This is a semantic program key, not merely a JSON-equivalence hash:
        # schema property declaration order defines a distinct language when
        # SyntaxProfile.property_order == "schema".
        sort_keys=False,
        separators=(",", ":"),
    )
    return encoded


def _profile_key(profile: SyntaxProfile) -> tuple[tuple[str, object], ...]:
    return tuple(sorted(asdict(profile).items()))


def _packed_partition_bytes(partitions: Iterable[object]) -> int:
    total = 0
    for partition in partitions:
        total += 256
        csr_bytes = getattr(partition.override_groups, "resident_bytes", None)
        if csr_bytes is not None:
            total += csr_bytes
            continue
        for _outcome, membership in partition.override_groups:
            total += 192 + len(membership.uint32_be)
        residual = partition.residual_token_ids
        if residual:
            total += 128 + len(residual.uint32_be)
    return total


def _program_bytes(program: ParametricKimiProgram) -> int:
    """Charge the completed schema once; borrowed views own no native payload."""
    snapshot = program._native_planner_schema_snapshot
    total = (
        sys.getsizeof(program)
        + len(program.key.canonical_descriptor_json.encode("utf-8"))
        + (0 if snapshot is None else snapshot.resident_bytes)
        + _rerootable_bundle_resident_bytes(
            program.base, program.reduction_base, program.program_base
        )
        + program.classifier_pack.resident_bytes
    )
    if program.compiler is not None:
        # Explicit debug profiles may keep the rich compiler for reference use.
        total += (
            256 * program.compiler.oracle.num_rtn_states
            + 128 * len(program.compiler.states.cores)
            + 64 * len(program.compiler.choice_environments)
            + sum(
                parser._local_effect_transition_cache_index_bytes()
                for parser in program.compiler.oracle.schema_parsers
            )
            + program.builder.estimated_resident_bytes()
        )
    return total


def _resident_bytes(value: object) -> int:
    """Conservative one-time heap estimate for immutable portable kernels."""

    seen: set[int] = set()

    def visit(current: object) -> int:
        identity = id(current)
        if identity in seen:
            return 0
        seen.add(identity)
        if current is None or isinstance(current, (bool, int, float)):
            return sys.getsizeof(current)
        if isinstance(current, (str, bytes, bytearray, memoryview)):
            return sys.getsizeof(current) + (
                current.nbytes if isinstance(current, memoryview) else 0
            )
        if isinstance(current, dict):
            return sys.getsizeof(current) + sum(
                visit(key) + visit(item) for key, item in current.items()
            )
        if isinstance(current, (tuple, list, set, frozenset)):
            return sys.getsizeof(current) + sum(map(visit, current))
        if is_dataclass(current):
            return sys.getsizeof(current) + sum(
                visit(getattr(current, field.name)) for field in fields(current)
            )
        return sys.getsizeof(current)

    return max(1, visit(value))


def _kernel_resident_bytes(
    kernel: ParametricKimiKernel,
    *,
    packed_physical: bool = True,
) -> int:
    """Estimate one portable kernel without walking shared token objects.

    A horizon kernel retains the complete ordinary-token universe and packed
    partitions by reference.  Recursively traversing that immutable graph on
    every new block made cache admission more expensive than the already
    cached grammar specialization.  The cache only needs a conservative byte
    budget, so account its packed payload and structural cardinalities
    directly instead of revisiting every Python integer in the vocabulary.
    """

    if isinstance(kernel.entries, PackedParametricKimiEntries):
        entry_metrics = kernel.entries.metrics
        edge_count = entry_metrics.edge_count
        label_count = entry_metrics.label_count
        continuation_table_entries = entry_metrics.continuation_table_entries
        choice_steps = entry_metrics.choice_steps
        choice_programs = entry_metrics.choice_programs
        choice_ops = entry_metrics.choice_ops
        semantic_events = entry_metrics.semantic_events
    else:
        edge_count = 0
        label_count = 0
        continuation_table_entries = 0
        choice_steps = 0
        choice_programs = 0
        choice_ops = 0
        semantic_events = 0
        for entry in kernel.entries:
            edge_count += len(entry.edges)
            for edge in entry.edges:
                label_count += len(edge.labels)
                continuation_table_entries += len(
                    edge.continuation_program.target_table
                )
                choice_steps += len(edge.choice_effect.steps)
                semantic_events += len(edge.semantic_alternatives)
                for step in edge.choice_effect.steps:
                    choice_programs += len(step.programs)
                    choice_ops += sum(len(program.ops) for program in step.programs)

    reachability_rows = kernel.reachability.rows
    active_row_ids = getattr(reachability_rows, "active_row_ids", None)
    reachable_environment_bits = getattr(
        reachability_rows,
        "environment_bits",
        None,
    )
    if (
        packed_physical
        and isinstance(active_row_ids, PackedUInt32Rows)
        and isinstance(reachable_environment_bits, PackedEnvironmentBitRows)
        and isinstance(
            kernel.productive_environment_bits,
            PackedEnvironmentBitRows,
        )
    ):
        # Native arbitrary-start materialization already owns these columns as
        # immutable packed slabs.  Cache admission must charge those physical
        # payloads, not decode every potentially huge any-order bitset back to
        # a Python integer merely to estimate its significant byte length.
        payloads = (
            active_row_ids.payload,
            reachable_environment_bits.payload,
            kernel.productive_environment_bits.payload,
        )
        # Native adoption can retain all eight topology/suffix sections via
        # three views of one independently owned immutable export. Charge the
        # FULL owner (including header/padding/frontier/suffix), exactly once,
        # rather than just the visible slices or the same slab three times.
        owners = tuple(
            payload.obj
            if isinstance(payload, memoryview) and isinstance(payload.obj, bytes)
            else payload
            for payload in payloads
        )
        physical_bytes = sum(
            len(owner)
            for index, owner in enumerate(owners)
            if all(owner is not previous for previous in owners[:index])
        )
        reachability_bytes = 192 * len(active_row_ids) + physical_bytes
        productive_bytes = 0
    else:
        reachability_bytes = sum(
            192 + max(1, (environment_bits.bit_length() + 7) // 8)
            for _core_id, _continuation_id, environment_bits in (reachability_rows)
        )
        productive_bytes = sum(
            max(1, (bits.bit_length() + 7) // 8)
            for bits in kernel.productive_environment_bits
        )
    from ..native.schema_kernel import NativeKernelEntries

    shared_native = isinstance(kernel.entries, NativeKernelEntries)
    return max(
        1,
        4096
        # The program builder owns the immutable ordinary-token universe and
        # packed partitions.  A compiled kernel only owns these two reference
        # tuples, so charging their payload again both exaggerates residency
        # and causes premature LRU eviction.
        + (
            0
            if shared_native
            else 8 * len(kernel.partitions)
            + 160 * len(kernel.entries)
            + 256 * edge_count
            + 64 * label_count
            + 36 * continuation_table_entries
            + 96 * choice_steps
            + 96 * choice_programs
            + 128 * choice_ops
            + 96 * semantic_events
            + sum(
                192
                + len(spec.kind.encode("utf-8"))
                + sum(len(component.encode("utf-8")) + 16 for component in spec.path)
                for spec in kernel.semantic_choice_specs
            )
        )
        + reachability_bytes
        + productive_bytes
        + 36 * len(kernel.horizon_metrics.frontier_cells_by_position),
    )


def _rerootable_base_resident_bytes(
    base: ParametricRerootableTransitionBase,
) -> int:
    """Deterministically charge one cross-start symbolic grammar base.

    Charge physical ownership once, without counting shared tokenizer assets
    for each schema or exact block view.
    Cache admission and validation need a representation-stable estimate, so
    this accounts structural cardinalities and packed numeric payloads only.
    """

    cached = getattr(base, "_resident_accounting_bytes", None)
    if cached is not None:
        return cached
    from ..native.schema_kernel import NativeKernelEntries

    if isinstance(base.entries, NativeKernelEntries):
        # Native capacity is charged once by the program owner. These are
        # constant-count borrowed array/recipe wrappers, not hypothetical
        # Python entries/edges/specs that no longer exist.
        measured = sys.getsizeof(base) + _resident_bytes(
            (
                base.entries,
                base.entries.continuation_programs.c,
                base.packed_graph,
                base.packed_choice_effects,
                base.choice_effects.c,
                base.state_coordinates,
                base.state_rows,
                base.partitions,
                base.semantic_choice_specs,
                base.semantic_choice_depths,
            )
        )
        object.__setattr__(base, "_resident_accounting_bytes", measured)
        return measured
    if isinstance(base.entries, PackedParametricKimiEntries):
        entry_metrics = base.entries.metrics
        edge_count = entry_metrics.edge_count
        label_count = entry_metrics.label_count
        continuation_table_entries = entry_metrics.continuation_table_entries
        semantic_events = entry_metrics.semantic_events
        edge_choice_steps = entry_metrics.choice_steps
        edge_choice_programs = entry_metrics.choice_programs
        edge_choice_ops = entry_metrics.choice_ops
    else:
        edge_count = 0
        label_count = 0
        continuation_table_entries = 0
        semantic_events = 0
        edge_choice_steps = 0
        edge_choice_programs = 0
        edge_choice_ops = 0
        for entry in base.entries:
            edge_count += len(entry.edges)
            for edge in entry.edges:
                label_count += len(edge.labels)
                continuation_table_entries += len(
                    edge.continuation_program.target_table
                )
                semantic_events += len(edge.semantic_alternatives)
                edge_choice_steps += len(edge.choice_effect.steps)
                for step in edge.choice_effect.steps:
                    edge_choice_programs += len(step.programs)
                    edge_choice_ops += sum(
                        len(program.ops) for program in step.programs
                    )

    from ..protocols.kimi.parametric_kernel import PackedRerootableStateRows

    compact_rows = isinstance(base.state_rows, PackedRerootableStateRows)
    row_transition_count = (
        0
        if compact_rows
        else sum(len(row.transition_target_rows) for row in base.state_rows)
    )
    productivity_steps = 0
    productivity_programs = 0
    productivity_ops = 0
    for row in () if compact_rows else base.state_rows:
        effect = row.productivity_choice_effect
        if effect is None:
            continue
        productivity_steps += len(effect.steps)
        for step in effect.steps:
            productivity_programs += len(step.programs)
            productivity_ops += sum(len(program.ops) for program in step.programs)
    packed_choice_bytes = sum(
        int(getattr(base.packed_choice_effects, field_info.name).nbytes)
        for field_info in fields(base.packed_choice_effects)
    )
    semantic_metadata_bytes = sum(
        192
        + len(spec.kind.encode("utf-8"))
        + sum(len(component.encode("utf-8")) + 16 for component in spec.path)
        for spec in base.semantic_choice_specs
    )
    measured = max(
        1,
        4096
        # Partitions and the ordinary-token universe are immutable objects
        # already owned by the program builder; the base owns references.
        + 8 * len(base.partitions)
        + 8
        + 160 * len(base.entries)
        + 256 * edge_count
        + 64 * label_count
        + 36 * continuation_table_entries
        + 96 * semantic_events
        + 96 * edge_choice_steps
        + 96 * edge_choice_programs
        + 128 * edge_choice_ops
        + (
            256
            if compact_rows
            else 96 * len(base.state_coordinates) + 224 * len(base.state_rows)
        )
        + 16 * row_transition_count
        + 96 * productivity_steps
        + 96 * productivity_programs
        + 128 * productivity_ops
        + 192 * len(base.choice_effects)
        + packed_choice_bytes
        + base.packed_graph.resident_bytes
        + semantic_metadata_bytes,
    )
    object.__setattr__(base, "_resident_accounting_bytes", measured)
    return measured


def _rerootable_bundle_resident_bytes(
    base: ParametricRerootableTransitionBase,
    reduction_base: ParametricReductionBaseHostPlan,
    program_base: PackedParametricProgramBaseHostPlan,
) -> int:
    """Charge recipe wrappers, excluding the separately counted native payload."""

    total = (
        _rerootable_base_resident_bytes(base)
        + reduction_base.resident_bytes
        + program_base.resident_bytes
    )
    # The program owner charges the native snapshot. Do not charge borrowed
    # columns again here. Only follow ndarray/base metadata, never contents.
    from ..native.packed_rows import _native_module

    native_column_type = getattr(_native_module, "_SchemaColumnOwner", ())
    graph = base.packed_graph
    from ..native.schema_kernel import NativeKernelEntries

    graph_columns = (
        ()
        if isinstance(base.entries, NativeKernelEntries)
        else (
            graph.row_offsets,
            graph.transition_target_rows,
            graph.transition_choice_effect_ids,
            graph.productivity_modes,
            graph.productivity_choice_effect_ids,
            graph.state_local_core_ids,
            graph.state_continuation_ids,
        )
    )
    from ..native.schema_execution import NativeReductionBase

    exclusion_columns = (
        ()
        if isinstance(reduction_base, NativeReductionBase)
        else (reduction_base.ordinary_exclusion_membership_values,)
    )
    for column in (*exclusion_columns, *graph_columns):
        owner = column.base
        while getattr(owner, "base", None) is not None:
            owner = owner.base
        if isinstance(owner, memoryview):
            owner = owner.obj
        if isinstance(owner, native_column_type):
            total -= column.nbytes
    return total


def _executor_tensor_bytes(executor: ParametricKernelExecutor) -> int:
    import torch

    cached = getattr(executor, "estimated_resident_bytes", None)
    if cached is not None:
        return int(cached)
    device_bindings = getattr(executor, "_device_bindings", None)
    if device_bindings is not None:
        # Active-block slab executors are intentionally outside every
        # request/process LRU.  Their complete request-owned device footprint
        # is known before the single H2D, so do not recursively traverse the
        # lease/pool owner graph merely to produce telemetry.  Shared canonical
        # reduction assets remain charged by their own bounded cache.
        resident_bytes = int(device_bindings.resident_bytes)
        if resident_bytes <= 0:
            raise RuntimeError("executor device bindings lost their byte size")
        storage_id = int(device_bindings.storage_id)
        for tensor in (
            device_bindings.coordinate_packed_int64,
            device_bindings.coordinate_cell_indices,
            device_bindings.reduction_packed_int64,
            device_bindings.program_packed_uint8,
            device_bindings.terminal_bool,
        ):
            if tensor is None:
                continue
            if int(tensor.untyped_storage()._cdata) != storage_id:
                raise RuntimeError("executor device bindings changed slab storage")
            byte_start = int(tensor.storage_offset()) * tensor.element_size()
            byte_stop = byte_start + int(tensor.numel()) * tensor.element_size()
            if byte_start < 0 or byte_stop > resident_bytes:
                raise RuntimeError("executor device binding exceeds its logical span")
        if executor.execution_plan in {"full", "semiring"}:
            resident_bytes += int(
                getattr(
                    executor,
                    "semantic_choice_layout_estimated_bytes",
                    0,
                )
            )
        if executor.execution_plan == "viterbi":
            applications = executor._cooperative_beta_cache.layout
            if applications is not None:
                # The pre-ready COO is independently allocated, not a view
                # into the packed slab. Charge it before memoizing admission.
                resident_bytes += applications.resident_bytes
        executor.estimated_resident_bytes = resident_bytes
        return resident_bytes
    seen_objects: set[int] = set()
    reduction = getattr(executor, "reduction", None)
    packed = getattr(reduction, "packed", None)
    seen_storages = set(getattr(packed, "shared_storage_keys", ()))

    def visit(current: object) -> int:
        # Executor admission charges device tensor storages only. Host plans
        # have their own byte-bounded tier, so descending through their large
        # immutable scalar payloads cannot change the result and used to
        # dominate first-bind latency on compact arbitrary-start views.
        if current is None or isinstance(
            current,
            (bool, int, float, complex, str, bytes, bytearray, memoryview),
        ):
            return 0
        identity = id(current)
        if identity in seen_objects:
            return 0
        seen_objects.add(identity)
        if isinstance(current, torch.Tensor):
            storage = current.untyped_storage()
            key = device_storage_key(current)
            if key in seen_storages:
                return 0
            seen_storages.add(key)
            return storage.nbytes()
        resident_device_tensors = getattr(
            current,
            "resident_device_tensors",
            None,
        )
        if callable(resident_device_tensors):
            return sum(map(visit, resident_device_tensors()))
        if isinstance(current, dict):
            return sum(visit(item) for item in current.values())
        if isinstance(current, (tuple, list)):
            return sum(map(visit, current))
        if is_dataclass(current):
            return sum(
                visit(getattr(current, field.name))
                for field in fields(current)
                if field.name not in {"kernel", "compiler"}
            )
        attributes = getattr(current, "__dict__", None)
        if isinstance(attributes, dict):
            return sum(
                visit(value)
                for name, value in attributes.items()
                if name
                not in {
                    "kernel",
                    "compiler",
                    "choice_environments",
                    "build_stats",
                    "estimated_resident_bytes",
                    "host_cell_coordinates",
                    "_host_cells_by_core",
                    "_demanded_outgoing",
                }
            )
        slots = getattr(type(current), "__slots__", ())
        return sum(
            visit(getattr(current, name))
            for name in slots
            if isinstance(name, str)
            and name not in {"kernel", "compiler"}
            and hasattr(current, name)
        )

    resident_bytes = visit(executor)
    # Projected controls are retained by the executor, not by the membership
    # asset cache. Charge their complete backing even when another algorithm
    # shares its views; each retained cache entry must survive source eviction.
    if packed is not None:
        resident_bytes += sum(map(visit, packed.direct_device_tensors()))
    semantic_cache = getattr(executor, "_semantic_choice_cache", None)
    if semantic_cache is None or executor.execution_plan not in {
        "full",
        "semiring",
    }:
        result = max(1, resident_bytes)
        executor.estimated_resident_bytes = result
        return result
    if semantic_cache.layout is None:
        precomputed_semantic_bytes = getattr(
            executor,
            "semantic_choice_layout_estimated_bytes",
            None,
        )
        if precomputed_semantic_bytes is not None:
            resident_bytes += int(precomputed_semantic_bytes)
            result = max(1, resident_bytes)
            executor.estimated_resident_bytes = result
            return result
        batch = (
            executor.program if executor.program is not None else executor.applications
        )
        if batch is None:
            raise RuntimeError("executor has no edge program")
        resident_bytes += estimate_semantic_choice_layout_bytes(
            executor.kernel,
            executor.layout,
            batch,
            direct_program=executor.program is not None,
        )
    result = max(1, resident_bytes)
    executor.estimated_resident_bytes = result
    return result


def _terminal_key(
    coordinates: tuple[tuple[int, int, int], ...] | None,
    terminal_mode: str,
) -> tuple[str, tuple[tuple[int, int, int], ...] | None]:
    """Exact in-memory terminal identity; no digest or serialization."""
    if terminal_mode != "complete":
        return terminal_mode, None
    return terminal_mode, coordinates


def _executor_matches_compiled_geometry(
    executor: ParametricKernelExecutor,
    compiled: CompiledParametricKimiKernel,
) -> bool:
    return shares_parametric_kernel_geometry(executor.kernel, compiled.kernel)


def _compiled_geometry_matches(
    left: CompiledParametricKimiKernel,
    right: CompiledParametricKimiKernel,
) -> bool:
    return shares_parametric_kernel_geometry(left.kernel, right.kernel)


def _compatible_shared_geometry(
    executor: ParametricKernelExecutor | None,
    compiled: CompiledParametricKimiKernel,
) -> ParametricKernelExecutor | None:
    if executor is None or _executor_matches_compiled_geometry(executor, compiled):
        return executor
    return None


def _executor_bind_audit(
    compiled: CompiledParametricKimiKernel,
    executor: ParametricKernelExecutor,
    *,
    build_stats: _ExecutorBuildStats | None,
    terminal_mode: str,
    execution_plan: str,
    semiring_runtime: str,
    device: str,
    cache_scope: str,
    cache_hit: bool,
    cache_retained: bool,
    cache_miss_reason: str | None,
    evicted_keys: tuple[object, ...] = (),
) -> KimiExecutorBindAudit:
    if cache_hit:
        host_plan = host_sort = coordinate_bind = 0.0
        reduction = edge_program = terminal = other = 0.0
        compact_topology = reduction_host = reduction_device = 0.0
        edge_program_host = edge_program_device = 0.0
        semantic_layout_estimate = 0.0
    else:
        if build_stats is None:
            raise RuntimeError("executor cache miss lost its serving build timings")
        stats = build_stats
        host_plan = stats.coordinate_host_plan_seconds
        host_sort = stats.coordinate_host_sort_seconds
        coordinate_bind = stats.coordinate_device_bind_seconds
        compact_topology = stats.compact_topology_host_index_seconds
        reduction = stats.reduction_bind_seconds
        reduction_host = stats.reduction_host_plan_seconds
        reduction_device = stats.reduction_device_bind_seconds
        edge_program = stats.edge_program_bind_seconds
        edge_program_host = stats.edge_program_host_plan_seconds
        edge_program_device = stats.edge_program_device_bind_seconds
        terminal = stats.terminal_bind_seconds
        semantic_layout_estimate = stats.semantic_layout_estimate_seconds
        accounted = (
            stats.coordinate_layout_seconds
            + compact_topology
            + reduction
            + edge_program
            + terminal
            + semantic_layout_estimate
        )
        other = max(0.0, stats.total_seconds - accounted)
    batch = executor.program if executor.program is not None else executor.applications
    if batch is None:
        raise RuntimeError("executor has no packed edge representation")
    edge_count = (
        batch.edge_count if executor.program is not None else len(batch.group_edge_keys)
    )
    return KimiExecutorBindAudit(
        start_coordinate=compiled.kernel.start_coordinate,
        terminal_mode=terminal_mode,
        execution_plan=execution_plan,
        semiring_runtime=semiring_runtime,
        device=device,
        host_plan_bytes=int(executor.host_plan_bytes),
        layout_bytes=_executor_tensor_bytes(executor),
        edge_count=int(edge_count),
        cell_count=int(executor.layout.cell_coordinates.shape[0]),
        cache_scope=cache_scope,
        cache_hit=cache_hit,
        cache_retained=cache_retained,
        cache_miss_reason=cache_miss_reason,
        evicted_count=len(evicted_keys),
        coordinate_host_plan_seconds=host_plan,
        coordinate_host_sort_seconds=host_sort,
        coordinate_device_bind_seconds=coordinate_bind,
        reduction_bind_seconds=reduction,
        edge_program_bind_seconds=edge_program,
        terminal_bind_seconds=terminal,
        other_device_bind_seconds=other,
        edge_program_host_plan_seconds=edge_program_host,
        edge_program_device_bind_seconds=edge_program_device,
        compact_topology_host_index_seconds=compact_topology,
        reduction_host_plan_seconds=reduction_host,
        reduction_device_bind_seconds=reduction_device,
        semantic_layout_estimate_seconds=semantic_layout_estimate,
        shared_geometry=bool(getattr(executor, "shared_geometry", False)),
        shared_geometry_source_plan=getattr(
            executor,
            "shared_geometry_source_plan",
            None,
        ),
        active_slab_storage_id=(
            None
            if getattr(executor, "_device_bindings", None) is None
            else int(executor._device_bindings.storage_id)
        ),
        active_slab_logical_bytes=(
            0
            if getattr(executor, "_device_bindings", None) is None
            else int(executor._device_bindings.resident_bytes)
        ),
    )


class ParametricKimiServerCache:
    """Own schema/service assets; exact views belong only to samples."""

    def __init__(
        self,
        config: KimiServerCacheConfig | None = None,
    ) -> None:
        selected = config or KimiServerCacheConfig()
        if selected.arbitrary_start_max_states <= 0:
            raise ValueError("arbitrary_start_max_states must be positive")
        if selected.arbitrary_start_max_transitions <= 0:
            raise ValueError("arbitrary_start_max_transitions must be positive")
        self.profile_name = selected.profile_name
        self._program_store = None
        self.schema_persistent_budget_bytes = selected.schema_persistent_budget_bytes
        self._arbitrary_start_max_states = selected.arbitrary_start_max_states
        self._arbitrary_start_max_transitions = selected.arbitrary_start_max_transitions
        self._release_transient_token_artifacts = (
            selected.release_transient_token_artifacts
        )
        self._retain_packed_assets = selected.retain_packed_assets
        self._request_kernel_limits = selected.request_kernel
        self._request_executor_limits = selected.request_executor
        self._canonical_tools = ByteBoundedLRU[tuple[str, str, str], CanonicalToolSpec](
            selected.canonical_tools,
            size_of=_resident_bytes,
            key_size_of=_resident_bytes,
        )
        self._descriptors = ByteBoundedLRU[tuple[str, str, str], dict[str, Any]](
            selected.descriptor,
            size_of=_resident_bytes,
            key_size_of=_resident_bytes,
        )
        self._tokenizer_assets = ByteBoundedLRU[str, ParametricKimiTokenizerAssets](
            selected.tokenizer,
            size_of=_resident_bytes,
        )
        self._programs = ByteBoundedLRU[KimiProgramKey, ParametricKimiProgram](
            selected.program,
            size_of=_program_bytes,
            probation_limits=(
                _probation_limits(selected.program)
                if selected.program_two_hit_admission
                else None
            ),
        )
        self._packed_assets = PackedPartitionAssetCache(
            row_limits=selected.packed_membership_cpu,
            partition_limits=selected.packed_partition_cpu,
        )
        self._reduction_assets = ReductionAssetCache(
            cpu_limits=selected.membership_cpu,
            cpu_row_limits=selected.membership_row_cpu,
            device_limits=selected.membership_device,
            partition_geometry_limits=selected.partition_geometry_cpu,
            token_set_limits=selected.compact_token_set_cpu,
            token_set_union_limits=selected.compact_token_set_union_cpu,
            cancellation_cpu_limits=selected.cancellation_cpu,
            cancellation_device_limits=selected.cancellation_device,
        )

        configure_schema_pda_program_cache_limits(selected.schema_template)
        configure_state_token_precompile_cache_limits(
            local_effects=selected.state_token_local_effect,
            signature_vectors=selected.state_token_signature_vector,
            effect_projections=selected.state_token_effect_projection,
        )
        set_schema_pda_program_cache_retention(selected.retain_shared_compile_assets)
        set_state_token_precompile_cache_retention(
            selected.retain_shared_compile_assets
        )
        self._packed_assets.set_retention(selected.retain_packed_assets)
        self._reduction_assets.set_retention(
            selected.retain_reduction_assets,
        )

    def prewarm_tokenizer(
        self,
        vocabulary: DecodedVocabIndex,
    ) -> ParametricKimiTokenizerAssets:
        """Retain raw, schema-independent token assets in process memory."""
        return self._tokenizer_assets.get_or_build(
            vocabulary.fingerprint_sha256,
            lambda: build_parametric_kimi_tokenizer_assets(vocabulary),
        )

    def canonical_tool_spec(
        self,
        tools: list[dict[str, Any]],
        *,
        source_dialect: ToolSchemaDialect = "json_schema",
    ) -> CanonicalToolSpec:
        """Canonicalize once per exact tool schema in the process cache."""
        # Validate keys before lookup: json.dumps otherwise aliases an illegal
        # numeric property name with the corresponding legal string name.
        source_tools_json = _canonical_json(tools)
        process_key = (CANONICAL_TOOL_SPEC_VERSION, source_dialect, source_tools_json)
        return self._canonical_tools.get_or_build(
            process_key,
            lambda: canonicalize_openai_tools(tools, source_dialect=source_dialect),
        )

    def structural_descriptor(self, spec: CanonicalToolSpec) -> dict[str, Any]:
        """Retain the validated protocol descriptor in process memory."""
        process_key = (
            SERVER_CACHE_VERSION,
            KIMI_CONTROL_TOKEN_MAP_VERSION,
            spec.grammar_tools_json,
        )

        def build_descriptor() -> dict[str, Any]:
            descriptor = build_kimi_structural_tag_descriptor(spec.to_grammar_tools())
            _canonical_descriptor_json(descriptor)
            return descriptor

        return self._descriptors.get_or_build(process_key, build_descriptor)

    def compile_tools(
        self,
        tools: list[dict[str, Any]],
        vocabulary: DecodedVocabIndex,
        *,
        horizon: int,
        settings: KimiProgramSettings,
        source_dialect: ToolSchemaDialect = "json_schema",
    ) -> CompiledParametricKimiKernel:
        spec = self.canonical_tool_spec(
            tools,
            source_dialect=source_dialect,
        )
        return self.compile_tool_spec(
            spec,
            vocabulary,
            horizon=horizon,
            settings=settings,
        )

    def compile_tool_spec(
        self,
        spec: CanonicalToolSpec,
        vocabulary: DecodedVocabIndex,
        *,
        horizon: int,
        settings: KimiProgramSettings,
    ) -> CompiledParametricKimiKernel:
        """Compile an immutable canonical or fixed-cache tool artifact."""

        descriptor = self.structural_descriptor(spec)
        return self.compile_descriptor(
            descriptor,
            vocabulary,
            horizon=horizon,
            settings=settings,
        )

    def compile_descriptor(
        self,
        descriptor: dict[str, Any],
        vocabulary: DecodedVocabIndex,
        *,
        horizon: int,
        settings: KimiProgramSettings,
    ) -> CompiledParametricKimiKernel:
        return self.compile_descriptor_with_cache_outcome(
            descriptor,
            vocabulary,
            horizon=horizon,
            settings=settings,
        ).value

    def compile_descriptor_with_cache_outcome(
        self,
        descriptor: dict[str, Any],
        vocabulary: DecodedVocabIndex,
        *,
        horizon: int,
        settings: KimiProgramSettings,
    ) -> KimiCompileCacheOutcome:
        program_outcome = self.program_descriptor_with_cache_outcome(
            descriptor,
            vocabulary,
            settings=settings,
        )
        compiled = self.compile_program(program_outcome.value, horizon=horizon)
        return KimiCompileCacheOutcome(
            value=compiled,
            program_source=program_outcome.program_source,
            kernel_source="materialized",
        )

    def program_descriptor(
        self,
        descriptor: dict[str, Any],
        vocabulary: DecodedVocabIndex,
        *,
        settings: KimiProgramSettings,
    ) -> ParametricKimiProgram:
        """Compile or hydrate only schema-universal native-ready assets."""

        return self.program_descriptor_with_cache_outcome(
            descriptor,
            vocabulary,
            settings=settings,
        ).value

    def program_descriptor_with_cache_outcome(
        self,
        descriptor: dict[str, Any],
        vocabulary: DecodedVocabIndex,
        *,
        settings: KimiProgramSettings,
    ) -> KimiProgramCacheOutcome:
        """Return a schema program and its process/build source."""

        program_key = KimiProgramKey(
            canonical_descriptor_json=_canonical_descriptor_json(descriptor),
            profile=_profile_key(settings.schema_profile),
            tokenizer_fingerprint=vocabulary.fingerprint_sha256,
            eos_token_id=settings.eos_token_id,
            pad_token_id=settings.pad_token_id,
            max_fields=settings.max_fields,
            max_parameterized_choice_depth=(settings.max_parameterized_choice_depth),
            require_tool_call=settings.require_tool_call,
        )

        build_source = "compiled"

        def build_program() -> ParametricKimiProgram:
            nonlocal build_source
            if self._program_store is not None:
                restored = self._program_store.load(program_key, vocabulary)
                if restored is not None:
                    build_source = "disk"
                    return restored
            tokenizer_assets = self.prewarm_tokenizer(vocabulary)
            oracle = compile_kimi_compositional_oracle(
                descriptor,
                schema_profile=settings.schema_profile,
                max_parameterized_choice_depth=(
                    settings.max_parameterized_choice_depth
                ),
                require_tool_call=settings.require_tool_call,
            )
            compiler = ParametricKimiCompiler(oracle, max_fields=settings.max_fields)
            token_oracle = ParametricKimiTokenOracle(
                compiler,
                vocabulary,
                tokenizer_assets=tokenizer_assets,
            )
            program = ParametricKimiProgram(
                key=program_key,
                compiler=compiler,
                builder=ParametricKimiKernelBuilder(
                    compiler,
                    token_oracle,
                    eos_token_id=settings.eos_token_id,
                    pad_token_id=settings.pad_token_id,
                    partition_packer=(
                        self._packed_assets.pack if self._retain_packed_assets else None
                    ),
                ),
                lock=RLock(),
                _service_vocabulary=vocabulary,
            )

            base = program.builder.compile_rerootable_transition_base(
                max_states=self._arbitrary_start_max_states,
                max_transitions=self._arbitrary_start_max_transitions,
            )
            reduction_base = prepare_parametric_reduction_base_host_plan(
                base,
                # Cold interning is transaction-local. Native publication
                # replaces all resulting rows; the serving asset cache must
                # not retain a second Python membership/partition graph.
                asset_cache=ReductionAssetCache(),
            )
            program_base = prepare_packed_parametric_program_base_host_plan(
                base.entries
            )
            classifier_pack = build_canonical_classifier_pack(
                base,
                reduction_base,
            )
            if self._release_transient_token_artifacts:
                program.builder.release_transient_token_artifacts()
            else:
                # Debug profiles may retain rich reference artifacts, but
                # native construction workspaces are never admitted assets.
                program.builder.release_native_construction_workspace()
            program.base = base
            program.reduction_base = reduction_base
            program.program_base = program_base
            program.classifier_pack = classifier_pack
            from ..native.packed_rows import (
                _native_module,
                create_native_planner_schema_snapshot,
            )

            if _native_module is not None:
                snapshot = create_native_planner_schema_snapshot(program)
                publish_native_execution(program, snapshot)
                if self._release_transient_token_artifacts:
                    # Native publication still needs the cold compiler's protocol
                    # coordinates; release it only after all views are ready.
                    program.compiler = program.builder = None
            if self._program_store is not None:
                self._program_store.save(program)
            return program

        program, access = self._programs.get_or_build_detailed(
            program_key,
            build_program,
        )
        if access.hit or access.coalesced:
            source = "process"
        else:
            source = build_source
        return KimiProgramCacheOutcome(
            value=program,
            program_source=source,
        )

    def compile_program(
        self,
        program: ParametricKimiProgram,
        *,
        horizon: int,
        start_state: ParametricKimiState | None = None,
        start_environment_id: int = 0,
    ) -> CompiledParametricKimiKernel:
        """Compile one exact block from a cached portable program."""

        return self._compile_program(
            program,
            horizon=horizon,
            start_state=(
                (
                    ParametricKimiState(
                        *program._native_planner_schema_snapshot.protocol_coordinates()[
                            :2
                        ]
                    )
                    if program._native_planner_schema_snapshot is not None
                    else program.compiler.start
                )
                if start_state is None
                else start_state
            ),
            start_environment_id=start_environment_id,
        )

    def request_cache(
        self,
        program: ParametricKimiProgram,
    ) -> ParametricKimiRequestCache:
        """Create empty exact containers owned exclusively by one sample."""

        return ParametricKimiRequestCache(
            self,
            program,
            kernel_limits=self._request_kernel_limits,
            executor_limits=self._request_executor_limits,
        )

    def compile_from(
        self,
        compiled: CompiledParametricKimiKernel,
        *,
        horizon: int,
        start_state: ParametricKimiState,
        start_environment_id: int = 0,
    ) -> CompiledParametricKimiKernel:
        """Compile another block from the exact cached program instance."""

        return self._compile_program(
            compiled.program,
            horizon=horizon,
            start_state=start_state,
            start_environment_id=start_environment_id,
        )

    def _compile_program(
        self,
        program: ParametricKimiProgram,
        *,
        horizon: int,
        start_state: ParametricKimiState,
        start_environment_id: int,
    ) -> CompiledParametricKimiKernel:
        return self.request_cache(program).compile(
            horizon=horizon,
            start_state=start_state,
            start_environment_id=start_environment_id,
        )

    def executor(
        self,
        compiled: CompiledParametricKimiKernel,
        device: object,
        *,
        terminal_coordinates: tuple[tuple[int, int, int], ...] | None = None,
        terminal_mode: str = "complete",
        semiring_runtime: str = "auto",
        execution_plan: str = "full",
    ) -> ParametricKernelExecutor:
        executor, _audit = self.executor_with_cache_audit(
            compiled,
            device,
            terminal_coordinates=terminal_coordinates,
            terminal_mode=terminal_mode,
            semiring_runtime=semiring_runtime,
            execution_plan=execution_plan,
        )
        return executor

    def prepare_executor_host_plan(
        self,
        compiled: CompiledParametricKimiKernel,
        device: object,
        *,
        semiring_runtime: str = "auto",
        execution_plan: str = "full",
        prepare_classifier_block_plan: bool = False,
        shared_geometry_executor: ParametricKernelExecutor | None = None,
    ) -> KimiExecutorHostPreparation | None:
        """Build CPU geometry for the supplied sample-local topology."""

        import torch

        target_device = str(torch.device(device))
        runtime = resolve_parametric_semiring_runtime(target_device, semiring_runtime)
        shared_geometry_executor = _compatible_shared_geometry(
            shared_geometry_executor, compiled
        )
        if shared_geometry_executor is not None and (
            shared_geometry_executor.device != torch.device(target_device)
            or shared_geometry_executor.semiring_runtime != runtime
            or getattr(shared_geometry_executor, "_device_bindings", None) is not None
        ):
            shared_geometry_executor = None
        phase_seconds: dict[str, float] = {}
        reduction_base = compiled.program.reduction_base
        program_base = compiled.program.program_base

        def measure(name: str, operation: Callable[[], Any]) -> Any:
            from ..runtime.device_construction_audit import (
                device_construction_phase,
            )

            started = perf_counter()
            try:
                with device_construction_phase(name):
                    return operation()
            finally:
                phase_seconds[name] = phase_seconds.get(name, 0.0) + (
                    perf_counter() - started
                )

        started = perf_counter()
        host_plan = prepare_parametric_executor_host_plan(
            compiled.kernel,
            compiled.compiler,
            reduction_asset_cache=self._reduction_assets,
            execution_plan=execution_plan,
            semiring_runtime=runtime,
            reduction_base=reduction_base,
            program_base=program_base,
            shared_host_plan=(
                None
                if shared_geometry_executor is None
                else shared_geometry_executor._host_plan
            ),
            # The sample owns the exact topology/generation; no digest
            # or persistent host-plan encoding belongs on this path.
            compute_content_identity=False,
            _build_step=measure,
        )
        boolean_classifier_block_plan = None
        if (
            prepare_classifier_block_plan
            and execution_plan == "boolean"
        ):
            classifier_pack = compiled.program.classifier_pack
            boolean_classifier_block_plan = measure(
                "boolean_classifier_block_plan",
                lambda: prepare_canonical_classifier_block_plan(
                    classifier_pack,
                    host_plan,
                    geometry_generation=compiled.geometry_generation,
                ),
            )
        semantic_choice_layout_bytes: int | None = None
        if execution_plan in {"full", "semiring"} and runtime == "triton":
            if host_plan.packed_program is None:
                raise RuntimeError(
                    "semantic overlay accounting requires a packed Triton program"
                )
            semantic_choice_layout_bytes = measure(
                "semantic_layout_estimate",
                lambda: estimate_semantic_choice_layout_bytes(
                    compiled.kernel,
                    None,
                    host_plan.packed_program,
                    direct_program=True,
                    source_cell_offsets=host_plan.coordinate.cell_offsets,
                    direct_core_summary=(
                        None
                        if reduction_base is None
                        else (
                            reduction_base.semantic_edge_counts_by_core,
                            reduction_base.semantic_event_counts_by_core,
                            reduction_base.semantic_maximum_events_by_core,
                            reduction_base.semantic_occurrence_counts_by_core,
                            reduction_base.semantic_alternative_counts_by_core,
                        )
                    ),
                ),
            )
        total_seconds = perf_counter() - started
        return KimiExecutorHostPreparation(
            topology_key=compiled.topology_key,
            execution_plan=execution_plan,
            host_plan=host_plan,
            geometry_generation=compiled.geometry_generation,
            host_plan_sha256=None,
            total_seconds=total_seconds,
            coordinate_host_plan_seconds=phase_seconds.get("coordinate_host_plan", 0.0),
            coordinate_host_sort_seconds=phase_seconds.get("coordinate_host_sort", 0.0),
            compact_topology_host_index_seconds=phase_seconds.get(
                "compact_topology_host_index", 0.0
            ),
            reduction_host_plan_seconds=phase_seconds.get("reduction_host_plan", 0.0),
            semiring_runtime=runtime,
            edge_program_host_plan_seconds=phase_seconds.get(
                "edge_program_host_plan", 0.0
            ),
            semantic_choice_layout_bytes=semantic_choice_layout_bytes,
            semantic_layout_estimate_seconds=phase_seconds.get(
                "semantic_layout_estimate", 0.0
            ),
            boolean_classifier_block_plan=boolean_classifier_block_plan,
        )

    def executor_with_cache_audit(
        self,
        compiled: CompiledParametricKimiKernel,
        device: object,
        *,
        terminal_coordinates: tuple[tuple[int, int, int], ...] | None = None,
        terminal_mode: str = "complete",
        semiring_runtime: str = "auto",
        execution_plan: str = "full",
        host_preparation: KimiExecutorHostPreparation | None = None,
        shared_geometry_executor: ParametricKernelExecutor | None = None,
        device_completion_barrier: Callable[[], None] | None = None,
    ) -> tuple[ParametricKernelExecutor, KimiExecutorBindAudit]:
        """Build one executor without process admission; the sample owns it."""

        import torch

        target_device = str(torch.device(device))
        runtime = resolve_parametric_semiring_runtime(target_device, semiring_runtime)

        def build_uncached() -> tuple[
            ParametricKernelExecutor,
            KimiExecutorBindAudit,
        ]:
            exact = self._build_executor_with_stats(
                compiled,
                target_device,
                terminal_coordinates=terminal_coordinates,
                terminal_mode=terminal_mode,
                semiring_runtime=runtime,
                execution_plan=execution_plan,
                host_preparation=host_preparation,
                shared_geometry_executor=_compatible_shared_geometry(
                    shared_geometry_executor,
                    compiled,
                ),
                device_completion_barrier=device_completion_barrier,
            )
            executor = exact.executor
            return executor, _executor_bind_audit(
                compiled,
                executor,
                build_stats=exact.build_stats,
                terminal_mode=terminal_mode,
                execution_plan=execution_plan,
                semiring_runtime=runtime,
                device=target_device,
                cache_scope="uncached",
                cache_hit=False,
                cache_retained=False,
                cache_miss_reason="topology_not_resident",
            )

        return build_uncached()

    def build_transient_executor(
        self,
        compiled: CompiledParametricKimiKernel,
        device: object,
        *,
        host_preparation: KimiExecutorHostPreparation,
        device_bindings: ParametricExecutorDeviceBindings,
        terminal_coordinates: tuple[tuple[int, int, int], ...] | None = None,
        terminal_mode: str = "complete",
        semiring_runtime: str = "auto",
        execution_plan: str = "full",
    ) -> tuple[ParametricKernelExecutor, KimiExecutorBindAudit]:
        """Build one active-block executor without admitting it to an LRU."""

        import torch

        target_device = str(torch.device(device))
        runtime = resolve_parametric_semiring_runtime(
            target_device,
            semiring_runtime,
        )
        exact = self._build_executor_with_stats(
            compiled,
            target_device,
            terminal_coordinates=terminal_coordinates,
            terminal_mode=terminal_mode,
            semiring_runtime=runtime,
            execution_plan=execution_plan,
            host_preparation=host_preparation,
            device_bindings=device_bindings,
        )
        return exact.executor, _executor_bind_audit(
            compiled,
            exact.executor,
            build_stats=exact.build_stats,
            terminal_mode=terminal_mode,
            execution_plan=execution_plan,
            semiring_runtime=runtime,
            device=target_device,
            cache_scope="active_block",
            cache_hit=False,
            cache_retained=False,
            cache_miss_reason="transient_device_slab",
        )

    def _build_executor_with_stats(
        self,
        compiled: CompiledParametricKimiKernel,
        target_device: str,
        *,
        terminal_coordinates: tuple[tuple[int, int, int], ...] | None,
        terminal_mode: str,
        semiring_runtime: str,
        execution_plan: str,
        host_preparation: KimiExecutorHostPreparation | None = None,
        shared_geometry_executor: ParametricKernelExecutor | None = None,
        device_bindings: ParametricExecutorDeviceBindings | None = None,
        device_completion_barrier: Callable[[], None] | None = None,
    ) -> _CachedExecutor:
        resolved_runtime = resolve_parametric_semiring_runtime(
            target_device, semiring_runtime
        )
        if device_bindings is not None and host_preparation is None:
            raise ValueError("transient device bindings require a host preparation")
        if host_preparation is not None:
            if host_preparation.topology_key != compiled.topology_key:
                raise ValueError("executor host preparation topology changed")
            if host_preparation.execution_plan != execution_plan:
                raise ValueError("executor host preparation plan changed")
            if host_preparation.semiring_runtime != resolved_runtime:
                raise ValueError("executor host preparation runtime changed")
            if host_preparation.geometry_generation is not compiled.geometry_generation:
                # Host plans contain compiler-local core, continuation, edge and
                # partition IDs.  A same-content cache key may be rebuilt after
                # its independently budgeted kernel/program tiers are evicted,
                # so an asynchronously supplied plan from that older generation
                # is not safe to bind.  Treat this as a recoverable cache race
                # and rebuild exact host geometry for the caller below.
                if device_bindings is not None:
                    raise RuntimeError(
                        "transient device bindings changed geometry generation"
                    )
                host_preparation = None
        if host_preparation is None:
            # Sharing Boolean coordinates/program does not provide weighted
            # reduction inputs. Always project the schema-native base; omitting
            # this preparation made the constructor rebuild every partition via
            # compatibility recipes on the first unsafe round.
            host_preparation = self.prepare_executor_host_plan(
                compiled,
                target_device,
                semiring_runtime=resolved_runtime,
                execution_plan=execution_plan,
                shared_geometry_executor=shared_geometry_executor,
            )
        if (
            host_preparation is not None
            and host_preparation.geometry_generation is not compiled.geometry_generation
        ):
            raise RuntimeError("fresh executor host preparation changed generation")
        phase_seconds: dict[str, float] = {}

        def measure(name: str, operation: Callable[[], Any]) -> Any:
            from ..runtime.device_construction_audit import (
                device_construction_phase,
            )

            started = perf_counter()
            try:
                with device_construction_phase(name):
                    return operation()
            finally:
                phase_seconds[name] = phase_seconds.get(name, 0.0) + (
                    perf_counter() - started
                )

        started = perf_counter()
        executor = ParametricKernelExecutor(
            compiled.kernel,
            compiled.compiler,
            target_device,
            terminal_coordinates=terminal_coordinates,
            terminal_mode=terminal_mode,
            semiring_runtime=semiring_runtime,
            reduction_asset_cache=self._reduction_assets,
            execution_plan=execution_plan,
            host_plan=(
                None if host_preparation is None else host_preparation.host_plan
            ),
            prepared_host_plan_sha256=(
                None if host_preparation is None else host_preparation.host_plan_sha256
            ),
            shared_geometry_executor=shared_geometry_executor,
            device_bindings=device_bindings,
            _build_step=measure,
        )
        classifier_plan = (
            None
            if host_preparation is None
            else host_preparation.boolean_classifier_block_plan
        )
        if classifier_plan is not None:
            if classifier_plan.geometry_generation is not compiled.geometry_generation:
                raise RuntimeError("Boolean classifier BLOCK plan changed generation")
            executor._boolean_support_cache.classifier_block_plan = classifier_plan
        if execution_plan == "boolean":
            from ..native.cooperative_beta import cooperative_boolean_enabled

            if cooperative_boolean_enabled():
                measure(
                    "cooperative_boolean_applications",
                    executor.cooperative_beta_applications,
                )
        # Viterbi CSR/workspace admission belongs to the eligible, first
        # unsafe consumer. Legacy/structural executors must not materialize
        # an unused persistent table merely because their plan is Viterbi.
        if (
            host_preparation is not None
            and host_preparation.semantic_choice_layout_bytes is not None
        ):
            executor.semantic_choice_layout_estimated_bytes = int(
                host_preparation.semantic_choice_layout_bytes
            )
        if device_completion_barrier is not None:
            device_completion_barrier()
        bind_seconds = perf_counter() - started
        host_seconds = (
            0.0 if host_preparation is None else host_preparation.total_seconds
        )
        coordinate_host_plan_seconds = (
            phase_seconds.get("coordinate_host_plan", 0.0)
            if host_preparation is None
            else host_preparation.coordinate_host_plan_seconds
        )
        coordinate_host_sort_seconds = (
            phase_seconds.get("coordinate_host_sort", 0.0)
            if host_preparation is None
            else host_preparation.coordinate_host_sort_seconds
        )
        reduction_host_plan_seconds = (
            0.0
            if host_preparation is None
            else host_preparation.reduction_host_plan_seconds
        )
        compact_topology_host_index_seconds = (
            phase_seconds.get("compact_topology_host_index", 0.0)
            if host_preparation is None
            else host_preparation.compact_topology_host_index_seconds
        )
        edge_program_host_plan_seconds = (
            phase_seconds.get("edge_program_host_plan", 0.0)
            if host_preparation is None
            else host_preparation.edge_program_host_plan_seconds
        )
        edge_program_device_bind_seconds = phase_seconds.get("edge_program_bind", 0.0)
        return _CachedExecutor(
            executor=executor,
            build_stats=_ExecutorBuildStats(
                total_seconds=host_seconds + bind_seconds,
                coordinate_layout_seconds=(
                    coordinate_host_plan_seconds
                    + phase_seconds.get("coordinate_layout", 0.0)
                ),
                coordinate_host_plan_seconds=coordinate_host_plan_seconds,
                coordinate_host_sort_seconds=coordinate_host_sort_seconds,
                coordinate_device_bind_seconds=phase_seconds.get(
                    "coordinate_device_bind", 0.0
                ),
                compact_topology_host_index_seconds=(
                    compact_topology_host_index_seconds
                ),
                reduction_bind_seconds=(
                    reduction_host_plan_seconds
                    + phase_seconds.get("reduction_bind", 0.0)
                ),
                reduction_host_plan_seconds=reduction_host_plan_seconds,
                reduction_device_bind_seconds=phase_seconds.get("reduction_bind", 0.0),
                edge_program_bind_seconds=(
                    edge_program_host_plan_seconds + edge_program_device_bind_seconds
                ),
                edge_program_host_plan_seconds=(edge_program_host_plan_seconds),
                edge_program_device_bind_seconds=(edge_program_device_bind_seconds),
                terminal_bind_seconds=phase_seconds.get("terminal_bind", 0.0),
                semantic_layout_estimate_seconds=(
                    0.0
                    if host_preparation is None
                    else host_preparation.semantic_layout_estimate_seconds
                ),
            ),
        )

    def snapshot(self) -> KimiServerCacheSnapshot:
        return KimiServerCacheSnapshot(
            profile_name=self.profile_name,
            schema_persistent_budget_bytes=(self.schema_persistent_budget_bytes),
            canonical_tools=self._canonical_tools.snapshot(),
            descriptors=self._descriptors.snapshot(),
            tokenizers=self._tokenizer_assets.snapshot(),
            programs=self._programs.snapshot(),
            reduction_assets=self._reduction_assets.snapshot(),
            packed_assets=self._packed_assets.snapshot(),
            shared_components=SharedComponentCacheSnapshot(
                schema_templates=schema_pda_program_cache_snapshot(),
                state_token=state_token_precompile_cache_snapshot(),
            ),
        )

    def set_retention(
        self,
        enabled: bool,
        *,
        include_shared_components: bool = False,
    ) -> None:
        """Freeze or unfreeze all serving tiers without invalidating hits."""

        self._tokenizer_assets.set_retention(enabled)
        self._canonical_tools.set_retention(enabled)
        self._descriptors.set_retention(enabled)
        self._programs.set_retention(enabled)
        self._reduction_assets.set_retention(
            enabled,
        )
        if include_shared_components:
            self._packed_assets.set_retention(enabled)
            set_schema_pda_program_cache_retention(enabled)
            set_state_token_precompile_cache_retention(enabled)

    def clear(self, *, include_shared_components: bool = False) -> None:
        self._programs.clear()
        self._descriptors.clear()
        self._canonical_tools.clear()
        self._tokenizer_assets.clear()
        self._reduction_assets.clear()
        if include_shared_components:
            self._packed_assets.clear()
            clear_schema_pda_program_cache()
            clear_state_token_precompile_caches()

    def clear_schema_entries(
        self,
        *,
        include_shared_components: bool = False,
    ) -> None:
        """Drop schema-specific tiers while retaining process-wide assets.

        This is the reset required by a new-schema-cold benchmark: the service,
        tokenizer byte trie and vocabulary preprocessing stay warm, while no
        complete program, horizon kernel or device executor from an earlier
        schema may survive.  A fully empty schema/component-cache arm also
        clears the process-wide grammar compiler tiers explicitly.
        """

        self._programs.clear()
        self._descriptors.clear()
        self._canonical_tools.clear()
        self._reduction_assets.clear()
        if include_shared_components:
            self._packed_assets.clear()
            clear_schema_pda_program_cache()
            clear_state_token_precompile_caches()


class ParametricKimiRequestCache:
    """Retain exact runtime assets only for the lifetime of one sample."""

    def __init__(
        self,
        server: ParametricKimiServerCache,
        program: ParametricKimiProgram,
        *,
        kernel_limits: CacheLimits,
        executor_limits: CacheLimits,
    ) -> None:
        self.server = server
        self.program = program
        snapshot = program._native_planner_schema_snapshot
        self.native_registry = None
        self.runtime_compiler = None
        if snapshot is not None and snapshot.protocol_coordinates() is not None:
            from ..native.schema_request import (
                NativeChoiceEnvironmentRegistry,
                NativeRuntimeCompiler,
            )

            # Match the public CanvasRequest: a strict global-counter EOS
            # is a packed guarded transition, not the legacy env==0 shortcut.
            self.native_registry = NativeChoiceEnvironmentRegistry(
                snapshot, guarded_eos=bool(getattr(program, "native_counter_proof", None)))
            self.runtime_compiler = NativeRuntimeCompiler(
                snapshot, self.native_registry
            )
        self._kernels = ByteBoundedLRU[KimiKernelKey, CompiledParametricKimiKernel](
            kernel_limits,
            size_of=lambda compiled: compiled.resident_bytes,
        )
        self._executors = ByteBoundedLRU[
            tuple[KimiKernelKey, object, str, str, str, str], ParametricKernelExecutor
        ](
            executor_limits,
            size_of=_executor_tensor_bytes,
            diagnostic_history_entries=max(16, executor_limits.max_entries * 4),
        )

    def compile(
        self,
        *,
        horizon: int,
        start_state: ParametricKimiState,
        start_environment_id: int = 0,
    ) -> CompiledParametricKimiKernel:
        key = KimiKernelKey(
            program=self.program.key,
            horizon=horizon,
            start_core_id=start_state.local_core_id,
            start_continuation_id=start_state.continuation_id,
            start_environment_id=start_environment_id,
        )
        return self._kernels.get_or_build(
            key,
            lambda: self.compile_request_local_exact(
                horizon=horizon,
                start_state=start_state,
                start_environment_id=start_environment_id,
            ),
        )

    def compile_request_local_exact(
        self,
        *,
        horizon: int,
        start_state: ParametricKimiState,
        start_environment_id: int = 0,
    ) -> CompiledParametricKimiKernel:
        """Materialize a dynamic exact view without shared exact lookup/write.

        Schema-universal transition/program bases remain reusable.  The
        resulting exact kernel is owned only by this request cache and is not
        inserted into process LRUs or the disk cache.
        """

        key = KimiKernelKey(
            program=self.program.key,
            horizon=horizon,
            start_core_id=start_state.local_core_id,
            start_continuation_id=start_state.continuation_id,
            start_environment_id=start_environment_id,
        )
        with self.program.lock:
            kernel = self.program.base.materialize_horizon_view(
                length=horizon,
                start_state=start_state,
                start_environment_id=start_environment_id,
                choice_environments=(
                    self.program.compiler.choice_environments
                    if self.native_registry is None
                    else self.native_registry
                ),
            )
        if self.native_registry is not None:
            kernel = replace(
                kernel, native_schema_snapshot=self.native_registry.snapshot
            )
        return CompiledParametricKimiKernel(
            key=key,
            program=self.program,
            kernel=kernel,
            resident_bytes=_kernel_resident_bytes(kernel),
            topology_key=key,
            runtime_compiler=self.runtime_compiler,
        )

    def compile_request_local_from_native_topology(
        self,
        *,
        horizon: int,
        start_state: ParametricKimiState,
        start_environment_id: int,
        runtime: object,
        topology: object,
    ) -> CompiledParametricKimiKernel:
        """Adopt one request-owned native reroot without shared exact tiers."""

        runtime.validate_program(self.program)
        runtime.validate_topology_result(topology)
        # The runtime gate binds this request to the exact published program,
        # even if the same schema key has been evicted and compiled again.
        with self.program.lock:
            kernel = self.program.base.materialize_horizon_view_from_native_result(
                length=horizon,
                start_state=start_state,
                start_environment_id=start_environment_id,
                choice_environments=(
                    self.program.compiler.choice_environments
                    if self.native_registry is None
                    else self.native_registry
                ),
                result=topology,
                schema_snapshot=runtime.snapshot,
            )
        key = KimiKernelKey(
            program=self.program.key,
            horizon=horizon,
            start_core_id=start_state.local_core_id,
            start_continuation_id=start_state.continuation_id,
            start_environment_id=start_environment_id,
        )
        return CompiledParametricKimiKernel(
            key=key,
            program=self.program,
            kernel=kernel,
            resident_bytes=_kernel_resident_bytes(kernel),
            topology_key=key,
            runtime_compiler=self.runtime_compiler,
        )

    def try_compile_cached(
        self,
        *,
        horizon: int,
        start_state: ParametricKimiState,
        start_environment_id: int = 0,
    ) -> CompiledParametricKimiKernel | None:
        """Return a resident/rebindable topology without starting compilation."""

        key = KimiKernelKey(
            program=self.program.key,
            horizon=horizon,
            start_core_id=start_state.local_core_id,
            start_continuation_id=start_state.continuation_id,
            start_environment_id=start_environment_id,
        )
        resident = self._kernels.peek(key)
        if resident is not None:
            exact = self._kernels.get(key)
            if exact is not None and exact.program is self.program:
                return exact
        return None

    def executor(
        self,
        compiled: CompiledParametricKimiKernel,
        device: object,
        *,
        terminal_coordinates: tuple[tuple[int, int, int], ...] | None = None,
        terminal_mode: str = "complete",
        semiring_runtime: str = "auto",
        execution_plan: str = "full",
    ) -> ParametricKernelExecutor:
        executor, _audit = self.executor_with_cache_audit(
            compiled,
            device,
            terminal_coordinates=terminal_coordinates,
            terminal_mode=terminal_mode,
            semiring_runtime=semiring_runtime,
            execution_plan=execution_plan,
        )
        return executor

    def has_cached_executor(
        self,
        compiled: CompiledParametricKimiKernel,
        device: object,
        *,
        terminal_coordinates: tuple[tuple[int, int, int], ...] | None = None,
        terminal_mode: str = "complete",
        semiring_runtime: str = "auto",
        execution_plan: str = "full",
    ) -> bool:
        """Probe only this sample and the exact geometry generation."""

        import torch

        target_device = str(torch.device(device))
        runtime = resolve_parametric_semiring_runtime(target_device, semiring_runtime)
        key = (
            compiled.topology_key,
            compiled.geometry_generation,
            target_device,
            _terminal_key(terminal_coordinates, terminal_mode),
            runtime,
            execution_plan,
        )
        resident = self._executors.peek(key)
        return resident is not None and _executor_matches_compiled_geometry(
            resident,
            compiled,
        )

    def cached_executor_resident_bytes(
        self,
        compiled: CompiledParametricKimiKernel,
        device: object,
        *,
        terminal_coordinates: tuple[tuple[int, int, int], ...] | None = None,
        terminal_mode: str = "complete",
        semiring_runtime: str = "auto",
        execution_plan: str = "full",
    ) -> int | None:
        """Account only this sample's matching executor."""

        import torch

        target_device = str(torch.device(device))
        runtime = resolve_parametric_semiring_runtime(target_device, semiring_runtime)
        key = (
            compiled.topology_key,
            compiled.geometry_generation,
            target_device,
            _terminal_key(terminal_coordinates, terminal_mode),
            runtime,
            execution_plan,
        )
        resident = self._executors.peek(key)
        if resident is not None and _executor_matches_compiled_geometry(
            resident,
            compiled,
        ):
            return _executor_tensor_bytes(resident)
        return None

    def executor_with_cache_audit(
        self,
        compiled: CompiledParametricKimiKernel,
        device: object,
        *,
        terminal_coordinates: tuple[tuple[int, int, int], ...] | None = None,
        terminal_mode: str = "complete",
        semiring_runtime: str = "auto",
        execution_plan: str = "full",
        host_preparation: KimiExecutorHostPreparation | None = None,
        shared_geometry_executor: ParametricKernelExecutor | None = None,
        device_completion_barrier: Callable[[], None] | None = None,
    ) -> tuple[ParametricKernelExecutor, KimiExecutorBindAudit]:
        import torch

        if compiled.program is not self.program:
            raise ValueError("executor belongs to another request program")
        target_device = str(torch.device(device))
        runtime = resolve_parametric_semiring_runtime(target_device, semiring_runtime)
        key = (
            compiled.topology_key,
            compiled.geometry_generation,
            target_device,
            _terminal_key(terminal_coordinates, terminal_mode),
            runtime,
            execution_plan,
        )
        built_audit = None

        def build():
            nonlocal built_audit
            executor, built_audit = self.server.executor_with_cache_audit(
                compiled,
                target_device,
                terminal_coordinates=terminal_coordinates,
                terminal_mode=terminal_mode,
                semiring_runtime=runtime,
                execution_plan=execution_plan,
                host_preparation=host_preparation,
                shared_geometry_executor=shared_geometry_executor,
                device_completion_barrier=device_completion_barrier,
            )
            return executor

        executor, access = self._executors.get_or_build_detailed(key, build)
        if not _executor_matches_compiled_geometry(executor, compiled):
            raise RuntimeError("request executor geometry changed")
        if built_audit is not None:
            return executor, replace(
                built_audit,
                cache_scope="request",
                cache_retained=access.retained,
                evicted_count=built_audit.evicted_count + len(access.evicted_keys),
            )
        return executor, _executor_bind_audit(
            compiled,
            executor,
            build_stats=None,
            terminal_mode=terminal_mode,
            execution_plan=execution_plan,
            semiring_runtime=runtime,
            device=target_device,
            cache_scope="request",
            cache_hit=True,
            cache_retained=access.retained,
            cache_miss_reason=access.miss_reason,
            evicted_keys=access.evicted_keys,
        )

    def snapshot(self) -> KimiRequestCacheSnapshot:
        return KimiRequestCacheSnapshot(
            kernels=self._kernels.snapshot(),
            executors=self._executors.snapshot(),
        )

    def clear(self) -> None:
        """Release only this sample's runtime assets."""
        self._executors.clear()
        self._kernels.clear()
        if self.native_registry is not None:
            self.native_registry.clear()
