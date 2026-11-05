"""Schema -> merged lexical states -> shared factored token effects -> native assets.

No model loading, model IDs, host paths, disk caches or horizon-specific graph.
The native tool-call frontend is selected explicitly by the model adapter.
"""

import time
from collections.abc import Mapping
from dataclasses import asdict
from threading import RLock
from types import MappingProxyType, SimpleNamespace

LIMIT = 2**31 - 1


class CompiledSchema:
    """Reusable schema and vocabulary assets; request state stays separate.

    Produced by :func:`compile_schema`. The native snapshot, transition tables
    and compiler coordinates are owned internally. Creating a runtime does not
    recompile the schema, and closing a runtime does not invalidate this asset.
    """

    __slots__ = ("_program", "_stats", "_pad_token_id", "_eos_token_ids")

    def __init__(self, program, stats, *, pad_token_id, eos_token_ids):
        self._program = program
        self._stats = MappingProxyType(stats)
        self._pad_token_id = pad_token_id
        self._eos_token_ids = eos_token_ids

    @property
    def stats(self):
        """Read-only compilation diagnostics, independent of runtime state."""
        return self._stats

    @property
    def semantic_loss(self):
        """Whether compilation retained branch and scalar replay provenance."""
        return self._program.semantic_loss

    @property
    def output_format(self):
        return self._program.output_format

    @property
    def native_tool_names(self):
        return self._program.native_tool_names

    def new_runtime(self, *, horizon_capacity, environment_capacity=65536, device="cuda", timing=False):
        """Bind reusable device resources; the runtime creates isolated requests."""
        from ..runtime_cache import lease_runtime
        from .runtime import CanvasRuntime

        options = dict(
            horizon_capacity=horizon_capacity,
            environment_capacity=environment_capacity,
            device=device,
            timing=timing,
        )
        return lease_runtime(
            self,
            options,
            lambda: CanvasRuntime(
                self._program,
                pad_token_id=self._pad_token_id,
                **options,
                eos_token_ids=self._eos_token_ids,
                semantic_loss=self.semantic_loss,
                output_format=self.output_format,
                native_tool_names=self.native_tool_names,
            ),
        )


def build_vocabulary(token_bytes):
    """Build reusable token assets from the host's exact token-ID/byte mapping.

    The host excludes model controls and supplies any protocol-marker pieces.
    Tokenizer normalization is host-specific; trie construction is core-owned.
    """
    from dconstrain._core.compiler.decoded_vocab import DecodedVocabIndex

    return DecodedVocabIndex.from_pieces(token_bytes)


def compile_schema(
    schema,
    vocabulary,
    config=None,
    *,
    eos_token_id,
    eos_token_ids=None,
    pad_token_ids=None,
    output_format="json",
    native_marker_ids=None,
    kimi_role_end_token_id=None,
):
    """Compile semantic input into an opaque, reusable schema asset.

    ``json`` accepts the schema directly; ``json_calls`` is the JSON tool-call
    language, ``tool_call`` is Gemma's native tool-call language, and
    ``kimi_tool_call`` is the required Kimi native wire. Dataset
    rows and model scheduling are adapter responsibilities. Compilation errors
    propagate without switching algorithms or returning a partial artifact.
    """
    from .config import CompilerConfig

    if config is None:
        config = CompilerConfig()
    program, _parser, _snapshot, stats = _compile_schema_components(
        {"schema": schema, "output_format": output_format},
        {
            "vocabulary": vocabulary,
            "eos": eos_token_id,
            "eos_ids": eos_token_ids,
            "pad_ids": pad_token_ids,
            "native_marker_ids": native_marker_ids,
            "kimi_role_end_token_id": kimi_role_end_token_id,
        },
        config,
    )
    return CompiledSchema(
        program,
        stats,
        pad_token_id=eos_token_id,
        eos_token_ids=tuple(dict.fromkeys((eos_token_id, *(eos_token_ids or ())))),
    )


def _compile_schema_components(row, service, config):
    from dconstrain._api.config import CompilerConfig

    if isinstance(config, Mapping):
        config = CompilerConfig(
            **{name: config[name] for name in CompilerConfig.__dataclass_fields__ if name in config}
        )
    elif not isinstance(config, CompilerConfig):
        raise TypeError("config must be CompilerConfig or a settings mapping")
    output_format = row.get("output_format", "json")
    if output_format not in {"json", "json_calls", "tool_call", "kimi_tool_call"}:
        raise ValueError("output_format must be json, json_calls, tool_call or kimi_tool_call")

    from dconstrain._api.core.coordinates import SchemaCoordinates, TokenOracle
    from dconstrain._api.core.partitions import prune_rejected_partitions
    from dconstrain._api.core.root_specialization import specialize_root_effects
    from dconstrain._api.frontends.membership import compile_map_schema_pda
    from dconstrain._core.compiler.symbolic.parametric_schema import (
        ParametricSchemaCompiler,
    )
    from dconstrain._core.grammars.json import SyntaxProfile
    from dconstrain._core.native.packed_rows import (
        create_native_planner_schema_snapshot,
    )
    from dconstrain._core.native.schema_execution import publish_native_execution
    from dconstrain._core.protocols.kimi.parametric_kernel import (
        ParametricKimiKernelBuilder,
        build_canonical_classifier_pack,
    )
    from dconstrain._core.runtime.torch.symbolic.parametric_program import (
        prepare_packed_parametric_program_base_host_plan,
    )
    from dconstrain._core.runtime.torch.symbolic.parametric_reduction import (
        ReductionAssetCache,
        prepare_parametric_reduction_base_host_plan,
    )

    profile = SyntaxProfile(
        property_order=config.property_order,
        whitespace="json",
        allow_additional_properties=True,
        max_nesting_depth=config.depth,
        max_generic_nesting_depth=config.depth,
        max_any_order_properties=30,
    )
    phases = {}

    def stage(name, call):
        start = time.perf_counter()
        result = call()
        phases[name + "_seconds"] = time.perf_counter() - start
        return result

    def frontend():
        if output_format == "kimi_tool_call":
            from dconstrain._api.frontends.kimi_controls import compile_counter_tools

            parser = compile_counter_tools(
                row["schema"],
                profile,
                semantic_loss=config.semantic_loss,
                max_new_tokens=config.native_max_new_tokens,
                start_index=config.native_start_index,
                role_end_token_id=service.get("kimi_role_end_token_id"),
            )
        elif output_format == "tool_call":
            from dconstrain._api.frontends.gemma_tools import compile_tools

            parser = compile_tools(
                row["schema"],
                profile,
                semantic_loss=config.semantic_loss,
                native_marker_ids=service.get("native_marker_ids"),
            )
        elif output_format == "json_calls":
            from dconstrain._api.frontends.json_calls import compile_calls

            parser = compile_calls(row["schema"], profile, semantic_loss=config.semantic_loss)
        else:
            parser = compile_map_schema_pda(
                row["schema"],
                profile=profile,
                parameterized_any_order=True,
                max_rtn_states=LIMIT,
                max_literal_bytes=LIMIT,
                max_epsilon_threads=LIMIT,
                semantic_loss=config.semantic_loss,
            )
        return specialize_root_effects(parser)

    parser = stage("frontend", frontend)
    if output_format == "kimi_tool_call":
        from dconstrain._api.core.kimi_coordinates import AtomicCounterCoordinates

        coordinates = AtomicCounterCoordinates(ParametricSchemaCompiler(parser))
    elif output_format == "tool_call":
        from dconstrain._api.core.coordinates import AtomicSchemaCoordinates

        coordinates = AtomicSchemaCoordinates(
            ParametricSchemaCompiler(parser), parser._gemma_atomic_control_sentinels
        )
    else:
        coordinates = SchemaCoordinates(ParametricSchemaCompiler(parser))
    builder = ParametricKimiKernelBuilder(
        coordinates,
        TokenOracle(coordinates, service["vocabulary"]),
        eos_token_id=service["eos"],
        pad_token_id=service["eos"],
        eos_token_ids=service.get("eos_ids"),
        pad_token_ids=service.get("pad_ids"),
    )
    base = stage(
        "rerootable_base",
        lambda: builder.compile_rerootable_transition_base(max_states=LIMIT, max_transitions=LIMIT),
    )
    base, prune_stats = stage("reject_pruning", lambda: prune_rejected_partitions(base))
    reduction = stage(
        "reduction",
        lambda: prepare_parametric_reduction_base_host_plan(base, asset_cache=ReductionAssetCache()),
    )
    program_base = stage(
        "packed_program",
        lambda: prepare_packed_parametric_program_base_host_plan(base.entries),
    )
    classifier = stage("classifier", lambda: build_canonical_classifier_pack(base, reduction))
    builder.release_transient_token_artifacts()
    if len(coordinates.choice_environments) != 1:
        raise RuntimeError("Cold compilation created sample-specific environments")
    program = SimpleNamespace(
        compiler=coordinates,
        builder=builder,
        lock=RLock(),
        _service_vocabulary=service["vocabulary"],
        _native_planner_schema_snapshot=None,
        base=base,
        reduction_base=reduction,
        program_base=program_base,
        classifier_pack=classifier,
        semantic_loss=config.semantic_loss,
        requested_cpu_threads=config.cpu_threads,
        native_counter_proof=getattr(parser, "_kimi_counter_proof", None),
        output_format=output_format,
        native_tool_names=getattr(parser, "_native_tool_names", ()),
    )
    snapshot = stage("native_snapshot", lambda: create_native_planner_schema_snapshot(program))

    stage("native_publication", lambda: publish_native_execution(program, snapshot))
    program.compiler = program.builder = None
    return (
        program,
        parser,
        snapshot,
        dict(
            phases,
            **prune_stats,
            state_count=len(base.state_rows),
            transition_count=base.metrics.transition_count,
            schema_profile=asdict(profile),
            membership_only=not config.semantic_loss,
            semantic_loss=config.semantic_loss,
            semantic_choice_count=len(parser._semantic_choice_specs),
            output_format=output_format,
            raw_snapshot_bytes=len(snapshot.to_bytes()),
            schema_lowering_events=getattr(parser, "_schema_lowering_events", ()),
        ),
    )


__all__ = ["CompiledSchema", "build_vocabulary", "compile_schema"]
