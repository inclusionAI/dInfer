"""Optional per-call cooperative CUDA beta runtime.

The extension launched here is persistent only for one finite H-step solve.  It
does not install a server-lifetime polling kernel and therefore owns no SMs
between calls.  Import and JIT compilation are both opt-in so CPU installs and
ordinary Triton serving retain their existing dependency and startup surface.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

# Address/index representation bounds, not workspace quotas. Actual CUDA OOM
# propagates to the caller; it must not silently select a slower solver.
# Keep these identical to the native exports.
NATIVE_LAYOUT_MAX_BYTES = (1 << 63) - 1
GLOBAL_VITERBI_MAX_CELLS = ((1 << 31) - 1) // 2
PERSISTENT_VITERBI_MAX_CELLS = 8192


def persistent_viterbi_cell_capacity(device: torch.device) -> int:
    """Preparation-time capability query; native caches it once per device."""
    if device.type != "cuda":
        return 0
    module = _native_module()
    if module is None or not hasattr(module, "persistent_viterbi_cell_capacity"):
        return 2048  # Older optional extension retains its original bound.
    index = device.index if device.index is not None else torch.cuda.current_device()
    return int(module.persistent_viterbi_cell_capacity(index))


def persistent_viterbi_rank_elements(cells: int, device: torch.device) -> int:
    """One BLOCK's rank backing, including scratch beyond the shared fast path."""
    if not 0 < cells <= GLOBAL_VITERBI_MAX_CELLS:
        raise ValueError("Viterbi cells exceed int32 rank index representation")
    if device.type != "cuda" or cells <= persistent_viterbi_cell_capacity(device):
        return cells
    return cells + 3 * (1 << (cells - 1).bit_length())


def _boolean_environment(name: str, *, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


def cooperative_beta_enabled() -> bool:
    """Return whether the experimental per-call CUDA path was requested."""

    return _boolean_environment("FA_DECODE_COOPERATIVE_BETA")


def cooperative_boolean_enabled() -> bool:
    """Return whether the finite cooperative Boolean path was requested."""

    return _boolean_environment("FA_DECODE_COOPERATIVE_BOOLEAN")


def _load_configured_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(
        f"{__package__}._cooperative_beta_cuda",
        path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load cooperative beta extension from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _jit_module() -> Any:
    from torch.utils.cpp_extension import load

    source = Path(__file__).with_name("cuda") / "cooperative_beta.cu"
    csr_header = source.with_name("stable_application_csr.cuh")
    reduction_header = source.with_name("solver_reduction.cuh")
    chain_header = source.with_name("solver_chain.cuh")
    mass_header = source.with_name("guarded_mass_normalization.cuh")
    bridge_header = source.parent.parent / "cpp" / "planner_dma_bridge.h"
    for path in (
        source,
        csr_header,
        reduction_header,
        chain_header,
        mass_header,
        bridge_header,
    ):
        if not path.is_file():
            raise ImportError(f"cooperative beta CUDA source is missing: {path}")
    return load(
        name="dconstrain_cooperative_beta_cuda",
        # Explicit input to Torch's existing JIT versioner as well as Ninja.
        # Header-only changes must rebuild even within the same process.
        sources=[
            str(source),
            str(csr_header),
            str(reduction_header),
            str(chain_header),
            str(mass_header),
        ],
        # This extension targets C++17, like the packaged CPU extensions.
        # Do not inherit a newer Torch JIT default: CUDA's libc++ headers
        # trigger a GCC 10 frontend crash in C++20 on the supported host.
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "--expt-relaxed-constexpr",
            "-x",
            "cu",
            "-DFA_DECODE_EXPECTED_PLANNER_ABI=13",
        ],
        with_cuda=True,
        verbose=_boolean_environment("FA_DECODE_COOPERATIVE_BETA_JIT_VERBOSE"),
    )


def _load_native_module() -> tuple[Any | None, str]:
    configured = os.environ.get("FA_DECODE_COOPERATIVE_BETA_EXTENSION")
    if configured is not None:
        return _load_configured_module(Path(configured)), "configured_extension"
    try:
        from . import _cooperative_beta_cuda
    except ImportError:
        if not _boolean_environment("FA_DECODE_COOPERATIVE_BETA_JIT"):
            return None, "extension_unavailable"
        try:
            return _jit_module(), "jit_extension"
        except (ImportError, OSError, RuntimeError):
            if _boolean_environment("FA_DECODE_COOPERATIVE_BETA_JIT_REQUIRED"):
                raise
            return None, "jit_build_failed"
    return _cooperative_beta_cuda, "packaged_extension"


_NATIVE_MODULE: Any | None = None
_NATIVE_STATUS = "not_loaded"


def _native_module() -> Any | None:
    global _NATIVE_MODULE, _NATIVE_STATUS
    if _NATIVE_STATUS == "not_loaded":
        _NATIVE_MODULE, _NATIVE_STATUS = _load_native_module()
    return _NATIVE_MODULE


def cooperative_beta_status() -> str:
    """Return the extension/capability state without launching a kernel."""

    module = _native_module()
    if module is None:
        return _NATIVE_STATUS
    if not bool(module.cooperative_launch_supported()):
        return "device_unsupported"
    return _NATIVE_STATUS


def cooperative_beta_available() -> bool:
    """Return whether the current CUDA device can launch the native kernel."""

    module = _native_module()
    return module is not None and bool(module.cooperative_launch_supported())


def cooperative_boolean_available() -> bool:
    """Return whether the loaded extension contains the Boolean entry point."""

    module = _native_module()
    return (
        module is not None
        and hasattr(module, "run_cooperative_boolean")
        and bool(module.cooperative_launch_supported())
    )


def cooperative_boolean_device_available() -> bool:
    """Return whether Boolean can publish one start-cell answer on device."""

    module = _native_module()
    return (
        module is not None
        and hasattr(module, "run_cooperative_boolean_device")
        and bool(module.cooperative_launch_supported())
    )


def planner_cooperative_boolean_available() -> bool:
    """Return whether direct native planner consumption is available."""

    module = _native_module()
    return (
        module is not None
        and hasattr(module, "run_planner_cooperative_boolean")
        and bool(module.cooperative_launch_supported())
    )


def native_parallel_proposal_available() -> bool:
    """Return whether the loaded CUDA extension exposes proposal fusion."""

    module = _native_module()
    return module is not None and hasattr(module, "run_native_parallel_proposal")


def persistent_log_viterbi_available() -> bool:
    """Exact log-score DP with one CTA or a native-owned cooperative grid."""
    module = _native_module()
    return module is not None and all(
        hasattr(module, name) for name in ("run_persistent_log_viterbi_fused_csr",)
    )


def run_persistent_log_viterbi_fused(*arguments: object) -> None:
    """Run one initialized DP plus terminal selection/backtrace CTA."""

    module = _native_module()
    if module is None or not hasattr(module, "run_persistent_log_viterbi_fused_csr"):
        raise RuntimeError("fused persistent log-score Viterbi is unavailable")
    module.run_persistent_log_viterbi_fused_csr(*arguments)


def persistent_semantic_viterbi_available() -> bool:
    module = _native_module()
    return module is not None and hasattr(
        module, "run_persistent_semantic_viterbi_fused_csr"
    )


def native_semantic_prefix_available() -> bool:
    module = _native_module()
    return module is not None and all(
        hasattr(module, name)
        for name in (
            "run_native_semantic_prefix",
            "run_device_prefix_semantic_viterbi",
        )
    )


def run_native_semantic_prefix(*arguments: object) -> None:
    module = _native_module()
    if module is None or not hasattr(module, "run_native_semantic_prefix"):
        raise RuntimeError("native semantic prefix is unavailable")
    module.run_native_semantic_prefix(*arguments)


def run_device_prefix_semantic_viterbi(*arguments: object) -> None:
    module = _native_module()
    if module is None or not hasattr(module, "run_device_prefix_semantic_viterbi"):
        raise RuntimeError("device-prefix semantic Viterbi is unavailable")
    module.run_device_prefix_semantic_viterbi(*arguments)


def run_persistent_semantic_viterbi_fused(*arguments: object) -> None:
    """Same witness recurrence with a request-local ordered cut objective."""
    module = _native_module()
    if module is None or not hasattr(
        module, "run_persistent_semantic_viterbi_fused_csr"
    ):
        raise RuntimeError("persistent semantic Viterbi is unavailable")
    module.run_persistent_semantic_viterbi_fused_csr(*arguments)


def native_device_proposal_available() -> bool:
    module = _native_module()
    return module is not None and all(
        hasattr(module, name)
        for name in (
            "run_native_device_proposal_into",
            "pack_tp_device_proposal_outcome",
            "unpack_tp_device_proposal_outcome",
            "run_planner_cooperative_boolean_device",
        )
    )


def run_native_device_proposal_into(*arguments: object) -> None:
    """Write only BLOCK-owned outputs; no output Tensor or host record publication."""
    module = _native_module()
    if module is None or not hasattr(module, "run_native_device_proposal_into"):
        raise RuntimeError("native device proposal into is unavailable")
    module.run_native_device_proposal_into(*arguments)


def pack_tp_device_proposal_outcome(
    *arguments: object,
    require_nonempty: bool = False,
    boolean_evaluated: bool = True,
    weighted_result: bool = False,
    sampling_packet: Tensor | None = None,
    semantic_control: Tensor | None = None,
    semantic_capacity: int = 0,
    round_control: Tensor | None = None,
    scalar_control: Tensor | None = None,
    native_control: Tensor | None = None,
) -> None:
    module = _native_module()
    if module is None or not hasattr(module, "pack_tp_device_proposal_outcome"):
        raise RuntimeError("native device proposal outcome is unavailable")
    if scalar_control is not None and semantic_control is None:
        raise ValueError("scalar status has no semantic prefix owner")
    if native_control is not None and (sampling_packet is not None or weighted_result):
        raise ValueError("native structural receipt has a different owner")
    if round_control is not None:
        if (
            weighted_result
            or not boolean_evaluated
            or sampling_packet is not None
            and semantic_control is not None
            or semantic_control is None
            and semantic_capacity
        ):
            raise ValueError("prepared branch cannot mix result protocols")
        module.pack_tp_device_proposal_outcome(
            *arguments,
            require_nonempty,
            True,
            False,
            sampling_packet,
            semantic_control,
            semantic_capacity,
            round_control,
            **(
                {"scalar_control": scalar_control} if scalar_control is not None else {}
            ),
            **(
                {"native_control": native_control} if native_control is not None else {}
            ),
        )
    elif semantic_control is not None:
        if (
            not weighted_result
            or sampling_packet is not None
            or not hasattr(module, "run_native_semantic_weighted_transfer_into")
        ):
            raise RuntimeError("semantic deferred result protocol is unavailable")
        module.pack_tp_device_proposal_outcome(
            *arguments,
            require_nonempty,
            False,
            True,
            None,
            semantic_control,
            semantic_capacity,
            **(
                {"scalar_control": scalar_control} if scalar_control is not None else {}
            ),
        )
    elif semantic_capacity:
        raise ValueError("semantic capacity has no control owner")
    elif sampling_packet is not None:
        if not weighted_result or not hasattr(
            module, "run_planner_sampling_numeric_291"
        ):
            raise RuntimeError("ordered sampling result protocol is unavailable")
        module.pack_tp_device_proposal_outcome(
            *arguments, require_nonempty, False, True, sampling_packet
        )
    elif weighted_result:
        if not hasattr(module, "run_weighted_viterbi_transfer_into"):
            raise RuntimeError("weighted result protocol is unavailable")
        module.pack_tp_device_proposal_outcome(
            *arguments, require_nonempty, False, True
        )
    else:
        module.pack_tp_device_proposal_outcome(
            *arguments,
            require_nonempty,
            boolean_evaluated,
            **(
                {"native_control": native_control} if native_control is not None else {}
            ),
        )


def weighted_viterbi_device_available(
    *, native_guarded: bool = False, semantic_transport: bool = False
) -> bool:
    module = _native_module()
    if native_guarded and semantic_transport:
        return False
    name = (
        "run_native_semantic_weighted_transfer_into"
        if semantic_transport
        else "run_native_guarded_weighted_viterbi_transfer_into"
        if native_guarded
        else "run_weighted_viterbi_transfer_into"
    )
    return module is not None and hasattr(module, name)


def run_weighted_viterbi_transfer_into(
    *arguments: object,
    native_guarded: bool = False,
    semantic_transport: bool = False,
    round_control: Tensor | None = None,
) -> None:
    module = _native_module()
    if native_guarded and semantic_transport:
        raise ValueError("weighted transfer cannot mix guarded protocols")
    name = (
        "run_native_semantic_weighted_transfer_into"
        if semantic_transport
        else "run_native_guarded_weighted_viterbi_transfer_into"
        if native_guarded
        else "run_weighted_viterbi_transfer_into"
    )
    if module is None or not hasattr(module, name):
        raise RuntimeError("weighted Viterbi device transfer is unavailable")
    if round_control is not None:
        if native_guarded:
            raise ValueError("prepared MAP cannot mix transfer protocols")
        getattr(module, name)(*arguments, round_control)
    else:
        getattr(module, name)(*arguments)


def weighted_posterior_device_available(
    *, native_guarded: bool = False, semantic_transport: bool = False
) -> bool:
    module = _native_module()
    if native_guarded and semantic_transport:
        return False
    name = (
        "run_native_semantic_posterior_transfer_into"
        if semantic_transport
        else "run_native_guarded_weighted_posterior_transfer_into"
        if native_guarded
        else "run_weighted_posterior_transfer_into"
    )
    return (
        module is not None
        and hasattr(module, name)
        and hasattr(module, "prepare_planner_full_logits")
    )


def run_weighted_posterior_transfer_into(
    *arguments: object,
    native_guarded: bool = False,
    semantic_transport: bool = False,
    round_control: Tensor | None = None,
) -> None:
    """Use global selected/current posterior, retaining the common TP commit."""
    module = _native_module()
    if native_guarded and semantic_transport:
        raise ValueError("weighted transfer cannot mix guarded protocols")
    name = (
        "run_native_semantic_posterior_transfer_into"
        if semantic_transport
        else "run_native_guarded_weighted_posterior_transfer_into"
        if native_guarded
        else "run_weighted_posterior_transfer_into"
    )
    if module is None or not hasattr(module, name):
        raise RuntimeError("weighted posterior device transfer is unavailable")
    if round_control is not None:
        if native_guarded:
            raise ValueError("prepared posterior cannot mix native guarded transfer")
        getattr(module, name)(*arguments, round_control)
    else:
        getattr(module, name)(*arguments)


def prepare_compact_viterbi_scores(*arguments: object) -> None:
    """Copy, reserve-mask, and sanitize one compact log-score matrix."""

    module = _native_module()
    if module is None or not hasattr(module, "prepare_compact_viterbi_scores"):
        raise RuntimeError("compact Viterbi score preparation is unavailable")
    module.prepare_compact_viterbi_scores(*arguments)


def unpack_tp_device_proposal_outcome(
    wire: Tensor, tokens: Tensor, origin: Tensor
) -> None:
    module = _native_module()
    if module is None or not hasattr(module, "unpack_tp_device_proposal_outcome"):
        raise RuntimeError("native device proposal TP unpack is unavailable")
    module.unpack_tp_device_proposal_outcome(wire, tokens, origin)


def unpack_tp_legacy_canvas_outcome(
    wire: Tensor, tokens: Tensor, origin: Tensor
) -> bool:
    """Fuse legacy token/origin decode after the caller's checked status read.

    Return False without modifying outputs when an older/CPU installation has
    no matching entry point, so the caller can retain the original exact path.
    """
    if not wire.is_cuda or not tokens.is_cuda or not origin.is_cuda:
        return False
    module = _native_module()
    if module is None or not hasattr(module, "unpack_tp_legacy_canvas_outcome"):
        return False
    module.unpack_tp_legacy_canvas_outcome(wire, tokens, origin)
    return True


def run_bound_packed_boolean_device(*arguments: object) -> None:
    module = _native_module()
    if module is None or not hasattr(module, "run_bound_packed_boolean_device"):
        raise RuntimeError("bound packed Boolean CUDA entry point is unavailable")
    module.run_bound_packed_boolean_device(*arguments)


def pack_tp_canvas_outcome(
    *,
    current_tokens: Tensor,
    origin_mask: Tensor,
    canvas_aligned: Tensor,
    wire: Tensor,
    mask_id: int,
    changed: bool,
    done: bool,
) -> bool:
    """Pack the TP canvas/status wire, or return false if unavailable."""

    module = _native_module()
    if module is None or not hasattr(module, "pack_tp_canvas_outcome"):
        return False
    module.pack_tp_canvas_outcome(
        current_tokens,
        origin_mask,
        canvas_aligned,
        wire,
        int(mask_id),
        bool(changed),
        bool(done),
    )
    return True


def run_native_parallel_proposal(
    *,
    canvas: Tensor,
    slot_kinds: Tensor,
    original_mask: Tensor,
    prompt_tail_len: int,
    m2t_tokens: Tensor,
    m2t_probabilities: Tensor,
    t2t_tokens: Tensor,
    t2t_probabilities: Tensor,
    anti_loop_t2t_probabilities: Tensor,
    mask_id: int,
    delete_id: int,
    split_id: int,
    token_editable_kind: int,
    mask_active_kind: int,
    m2t_threshold: float,
    edit_threshold: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build the common native proposal with one CUDA launch.

    Slot kinds are emitted beside the action tape by the same kernel.  The
    third tensor is a fixed-size device record whose single host copy is the
    natural completion boundary for the proposal transaction.
    """

    module = _native_module()
    if module is None or not hasattr(module, "run_native_parallel_proposal"):
        raise RuntimeError(f"native parallel proposal is unavailable: {_NATIVE_STATUS}")
    result = module.run_native_parallel_proposal(
        canvas,
        slot_kinds,
        original_mask,
        int(prompt_tail_len),
        m2t_tokens,
        m2t_probabilities,
        t2t_tokens,
        t2t_probabilities,
        anti_loop_t2t_probabilities,
        int(mask_id),
        int(delete_id),
        int(split_id),
        int(token_editable_kind),
        int(mask_active_kind),
        float(m2t_threshold),
        float(edit_threshold),
    )
    action_tape, candidate_slot_kinds, candidate_mask_positions, host_record = result
    return action_tape, candidate_slot_kinds, candidate_mask_positions, host_record


def run_planner_cooperative_boolean(
    *,
    bridge: object,
    fixed_tokens: Tensor,
    wildcard_positions: Tensor,
    reserved_token_ids: tuple[int, ...] = (),
    vocab_size: int | None = None,
) -> tuple[int, bool, int, int, int]:
    """Consume one request-owned native planner descriptor directly."""

    module = _native_module()
    if module is None or not hasattr(module, "run_planner_cooperative_boolean"):
        raise RuntimeError(
            f"planner cooperative Boolean is unavailable: {_NATIVE_STATUS}"
        )
    args = (bridge, fixed_tokens, wildcard_positions)
    # Preserve the existing no-exclusion entry point for legacy callers.
    if vocab_size is not None:
        args += (list(reserved_token_ids), vocab_size)
    elif reserved_token_ids:
        args += (list(reserved_token_ids),)
    status, viable, blocks, group_support_count, cell_count = module.run_planner_cooperative_boolean(*args)
    return (
        int(status),
        bool(viable),
        int(blocks),
        int(group_support_count),
        int(cell_count),
    )


def run_planner_cooperative_boolean_device(
    *,
    bridge: object,
    fixed_tokens: Tensor,
    wildcard_positions: Tensor,
    device_viability: Tensor,
) -> tuple[int, int, int, int]:
    """Queue viability into one caller-owned CUDA scalar without a host wait."""

    module = _native_module()
    if module is None or not hasattr(module, "run_planner_cooperative_boolean_device"):
        raise RuntimeError(
            f"planner cooperative Boolean device output is unavailable: "
            f"{_NATIVE_STATUS}"
        )
    status, _host_placeholder, blocks, group_support_count, cell_count = (
        module.run_planner_cooperative_boolean_device(
            bridge,
            fixed_tokens,
            wildcard_positions,
            device_viability,
        )
    )
    return (
        int(status),
        int(blocks),
        int(group_support_count),
        int(cell_count),
    )


def run_cooperative_beta(
    *,
    beta: Tensor,
    group_sums: Tensor,
    application_sources: Tensor,
    application_targets: Tensor,
    application_groups: Tensor,
    source_alpha: Tensor | None,
    group_factors: Tensor | None,
    probabilities: Tensor,
    structural_token: int | None,
    structural_allowed: Tensor | None,
) -> int:
    """Run all backward positions in one finite cooperative CUDA launch.

    Returns the number of persistent blocks selected by the native occupancy
    query.  Validation remains in the extension so no malformed tensor can
    reach the raw CUDA launcher.
    """

    module = _native_module()
    if module is None:
        raise RuntimeError(f"cooperative beta is unavailable: {_NATIVE_STATUS}")
    collect_marginals = source_alpha is not None
    if collect_marginals != (group_factors is not None):
        raise ValueError("source alpha and group factors must be provided together")
    empty_double = beta.new_empty((0,))
    empty_bool = beta.new_empty((0,), dtype=torch.bool)
    return int(
        module.run_cooperative_beta(
            beta,
            group_sums,
            application_sources,
            application_targets,
            application_groups,
            empty_double if source_alpha is None else source_alpha,
            empty_double if group_factors is None else group_factors,
            probabilities,
            -1 if structural_token is None else structural_token,
            empty_bool if structural_allowed is None else structural_allowed,
            collect_marginals,
        )
    )


def run_cooperative_boolean(
    *,
    target_viability: Tensor,
    source_viability: Tensor,
    terminal: Tensor,
    group_support: Tensor,
    application_sources: Tensor,
    application_targets: Tensor,
    application_groups: Tensor,
) -> tuple[Tensor, int]:
    """Run one complete finite Boolean recurrence in one cooperative launch."""

    module = _native_module()
    if module is None:
        raise RuntimeError(f"cooperative Boolean is unavailable: {_NATIVE_STATUS}")
    blocks = int(
        module.run_cooperative_boolean(
            target_viability,
            source_viability,
            terminal,
            group_support,
            application_sources,
            application_targets,
            application_groups,
        )
    )
    final = target_viability if group_support.shape[0] % 2 == 0 else source_viability
    return final, blocks


def run_cooperative_boolean_device(
    *,
    target_viability: Tensor,
    source_viability: Tensor,
    terminal: Tensor,
    group_support: Tensor,
    application_sources: Tensor,
    application_targets: Tensor,
    application_groups: Tensor,
    device_viability: Tensor,
    start_cell: int,
) -> int:
    """Run Boolean and emit its normalized start-cell answer in the kernel."""

    module = _native_module()
    if module is None or not hasattr(module, "run_cooperative_boolean_device"):
        raise RuntimeError(
            f"cooperative Boolean device output is unavailable: {_NATIVE_STATUS}"
        )
    return int(
        module.run_cooperative_boolean_device(
            target_viability,
            source_viability,
            terminal,
            group_support,
            application_sources,
            application_targets,
            application_groups,
            device_viability,
            int(start_cell),
        )
    )


def run_cooperative_alpha(
    *,
    alpha: Tensor,
    group_sums: Tensor,
    application_sources: Tensor,
    application_targets: Tensor,
    application_groups: Tensor,
    probabilities: Tensor,
    structural_token: int | None,
    structural_allowed: Tensor | None,
) -> int:
    """Run all forward positions in one finite cooperative CUDA launch."""

    module = _native_module()
    if module is None:
        raise RuntimeError(f"cooperative alpha is unavailable: {_NATIVE_STATUS}")
    empty_bool = alpha.new_empty((0,), dtype=torch.bool)
    return int(
        module.run_cooperative_alpha(
            alpha,
            group_sums,
            application_sources,
            application_targets,
            application_groups,
            probabilities,
            -1 if structural_token is None else structural_token,
            empty_bool if structural_allowed is None else structural_allowed,
        )
    )


def run_cooperative_alpha_viterbi(
    *,
    alpha: Tensor,
    viterbi: Tensor,
    group_sums: Tensor,
    group_maxima: Tensor,
    application_sources: Tensor,
    application_targets: Tensor,
    application_groups: Tensor,
    probabilities: Tensor,
    structural_token: int | None,
    structural_allowed: Tensor | None,
) -> int:
    """Run forward probability and max-plus scores in one cooperative launch."""

    module = _native_module()
    if module is None:
        raise RuntimeError(
            f"cooperative alpha/Viterbi is unavailable: {_NATIVE_STATUS}"
        )
    empty_bool = alpha.new_empty((0,), dtype=torch.bool)
    return int(
        module.run_cooperative_alpha_viterbi(
            alpha,
            viterbi,
            group_sums,
            group_maxima,
            application_sources,
            application_targets,
            application_groups,
            probabilities,
            -1 if structural_token is None else structural_token,
            empty_bool if structural_allowed is None else structural_allowed,
        )
    )


__all__ = [
    "cooperative_beta_available",
    "cooperative_beta_enabled",
    "cooperative_beta_status",
    "cooperative_boolean_available",
    "cooperative_boolean_device_available",
    "cooperative_boolean_enabled",
    "native_parallel_proposal_available",
    "pack_tp_canvas_outcome",
    "planner_cooperative_boolean_available",
    "run_cooperative_alpha",
    "run_cooperative_alpha_viterbi",
    "run_cooperative_beta",
    "run_cooperative_boolean",
    "run_cooperative_boolean_device",
    "run_native_parallel_proposal",
    "run_planner_cooperative_boolean",
    "run_planner_cooperative_boolean_device",
]
