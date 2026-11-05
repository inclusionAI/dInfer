"""Specialize local effects only where an external return stack is impossible.

This preserves membership, semantic operations and choice guards. It removes only residual
returns from earlier token prefixes at structurally proven root-only PCs.
End-of-token returns still take the original authoritative exact replay path.
"""
from array import array


def closed_root_sources(parser):
    # Local rule reachability follows the continuation of a call, not its
    # callee. Seed every callee separately to conservatively exclude every PC
    # which could ever execute with a nonempty external return stack.
    def reachable(seeds):
        seen = set(seeds)
        pending = list(seen)
        while pending:
            pc = pending.pop()
            successors = list(parser._epsilon_edges[pc])
            successors.extend(t for edges in parser._byte_edges[pc].values() for t, _ in edges)
            successors.extend(t for t, _ in parser._choice_edges[pc])
            successors.extend(ret for _, ret in parser._call_edges[pc])
            for target in successors:
                if target not in seen:
                    seen.add(target)
                    pending.append(target)
        return seen

    root = reachable([parser._root_start_pc])
    nested = reachable(target for edges in parser._call_edges for target, _ in edges)
    return frozenset(root - nested)


def specialize(parser):
    """Legacy pure-MAP entry point; preserve its explicit admission boundary."""
    if parser._semantic_choice_specs:
        raise ValueError('This endpoint is restricted to pure MAP membership')
    return specialize_root_effects(parser)


def specialize_root_effects(parser):
    """Clip impossible external returns without erasing semantic provenance.

    Root-only reachability is structural: semantic choice edges participate in
    the proof exactly like membership guards. Their operations and specs stay
    in the packed program and in its pre-existing semantic fingerprint.
    """
    from dconstrain._core.native import local_effect as native
    pcs = closed_root_sources(parser)
    if not pcs:
        return parser
    compiler = parser._local_token_effect_compiler
    native.require_native_local_effect()
    flags = array('B', (int(pc in pcs) for pc in range(len(parser._byte_edges))))
    # Keep the existing closed-root domain for hydration/portable component
    # compatibility. The base fingerprint already includes semantic ops/specs.
    # Separate native effect identities from the unmodified portable grammar
    # and from old open-stack local effects in any process-wide caches.
    signature = "exact-flags-v2:" + flags.tobytes().hex()
    fingerprint = parser._effect_projection_fingerprint + ':map-closed-root-v1:' + signature
    with compiler._native_compiler_handle_lock:
        if compiler._native_compiler_handle is not None:
            raise RuntimeError('Root specialization must precede local-effect compilation')
        handle = native._native_module.create_local_effect_compiler(
            native._pack_program(compiler), compiler._complete_pc,
            compiler._max_local_threads, native.configured_local_effect_shards(), flags,
        )
        # Publish the new identity only after native construction succeeds.
        parser._effect_projection_fingerprint = fingerprint
        compiler.program_fingerprint = fingerprint
        compiler._native_compiler_handle = handle
        compiler._closed_root_sources = pcs
    return parser
