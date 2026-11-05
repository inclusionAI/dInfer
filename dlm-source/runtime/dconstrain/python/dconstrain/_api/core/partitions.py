"""Drop unused selectors only after the complete rerootable base is resolved.

An override with no label on any edge is a rejection in every core sharing
the partition. If its default is also unused, falling back to that default
is exactly the same rejection. Active-default partitions are left unchanged:
removing their rejected overrides would incorrectly accept those tokens.

This pass does not change any edge, token membership of an active label,
continuation program, choice guard, special token, or grammar production.
"""
from dataclasses import replace

def prune_rejected_partitions(base):
    from dconstrain._core.compiler.identity import StructuralKey
    from dconstrain._core.protocols.kimi.parametric_kernel import PackedParametricKimiEntries
    if not isinstance(base.entries, PackedParametricKimiEntries):
        raise TypeError('reject pruning requires the resolved packed base')
    entries=base.entries
    active=[set() for _ in base.partitions]
    # All cores and all continuation alternatives, independent of a prompt,
    # horizon, live choice environment, or sampled token sequence.
    for core,pid in enumerate(entries.partition_ids):
        begin=int(entries.label_offsets[int(entries.edge_offsets[core])])
        end=int(entries.label_offsets[int(entries.edge_offsets[core+1])])
        values=entries.label_values[begin:end]
        kinds=entries.label_kinds[begin:end]
        active[int(pid)].update(map(int,values[kinds==entries._ORDINARY_KIND]))
    partitions=[];removed=0;changed=0;retained_active_default=0
    for pid,partition in enumerate(base.partitions):
        groups=partition.override_groups
        used=active[pid]
        if partition.residual_token_ids:
            raise ValueError('reject pruning cannot run before exact replay resolution')
        if partition.default_outcome in used:
            retained_active_default+=1
            partitions.append(partition)
            continue
        if hasattr(groups,'_packed_csr'):
            if used and (min(used)<1 or max(used)>len(groups)):
                raise ValueError('active label is absent from its partition')
            if len(used)==len(groups):
                partitions.append(partition)
                continue
            selected=tuple(groups[value-1] for value in sorted(used))
        else:
            selected=tuple((outcome,membership) for outcome,membership in groups if outcome in used)
            if {outcome for outcome,_ in selected} != used:
                raise ValueError('active label is absent from its partition')
            if len(selected)==len(groups):
                partitions.append(partition)
                continue
        fingerprint=StructuralKey(('resolved-reject-pruning-v1',partition.artifact_fingerprint,tuple(sorted(used))))
        partitions.append(replace(partition,override_groups=selected,artifact_fingerprint=fingerprint,semantic_cache_key=fingerprint))
        removed+=len(groups)-len(selected);changed+=1
    result=replace(base,partitions=tuple(partitions)) if changed else base
    return result,dict(rejected_groups_removed=removed,partitions_compacted=changed,active_default_partitions_preserved=retained_active_default,groups_before=sum(len(p.override_groups) for p in base.partitions),groups_after=sum(len(p.override_groups) for p in result.partitions))
