"""Optional CPU grammar propagation arm; no model, GPU, or disk cache."""

import gc
import statistics

from stack_compiler.option import compile_schema


def summarize(values):
    ordered = sorted(values)
    if not ordered:
        raise ValueError("no samples")
    pos = (len(ordered) - 1) * 0.95
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return dict(
        raw=values,
        p50=statistics.median(values),
        p95=ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo),
        min=ordered[0],
        max=ordered[-1],
    )


def measure_schema(schema, pieces, *, eos_token_id, profile=None, horizons=(32, 256), warmup=3, scored=20):
    if warmup < 0 or scored < 1:
        raise ValueError("invalid sample counts")
    shared = compile_schema(schema, pieces, eos_token_id=eos_token_id, profile=profile)
    return measure_compiled(shared, horizons=horizons, warmup=warmup, scored=scored)


def measure_compiled(shared, *, horizons=(32, 256), warmup=3, scored=20):
    if warmup < 0 or scored < 1:
        raise ValueError("invalid sample counts")
    results = []
    for h in horizons:
        rows = []
        for i in range(warmup + scored):
            gc.collect()
            window, metrics = shared.warm(h, final=True)
            if i >= warmup:
                rows.append(metrics)
            del window  # drops this sample's concrete state/rows, not shared data
        results.append(
            dict(
                horizon=h,
                assembly="selective-stack",
                schema_cold=shared.cold_metrics,
                topology_ms=summarize([r["warm_assembly_ms"] for r in rows]),
                session_bind_ms=summarize([r["session_bind_ms"] for r in rows]),
                metrics=rows,
                profile=dict(
                    property_order=shared.profile.property_order,
                    max_nesting_depth=shared.profile.max_nesting_depth,
                    max_generic_nesting_depth=shared.profile.max_generic_nesting_depth,
                ),
                token_mapping=list(shared.token_ids),
                final_acceptance="root-complete",
                sample_cache="fresh session each iteration",
            )
        )
    return results
