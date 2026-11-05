"""One checked insertion into the supplied SGLang fork's native InDel step."""

import ast
import inspect
import textwrap
from functools import cache

NATIVE_STEP_SHA256 = "8335fd9ff02f3cfb910e5b93e2ca8624b1f28ab4e4f572fe06a4ac883feac725"


def _policy_inputs(tokens, masks, x, e_x, m2t, t2t, tail, remaining, stop):
    import torch

    candidates = (m2t | t2t)[tail:]
    proposals = torch.where(masks, x, e_x)[tail:]
    frozen = ~masks[tail:] & ~candidates
    canvas = tokens[tail:]
    if remaining <= canvas.numel():
        canvas = canvas.clone()
        canvas[remaining - 1 :] = stop
        frozen[remaining - 1 :] = True
    return canvas, candidates, proposals, frozen


def _policy_merge(x, e_x, tokens, m2t, t2t, tail):
    import torch

    x, e_x = x.clone(), e_x.clone()
    x[tail:] = torch.where(m2t[tail:], tokens, x[tail:])
    e_x[tail:] = torch.where(t2t[tail:], tokens, e_x[tail:])
    return x, e_x


def _native_scatter(canvas, m2t, t2t, x, e_x):
    import torch

    # Match native sequential M2T then T2T stores, including precedence.
    canvas.copy_(torch.where(t2t, e_x, torch.where(m2t, x, canvas)))


@cache
def tensor_fragments():
    """Compile only deterministic fixed-shape hook preparation and scatter.

    CPU calls use the same tensor functions without requiring a C++ compiler;
    serving CUDA calls are fullgraph compiled. No sampler/RNG call is captured.
    """
    import torch

    def dispatch(function):
        compiled = torch.compile(function, dynamic=True, fullgraph=True)

        def call(first, *args):
            return (compiled if first.is_cuda else function)(first, *args)

        return call

    return tuple(dispatch(fn) for fn in (_policy_inputs, _policy_merge, _native_scatter))


def instrument_step(original):
    """Keep native proposals, candidate masks, anti-loop draws and history.

    The subclass hook runs after native anti-loop resampling and before history
    records/scatter. The upstream class and its source files are never changed.
    """
    source = textwrap.dedent(inspect.getsource(original))
    tree = ast.parse(source)
    function = tree.body[0]
    if not isinstance(function, ast.FunctionDef):
        raise RuntimeError("Unexpected LLaDA step source")
    function.decorator_list = []
    body, count, scatters = [], 0, 0
    for statement in function.body:
        if (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Subscript)
            and isinstance(statement.targets[0].value, ast.Name)
            and statement.targets[0].value.id == "curr_input_ids"
            and isinstance(statement.targets[0].slice, ast.Name)
            and statement.targets[0].slice.id in {"mask_transfer_index", "edit_transfer_index"}
        ):
            if scatters == 0:
                body.extend(
                    ast.parse(
                        "_dlm_native_scatter(curr_input_ids, mask_transfer_index, edit_transfer_index, x, e_x)"
                    ).body
                )
            scatters += 1
            continue
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "transfer_positions" for target in statement.targets
        ):
            body.extend(
                ast.parse(
                    "x, e_x = self._dlm_filter_step(i, curr_input_ids, curr_logits, "
                    "mask_index, x, e_x, mask_transfer_index, edit_transfer_index)"
                ).body
            )
            count += 1
        body.append(statement)
    if (count, scatters) != (1, 2):
        raise RuntimeError("LLaDA native step no longer has the pinned hook/scatter boundaries")
    function.body = body
    ast.fix_missing_locations(tree)
    namespace = dict(original.__globals__)
    # The original mega-kernel updates tokens/history before returning, so it
    # cannot surround a Python grammar hook. Reuse its native transfer-mask
    # kernel in the explicit path; do not change the upstream module/global.
    if namespace.get("_DECODE_BACKEND") == "fused":
        namespace["_DECODE_BACKEND"] = "triton"
    namespace["_dlm_native_scatter"] = tensor_fragments()[2]
    exec(compile(tree, "<xgrammar-llada-semantic-local>", "exec"), namespace)
    result = namespace[function.name]
    result._dlm_sampler_execution = {
        "native_function_sha256": None,
        "source_admission": "AST hook boundaries and native API; no digest",
        "transfer_masks": "native Triton"
        if namespace.get("_DECODE_BACKEND") == "triton"
        else "native Python",
        "tensor_fragments": "fullgraph CUDA policy inputs, proposal merge and scatter",
        "full_step_fused": False,
        "rng_execution": "native sampling and anti-loop outside compiled fragments",
        "full_step_fusion_boundary": "native mega-kernel scatters and records history before Python hook",
    }
    return result
