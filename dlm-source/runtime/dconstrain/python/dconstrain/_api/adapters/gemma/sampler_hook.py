"""Keep vLLM's native sampler source, inserting only the authorized policy.

The two AST insertions run in eager mode. Native temperature, Gumbel candidates,
entropy, RNG draw order, renoising, argmax stability, termination and soft
self-conditioning calculations remain the original statements.
"""

import ast
import hashlib
import inspect
import textwrap

NATIVE_SAMPLER_SHA256 = (
    "01230adb501dfcea1e46cefc082cd19d3e5dc606ce7a4b152c5ace58fbe0e6c5"
)


def instrument(original, filter_tokens, finalize, *, filename="<native-max-commit>"):
    original = inspect.unwrap(original)
    installed_source = inspect.getsource(original)
    source = textwrap.dedent(installed_source)
    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != NATIVE_SAMPLER_SHA256:
        raise RuntimeError(
            "Unrecognized vLLM native sampler source; use the pinned 0.28.0+cu129 wheel"
        )
    tree = ast.parse(source)
    func = tree.body[0]
    if not isinstance(func, ast.FunctionDef):
        raise RuntimeError("Unexpected native sampler source")
    func.decorator_list = []
    filter_count = final_count = cast_count = 0
    body = []
    for statement in func.body:
        # Inductor's indexed store casts BF16 soft embeddings to the FP32
        # destination. Eager index_put requires that same cast explicitly.
        if isinstance(statement, ast.Assign) and any(
            isinstance(t, ast.Subscript)
            and isinstance(t.value, ast.Name)
            and t.value.id == "sc_embeds"
            for t in statement.targets
        ):
            statement.value = ast.Call(
                func=ast.Attribute(value=statement.value, attr="to", ctx=ast.Load()),
                args=[
                    ast.Attribute(
                        value=ast.Name(id="sc_embeds", ctx=ast.Load()),
                        attr="dtype",
                        ctx=ast.Load(),
                    )
                ],
                keywords=[],
            )
            cast_count += 1
        # Before native convergence copies argmax into the canvas, repair only
        # newly converged outputs. Native history/confidence are already fixed.
        if isinstance(statement, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "newly_converged"
            for t in statement.targets
        ):
            body.extend(
                ast.parse(
                    "_maxcommit_finalize(argmax_canvas, decode_slots, "
                    "converged & is_denoise, probs, token_entropy, stable, "
                    "step_after, max_denoising_steps, confidence_threshold, log_probs)"
                ).body
            )
            final_count += 1
        body.append(statement)
        if (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Call)
            and isinstance(statement.value.func, ast.Attribute)
            and isinstance(statement.value.func.value, ast.Name)
            and statement.value.func.value.id == "eb_mask"
            and statement.value.func.attr == "scatter_"
        ):
            body.extend(
                ast.parse(
                    "new_tokens, eb_mask = _maxcommit_filter("
                    "new_tokens, eb_mask, probs, token_entropy, decode_slots, is_encoder_phase, log_probs)"
                ).body
            )
            filter_count += 1
    if (filter_count, final_count, cast_count) != (1, 1, 1):
        raise RuntimeError(
            f"Native sampler API changed: hooks {(filter_count, final_count, cast_count)}"
        )
    func.body = body
    ast.fix_missing_locations(tree)
    namespace = dict(original.__globals__)
    namespace.update(_maxcommit_filter=filter_tokens, _maxcommit_finalize=finalize)
    exec(compile(tree, filename, "exec"), namespace)
    return namespace[func.name], dict(
        native_function_sha256=digest,
        installed_source_sha256=hashlib.sha256(installed_source.encode()).hexdigest(),
        retention_hooks=filter_count,
        terminal_hooks=final_count,
        eager_store_dtype_conversions=cast_count,
        sampler_execution="native-source eager with two policy hooks",
    )
