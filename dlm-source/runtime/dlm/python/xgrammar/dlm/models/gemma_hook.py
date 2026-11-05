"""Keep vLLM's native sampler source, inserting only the public XGrammar policy.

The two public hooks and original random draws run in eager mode. Deterministic
tensor regions between them are compiled independently. Native Gumbel candidates,
entropy, RNG draw order, renoising, argmax stability, termination and soft
self-conditioning calculations remain the original statements.
"""

import ast
import inspect
import linecache
import textwrap

NATIVE_SAMPLER_SHA256 = "01230adb501dfcea1e46cefc082cd19d3e5dc606ce7a4b152c5ace58fbe0e6c5"


def _names(statements, context):
    return {
        node.id
        for statement in statements
        for node in ast.walk(statement)
        if isinstance(node, ast.Name) and isinstance(node.ctx, context)
    }


def _partition(function):
    """Extract deterministic regions without moving either native RNG call.

    Compiler RNG lowering uses a different generator stream, even with a fixed
    seed. The complete original draw statements therefore remain outside every
    compiled function. Both public Python hooks are also explicit boundaries.
    """
    original_body = function.body
    locals_ = _names(original_body, ast.Store) | {argument.arg for argument in function.args.args}
    definitions, calls, pending, descriptions = [], [], [], []

    def flush(end):
        if not pending:
            return
        # A single torch.where already launches one kernel. Leave that small
        # native accept/renoise merge alone instead of dispatching a compiler.
        if len(pending) == 1 and isinstance(pending[0], ast.Assign):
            calls.extend(pending)
            pending.clear()
            return
        assigned = _names(pending, ast.Store)
        inputs = sorted((_names(pending, ast.Load) - assigned) & locals_)
        outputs = sorted(assigned & _names(original_body[end:], ast.Load))
        name = f"_dlm_tensor_region_{len(definitions)}"
        region = ast.FunctionDef(
            name=name,
            args=ast.arguments(
                posonlyargs=[],
                args=[ast.arg(arg=n) for n in inputs],
                kwonlyargs=[],
                kw_defaults=[],
                defaults=[],
            ),
            body=[
                *pending,
                ast.Return(ast.Tuple(elts=[ast.Name(id=n, ctx=ast.Load()) for n in outputs], ctx=ast.Load())),
            ],
            decorator_list=[],
        )
        definitions.append(region)
        call = ast.Call(
            func=ast.Name(id=name, ctx=ast.Load()),
            args=[ast.Name(id=n, ctx=ast.Load()) for n in inputs],
            keywords=[],
        )
        calls.append(
            ast.Assign(
                targets=[ast.Tuple(elts=[ast.Name(id=n, ctx=ast.Store()) for n in outputs], ctx=ast.Store())],
                value=call,
            )
            if outputs
            else ast.Expr(value=call)
        )
        descriptions.append(dict(name=name, inputs=inputs, outputs=outputs))
        pending.clear()

    for index, statement in enumerate(original_body):
        call_names = {
            node.func.id if isinstance(node.func, ast.Name) else node.func.attr
            for node in ast.walk(statement)
            if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute))
        }
        boundary = bool(call_names & {"rand_like", "randint", "_dlm_filter", "_dlm_finalize"})
        if boundary or isinstance(statement, ast.Return):
            flush(index)
            calls.append(statement)
        elif not (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
            and isinstance(statement.value.value, str)
        ):
            pending.append(statement)
    flush(len(original_body))
    function.body = calls
    return definitions, descriptions


def instrument(
    original,
    filter_tokens,
    finalize,
    *,
    filename="<xgrammar-gemma-semantic-local>",
    compile_region=None,
    expose_native_proposals=False,
):
    original = inspect.unwrap(original)
    installed_source = inspect.getsource(original)
    source = textwrap.dedent(installed_source)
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
            isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == "sc_embeds"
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
            isinstance(t, ast.Name) and t.id == "newly_converged" for t in statement.targets
        ):
            body.extend(
                ast.parse(
                    "_dlm_finalize(argmax_canvas, decode_slots, "
                    "converged & is_denoise, probs, token_entropy, stable, "
                    "step_after, max_denoising_steps, confidence_threshold, log_probs)"
                ).body
            )
            final_count += 1
        body.append(statement)
        # Observe the full native accept/renoise action tape only after the
        # original random_tokens draw. Keep noncandidate renoising untouched.
        if isinstance(statement, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "denoise_canvas" for target in statement.targets
        ):
            extra = ", new_tokens, random_tokens" if expose_native_proposals else ""
            body.extend(
                ast.parse(
                    "denoise_canvas = _dlm_filter(denoise_canvas, eb_mask, log_probs, "
                    "decode_slots, is_encoder_phase, valid_canvas_len" + extra + ")"
                ).body
            )
            filter_count += 1
    if (filter_count, final_count, cast_count) != (1, 1, 1):
        raise RuntimeError(f"Native sampler API changed: hooks {(filter_count, final_count, cast_count)}")
    func.body = body
    definitions, regions = _partition(func)
    tree.body = [*definitions, func]
    ast.fix_missing_locations(tree)
    # Register real generated source so Dynamo can inspect/cache the segments.
    generated = ast.unparse(tree) + "\n"
    linecache.cache[filename] = (len(generated), None, generated.splitlines(True), filename)
    namespace = dict(original.__globals__)
    namespace.update(_dlm_filter=filter_tokens, _dlm_finalize=finalize)
    exec(compile(generated, filename, "exec"), namespace)
    if compile_region is None:
        import torch

        def compile_region(fn):
            return torch.compile(fn, dynamic=True, fullgraph=True)

    for region in regions:
        name = region["name"]
        namespace[name] = compile_region(namespace[name])
    return namespace[func.name], dict(
        native_function_sha256=None,
        source_admission="AST hook boundaries and native API; no digest",
        native_tape_hooks=filter_count,
        terminal_hooks=final_count,
        eager_store_dtype_conversions=cast_count,
        sampler_execution="native-source deterministic compiled regions; eager RNG and public hooks",
        compiled_tensor_regions=regions,
        rng_execution="original rand_like then randint outside torch.compile",
        fullgraph=True,
        guide_source="native denoise_canvas after original random_tokens draw",
    )
