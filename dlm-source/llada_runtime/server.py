"""Pinned LLaDA2.2 service using the checked runtime contract."""

import fcntl
import hashlib
import os
import socket
import time
from pathlib import Path

from integration.configuration import ROOT as PACKAGE_ROOT
from integration.configuration import runtime_contract
from integration.source_tree import activate, loaded_origins
from llada_runtime.worker_contract import birth, gpu, validate_resource, write


def _bootstrap():
    # Multiprocessing imports this module in TP children. Activate the declared
    # XGrammar/SGLang sources before child targets can import their adapters.
    plan, choice = runtime_contract()
    activate(deployment=plan["identity"]["deployment"], xgrammar=True)
    from llada_runtime.failure_trace import install as install_failure_trace

    install_failure_trace()
    output = Path(os.environ["DCONSTRAIN_RUN_DIR"]) / "results"
    output.mkdir(parents=True, exist_ok=True)
    (output / "requests").mkdir(exist_ok=True)
    return plan, choice, output


PLAN, CHOICE, OUT = _bootstrap()
DEPLOYMENT = PLAN["identity"]["deployment"]


def install():
    from integration.canvas_overhead_capture import install as install_canvas_capture

    install_canvas_capture()
    from integration.stack_integration import install as stack_install

    stack_install()
    if os.environ.get("DCONSTRAIN_FREEZE_STARTUP_GC", "1") == "1":
        from llada_runtime.serving_heap import install as install_serving_heap

        install_serving_heap(OUT)
    if os.environ.get("DCONSTRAIN_STALL_GC_AUDIT") == "1":
        from llada_runtime.runtime_stall_audit import install as install_stall_audit

        install_stall_audit(OUT)
    if os.environ.get("DCONSTRAIN_ENGINEERING_METRICS") == "1":
        from llada_runtime.engineering_metrics import install as engineering_install

        engineering_install(OUT)
    from llada_runtime.instrumentation import install as measurement_install

    measurement_install(OUT)
    from llada_runtime.pipeline import install as optimization_install

    optimization_install()


def scheduler(*args, **kwargs):
    install()
    from sglang.srt.managers.scheduler import run_scheduler_process

    return run_scheduler_process(*args, **kwargs)


def main():
    validate_resource()
    assert not gpu()["applications"].strip()
    fd = os.open(
        str(PACKAGE_ROOT / "runs" / ("supervisor-" + (DEPLOYMENT.get("namespace") or "local") + ".lock")),
        os.O_RDWR | os.O_CREAT,
        0o600,
    )
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    from dconstrain._api.adapters.llada.config import LLaDAConfig, algorithm_settings, build_server_argv
    from dconstrain._api.adapters.llada.server import configure_environment

    model = DEPLOYMENT["checkpoint"]
    sock = socket.socket()
    sock.bind(("127.0.0.1", int(os.environ.get("DCONSTRAIN_HTTP_PORT", "0"))))
    port = sock.getsockname()[1]
    sock.close()
    threads = int(os.environ.get("DCONSTRAIN_COMPILE_THREADS", "1"))
    planner_threads = int(os.environ.get("DCONSTRAIN_PLANNER_THREADS", str(threads)))
    config = LLaDAConfig(
        model_path=model,
        policy="map",
        property_order=CHOICE.property_order,
        max_nesting_depth=4,
        max_generic_nesting_depth=4,
        tp_size=4,
        compile_workers=threads,
        port=port,
        memory_fraction=0.8,
    )
    configure_environment(config)
    os.environ.update(
        FA_DECODE_COOPERATIVE_BETA_JIT="0",
        FA_DECODE_COOPERATIVE_BETA_JIT_REQUIRED="0",
        FA_DECODE_PLANNER_CPU_THREADS=str(planner_threads),
    )
    install()
    from dconstrain._core.native import local_effect

    cold_library = Path(local_effect._native_module.__file__).resolve()
    assert cold_library == Path(os.environ["FA_DECODE_LOCAL_EFFECT_EXTENSION"]).resolve(), (
        "cold compiler library override was not loaded"
    )
    write(
        OUT / "COLD_LIBRARY.json",
        dict(path=str(cold_library), sha256=hashlib.sha256(cold_library.read_bytes()).hexdigest()),
    )
    from sglang.srt.entrypoints.http_server import launch_server
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    cfg = OUT / "algorithm.json"
    policy = algorithm_settings("map")
    if os.environ.get("DCONSTRAIN_LLADA_CERTIFIED_INDEL") == "1":
        policy.update(allow_delete=True, allow_insert=True, constrain_delete=True, constrain_insert=True)
    write(cfg, policy)
    argv = build_server_argv(config, cfg) + [
        "--attention-backend",
        "flashinfer",
        "--moe-runner-backend",
        "triton",
        "--disable-radix-cache",
        "--cuda-graph-max-bs",
        "1",
        "--disable-custom-all-reduce",
    ]
    import dconstrain.strategy_runtime as shared_runtime

    runtime_path = Path(shared_runtime.__file__).resolve()
    write(OUT / "IMPORT_ORIGINS.json", loaded_origins())
    write(OUT / "RUNTIME_IDENTITY.json", PLAN["identity"])
    args = prepare_server_args(argv)
    write(
        OUT / "SERVER.json",
        dict(
            pid=os.getpid(),
            birth=birth(os.getpid()),
            port=port,
            solver="shortrow native FP32 default; persistent FP32/FP64 retained as reference and guarded fallback",
            model="LLaDA2.2",
            compile_threads=threads,
            planner_threads=planner_threads,
            checkpoint_uri=DEPLOYMENT["checkpoint"],
            checkpoint=model,
            argv=argv,
            shared_runtime=dict(
                path=str(runtime_path),
                sha256=hashlib.sha256(runtime_path.read_bytes()).hexdigest(),
                preserve_capture_cache=os.environ.get("DCONSTRAIN_GRAPH_CAPTURE_PRESERVE_CACHE", "1"),
            ),
            at=time.time(),
        ),
    )
    try:
        launch_server(args, run_scheduler_process_func=scheduler)
    finally:
        os.close(fd)
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
