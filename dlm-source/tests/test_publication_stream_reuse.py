"""Use the public v13 bridge ABI on another CPU thread and a delayed CUDA stream."""

import ctypes as C
import gc
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from integration.native_loader import stack_bridge as load_bridge

stack_bridge = load_bridge()


class Bridge(C.Structure):
    _fields_ = [
        ("abi", C.c_uint32),
        ("context", C.c_void_p),
        ("wait", C.c_void_p),
        ("record", C.c_void_p),
        ("abort", C.c_void_p),
        ("sampling", C.c_void_p),
        ("weighted", C.c_void_p),
    ]


get_pointer = C.pythonapi.PyCapsule_GetPointer
get_pointer.argtypes = [C.py_object, C.c_char_p]
get_pointer.restype = C.c_void_p
wait_type = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p)
record_type = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_size_t)


def consume(publication):
    torch.cuda.set_device(0)
    stream = torch.cuda.Stream()
    cap = publication.capsule
    bridge = Bridge.from_address(get_pointer(cap, b"dconstrain._core.planner_dma_boolean_bridge.v13"))
    assert bridge.abi == 13
    view = (C.c_uint64 * 128)()
    assert wait_type(bridge.wait)(bridge.context, stream.cuda_stream, C.addressof(view), None) == 5
    with torch.cuda.stream(stream):
        torch.cuda._sleep(100_000_000)
    assert record_type(bridge.record)(bridge.context, stream.cuda_stream) == 5
    return stream


def test_cross_thread_consumer_blocks_reuse_until_its_cuda_event():
    pool = stack_bridge.PublicationPool(0)
    layout = stack_bridge.pack(
        np.array([[0, 0, 1], [1, 0, 1]], dtype="uint32"),
        np.array([1], dtype="uint32"),
        np.array([0], dtype="int64"),
        np.array([0], dtype="int64"),
        1,
        2,
        4,
        2,
    )
    with ThreadPoolExecutor(max_workers=1) as worker:
        for iteration in range(12):
            first = pool.publish(layout)
            address = first.info["device_address"]
            future = worker.submit(consume, first)
            del first
            stream = future.result()
            del future
            assert not stream.query(), "GPU delay unexpectedly completed before the reuse check"
            second = pool.publish(layout)
            assert second.info["device_address"] != address, "reused a buffer still leased by GPU work"
            stream.synchronize()
            gc.collect()
            third = pool.publish(layout)
            assert third.info["device_address"] == address and third.info["pool_hit"]
            del second, third
            torch.cuda.synchronize()
