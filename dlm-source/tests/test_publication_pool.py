"""CUDA ownership regression: a live capsule pins its device buffer."""

import gc

import numpy as np
import torch

from integration.native_loader import stack_bridge as load_bridge

stack_bridge = load_bridge()


def test_capsule_and_gpu_completion_control_buffer_reuse():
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
    first = pool.publish(layout)
    first_address = first.info["device_address"]
    capsule = first.capsule
    assert not first.info["pool_hit"]
    del first
    gc.collect()
    torch.cuda.synchronize()
    second = pool.publish(layout)
    assert second.info["device_address"] != first_address
    assert not second.info["pool_hit"]
    del capsule
    gc.collect()
    torch.cuda.synchronize()
    third = pool.publish(layout)
    assert third.info["pool_hit"] and third.info["device_address"] == first_address
    # Other publications remain valid when the pool owner is discarded.
    del pool
    gc.collect()
    assert second.capsule is not None and third.capsule is not None
    del second, third
    gc.collect()
    torch.cuda.synchronize()
