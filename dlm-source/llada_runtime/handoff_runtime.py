"""Immutable, stream-local terminal metadata prepared after model enqueue.

This does not cache a BLOCK, grammar state, receipt, lease or token payload.
The two constants mean legacy unchanged+done and incomplete grammar. All exact
terminal/owner checks must have succeeded before this tail may be copied.
"""

from collections import OrderedDict

import torch

TAILS = OrderedDict()
COUNTERS = dict(tail_allocations=0, tail_hits=0, terminal_packets=0)


def terminal_tail(device):
    device = torch.device(device)
    stream = torch.cuda.current_stream(device)
    key = (stream.device.index, stream.cuda_stream)
    value = TAILS.get(key)
    if value is None:
        value = torch.tensor([2, 0], dtype=torch.int64, device=device)
        TAILS[key] = value
        COUNTERS["tail_allocations"] += 1
        while len(TAILS) > 32:
            TAILS.popitem(last=False)
    else:
        TAILS.move_to_end(key)
        COUNTERS["tail_hits"] += 1
    return value
