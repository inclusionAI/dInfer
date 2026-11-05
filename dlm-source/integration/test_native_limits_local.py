"""Small raw RTN verifies the expanded budget ABI without large allocation."""

import json
import os
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def raw_literal_a():
    data = bytearray(b"NSRAW001")

    def u(*values):
        data.extend(struct.pack("<" + "I" * len(values), *values))

    u(0, 2, 0)  # root, nodes, choice specs
    u(0, 0, 0, 0, 1, 97, 1, 1)
    data.extend(struct.pack("<i", 0))
    u(1, 0, 0, 0, 0)
    return bytes(data)


def main():
    if sys.platform != "darwin":
        raise SystemExit("This gate uses the explicitly built local Darwin library.")
    os.environ["NS_NATIVE_LIBRARY"] = str(ROOT / "stack/stack_compiler/native_v3/libstack_native.so")
    sys.path.insert(0, str(ROOT / "stack"))
    from stack_compiler.native_v3.native_api import CachedHead, NativeError, Program, Vocabulary

    program = Program(raw_literal_a(), raw=True)
    vocabulary = Vocabulary([bytes([b]) for b in range(256)] + [None])
    tokens = program.prepare_tokens(vocabulary)
    records = []
    for cap in [100_000, 2_000_001, 8_000_000]:
        head = CachedHead(
            program, tokens, vocabulary, horizon=2, final=False, state_cap=cap, edge_cap=80_000_000
        )
        request = head.session()
        end = request.token_target(vocabulary, request.start, 97)
        assert end and request.token_target(vocabulary, end, 256) == end
        assert request.token_target(vocabulary, request.start, 98) == 0
        record = dict(cap=cap, head=head.stats(), request=request.head_stats())
        assert record["head"]["configuration_count"] == 3
        assert record["head"]["window_states"] == 2 and record["head"]["window_edges"] == 2
        assert record["request"]["private_states"] == 0
        records.append(record)
    for cap in [1, 8_000_001]:
        try:
            program.session(cap=cap, tokens=tokens)
        except NativeError:
            pass
        else:
            raise AssertionError("native session accepted invalid capacity")
    for cap in [1, 8_000_001]:
        try:
            CachedHead(program, tokens, vocabulary, horizon=2, state_cap=cap)
        except ValueError:
            pass
        else:
            raise AssertionError("Python cached-head accepted invalid capacity")
    out = dict(
        passed=True,
        records=records,
        scope="Darwin build; capacity admission, exact literal/PAD/reject behavior and private-state isolation; not a large-graph or Linux/GPU gate",
    )
    (ROOT / "evidence/NATIVE_LIMITS_LOCAL.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
