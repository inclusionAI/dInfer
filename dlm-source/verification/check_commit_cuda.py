"""CPU-reference / CUDA policy, packet and CUDA Graph regression checks."""

import argparse
import json
import random
import sys
from pathlib import Path

import torch


def main():
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT))
    from integration.source_tree import activate

    activate()
    from dconstrain.runtime import commit as ref

    from integration.native_loader import load_extension

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    m = load_extension("dconstrain_commit_policy", args.library)
    rng = random.Random(0)
    device = "cuda:0"
    checks = 0
    for h in [1, 9, 32, 128]:
        for trial in range(8):
            kinds = [rng.randrange(3) for _ in range(h)]
            allowed = torch.ones(h, dtype=torch.bool, device=device)
            m.progress_delete(torch.tensor(kinds, device=device), allowed)
            assert allowed.tolist() == list(ref.progress_delete_mask(kinds))
            checks += 1
            tail = 3
            n = tail + h
            old = list(range(n))
            proposal = [rng.randrange(8) for _ in range(h)]
            selected = [p if rng.random() < 0.5 else p + 10 for p in proposal]
            positions = tuple(i for i in range(h) if kinds[i] in (1, 2) and rng.random() < 0.75)
            result = old.copy()
            after = [0] * tail + kinds
            record = [float(x) for x in old] + [0.0] * (7 + 3 * h)
            for i in positions:
                result[tail + i] = selected[i]
                after[tail + i] = 1
                record[n + 7 + 3 * i] = 3.0 if kinds[i] == 2 else 5.0
                record[n + 7 + 3 * i + 1] = selected[i]
                record[n + 7 + 3 * i + 2] = 0.8
            control = [trial % 2, 1 - trial % 2]
            status = 1 if trial != 6 else -1
            reason = 4 if trial == 5 else 0

            def a(x, d=torch.int64):
                return torch.tensor(x, dtype=d, device=device)

            current = a(old)
            kind = a([0] * tail + kinds)
            p = a(proposal)
            s = a(selected)
            packet = a([reason, len(positions), sum(k == 2 for k in after[tail:])])
            out = a(result)
            out_kind = a(after)
            holes = a([k == 2 for k in after[tail:]], torch.bool)
            rec = a(record, torch.float64)
            chosen = (
                ref.refresh_positions(positions, selected, proposal)
                if control[0] == 1 and status == 1 and reason == 0
                else positions
            )
            m.llada_refresh(
                current,
                kind,
                p,
                s,
                a([status], torch.int32),
                packet,
                out,
                out_kind,
                holes,
                rec,
                2,
                a(control),
            )
            expected = old.copy()
            expected_kind = [0] * tail + kinds
            for i in chosen:
                expected[tail + i] = selected[i]
                expected_kind[tail + i] = 1
            assert out.tolist() == expected, (h, trial)
            assert out_kind.tolist() == expected_kind
            assert packet.tolist() == [reason, len(chosen), sum(k == 2 for k in expected_kind[tail:])]
            assert current.tolist() == old and kind.tolist() == [0] * tail + kinds
            # Confidence and selected action lanes remain the original numerical result.
            actual = rec.tolist()
            assert all(
                actual[n + 7 + 3 * i + 1 : n + 7 + 3 * i + 3] == record[n + 7 + 3 * i + 1 : n + 7 + 3 * i + 3]
                for i in range(h)
            )
            checks += 1
    # CUDA Graph replay: policies reuse caller storage, including changed contents.
    k = a([2, 2, 1, 2])
    allowed = a([True] * 4, torch.bool)
    g = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(g, stream=stream):
        m.progress_delete(k, allowed)
    torch.cuda.current_stream().wait_stream(stream)
    for values in [[2, 2, 2, 2], [1, 2, 1, 2], [0, 2, 1, 1]]:
        k.copy_(a(values))
        allowed.fill_(True)
        g.replay()
        assert allowed.tolist() == list(ref.progress_delete_mask(values))
        checks += 1
    # Call-index-only corrections do not invalidate field-value proposals.
    for sel, prop, ids, expected in [
        ([25, 15, 99, 8], [25, 16, 99, 8], (25, 15, 99), (0, 1, 2, 3)),
        ([25, 15, 99, 8], [25, 16, 99, 9], (25, 15, 99), (1, 3)),
        ([25, 15, 98, 8], [25, 16, 98, 8], (25, 15, 99), (1,)),
        ([15, 99, 8, 8], [16, 99, 8, 8], (25, 15, 99), (0,)),
    ]:
        h = len(sel)
        n = h
        old = [100] * h
        record = [100.0] * h + [0.0] * (7 + 3 * h)
        for i, t in enumerate(sel):
            record[n + 7 + 3 * i : n + 7 + 3 * i + 3] = [3.0, float(t), 0.9]
        current = a(old)
        kind = a([2] * h)
        out = a(sel)
        outkind = a([1] * h)
        holes = a([False] * h, torch.bool)
        packet = a([0, h, 0])
        rec = a(record, torch.float64)
        m.llada_refresh(
            current,
            kind,
            a(prop),
            a(sel),
            a([1], torch.int32),
            packet,
            out,
            outkind,
            holes,
            rec,
            2,
            a([1, 0]),
            *ids,
        )
        assert out.tolist() == [sel[i] if i in expected else 100 for i in range(h)]
        assert packet.tolist() == [0, len(expected), h - len(expected)]
        ignored = tuple(i for i in range(1, h - 1) if tuple(sel[i - 1 : i + 2]) == ids)
        assert ref.refresh_positions(tuple(range(h)), sel, prop, ignored_positions=ignored) == expected
        checks += 1
    # A physical canvas gets one effective deferral. Neither ignored protocol
    # changes nor unpublished/forced rounds consume its budget.
    budget = torch.ones(1, dtype=torch.int32, device=device)
    for trial, (control_value, reason, proposed, expected_budget, expected_output) in enumerate(
        [
            (0, 0, [0, 1, 2], 1, [10, 1, 2]),
            (1, 4, [0, 1, 2], 1, [10, 1, 2]),
            (1, 0, [0, 0, 0], 1, [10, 1, 2]),
            (1, 0, [0, 1, 2], 0, [10, 100, 100]),
            (1, 0, [0, 1, 2], 0, [10, 1, 2]),
        ]
    ):
        n = h = 3
        current = a([100] * h)
        kinds = a([2] * h)
        selected = a([10, 1, 2])
        output = selected.clone()
        output_kinds = a([1] * h)
        holes = a([False] * h, torch.bool)
        packet = a([reason, h, 0])
        record = a([100.0] * h + [0.0] * 7 + [3.0, 10.0, 0.9, 3.0, 1.0, 0.8, 3.0, 2.0, 0.7], torch.float64)
        m.llada_refresh(
            current,
            kinds,
            a(proposed),
            selected,
            a([1], torch.int32),
            packet,
            output,
            output_kinds,
            holes,
            record,
            2,
            a([control_value, 0]),
            refresh_budget=budget,
        )
        assert budget.item() == expected_budget, trial
        assert output.tolist() == expected_output, trial
        assert selected.tolist() == [10, 1, 2] and current.tolist() == [100] * h
        checks += 1

    # The grammar-selected key has tiny *model* probability and was not in
    # the ordinary transfer. Stage it as editable context; postpone its value.
    for control_value, slot_kind in [(1, 2), (0, 2), (1, 0)]:
        current = a([100, 100])
        kinds = a([slot_kind, 2])
        selected = a([10, 1])
        output = a([100, 1])
        output_kinds = a([slot_kind, 1])
        holes = a([slot_kind == 2, False], torch.bool)
        packet = a([0, 1, int(slot_kind == 2)])
        record = a([100.0, 100.0] + [0.0] * 7 + [0.0, 10.0, 7.5e-5, 3.0, 1.0, 0.99], torch.float64)
        original_confidence = record[[11, 14]].clone()
        budget = a([1], torch.int32)
        m.llada_refresh(
            current,
            kinds,
            a([0, 1]),
            selected,
            a([1], torch.int32),
            packet,
            output,
            output_kinds,
            holes,
            record,
            2,
            a([control_value, 0]),
            refresh_budget=budget,
            stage_mask_corrections=True,
        )
        stages = control_value == 1 and slot_kind == 2
        assert output.tolist() == ([10, 100] if stages else [100, 1])
        assert record[[11, 14]].tolist() == original_confidence.tolist()
        assert budget.item() == (0 if stages else 1)
        assert current.tolist() == [100, 100] and selected.tolist() == [10, 1]
        checks += 1

    args.output.write_text(
        json.dumps(dict(passed=True, checks=checks, seed=0, torch=torch.__version__)) + "\n"
    )
    print("passed", checks)


if __name__ == "__main__":
    main()
