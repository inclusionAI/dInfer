import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import llada_runtime


class CaptureTest(unittest.TestCase):
    def test_exact_result_retirement_dedup_and_request_isolation(self):
        state = {"canvas": 0}

        class Ticket:
            _service = object()
            _slot = 0
            _request_identity = 7
            _generation = 1
            reads = 0
            retired = False

            def poll(self):
                self.reads += 1
                return dict(
                    request_identity=7,
                    generation=1,
                    worker_nanoseconds=100,
                    topology_nanoseconds=30,
                    executor_nanoseconds=20,
                    classifier_nanoseconds=40,
                    pack_nanoseconds=10,
                )

            def topology_result(self):
                return sentinel

        ticket = Ticket()
        sentinel = object()
        dma = SimpleNamespace(_ticket=ticket)
        publication = SimpleNamespace(ticket=dma, key=(0, 19, False))

        class Session:
            def stage_native_planner_block(self):
                return publication

        class Runtime:
            def retire(self, value):
                value._ticket.retired = True

        packed = ModuleType("dconstrain._core.native.packed_rows")
        packed.PlannerTicket = Ticket
        packed.NativePlannerRuntime = Runtime
        session = SimpleNamespace(
            ParametricKimiBlockSession=Session, create_native_planner_runtime=lambda: sentinel
        )
        llada = ModuleType("dconstrain._core.models.llada")
        llada.parametric_session = session
        instrumentation = SimpleNamespace(ACTIVE=state, PENDING=None)
        with (
            patch.dict(
                sys.modules,
                {
                    "dconstrain._core.native.packed_rows": packed,
                    "dconstrain._core.models.llada": llada,
                    "llada_runtime.instrumentation": instrumentation,
                },
            ),
            patch.object(llada_runtime, "instrumentation", instrumentation, create=True),
        ):
            path = Path(__file__).resolve().parents[1] / "integration/canvas_overhead_capture.py"
            spec = importlib.util.spec_from_file_location("capture", path)
            capture = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(capture)
            capture.install()
            self.assertIs(Session().stage_native_planner_block(), publication)
            self.assertIs(ticket.topology_result(), sentinel)
            Runtime().retire(dma)
            self.assertTrue(ticket.retired)
            self.assertEqual(ticket.reads, 1)
            self.assertEqual(len(state["default_canvas_native"]), 1)
            self.assertEqual(state["default_canvas_native"][0]["horizon"], 19)
            self.assertIs(session.create_native_planner_runtime(), sentinel)
            self.assertEqual(len(state["default_planner_setup"]), 1)
            instrumentation.ACTIVE = {"canvas": 0}
            Runtime().retire(dma)
            self.assertNotIn("default_canvas_native", instrumentation.ACTIVE)
            instrumentation.ACTIVE = None
            self.assertIs(ticket.topology_result(), sentinel)

    def test_retirement_alone_collects_a_ready_worker(self):
        # Exercise the graph path which never imports Python topology.
        from types import SimpleNamespace

        path = Path(__file__).resolve().parents[1] / "integration/canvas_overhead_capture.py"
        spec = importlib.util.spec_from_file_location("capture2", path)
        capture = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(capture)
        ticket = SimpleNamespace(
            _service=object(),
            _slot=0,
            _request_identity=2,
            _generation=3,
            poll=lambda: dict(request_identity=2, generation=3, worker_nanoseconds=200),
        )
        key = capture.ticket_key(ticket)
        state = {
            "canvas": 2,
            "_default_canvas_tickets": {key: dict(revision=2, horizon=32, final=False, canvas=2)},
        }
        instrumentation = SimpleNamespace(ACTIVE=state, PENDING=None)
        with patch.object(llada_runtime, "instrumentation", instrumentation, create=True):
            capture.record(ticket)
            capture.record(ticket)
        self.assertEqual(len(state["default_canvas_native"]), 1)
        self.assertEqual(state["default_canvas_native"][0]["worker_nanoseconds"], 200)


if __name__ == "__main__":
    unittest.main()
