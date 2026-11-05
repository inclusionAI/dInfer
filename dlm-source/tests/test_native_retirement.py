import gc
import importlib.util
import threading
import types
import unittest
import weakref
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "integration/native_retirement.py"
spec = importlib.util.spec_from_file_location("retire_test", p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class RetirementTest(unittest.TestCase):
    def test_owner_is_not_resurrected_and_each_handle_is_deleted_once(self):
        pool = m.NativeReclaimer(2)
        started = threading.Event()
        release = threading.Event()
        done = []

        def delete(handle):
            started.set()
            self.assertTrue(release.wait(5))
            done.append(handle)

        class Handle:
            def __init__(self, handle):
                self.handle = handle

            def stats(self):
                return {"configuration_count": 50}

        api = types.SimpleNamespace(LIB=types.SimpleNamespace())
        for name, symbol in [
            ("Session", "ns_session_delete"),
            ("Window", "ns_window_delete"),
            ("CachedHead", "ns_head_delete"),
            ("TokenProgram", "ns_token_delete"),
            ("Program", "ns_program_delete"),
        ]:
            setattr(api, name, type(name, (Handle,), {}))
            setattr(api.LIB, symbol, delete)
        m.install(api, pool)
        obj = api.Session(41)
        ref = weakref.ref(obj)
        del obj
        gc.collect()
        self.assertTrue(started.wait(5))
        self.assertIsNone(ref())
        self.assertEqual(done, [])
        release.set()
        pool.drain()
        self.assertEqual(done, [41])
        self.assertEqual(pool.stats()["completed"], 1)
        pool.close()

    def test_full_queue_uses_accounted_foreground_fallback(self):
        pool = m.NativeReclaimer(1)
        started = threading.Event()
        release = threading.Event()
        done = []

        def slow(handle):
            started.set()
            self.assertTrue(release.wait(5))
            done.append(handle)

        pool.retire(slow, 1, "large")
        self.assertTrue(started.wait(5))
        pool.retire(lambda h: done.append(h), 2, "inline")
        self.assertEqual(done, [2])
        self.assertEqual(pool.stats()["high_water"], 1)
        release.set()
        pool.close()
        self.assertEqual(done, [2, 1])
        self.assertEqual(pool.stats()["inline"], 1)

    def test_nested_worker_retirement_cannot_deadlock(self):
        pool = m.NativeReclaimer(1)
        done = []

        def parent(h):
            pool.retire(lambda x: done.append(x), h + 1, "nested")
            done.append(h)

        pool.retire(parent, 10, "outer")
        pool.close()
        self.assertEqual(done, [11, 10])
        self.assertEqual(pool.stats()["completed"], 2)

    def test_shutdown_fallback_and_failure_are_observable(self):
        pool = m.NativeReclaimer(1)
        pool.close()
        done = []
        pool.retire(lambda h: done.append(h), 7, "late")
        self.assertEqual(done, [7])

        def fail(h):
            raise ValueError("injected delete failure")

        pool.retire(fail, 8, "bad")
        with self.assertRaisesRegex(RuntimeError, "retirement failed"):
            pool.drain()


if __name__ == "__main__":
    unittest.main()
