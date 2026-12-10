"""Local coverage of the Ray startup race, the hard deadline, and the no-autocluster address boundary.

Arguments: none. Real Popen and loopback sockets combined with an imitated Ray process identity; the Ray module itself is a stub.
Example: python -m unittest discover -s tests -p test_ray_isolation_boundaries.py -v
"""

import asyncio
import json
import os
import select
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from verify.delivery import patch_eval
from verify.resources import payload_module
guard = payload_module("ray_isolation.py")

PROBE = Path(guard.__file__)


@contextmanager
def listener_child():
    """Start a Python socket subprocess owned by this test, with stdin controlling when it listens."""
    code = (
        "import socket,sys\n"
        "s=socket.socket(); s.bind(('127.0.0.1',0))\n"
        "print(s.getsockname()[1],flush=True)\n"
        "sys.stdin.readline(); s.listen(); print('LISTEN',flush=True)\n"
        "sys.stdin.readline()\n"
    )
    with subprocess.Popen([sys.executable, "-u", "-c", code], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as child:
        try:
            if not select.select([child.stdout], [], [], 5)[0]:
                raise AssertionError("local socket child did not bind")
            yield child, int(child.stdout.readline())
        finally:
            if child.poll() is None:
                child.terminate()
            child.communicate(timeout=5)


def listen(child):
    """Tell only the subprocess owned by this test to enter its listening phase."""
    child.stdin.write("listen\n")
    child.stdin.flush()
    if not select.select([child.stdout], [], [], 5)[0]:
        raise AssertionError("local socket child did not listen")
    assert child.stdout.readline().strip() == "LISTEN"


class StartupBoundaryTest(unittest.TestCase):
    """The socket belongs to the subprocess; only the Ray process enumeration is replaced, no real Ray starts."""

    def setUp(self):
        """This group covers the Ray and socket stages only; the real controller process contract is covered by the launch regressions."""
        self.enterContext(patch.object(guard, "_controller_launch_running", return_value=True))

    def test_gcs_visible_before_bind_then_raylet_ready(self):
        """A missing process, a GCS that is not listening yet, and a missing raylet are all explicitly not-ready before ready is allowed."""
        with listener_child() as (child, port):
            address = f"127.0.0.1:{port}"
            processes = []
            with patch.object(guard, "_ray_processes", return_value=processes):
                self.assertEqual(guard.local_member(address, 0),
                                 {"ready": False, "reason": "gcs_process_missing"})
                processes.append((str(child.pid), ["gcs_server", f"--gcs_server_port={port}"]))
                self.assertIsNone(guard._owns_listener(str(child.pid), port))
                self.assertEqual(guard.local_member(address, 0),
                                 {"ready": False, "reason": "gcs_listener_missing"})
                listen(child)
                self.assertTrue(guard._owns_listener(str(child.pid), port))
                self.assertEqual(guard.local_member(address, 0),
                                 {"ready": False, "reason": "raylet_process_missing"})
                processes.append(("999999", ["raylet", f"--gcs-address={address}",
                                             "--node_id=owned-node",
                                             f"--python_worker_command={sys.executable} worker.py"]))
                self.assertEqual(guard.local_member(address, 0)["node_id"], "owned-node")

    def test_foreign_listener_and_multiple_gcs_are_not_startup_not_ready(self):
        """A listener owned by the subprocess rather than the declared GCS pid is rejected outright,
        and a missing GCS cannot excuse a stale listener."""
        with listener_child() as (child, port):
            listen(child)
            address = f"127.0.0.1:{port}"
            for processes in ([], [(str(os.getpid()), ["gcs_server", f"--gcs_server_port={port}"])]):
                with self.subTest(processes=processes), patch.object(guard, "_ray_processes", return_value=processes):
                    with self.assertRaisesRegex(RuntimeError, "not owned"):
                        guard.local_member(address, 0)
            processes = [(str(pid), ["gcs_server", f"--gcs_server_port={port}"])
                         for pid in (child.pid, os.getpid())]
            with patch.object(guard, "_ray_processes", return_value=processes):
                with self.assertRaisesRegex(RuntimeError, "Multiple GCS"):
                    guard.local_member(address, 0)
            with patch.object(guard.os, "readlink", side_effect=PermissionError("denied")):
                with self.assertRaises(PermissionError):
                    guard._owns_listener(str(child.pid), port)

    def test_foreign_raylet_and_proc_permission_errors_propagate(self):
        """A foreign GCS address and a /proc permission error must not be masked by retries."""
        with patch.object(guard, "_ray_processes", return_value=[
            ("123", ["raylet", "--gcs-address=127.0.0.2:12345"]),
        ]):
            with self.assertRaisesRegex(RuntimeError, "Foreign Raylet"):
                guard.local_member("127.0.0.1:12345", 0)
        with patch.object(Path, "iterdir", return_value=iter([Path("/proc/123")])), \
                patch.object(Path, "read_bytes", side_effect=PermissionError("denied")):
            with self.assertRaises(PermissionError):
                list(guard._ray_processes())


class AddressBoundaryTest(unittest.TestCase):
    """The real CLI subprocess only imports the test stub and never starts Ray."""

    def test_invalid_targets_fail_before_importing_ray(self):
        """local, auto, URI, IPv6, and an invalid port are rejected before Ray is imported, so no cluster can be created."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            marker = root / "ray-imported"
            (root / "ray.py").write_text(
                "import os\nfrom pathlib import Path\n"
                "Path(os.environ['RAY_TEST_MARKER']).write_text('IMPORTED')\n"
                "raise AssertionError('Ray must not be imported for invalid target')\n"
            )
            env = dict(os.environ, PYTHONPATH=temp, RAY_TEST_MARKER=str(marker))
            for target in ("local", "auto", "", "127.0.0.1", "localhost:12345",
                           "ray://127.0.0.1:12345", "[::1]:12345", "127.0.0.1:0",
                           "127.0.0.1:65536", "127.0.0.1:-1",
                           # Fullwidth digits U+FF11..U+FF15: int() accepts them, a port must not.
                           "127.0.0.1:\uff11\uff12\uff13\uff14\uff15",
                           "0.0.0.0:12345", "224.0.0.1:12345"):
                with self.subTest(target=target), subprocess.Popen(
                    [sys.executable, str(PROBE), "cluster", target], env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                ) as child:
                    stdout, stderr = child.communicate(timeout=5)
                    self.assertNotEqual(child.returncode, 0)
                    self.assertIn("IPv4", stderr)
                    self.assertNotIn("HARBOR_RAY_ISOLATION=", stdout)
                    self.assertFalse(marker.exists())

    def test_explicit_target_reaches_stub_and_overrides_stale_environment(self):
        """A valid address is passed through to the read-only stub; a stale RAY_ADDRESS=local cannot override the target."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            marker = root / "ray-init"
            (root / "ray.py").write_text(
                "import json,os\nfrom pathlib import Path\n"
                "def init(**kwargs):\n"
                "    Path(os.environ['RAY_TEST_MARKER']).write_text(json.dumps([kwargs['address'],os.environ['RAY_ADDRESS']]))\n"
                "def nodes(): return []\n"
                "def shutdown(): pass\n"
            )
            env = dict(os.environ, PYTHONPATH=temp, RAY_ADDRESS="local", RAY_TEST_MARKER=str(marker))
            with subprocess.Popen([sys.executable, str(PROBE), "cluster", "127.0.0.1:12345"],
                                  env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as child:
                stdout, stderr = child.communicate(timeout=5)
                self.assertEqual(child.returncode, 0, stderr)
                self.assertIn("HARBOR_RAY_ISOLATION=", stdout)
            self.assertEqual(json.loads(marker.read_text()), ["127.0.0.1:12345"] * 2)


class DeadlineBoundaryTest(unittest.IsolatedAsyncioTestCase):
    """A controllable task clock and real asyncio timing separately cover the deadline and cancellable waits."""

    def setUp(self):
        """Only the task clock is replaced, leaving the asyncio monotonic clock alone."""
        self.clock = SimpleNamespace(now=0.0)
        self.fake_time = SimpleNamespace(monotonic=lambda: self.clock.now)
        self.calls = []
        self.nodes = [{"NodeID": pod, "Alive": True, "Resources": {"GPU": 8}}
                      for pod in ("head", "worker")]

    def probe(self, durations):
        """Imitate every remote wait, recording the remaining budget handed out before advancing the task clock."""
        steps = iter(durations)

        async def invoke(environment, pod, operation, address, **kwargs):
            self.calls.append((operation, kwargs["timeout_sec"]))
            self.clock.now += next(steps)
            if operation == "cluster":
                return {"nodes": self.nodes}
            return {"ready": True, "node_id": pod, "python": sys.executable}
        return invoke

    async def wait(self, budget=10):
        """Runs the isolated wait only: no controller and no service is started."""
        await patch_eval._wait_for_ray_membership(object(), ["head", "worker"],
                                                   "127.0.0.1:12345", 8, budget)

    async def test_every_probe_receives_remaining_budget(self):
        """A ten-second total budget decays 10/7/4 instead of granting each probe a fresh thirty seconds."""
        with patch.object(patch_eval, "time", self.fake_time), \
                patch.object(patch_eval, "_ray_probe", side_effect=self.probe([3, 3, 3])):
            await self.wait()
        self.assertEqual(self.calls, [("member", 10), ("member", 7), ("cluster", 4)])
        self.assertEqual(self.clock.now, 9)

    async def test_late_member_or_cluster_success_is_rejected(self):
        """Even when the async double ignores the budget and returns success, nothing may pass after the deadline."""
        for durations, count in (([11], 1), ([3, 3, 5], 3)):
            self.clock.now = 0
            self.calls.clear()
            with self.subTest(durations=durations), patch.object(patch_eval, "time", self.fake_time), \
                    patch.object(patch_eval, "_ray_probe", side_effect=self.probe(durations)):
                with self.assertRaisesRegex(RuntimeError, "timed out"):
                    await self.wait()
            self.assertEqual(len(self.calls), count)

    async def test_deadline_is_checked_after_membership_validation(self):
        """A success verdict that itself exhausts the budget must not return at the very end."""
        def slow_validation(*args):
            self.clock.now += 10
            return True
        with patch.object(patch_eval, "time", self.fake_time), \
                patch.object(patch_eval, "_ray_probe", side_effect=self.probe([1, 1, 1])), \
                patch.object(guard, "validate_membership", side_effect=slow_validation):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                await self.wait()

    async def test_true_async_timeout_cancels_ignored_exec_timeout(self):
        """When the platform double ignores timeout_sec, the overall asyncio ceiling still cancels the wait."""
        cancelled = asyncio.Event()
        captured = []

        async def hung_exec(command, **kwargs):
            captured.append(kwargs["timeout_sec"])
            try:
                await asyncio.sleep(60)
            finally:
                cancelled.set()

        started = time.perf_counter()
        with self.assertRaisesRegex(RuntimeError, "timed out"):
            await patch_eval._wait_for_ray_membership(SimpleNamespace(exec=hung_exec),
                                                       ["head"], "127.0.0.1:12345", 8, 0.05)
        self.assertLess(time.perf_counter() - started, 1)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(captured, [1])

    async def test_only_explicit_startup_reasons_and_missing_nodes_retry(self):
        """Three explicit startup reasons and a missing expected node may keep waiting; every other error stays not-ready."""
        for reason in ("gcs_process_missing", "gcs_listener_missing", "raylet_process_missing"):
            rounds, clusters, sleeps = 0, 0, []
            self.clock.now = 0

            async def probe(environment, pod, operation, address, **kwargs):
                nonlocal rounds, clusters
                self.clock.now += 1
                if operation == "cluster":
                    clusters += 1
                    return {"nodes": self.nodes[:1] if clusters == 1 else self.nodes}
                if pod == "head":
                    rounds += 1
                    if rounds == 1:
                        return {"ready": False, "reason": reason}
                return {"ready": True, "node_id": pod, "python": sys.executable}

            async def sleep(delay):
                sleeps.append(delay)
                self.clock.now += delay

            with self.subTest(reason=reason), patch.object(patch_eval, "time", self.fake_time), \
                    patch.object(patch_eval, "_ray_probe", side_effect=probe), \
                    patch.object(patch_eval.asyncio, "sleep", side_effect=sleep):
                await self.wait(100)
            self.assertEqual(len(sleeps), 2)

    async def test_errors_and_unrecognized_not_ready_never_retry(self):
        """Permission, foreign-node, and non-owned listener errors propagate immediately without sleeping."""
        for error in (PermissionError("denied"), RuntimeError("Foreign NodeID"), RuntimeError("not owned")):
            probe = AsyncMock(side_effect=error)
            with self.subTest(error=error), patch.object(patch_eval, "_ray_probe", probe), \
                    patch.object(patch_eval.asyncio, "sleep", new_callable=AsyncMock) as sleep:
                with self.assertRaises(type(error)):
                    await self.wait()
                self.assertEqual(probe.await_count, 1)
                sleep.assert_not_awaited()
        with patch.object(patch_eval, "_ray_probe", new=AsyncMock(return_value={"ready": False})), \
                patch.object(patch_eval.asyncio, "sleep", new_callable=AsyncMock) as sleep:
            with self.assertRaisesRegex(RuntimeError, "Unrecognized"):
                await self.wait()
            sleep.assert_not_awaited()

    async def test_sleep_is_capped_by_remaining_budget(self):
        """When the nodes are not all up, the trailing sleep may only use the one remaining second."""
        sleeps = []

        async def probe(*args, **kwargs):
            self.clock.now += 1
            return {"ready": False, "reason": "raylet_process_missing"}

        async def sleep(delay):
            sleeps.append(delay)
            self.clock.now += delay

        with patch.object(patch_eval, "time", self.fake_time), \
                patch.object(patch_eval, "_ray_probe", side_effect=probe), \
                patch.object(patch_eval.asyncio, "sleep", side_effect=sleep):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                await self.wait(3)
        self.assertEqual(sleeps, [1])
        self.assertEqual(self.clock.now, 3)


if __name__ == "__main__":
    unittest.main()
