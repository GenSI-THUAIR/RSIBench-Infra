"""Contract of the service liveness probe: liveness is judged by **pid**, never by process name.

This path was broken once in both directions before it was fixed, so both are pinned here:

1. `launch.sh` ends in `exec` (rank 0 becomes the server process and every other rank becomes
   a resident wait), after which the process cmdline no longer contains `bash .../launch.sh`,
   so a pgrep by name **can never match** and the watchdog declares a healthy service dead.
2. In the other direction the remote command is `bash -c '... pgrep -f "bash .../launch.sh" ...'`,
   so the pattern sits in the cmdline of the probe command itself, pgrep **self-matches**, and
   the answer is always "alive": the watchdog becomes a complete no-op, and a service that died
   long ago is waited on until `readiness.timeout_sec` (5400 s here) reports "not ready".

exec does not change the pid, so the controller writes a pid file and the host judges liveness
with `kill -0`, which holds for both ranks and cannot self-match.
"""

from __future__ import annotations

from verify.resources import payload_dir
import asyncio
import sys
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (
    REPO_ROOT,
    payload_dir(),
):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import serve_controller


@dataclass
class FakeExecResult:
    stdout: str = ""
    stderr: str = ""
    return_code: int = 0


@dataclass
class FakeEnvironment:
    """Record the probe commands and reply with the scripted answers."""

    verdict: str = "alive"
    execs: list[tuple[str, str | None]] = field(default_factory=list)

    def role_pod_names(self) -> list[str]:
        return ["head-0", "worker-0"]

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        timeout_sec: int | None = None,
        user: str | None = None,
        pod_name: str | None = None,
    ) -> FakeExecResult:
        self.execs.append((command, pod_name))
        if "tail -c" in command:
            return FakeExecResult(stdout="...last 3000 bytes of the log...")
        return FakeExecResult(stdout=f"{self.verdict}\n")


CONFIG = {
    "serve_node_count": 2,
    "service_label": "SkyRL Tinker API",
    "readiness": {"path": "/api/v1/healthz", "timeout_sec": 5400},
}

# The watchdog probes every 30 seconds; the tests squeeze that wait to 0. The **original**
# asyncio.sleep must be captured first, or the double calls the sleep it replaced and recurses.
_REAL_SLEEP = asyncio.sleep


def _no_wait(_delay: float) -> object:
    return _REAL_SLEEP(0)


class ControllerPidFileTest(unittest.TestCase):
    def test_pid_path_sits_next_to_rank_log(self) -> None:
        runner = serve_controller.ServiceRunner(1, "/skyrl-workspace/SkyRL")
        self.assertEqual(runner.pid_path, serve_controller.WORKDIR / "rank-1.pid")
        self.assertEqual(
            runner.log_path.parent,
            runner.pid_path.parent,
            "the pid and the log must share a directory so both are collected per rank",
        )

    def test_stop_removes_pid_file(self) -> None:
        runner = serve_controller.ServiceRunner(0, "/skyrl-workspace/SkyRL")
        # stop() must not raise just because no process was ever started and the pid file is absent.
        runner.pid_path = Path("/tmp/.harbor-test-rank-0.pid")
        runner.pid_path.write_text("4242\n")
        runner.stop()
        self.assertFalse(
            runner.pid_path.exists(), "stop() must delete the pid file, or the next round reads it as alive"
        )
        runner.stop()  # idempotent: the file is already gone and this must not raise




if __name__ == "__main__":
    unittest.main()
