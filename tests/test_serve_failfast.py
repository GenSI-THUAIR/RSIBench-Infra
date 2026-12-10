"""The infer_verifier fail-fast on an already exited launch process, and the serve_controller rc contract.

Arguments: none. The rc probing part drives `_raise_if_launch_exited` with a fake environment; the
wrapper command part really runs bash in a temporary directory to verify the rc file semantics after launch exits.

Example:
    python3 -m unittest tests.test_serve_failfast
"""

from __future__ import annotations

from verify.resources import payload_dir
import importlib.util
import os
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from verify.inference.infer_verifier import InferVerifier

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_serve_controller():
    """Load serve_controller as a standalone module the way the verifier uploads it; returns the module object."""
    path = payload_dir() / "serve_controller.py"
    spec = importlib.util.spec_from_file_location("serve_controller", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _verifier_with_probe(*outputs: object) -> tuple[InferVerifier, MagicMock]:
    """Build a verifier carrying only the rc probing dependencies.

    exec returns the given values in order; the instance and the environment are returned.
    """
    verifier = InferVerifier.__new__(InferVerifier)
    verifier.logger = MagicMock()
    environment = MagicMock()
    environment.exec = AsyncMock(
        side_effect=[
            value
            if isinstance(value, (Exception, MagicMock))
            else MagicMock(return_code=0, stdout=value, stderr="")
            for value in outputs
        ]
    )
    return verifier, environment


class LaunchExitFailFastTest(unittest.IsolatedAsyncioTestCase):
    """When the rc file appears with a non-zero value, raise the root cause immediately instead of waiting out the health window."""

    async def test_nonzero_rc_raises_with_log_tail(self) -> None:
        verifier, environment = _verifier_with_probe(
            "1", "RuntimeError: aclnnAddRmsNormBias not in libopapi.so"
        )
        with self.assertRaises(RuntimeError) as raised:
            await verifier._raise_if_launch_exited(environment)
        message = str(raised.exception)
        self.assertIn("rc=1", message)
        self.assertIn("aclnnAddRmsNormBias", message)

    async def test_running_marker_keeps_waiting(self) -> None:
        verifier, environment = _verifier_with_probe("RUNNING")
        await verifier._raise_if_launch_exited(environment)
        environment.exec.assert_awaited_once()

    async def test_zero_rc_defers_to_health_poll(self) -> None:
        # launch.sh is legitimately allowed to exit 0 after daemonizing; service availability is then
        # decided by the health poll and must not be mistaken for a failed deployment.
        verifier, environment = _verifier_with_probe("0")
        await verifier._raise_if_launch_exited(environment)
        environment.exec.assert_awaited_once()

    async def test_transport_error_skips_this_round(self) -> None:
        verifier, environment = _verifier_with_probe(RuntimeError("ssh flake"))
        await verifier._raise_if_launch_exited(environment)


class LaunchWrapperCommandTest(unittest.TestCase):
    """The real bash semantics of the serve_controller wrapper command."""

    def test_failing_launch_writes_rc_and_log_survives(self) -> None:
        serve_controller = _load_serve_controller()
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            launch = work / "launch.sh"
            launch.write_text("#!/bin/bash\necho boom-log\nexit 7\n")
            rc_path = work / "rank-0.rc"
            log_path = work / "rank-0.log"
            command = serve_controller.launch_wrapper_command(launch, rc_path)
            with log_path.open("wb") as log_file:
                subprocess.run(
                    ["bash", "-c", command],
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    check=False,
                    timeout=30,
                )
            self.assertEqual(rc_path.read_text().strip(), "7")
            self.assertIn("boom-log", log_path.read_text())

    def test_healthy_exec_style_launch_writes_no_rc_while_running(self) -> None:
        serve_controller = _load_serve_controller()
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            launch = work / "launch.sh"
            # Imitate the oracle shape: exec a resident service process so launch.sh never returns.
            launch.write_text("#!/bin/bash\nexec sleep 5\n")
            rc_path = work / "rank-0.rc"
            command = serve_controller.launch_wrapper_command(launch, rc_path)
            process = subprocess.Popen(
                ["bash", "-c", command],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                # While the service is alive the rc never appears, so the healthy path cannot be mistaken for an exit.
                self.assertIsNone(process.poll())
                self.assertFalse(rc_path.exists())
            finally:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
