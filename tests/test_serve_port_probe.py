"""Service port ownership validation: the two-stage probe script plus the verifier wiring.

Arguments: none. The probe tests listen on a random port inside this process and then run the
script as a subprocess; the wiring tests use a fake environment and never reach a real platform.

Why this exists: GPU pods use host networking, so a health 200 can come from a different job on
the same host (observed once: the local instance exited immediately with EADDRINUSE while the
gate and the benchmark scored another job's model and still reported deploy_success=1). Under a
shared netns /proc/net is also a host-wide table whose single read can miss rows (an early probe
revision failed healthy deployments for exactly that reason), so end-to-end nonce arbitration
must be able to rescue OWNED when the socket table misses.

Example:
  PYTHONPATH=. python3 -m unittest tests.test_serve_port_probe
"""

from __future__ import annotations

from verify.resources import payload_dir
import inspect
import logging
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, patch

from harbor.environments.base import ExecResult

from verify.delivery import patch_eval
from verify.inference.infer_verifier import InferVerifier
from verify.delivery.patch_eval import ForeignPortOwner, ServiceNotListening, PortProbeError, assert_port_owned

PROBE = payload_dir() / "serve_port_probe.py"
# The unit tests do not need to fight the real host table traversal race, so retries are in milliseconds.
FAST_ENV = {
    **os.environ,
    "PORT_PROBE_TABLE_ATTEMPTS": "2",
    "PORT_PROBE_TABLE_RETRY_SEC": "0.05",
    "PORT_PROBE_NONCE_WAIT_SEC": "0.3",
}


def _run_probe(
    port: int, pid_file: Path, *extra: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(PROBE), str(port), str(pid_file), *extra],
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
        env=FAST_ENV,
    )


class ServePortProbeScriptTest(unittest.TestCase):
    """Both stages of the script decision for a real LISTEN socket."""

    def _pid_file(self, pid: int) -> Path:
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "rank-0.pid"
        path.write_text(f"{pid}\n")
        return path

    def _sleep_child(self) -> subprocess.Popen[bytes]:
        child = subprocess.Popen(["sleep", "30"])
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        return child

    def test_owned_listener_ipv4(self) -> None:
        """The listener is inside the pid tree (this process itself): OWNED, exit 0."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            port = sock.getsockname()[1]
            proc = _run_probe(port, self._pid_file(os.getpid()))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("OWNED", proc.stdout)

    def test_owned_listener_ipv6(self) -> None:
        """The tcp6 table must parse too (launch.sh binding [::]:8000 takes this path)."""
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock:
            sock.bind(("::1", 0))
            sock.listen(1)
            port = sock.getsockname()[1]
            proc = _run_probe(port, self._pid_file(os.getpid()))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_foreign_listener_fails_with_diag(self) -> None:
        """The listener is outside the pid tree and nonce arbitration is off: FOREIGN, exit 3, diagnostics."""
        child = self._sleep_child()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            port = sock.getsockname()[1]
            # The pid tree root points at the sleep child; the listener (this process) is outside that tree.
            proc = _run_probe(port, self._pid_file(child.pid))
        self.assertEqual(proc.returncode, 3, proc.stdout + proc.stderr)
        self.assertIn("FOREIGN", proc.stdout)
        self.assertIn("DIAG", proc.stdout)

    def test_no_listener(self) -> None:
        """The port has no listener (the service vanished after health) and there is no arbitration: exit 2."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        proc = _run_probe(port, self._pid_file(os.getpid()))
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)

    def test_missing_pid_file(self) -> None:
        """The pid file is missing (the controller never started a service): exit 4."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            port = sock.getsockname()[1]
            proc = _run_probe(port, Path("/nonexistent/rank-0.pid"))
        self.assertEqual(proc.returncode, 4, proc.stdout + proc.stderr)

    def _http_server(self, log_path: Path, *, route_only: bool = False) -> tuple[subprocess.Popen[bytes], int]:
        """Start a local HTTP service that writes its access log to *log_path*.

        route_only=True imitates the Ray Serve shape: the access log only records
        `<request-id> -- GET / 404` and never the original path.
        """
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe_sock:
            probe_sock.bind(("127.0.0.1", 0))
            port = probe_sock.getsockname()[1]
        log_file = open(log_path, "wb")  # noqa: SIM115 - handed to addCleanup
        self.addCleanup(log_file.close)
        if route_only:
            command = [sys.executable, "-c", _ROUTE_ONLY_SERVER, str(port)]
        else:
            command = [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1"]
        server = subprocess.Popen(command, stdout=log_file, stderr=log_file)
        self.addCleanup(server.wait)
        self.addCleanup(server.kill)
        for _ in range(50):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    break
            except OSError:
                time.sleep(0.1)
        else:
            raise AssertionError("the local HTTP service never became ready")
        return server, port

    def test_nonce_arbitration_rescues_owned(self) -> None:
        """When the socket table misses (a misplaced pid tree root imitates a dropped row), a nonce
        that lands in the service log must still be judged OWNED.

        A regression test for a false-positive outage: under a shared host netns a single
        /proc/net read can miss our own LISTEN row, so the table alone must not convict.
        """
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        log_path = tmp / "rank-0.log"
        _, port = self._http_server(log_path)
        child = self._sleep_child()
        proc = _run_probe(
            port,
            self._pid_file(child.pid),
            "--endpoint",
            f"http://127.0.0.1:{port}",
            "--log",
            str(log_path),
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("via=nonce", proc.stdout)

    def test_nonce_in_request_id_header_rescues_route_only_access_log(self) -> None:
        """When the access log only records the route and a request ID (the Ray Serve shape), the
        nonce carried in X-Request-ID must still be judged OWNED.

        Observed with Ray Serve: it records the probe request as `GET / 404`, so a nonce carried
        in the path never reaches the log.
        """
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        log_path = tmp / "rank-0.log"
        _, port = self._http_server(log_path, route_only=True)
        child = self._sleep_child()
        proc = _run_probe(
            port,
            self._pid_file(child.pid),
            "--endpoint",
            f"http://127.0.0.1:{port}",
            "--log",
            str(log_path),
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("via=nonce", proc.stdout)
        self.assertNotIn("harbor-port-probe", log_path.read_text().split("\n")[0].split(" -- ")[-1])

    def test_nonce_miss_confirms_foreign(self) -> None:
        """The responder's access log is not our log, so nonce arbitration fails: FOREIGN."""
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        server_log = tmp / "other.log"
        our_log = tmp / "rank-0.log"
        our_log.write_text("")
        _, port = self._http_server(server_log)
        child = self._sleep_child()
        proc = _run_probe(
            port,
            self._pid_file(child.pid),
            "--endpoint",
            f"http://127.0.0.1:{port}",
            "--log",
            str(our_log),
        )
        self.assertEqual(proc.returncode, 3, proc.stdout + proc.stderr)
        self.assertIn("FOREIGN", proc.stdout)


# Imitates the Ray Serve access log: only the request ID and the matched route (a fixed "/"), never the original path.
_ROUTE_ONLY_SERVER = """
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(404); self.end_headers()
        rid = self.headers.get("X-Request-ID", "generated-id")
        print(f"default_TinkerServer replica {rid} -- GET / 404 1.0ms", flush=True)
    def log_message(self, *args): pass
HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""


class _FakeServeEnvironment:
    """Replay a sequence of exec results; records uploads and commands for assertions."""

    def __init__(self, exec_results: list[ExecResult | Exception]) -> None:
        self.exec_results = list(exec_results)
        self.commands: list[str] = []
        self.uploads: list[str] = []

    async def upload_file(self, source: object, destination: str) -> None:
        self.uploads.append(destination)

    async def exec(self, command: str, **kwargs: object) -> ExecResult:
        self.commands.append(command)
        outcome = self.exec_results.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


_OWNED = ExecResult(
    stdout="OWNED port=8000 via=socket-table attempt=1", stderr="", return_code=0
)
_FOREIGN = ExecResult(
    stdout="FOREIGN port=8000 nonce=request failed (likely a foreign job on the same host)",
    stderr="",
    return_code=3,
)
_SSH_FLAKE = ExecResult(stdout="", stderr="Error: ssh probe failed", return_code=1)

_LOGGER = logging.getLogger(__name__)


class AssertPortOwnedTest(unittest.IsolatedAsyncioTestCase):
    """The pass, fail, and transient-flake boundaries of assert_port_owned."""

    async def test_owned_passes_and_uploads_probe(self) -> None:
        environment = _FakeServeEnvironment([_OWNED])
        await assert_port_owned(
            cast(Any, environment), _LOGGER, endpoint="http://[::1]:8000", port=8000
        )
        self.assertEqual(
            environment.uploads, ["/logs/verifier/serve_port_probe.py"]
        )
        # The nonce arbitration arguments must reach the probe command.
        self.assertIn("serve_port_probe.py 8000", environment.commands[0])
        self.assertIn("--endpoint", environment.commands[0])
        self.assertIn("--log", environment.commands[0])

    async def test_foreign_raises(self) -> None:
        environment = _FakeServeEnvironment([_FOREIGN])
        with self.assertRaisesRegex(ForeignPortOwner, "foreign host listener"):
            await assert_port_owned(cast(Any, environment), _LOGGER, port=8000)

    async def test_transient_ssh_failure_retries(self) -> None:
        environment = _FakeServeEnvironment([_SSH_FLAKE, _OWNED])
        with patch("harbor_envs.abstract_mlplat.retry.asyncio.sleep", new=AsyncMock()):
            await assert_port_owned(cast(Any, environment), _LOGGER, port=8000)
        self.assertEqual(len(environment.commands), 2)

    async def test_no_listener_and_missing_pid_are_not_foreign_owner(self) -> None:
        for code, error in ((2, ServiceNotListening), (4, PortProbeError), (1, PortProbeError)):
            environment = _FakeServeEnvironment([ExecResult(stdout="probe evidence", stderr="", return_code=code)])
            with self.subTest(code=code), self.assertRaises(error):
                await assert_port_owned(cast(Any, environment), _LOGGER, port=8000)


class VerifierWiringTest(unittest.TestCase):
    """Structural lock: the ownership check runs after readiness and before scoring, with an endpoint."""

    def test_infer_probe_runs_after_health(self) -> None:
        source = inspect.getsource(InferVerifier._start_patched_service)
        self.assertIn("assert_port_owned", source)
        self.assertGreater(
            source.index("assert_port_owned"),
            source.rindex("_wait_for_health"),
        )
        # Nonce arbitration depends on the endpoint; without it a dropped table row would again
        # fail a healthy deployment.
        self.assertIn("endpoint=endpoint", source)
        # Unknown ownership stays an infrastructure error instead of a candidate reward of 0.
        self.assertIn("ServiceEndpointError", source)


    def test_probe_script_is_shipped(self) -> None:
        """The probe must exist in the trusted payload list (a missing verifier_script fails loud)."""
        self.assertTrue(
            patch_eval.verifier_script(patch_eval.PORT_PROBE_NAME).is_file()
        )


if __name__ == "__main__":
    unittest.main()
