"""Offline coverage of the delivery helpers that every task verifier goes through.

`verify/delivery/patch_eval.py` is the one module the inference, runtime, training, and GRM
verifiers all import. It uploads the trusted controller payloads, launches the submission in a
clean scoring job, proves the readiness responder belongs to this trial, re-reads the engine
baseline, and supervises the detached drivers that produce every recorded score. None of that
needs a GPU or a cloud credential, so the checks below replace only the pod:

* the readiness poller talks to loopback HTTP servers, including one that answers with bytes no
  HTTP client can parse and one reached while a dead proxy is exported;
* `start_patched_service` runs against a recording environment that returns the evidence frames a
  real pod would print, so the trusted-upload set, the rank ordering, the Ray port evidence gate,
  the Ray membership deadline, and the runtime-adapter receipt are decided by the module under
  test;
* `assert_port_owned` is answered with each exit code the remote probe can return, so the split
  between "this submission handed its port to a foreign listener" and "the probe never reached the
  pod" is observed rather than assumed;
* `verify_clean_baseline` runs the real `git` plumbing against a real local repository. The double
  drops the `sudo -n` prefix it cannot use and redirects the fixed scratch index into the test
  directory, and a separate check asserts the command text still carries both;
* `run_detached` and `_stop_detached_driver` execute their real shell wrappers with `bash`, so the
  detached session leader, the token-stamped receipt, the stale-receipt arbitration, and the "kill
  only the process group I registered" rule are observed on real processes instead of strings.

Example: python -m pytest tests/test_patch_eval.py -q
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import logging
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import tempfile
import threading
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

from harbor.environments.base import ExecResult

from tests.verifier_pod import VerifierPod
from verify.delivery import patch_eval
from verify.delivery.patch_eval import (
    CONFIG_NAME,
    CONTROLLER_NAME,
    LOG_ARCHIVE_TIMEOUT_SEC,
    LOG_TAIL_TIMEOUT_SEC,
    METADATA_NAME,
    OCI_LAYER_NAME,
    PORT_PROBE_NAME,
    SERVE_PID_PATH,
    ControllerExitError,
    ForeignPortOwner,
    PortProbeError,
    ServiceEndpointError,
    ServiceNotListening,
    archive_detached_log,
    assert_port_owned,
    exec_detail,
    failure_log_tail,
    load_json_artifact,
    log_note,
    raise_if_environment_stopped,
    resolve_runtime_adapter,
    run_detached,
    start_patched_service,
    submission_artifact,
    tail_log,
    verify_clean_baseline,
    wait_for_http_ready,
)
from verify.resources import payload_file, payload_module

RAY_CONTRACT = payload_module("ray_isolation.py").RAY_PORT_CONTRACT
# Fixed scratch index hard-coded by verify_clean_baseline's worktree command.
BASELINE_INDEX = "/tmp/.harbor-benchmark-baseline.index"


# ----------------------------------------------------------------------------
# Shared doubles
# ----------------------------------------------------------------------------


@dataclass
class Call:
    """One recorded `environment.exec` invocation."""

    command: str
    cwd: str | None = None
    timeout_sec: float | None = None
    user: str | int | None = None
    pod_name: str | None = None


@dataclass
class Upload:
    """One recorded `environment.upload_file` invocation with the bytes that were sent."""

    destination: str
    pod_name: str | None
    payload: bytes


class ServiceEnvironment:
    """A recording stand-in for the Harbor platform environment `start_patched_service` drives.

    Commands are answered by the first handler whose needle appears in the command, so a check
    only programs the evidence it cares about; everything else returns a clean exit. Programming
    the same needle twice replaces its answer, so a check can keep a healthy evidence set and
    spoil one probe of it.
    """

    def __init__(
        self,
        *,
        pods: tuple[str, ...] = (),
        head: str | None = None,
        host: str = "job-pod-0.cluster",
        ipv4: str = "10.4.0.7",
        endpoint: str = "http://job-pod-0.cluster:30000",
    ) -> None:
        self.calls: list[Call] = []
        self.uploads: list[Upload] = []
        self.addresses = SimpleNamespace(host=host, ipv4=ipv4, endpoint=endpoint)
        self.address_requests: list[tuple[int, str | None]] = []
        self._pods = pods
        self._handlers: list[tuple[str, Any]] = []
        if head is not None:
            self.head_pod = head

    def respond(self, needle: str, result: Any) -> None:
        """Answer every exec containing *needle* with an `ExecResult` or a `(command, pod)` callable."""
        for index, (programmed, _) in enumerate(self._handlers):
            if programmed == needle:
                self._handlers[index] = (needle, result)
                return
        self._handlers.append((needle, result))

    async def exec(self, command, cwd=None, timeout_sec=None, user=None, pod_name=None):
        self.calls.append(Call(command, cwd, timeout_sec, user, pod_name))
        for needle, result in self._handlers:
            if needle in command:
                return result(command, pod_name) if callable(result) else result
        return ExecResult(return_code=0, stdout="", stderr="")

    async def upload_file(self, source, destination, pod_name=None):
        self.uploads.append(Upload(destination, pod_name, Path(source).read_bytes()))

    def role_pod_names(self):
        return list(self._pods)

    async def service_addresses(self, port, *, pod_name=None):
        self.address_requests.append((port, pod_name))
        return self.addresses

    def commands(self, needle: str) -> list[Call]:
        """Return the recorded calls whose command contains *needle*."""
        return [call for call in self.calls if needle in call.command]

    def destinations(self) -> list[str]:
        return [upload.destination for upload in self.uploads]


class LocalShellEnvironment:
    """Runs every command with a real `bash`, honouring `cwd`, and records what was asked.

    `run_detached` and `_stop_detached_driver` embed shell wrappers that detach a session leader,
    stamp a receipt with a per-invocation token, and clean up only their own process group. Running
    them for real is the only way to observe those properties.
    """

    def __init__(self) -> None:
        self.calls: list[Call] = []
        self.launch_failure: ExecResult | None = None
        self.rewrites: list[tuple[str, str]] = []

    async def exec(self, command, cwd="/tmp", timeout_sec=None, user=None, pod_name=None):
        self.calls.append(Call(command, cwd, timeout_sec, user, pod_name))
        if self.launch_failure is not None and "setsid" in command:
            return self.launch_failure
        local = command
        for old, new in self.rewrites:
            local = local.replace(old, new)
        process = await asyncio.create_subprocess_exec(
            "bash", "-c", local, cwd=cwd,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        return ExecResult(
            return_code=process.returncode, stdout=stdout.decode(), stderr=stderr.decode()
        )


@contextmanager
def http_service(statuses: list[int] | None = None, body: bytes = b"ready"):
    """Serve `/health` on the loopback interface, answering each request with the next status."""
    pending = list(statuses or [200])

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):  # noqa: N802 - name fixed by http.server
            status = pending.pop(0) if len(pending) > 1 else pending[0]
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@contextmanager
def foreign_listener():
    """Accept connections and answer with bytes that are not an HTTP status line."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)

    def serve():
        while True:
            try:
                connection, _ = listener.accept()
            except OSError:
                return
            with connection:
                try:
                    connection.recv(4096)
                    connection.sendall(b"GARBAGE FROM A FOREIGN LISTENER\r\n\r\n")
                except OSError:
                    pass

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{listener.getsockname()[1]}"
    finally:
        listener.close()
        thread.join(timeout=5)


@contextmanager
def closed_port():
    """Yield an endpoint whose port has no listener, so every connection is refused at once."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    yield f"http://127.0.0.1:{port}"


@contextmanager
def fast_poll():
    """Drop the pause the readiness and Ray-membership loops leave between probe sweeps.

    Both intervals are sized for a model server that needs minutes to load weights, so a check
    that wants to observe the second or sixth sweep would otherwise have to wait out real poll
    intervals. Only the pause is replaced: the probes, the liveness hook, the accepted-status
    rule, and the deadline arithmetic all stay as shipped.
    """
    loop_sleep = asyncio.sleep

    async def no_pause(delay, *args, **kwargs):
        await loop_sleep(0)

    with patch.object(patch_eval.asyncio, "sleep", no_pause):
        yield


def silent_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.addHandler(logging.NullHandler())
    logger.propagate = False
    return logger


# ----------------------------------------------------------------------------
# Verifier configuration contract
# ----------------------------------------------------------------------------


class SubmissionArtifactTest(unittest.TestCase):
    """Exactly one submission artifact name may be declared by a verifier configuration."""

    def test_layer_artifact_is_returned(self) -> None:
        self.assertEqual(submission_artifact({"layer_artifact": "submit_oci.tar.gz"}),
                         "submit_oci.tar.gz")

    def test_patch_artifact_is_returned(self) -> None:
        self.assertEqual(submission_artifact({"patch_artifact": "sglang.patch"}), "sglang.patch")

    def test_declaring_both_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly one"):
            submission_artifact({"layer_artifact": "a.tar.gz", "patch_artifact": "b.patch"})

    def test_declaring_neither_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly one"):
            submission_artifact({})

    def test_an_empty_name_counts_as_absent(self) -> None:
        """An empty string must not satisfy the declaration; it would upload a directory path."""
        with self.assertRaisesRegex(ValueError, "exactly one"):
            submission_artifact({"layer_artifact": "", "patch_artifact": ""})
        self.assertEqual(submission_artifact({"layer_artifact": "", "patch_artifact": "x.patch"}),
                         "x.patch")


class RuntimeAdapterResolutionTest(unittest.TestCase):
    """A runtime adapter is trusted code, so only a plain file inside `tests/` may resolve."""

    def setUp(self) -> None:
        self.tests_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.tests_dir / "adapter.py").write_text("print('adapter')\n")
        (self.tests_dir / "nested").mkdir()
        (self.tests_dir / "nested" / "adapter.py").write_text("print('nested')\n")

    def test_absent_declaration_resolves_to_none(self) -> None:
        self.assertIsNone(resolve_runtime_adapter(self.tests_dir, None))

    def test_relative_file_resolves_inside_tests(self) -> None:
        self.assertEqual(resolve_runtime_adapter(self.tests_dir, "adapter.py"),
                         (self.tests_dir / "adapter.py").resolve())

    def test_nested_relative_file_resolves(self) -> None:
        self.assertEqual(resolve_runtime_adapter(self.tests_dir, "nested/adapter.py"),
                         (self.tests_dir / "nested" / "adapter.py").resolve())

    def test_non_string_declaration_is_rejected(self) -> None:
        for name in (1, 1.5, True, [], {"path": "adapter.py"}):
            with self.subTest(name=name), self.assertRaises(TypeError):
                resolve_runtime_adapter(self.tests_dir, name)

    def test_empty_declaration_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            resolve_runtime_adapter(self.tests_dir, "")

    def test_absolute_path_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "relative"):
            resolve_runtime_adapter(self.tests_dir, str(self.tests_dir / "adapter.py"))

    def test_parent_traversal_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "relative"):
            resolve_runtime_adapter(self.tests_dir, "../adapter.py")

    def test_non_python_suffix_is_rejected(self) -> None:
        (self.tests_dir / "adapter.sh").write_text("echo adapter\n")
        with self.assertRaisesRegex(ValueError, "relative"):
            resolve_runtime_adapter(self.tests_dir, "adapter.sh")

    def test_symlinked_leaf_is_rejected(self) -> None:
        outside = Path(self.enterContext(tempfile.TemporaryDirectory())) / "evil.py"
        outside.write_text("print('evil')\n")
        (self.tests_dir / "link.py").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "symlink"):
            resolve_runtime_adapter(self.tests_dir, "link.py")

    def test_symlinked_parent_is_rejected(self) -> None:
        outside = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (outside / "adapter.py").write_text("print('evil')\n")
        (self.tests_dir / "linked").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            resolve_runtime_adapter(self.tests_dir, "linked/adapter.py")

    def test_directory_named_like_a_module_is_rejected(self) -> None:
        (self.tests_dir / "package.py").mkdir()
        with self.assertRaisesRegex(ValueError, "outside trusted"):
            resolve_runtime_adapter(self.tests_dir, "package.py")

    def test_missing_file_is_rejected(self) -> None:
        with self.assertRaises(FileNotFoundError):
            resolve_runtime_adapter(self.tests_dir, "absent.py")


class JsonArtifactTest(unittest.TestCase):
    """Driver artifacts are JSON objects; any other shape must fail loudly, not silently index."""

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def _artifact(self, text: str) -> Path:
        path = self.root / "artifact.json"
        path.write_text(text)
        return path

    def test_object_is_loaded(self) -> None:
        self.assertEqual(load_json_artifact(self._artifact('{"throughput": 12.5}')),
                         {"throughput": 12.5})

    def test_non_object_json_is_rejected(self) -> None:
        for text in ("[1, 2]", '"summary"', "17", "null"):
            with self.subTest(text=text), self.assertRaisesRegex(TypeError, "JSON object"):
                load_json_artifact(self._artifact(text))

    def test_invalid_json_is_rejected(self) -> None:
        with self.assertRaises(json.JSONDecodeError):
            load_json_artifact(self._artifact("{not json}"))


# ----------------------------------------------------------------------------
# Readiness polling
# ----------------------------------------------------------------------------


class ReadinessPollTest(unittest.IsolatedAsyncioTestCase):
    """`wait_for_http_ready` decides deployment success, so each accept/reject path is observed."""

    def setUp(self) -> None:
        self.logger = silent_logger("tests.patch_eval.readiness")

    async def test_accepted_status_returns(self) -> None:
        with http_service([200]) as endpoint:
            await wait_for_http_ready(endpoint, "/health", 10, self.logger, "stub")

    async def test_declared_status_is_accepted(self) -> None:
        """A task may declare a non-200 readiness status; the HTTPError path must honour it."""
        with http_service([404]) as endpoint:
            await wait_for_http_ready(endpoint, "/health", 10, self.logger, "stub", (404,))

    async def test_service_that_becomes_ready_is_awaited(self) -> None:
        with http_service([503, 503, 200]) as endpoint, fast_poll():
            await wait_for_http_ready(endpoint, "/health", 20, self.logger, "stub")

    async def test_unaccepted_status_times_out(self) -> None:
        with http_service([503]) as endpoint:
            with self.assertRaisesRegex(RuntimeError, "did not become ready within 1s"):
                await wait_for_http_ready(endpoint, "/health", 1, self.logger, "stub")

    async def test_refused_connection_times_out(self) -> None:
        with closed_port() as endpoint:
            with self.assertRaisesRegex(RuntimeError, "did not become ready"):
                await wait_for_http_ready(endpoint, "/health", 1, self.logger, "stub")

    async def test_non_http_responder_is_not_ready(self) -> None:
        """A foreign listener on a host-networked port answers unparseable bytes, not a status."""
        with foreign_listener() as endpoint:
            with self.assertRaisesRegex(RuntimeError, "did not become ready"):
                await wait_for_http_ready(endpoint, "/health", 1, self.logger, "stub")

    async def test_system_proxy_settings_are_ignored(self) -> None:
        """The poller must reach the pod through its own empty ProxyHandler, not an exported proxy.

        `no_proxy` is cleared as well: urllib exempts the hosts it lists, so leaving a loopback
        entry in place would let the request succeed even without the bypass under test.
        """
        with http_service([200]) as endpoint, socket.socket() as dead:
            dead.bind(("127.0.0.1", 0))
            proxy = f"127.0.0.1:{dead.getsockname()[1]}"
            environ = {key: proxy for key in ("http_proxy", "HTTP_PROXY", "all_proxy")}
            with patch.dict(os.environ, environ):
                for key in ("no_proxy", "NO_PROXY"):
                    os.environ.pop(key, None)
                await wait_for_http_ready(endpoint, "/health", 10, self.logger, "stub")

    async def test_liveness_check_failure_propagates(self) -> None:
        """A service that already exited must abort readiness instead of waiting out the budget."""

        class Exited(RuntimeError):
            pass

        async def liveness():
            raise Exited("rank-0 exited with rc=1")

        with closed_port() as endpoint:
            with self.assertRaises(Exited):
                await wait_for_http_ready(endpoint, "/health", 30, self.logger, "stub",
                                          liveness_check=liveness)

    async def test_liveness_check_runs_before_every_probe(self) -> None:
        calls = []

        async def liveness():
            calls.append(1)

        with http_service([503, 503, 200]) as endpoint, fast_poll():
            await wait_for_http_ready(endpoint, "/health", 20, self.logger, "stub",
                                      liveness_check=liveness)
        self.assertEqual(len(calls), 3)

    async def test_progress_is_logged_every_sixth_attempt(self) -> None:
        logger = logging.getLogger("tests.patch_eval.readiness.progress")
        with closed_port() as endpoint, fast_poll():
            with self.assertLogs(logger, level="INFO") as captured:
                with self.assertRaisesRegex(RuntimeError, "did not become ready"):
                    await wait_for_http_ready(endpoint, "/health", 1, logger, "stub")
        self.assertTrue(any("Waiting for patched stub service" in line for line in captured.output))

    async def test_the_wait_ends_on_its_own_deadline(self) -> None:
        """The loop guard must end the wait even when the enclosing timeout has not fired.

        The module clock is replaced so the budget is exhausted after the first probes; the event
        loop keeps its own clock, so the refusal comes from the deadline comparison in the loop.
        """
        ticks = iter(1000.0 + 0.6 * step for step in range(64))
        with closed_port() as endpoint, fast_poll():
            with patch.object(patch_eval, "time", SimpleNamespace(monotonic=lambda: next(ticks))):
                with self.assertRaisesRegex(RuntimeError, "did not become ready within 1s"):
                    await wait_for_http_ready(endpoint, "/health", 1, self.logger, "stub")

    async def test_a_blocked_attempt_is_bounded_by_the_budget(self) -> None:
        """The outer `asyncio.timeout` must end the wait even when one attempt never returns."""

        async def liveness():
            await asyncio.sleep(30)

        with http_service([200]) as endpoint:
            with self.assertRaisesRegex(RuntimeError, "did not become ready within 1s"):
                await wait_for_http_ready(endpoint, "/health", 1, self.logger, "stub",
                                          liveness_check=liveness)


# ----------------------------------------------------------------------------
# Launching the submission in a clean scoring job
# ----------------------------------------------------------------------------


def write_config(path: Path, **overrides: Any) -> Path:
    """Write a minimal verifier configuration for the launcher under test."""
    config: dict[str, Any] = {
        "serve_node_count": 1,
        "serve_gpus_per_node": 8,
        "layer_artifact": "submit_oci.tar.gz",
    }
    config.update(overrides)
    path.write_text(json.dumps(config, indent=2) + "\n")
    return path


def ray_frame(payload: dict[str, Any]) -> ExecResult:
    """Build the single evidence line `ray_isolation.py` prints for one probe."""
    return ExecResult(return_code=0, stdout="HARBOR_RAY_ISOLATION=" + json.dumps(payload) + "\n")


class StartPatchedServiceTest(unittest.IsolatedAsyncioTestCase):
    """Trusted uploads, rank ordering, and every refusal of the clean-job launcher."""

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = write_config(self.root / CONFIG_NAME)
        self.patch_path = self.root / "submit_oci.tar.gz"
        self.patch_path.write_bytes(b"layer-bytes")
        self.metadata = self.root / METADATA_NAME
        self.metadata.write_text(json.dumps({"layer_sha256": "0" * 64}) + "\n")

    async def start(self, environment, **kwargs):
        return await start_patched_service(
            environment,
            python="python3",
            patch_artifact="submit_oci.tar.gz",
            patch_path=self.patch_path,
            metadata_path=self.metadata,
            config_path=self.config,
            port=30000,
            **kwargs,
        )

    async def test_single_node_uploads_the_trusted_payloads_and_returns_the_endpoint(self) -> None:
        environment = ServiceEnvironment()
        endpoint = await self.start(environment)
        self.assertEqual(endpoint, environment.addresses.endpoint)
        self.assertEqual(environment.destinations(), [
            f"/logs/verifier/{CONTROLLER_NAME}",
            f"/logs/verifier/{OCI_LAYER_NAME}",
            f"/logs/verifier/{CONFIG_NAME}",
            "/logs/verifier/submit_oci.tar.gz",
            f"/logs/verifier/{METADATA_NAME}",
        ])
        self.assertTrue(all(upload.pod_name is None for upload in environment.uploads))
        self.assertEqual(environment.address_requests, [(30000, None)])

    async def test_the_uploaded_controller_is_the_repository_source(self) -> None:
        """The controller and layer applier must come from the trusted payload bundle verbatim."""
        environment = ServiceEnvironment()
        await self.start(environment)
        sent = {upload.destination: upload.payload for upload in environment.uploads}
        for name in (CONTROLLER_NAME, OCI_LAYER_NAME):
            self.assertEqual(sent[f"/logs/verifier/{name}"], payload_file(name).read_bytes())
        self.assertEqual(sent["/logs/verifier/submit_oci.tar.gz"], b"layer-bytes")

    async def test_the_controller_command_names_rank_and_head(self) -> None:
        environment = ServiceEnvironment()
        await self.start(environment)
        launches = environment.commands(CONTROLLER_NAME)
        self.assertEqual(len(launches), 1)
        command = launches[0].command
        self.assertIn("--rank 0", command)
        self.assertIn(f"--head-ip {environment.addresses.host}", command)
        self.assertIn(f"--head-ipv4 {environment.addresses.ipv4}", command)
        self.assertIn("HARBOR_CONTROLLER_EXIT", command)
        self.assertNotIn("--runtime-adapter", command)

    async def test_multi_node_prepares_and_launches_every_pod_in_rank_order(self) -> None:
        write_config(self.config, serve_node_count=2)
        environment = ServiceEnvironment(pods=("pod-a", "pod-b", "pod-c"))
        await self.start(environment)
        self.assertEqual([call.pod_name for call in environment.commands("mkdir -p")],
                         ["pod-a", "pod-b"])
        self.assertEqual([call.user for call in environment.commands("mkdir -p")],
                         ["root", "root"])
        launches = environment.commands(CONTROLLER_NAME)
        self.assertEqual([(call.pod_name, "--rank 0" in call.command) for call in launches],
                         [("pod-a", True), ("pod-b", False)])
        self.assertIn("--rank 1", launches[1].command)
        self.assertEqual(sorted({upload.pod_name for upload in environment.uploads}),
                         ["pod-a", "pod-b"])
        self.assertEqual(len(environment.uploads), 10)

    async def test_fewer_pods_than_declared_nodes_is_rejected(self) -> None:
        write_config(self.config, serve_node_count=3)
        environment = ServiceEnvironment(pods=("pod-a", "pod-b"))
        with self.assertRaisesRegex(RuntimeError,
                                    "Job only has 2 pods, fewer than serve_node_count=3"):
            await self.start(environment)
        self.assertEqual(environment.uploads, [])

    async def test_a_pod_that_cannot_host_the_payloads_is_reported(self) -> None:
        write_config(self.config, serve_node_count=2)
        environment = ServiceEnvironment(pods=("pod-a", "pod-b"))
        environment.respond("mkdir -p", ExecResult(return_code=1, stderr="read-only file system"))
        with self.assertRaisesRegex(RuntimeError, "Failed to create /logs/verifier on pod pod-a"):
            await self.start(environment)

    async def test_a_controller_exit_is_reported_as_a_controller_failure(self) -> None:
        """The exit marker separates a candidate deployment failure from a transport failure."""
        environment = ServiceEnvironment()
        environment.respond(CONTROLLER_NAME, ExecResult(
            return_code=3, stdout="applying layer\nHARBOR_CONTROLLER_EXIT=3\n",
            stderr="launch.sh failed",
        ))
        with self.assertRaises(ControllerExitError) as caught:
            await self.start(environment)
        self.assertIn("rank 0 failed to start controller", str(caught.exception))

    async def test_a_transport_failure_is_not_a_controller_failure(self) -> None:
        environment = ServiceEnvironment()
        environment.respond(CONTROLLER_NAME, ExecResult(
            return_code=255, stdout="", stderr="ssh: connect to host port 22: broken pipe",
        ))
        with self.assertRaises(RuntimeError) as caught:
            await self.start(environment)
        self.assertNotIsInstance(caught.exception, ControllerExitError)

    async def test_a_mismatched_exit_marker_is_not_a_controller_failure(self) -> None:
        """A marker for a different code means the wrapper output was truncated or replayed."""
        environment = ServiceEnvironment()
        environment.respond(CONTROLLER_NAME, ExecResult(
            return_code=4, stdout="HARBOR_CONTROLLER_EXIT=0\n",
        ))
        with self.assertRaises(RuntimeError) as caught:
            await self.start(environment)
        self.assertNotIsInstance(caught.exception, ControllerExitError)


class EvaluationBaselineUploadTest(unittest.IsolatedAsyncioTestCase):
    """A declared evaluation baseline is packaged from the trusted task directory, or refused."""

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.environment_dir = self.root / "environment"
        self.environment_dir.mkdir()
        self.baseline_file = self.environment_dir / "bench.py"
        self.baseline_file.write_bytes(b"print('baseline harness')\n")
        digest = hashlib.sha256(self.baseline_file.read_bytes()).hexdigest()
        self.config = write_config(self.root / CONFIG_NAME,
                                   evaluation_baseline={"bench.py": digest})
        self.patch_path = self.root / "submit_oci.tar.gz"
        self.patch_path.write_bytes(b"layer")
        self.metadata = self.root / METADATA_NAME
        self.metadata.write_text("{}\n")

    async def start(self, environment, **kwargs):
        return await start_patched_service(
            environment, python="python3", patch_artifact="submit_oci.tar.gz",
            patch_path=self.patch_path, metadata_path=self.metadata,
            config_path=self.config, port=30000, **kwargs,
        )

    async def test_baseline_manifest_and_installer_are_uploaded(self) -> None:
        environment = ServiceEnvironment()
        await self.start(environment, evaluation_baseline_dir=self.environment_dir)
        destinations = environment.destinations()
        self.assertIn("/logs/verifier/evaluation-baseline.json", destinations)
        self.assertIn("/logs/verifier/evaluation_baseline.py", destinations)
        manifest = json.loads((self.root / "verifier-config.baseline.json").read_text())
        self.assertEqual(manifest["schema"], "evaluation-baseline/2")
        self.assertEqual(set(manifest["files"]), {"bench.py"})

    async def test_a_baseline_without_a_trusted_directory_is_rejected(self) -> None:
        environment = ServiceEnvironment()
        with self.assertRaisesRegex(ValueError, "trusted task environment directory"):
            await self.start(environment)
        self.assertEqual(environment.uploads, [])

    async def test_a_baseline_whose_source_changed_is_rejected(self) -> None:
        self.baseline_file.write_bytes(b"print('tampered')\n")
        environment = ServiceEnvironment()
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            await self.start(environment, evaluation_baseline_dir=self.environment_dir)


class RuntimeAdapterEvidenceTest(unittest.IsolatedAsyncioTestCase):
    """The adapter the controller loaded must prove its rank and its exact SHA-256 back to the host."""

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = write_config(self.root / CONFIG_NAME)
        self.patch_path = self.root / "submit_oci.tar.gz"
        self.patch_path.write_bytes(b"layer")
        self.metadata = self.root / METADATA_NAME
        self.metadata.write_text("{}\n")
        self.adapter = self.root / "runtime_adapter.py"
        self.adapter.write_text("def adapt():\n    return 1\n")
        self.adapter_sha = hashlib.sha256(self.adapter.read_bytes()).hexdigest()

    async def start(self, environment, adapter=None, **kwargs):
        return await start_patched_service(
            environment, python="python3", patch_artifact="submit_oci.tar.gz",
            patch_path=self.patch_path, metadata_path=self.metadata,
            config_path=self.config, port=30000,
            runtime_adapter=self.adapter if adapter is None else adapter, **kwargs,
        )

    def evidence_response(self, **overrides: Any):
        payload = {
            "schema": "runtime-adapter-evidence/1",
            "rank": 0,
            "adapter_sha256": self.adapter_sha,
        }
        payload.update(overrides)
        return ExecResult(
            return_code=0,
            stdout="HARBOR_RUNTIME_ADAPTER=" + json.dumps(payload, sort_keys=True) + "\n",
        )

    async def test_matching_evidence_is_persisted_next_to_the_configuration(self) -> None:
        environment = ServiceEnvironment()
        environment.respond("HARBOR_RUNTIME_ADAPTER", self.evidence_response())
        await self.start(environment)
        launch = environment.commands(CONTROLLER_NAME)[0].command
        self.assertIn("--runtime-adapter /logs/verifier/runtime_adapter.py", launch)
        self.assertIn(f"--runtime-adapter-sha256 {self.adapter_sha}", launch)
        self.assertIn("/logs/verifier/runtime_adapter.py", environment.destinations())
        receipt = json.loads(
            (self.root / "verifier-config-runtime-adapter-rank-0.json").read_text()
        )
        self.assertEqual(receipt["adapter_sha256"], self.adapter_sha)

    async def test_an_unreadable_evidence_file_is_reported(self) -> None:
        environment = ServiceEnvironment()
        environment.respond("HARBOR_RUNTIME_ADAPTER",
                            ExecResult(return_code=1, stderr="No such file or directory"))
        with self.assertRaisesRegex(RuntimeError, "No such file"):
            await self.start(environment)

    async def test_an_evidence_read_that_wrote_to_neither_stream_is_reported(self) -> None:
        """The failure an operator reads is whichever stream the read wrote, so the fixed text is
        reachable only when it wrote nothing at all - which is what the guide promises about it, and
        what a read reporting its own exit code into no stream leaves the host holding."""
        environment = ServiceEnvironment()
        environment.respond("HARBOR_RUNTIME_ADAPTER", ExecResult(return_code=1))
        with self.assertRaisesRegex(RuntimeError, "adapter evidence read failed"):
            await self.start(environment)

    async def test_a_missing_evidence_frame_is_rejected(self) -> None:
        environment = ServiceEnvironment()
        environment.respond("HARBOR_RUNTIME_ADAPTER", ExecResult(return_code=0, stdout="ok\n"))
        with self.assertRaisesRegex(RuntimeError, "frame missing or ambiguous"):
            await self.start(environment)

    async def test_two_evidence_frames_are_rejected(self) -> None:
        frame = self.evidence_response().stdout or ""
        environment = ServiceEnvironment()
        environment.respond("HARBOR_RUNTIME_ADAPTER", ExecResult(return_code=0, stdout=frame * 2))
        with self.assertRaisesRegex(RuntimeError, "frame missing or ambiguous"):
            await self.start(environment)

    async def test_evidence_identity_is_enforced(self) -> None:
        for field_name, value in (
            ("schema", "runtime-adapter-evidence/2"),
            ("rank", 1),
            ("adapter_sha256", "f" * 64),
        ):
            with self.subTest(field=field_name):
                environment = ServiceEnvironment()
                environment.respond("HARBOR_RUNTIME_ADAPTER",
                                    self.evidence_response(**{field_name: value}))
                with self.assertRaisesRegex(RuntimeError, "identity mismatch"):
                    await self.start(environment)

    async def test_a_relative_adapter_path_is_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "absolute Path"):
            await self.start(ServiceEnvironment(), adapter=Path("runtime_adapter.py"))

    async def test_a_string_adapter_path_is_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "absolute Path"):
            await self.start(ServiceEnvironment(), adapter=str(self.adapter))

    async def test_a_symlinked_adapter_is_rejected(self) -> None:
        link = self.root / "linked_adapter.py"
        link.symlink_to(self.adapter)
        with self.assertRaisesRegex(ValueError, "non-symlink Python file"):
            await self.start(ServiceEnvironment(), adapter=link)

    async def test_a_non_python_adapter_is_rejected(self) -> None:
        shell = self.root / "adapter.sh"
        shell.write_text("echo adapt\n")
        with self.assertRaisesRegex(ValueError, "non-symlink Python file"):
            await self.start(ServiceEnvironment(), adapter=shell)


class RayIsolationLaunchTest(unittest.IsolatedAsyncioTestCase):
    """Ray isolation accepts only platform port evidence and a fully attested pod set."""

    PODS = ("pod-head", "pod-worker")

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = write_config(self.root / CONFIG_NAME, serve_node_count=2,
                                   serve_gpus_per_node=8)
        self.patch_path = self.root / "submit_oci.tar.gz"
        self.patch_path.write_bytes(b"layer")
        self.metadata = self.root / METADATA_NAME
        self.metadata.write_text("{}\n")

    async def start(self, environment, **kwargs):
        return await start_patched_service(
            environment, python="python3", patch_artifact="submit_oci.tar.gz",
            patch_path=self.patch_path, metadata_path=self.metadata,
            config_path=self.config, port=30000, ray_isolation=True, **kwargs,
        )

    def environment(self, *, pods=PODS, head="pod-head") -> ServiceEnvironment:
        return ServiceEnvironment(pods=pods, head=head)

    def install_evidence(
        self,
        environment: ServiceEnvironment,
        *,
        allocation: dict[str, Any] | None = None,
        gpus: int = 8,
        member: Any = None,
    ) -> None:
        """Answer the three Ray probes with the frames a healthy two-pod cluster would print."""
        node_ids = {pod: f"node-{index}" for index, pod in enumerate(self.PODS)}
        environment.respond("ray_isolation.py allocate", ray_frame(
            allocation if allocation is not None
            else {"port": 9418, "source": "head:PORT5", "contract": RAY_CONTRACT}
        ))
        environment.respond("ray_isolation.py member", member or (
            lambda command, pod: ray_frame(
                {"ready": True, "node_id": node_ids[pod], "python": "python3"}
            )
        ))
        environment.respond("ray_isolation.py cluster", lambda command, pod: ray_frame({
            "nodes": [
                {"NodeID": node_id, "Alive": True, "Resources": {"GPU": gpus}}
                for node_id in node_ids.values()
            ]
        }))

    async def test_attested_cluster_starts_with_the_allocated_gcs_address(self) -> None:
        environment = self.environment()
        self.install_evidence(environment)
        endpoint = await self.start(environment)
        self.assertEqual(endpoint, environment.addresses.endpoint)
        launches = environment.commands(CONTROLLER_NAME)
        self.assertEqual([call.pod_name for call in launches], list(self.PODS))
        for call in launches:
            self.assertIn("env RAY_PORT=9418", call.command)
            self.assertIn(f"RAY_ADDRESS={environment.addresses.ipv4}:9418", call.command)
            self.assertIn(f"HARBOR_SERVE_HEAD_IPV4={environment.addresses.ipv4}", call.command)
        self.assertIn(f"/logs/verifier/ray_isolation.py", environment.destinations())
        self.assertEqual(len(environment.commands("ray_isolation.py member")), 2)
        self.assertEqual(len(environment.commands("ray_isolation.py cluster")), 1)

    async def test_the_head_pod_is_launched_first(self) -> None:
        """Rank 0 must be the platform head so every rank joins the GCS address it selected."""
        environment = self.environment(pods=("pod-worker", "pod-head"))
        self.install_evidence(environment)
        await self.start(environment)
        launches = environment.commands(CONTROLLER_NAME)
        self.assertEqual([call.pod_name for call in launches], ["pod-head", "pod-worker"])
        self.assertIn("--rank 0", launches[0].command)

    async def test_an_unknown_head_is_rejected(self) -> None:
        environment = self.environment(head="pod-elsewhere")
        with self.assertRaisesRegex(RuntimeError, "actual head and exact platform pod set"):
            await self.start(environment)

    async def test_a_missing_head_is_rejected(self) -> None:
        environment = ServiceEnvironment(pods=self.PODS)
        with self.assertRaisesRegex(RuntimeError, "actual head and exact platform pod set"):
            await self.start(environment)

    async def test_extra_platform_pods_are_rejected(self) -> None:
        """Ray isolation must cover the whole job, so a wider pod set cannot be truncated."""
        environment = self.environment(pods=("pod-head", "pod-worker", "pod-spare"))
        with self.assertRaisesRegex(RuntimeError, "actual head and exact platform pod set"):
            await self.start(environment)

    async def test_a_static_ray_address_override_is_rejected(self) -> None:
        for variable in ("RAY_PORT", "RAY_ADDRESS"):
            with self.subTest(variable=variable):
                write_config(self.config, serve_node_count=2, serve_gpus_per_node=8,
                             launch_env={variable: "10.0.0.1:6379"})
                environment = self.environment()
                with self.assertRaisesRegex(RuntimeError, "must not override trusted Ray"):
                    await self.start(environment)

    async def test_invalid_port_evidence_is_rejected(self) -> None:
        contract = {"port": 9418, "source": "head:PORT5", "contract": RAY_CONTRACT}
        for label, allocation in (
            ("unsigned source", {**contract, "source": "scan:9418"}),
            ("non-numeric slot", {**contract, "source": "head:PORTx"}),
            ("non-string source", {**contract, "source": 5}),
            ("foreign contract", {**contract, "contract": "ray-2.9.0-cli-defaults"}),
            ("worker range port", {**contract, "port": 10500}),
            ("api port", {**contract, "port": 30000}),
            ("client port", {**contract, "port": 10001}),
        ):
            with self.subTest(label=label):
                environment = self.environment()
                self.install_evidence(environment, allocation=allocation)
                with self.assertRaisesRegex(RuntimeError, "invalid platform port evidence"):
                    await self.start(environment)

    async def test_a_failed_probe_is_reported_with_its_pod(self) -> None:
        environment = self.environment()
        self.install_evidence(environment)
        environment.respond("ray_isolation.py allocate",
                            ExecResult(return_code=1, stderr="no platform allocations"))
        with self.assertRaisesRegex(RuntimeError, "Ray isolation allocate failed on pod-head"):
            await self.start(environment)

    async def test_a_probe_without_a_unique_frame_is_rejected(self) -> None:
        for label, stdout in (("no frame", "started\n"),
                              ("two frames", 'HARBOR_RAY_ISOLATION={"port": 9418}\n' * 2)):
            with self.subTest(label=label):
                environment = self.environment()
                self.install_evidence(environment)
                environment.respond("ray_isolation.py allocate",
                                    ExecResult(return_code=0, stdout=stdout))
                with self.assertRaisesRegex(RuntimeError, "missing unique result"):
                    await self.start(environment)

    async def test_an_unrecognized_not_ready_reason_is_rejected(self) -> None:
        """Only the documented Ray startup states may be waited out; anything else is a failure."""
        environment = self.environment()
        self.install_evidence(environment, member=lambda command, pod: ray_frame(
            {"ready": False, "reason": "gcs_port_mismatch", "node_id": pod, "python": "python3"}
        ))
        with self.assertRaisesRegex(RuntimeError, "Unrecognized Ray startup-not-ready result"):
            await self.start(environment)

    async def test_a_pod_that_is_still_starting_is_swept_again(self) -> None:
        """A documented startup state is waited out, and the next sweep must re-probe every pod."""
        node_ids = {pod: f"node-{index}" for index, pod in enumerate(self.PODS)}
        probed: list[str] = []

        def member(command, pod):
            probed.append(pod)
            if len(probed) <= len(self.PODS):
                return ray_frame({"ready": False, "reason": "raylet_process_missing",
                                  "node_id": node_ids[pod], "python": "python3"})
            return ray_frame({"ready": True, "node_id": node_ids[pod], "python": "python3"})

        environment = self.environment()
        self.install_evidence(environment, member=member)
        with fast_poll():
            endpoint = await self.start(environment)
        self.assertEqual(endpoint, environment.addresses.endpoint)
        self.assertEqual(probed, [*self.PODS, *self.PODS])
        self.assertEqual(len(environment.commands("ray_isolation.py cluster")), 1)

    async def test_a_cluster_that_never_completes_is_bounded_by_the_shared_deadline(self) -> None:
        """The attestation budget is spent between probes, not only by the outer timeout.

        The module clock is replaced so the budget is exhausted deterministically after the first
        pods have answered; the event loop keeps its own clock, so the failure comes from the
        shared Ray deadline rather than from the enclosing `asyncio.timeout`.
        """
        ticks = iter(1000.0 + 0.4 * step for step in range(64))
        environment = self.environment()
        self.install_evidence(environment, member=lambda command, pod: ray_frame(
            {"ready": False, "reason": "gcs_process_missing", "node_id": pod, "python": "python3"}
        ))
        with patch.object(patch_eval, "time", SimpleNamespace(monotonic=lambda: next(ticks))):
            with self.assertRaisesRegex(RuntimeError, "timed out before complete pod attestation"):
                await self.start(environment, timeout_sec=1)
        self.assertEqual(environment.commands("ray_isolation.py cluster"), [])

    async def test_a_foreign_gpu_allocation_is_rejected(self) -> None:
        environment = self.environment()
        self.install_evidence(environment, gpus=4)
        with self.assertRaisesRegex(RuntimeError, "GPU allocation differs"):
            await self.start(environment)


# ----------------------------------------------------------------------------
# Clean scoring job state
# ----------------------------------------------------------------------------


class GitBaselineEnvironment:
    """Runs the baseline commands locally with real `git`.

    Two substitutions make that possible without a pod: `sudo -n` is dropped, because the test owns
    the repository it created, and the fixed scratch index is redirected into the test directory so
    a run leaves nothing behind in `/tmp`. The recorded command text is asserted separately.
    """

    def __init__(self, index: Path) -> None:
        self.index = index
        self.calls: list[Call] = []

    async def exec(self, command, cwd="/tmp", timeout_sec=None, user=None, pod_name=None):
        self.calls.append(Call(command, cwd, timeout_sec, user, pod_name))
        local = command.replace("sudo -n ", "").replace(BASELINE_INDEX, str(self.index))
        process = await asyncio.create_subprocess_exec(
            "bash", "-c", local, cwd=cwd,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        return ExecResult(
            return_code=process.returncode, stdout=stdout.decode(), stderr=stderr.decode()
        )


class CleanBaselineTest(unittest.IsolatedAsyncioTestCase):
    """The scoring job must start from the same engine commit and worktree the agent was given."""

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.repo = self.root / "engine"
        self.repo.mkdir()
        self._git("init", "-q", "-b", "main")
        (self.repo / "engine.py").write_text("print('engine v1')\n")
        self._git("add", "-A")
        self._git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                  "commit", "-q", "-m", "baseline")
        self.commit = self._git("rev-parse", "HEAD").strip()
        self.tree = self._git("write-tree").strip()
        self.environment = GitBaselineEnvironment(self.root / "baseline.index")

    def _git(self, *args: str) -> str:
        return subprocess.run(["git", "-C", str(self.repo), *args], check=True,
                              capture_output=True, text=True).stdout

    def metadata(self, **overrides: Any) -> dict[str, Any]:
        return {"base_commit": self.commit, "baseline_tree": self.tree, **overrides}

    async def test_an_untouched_repository_passes(self) -> None:
        await verify_clean_baseline(self.environment, str(self.repo), self.metadata())

    async def test_the_commands_run_as_root_against_the_fixed_scratch_index(self) -> None:
        """Both reads need `sudo -n`, and the scratch index must be removed before and after use."""
        await verify_clean_baseline(self.environment, str(self.repo), self.metadata())
        commit_command, tree_command = (call.command for call in self.environment.calls)
        self.assertEqual(commit_command,
                         f"sudo -n git -C {shlex.quote(str(self.repo))} rev-parse HEAD")
        self.assertEqual(tree_command.count(f"sudo -n rm -f $index"), 2)
        self.assertIn(f"index={BASELINE_INDEX}", tree_command)
        self.assertEqual([call.timeout_sec for call in self.environment.calls], [30, 300])

    async def test_a_different_commit_is_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "base commit mismatch"):
            await verify_clean_baseline(self.environment, str(self.repo),
                                        self.metadata(base_commit="a" * 40))

    async def test_an_unreadable_repository_is_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "base commit mismatch"):
            await verify_clean_baseline(self.environment, str(self.root / "absent"),
                                        self.metadata())

    async def test_a_modified_tracked_file_is_rejected(self) -> None:
        """A dirty worktree changes the written tree even though HEAD still matches."""
        (self.repo / "engine.py").write_text("print('engine patched')\n")
        with self.assertRaisesRegex(RuntimeError, "initial engine worktree mismatch"):
            await verify_clean_baseline(self.environment, str(self.repo), self.metadata())

    async def test_an_untracked_file_is_rejected(self) -> None:
        (self.repo / "leftover.py").write_text("print('left behind')\n")
        with self.assertRaisesRegex(RuntimeError, "initial engine worktree mismatch"):
            await verify_clean_baseline(self.environment, str(self.repo), self.metadata())

    async def test_a_recorded_tree_from_another_repository_is_rejected(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "initial engine worktree mismatch"):
            await verify_clean_baseline(self.environment, str(self.repo),
                                        self.metadata(baseline_tree="b" * 40))

    async def test_the_scratch_index_is_not_left_behind(self) -> None:
        await verify_clean_baseline(self.environment, str(self.repo), self.metadata())
        self.assertFalse(self.environment.index.exists())


class TerminalStateTest(unittest.IsolatedAsyncioTestCase):
    """A terminal platform state aborts the evaluation; an unanswered query does not."""

    async def test_an_environment_without_the_query_is_ignored(self) -> None:
        await raise_if_environment_stopped(SimpleNamespace(), context="Benchmark")

    async def test_a_live_environment_passes(self) -> None:
        await raise_if_environment_stopped(
            SimpleNamespace(terminal_state_reason=AsyncMock(return_value=None)),
            context="Benchmark",
        )

    async def test_a_terminal_state_aborts_with_its_reason(self) -> None:
        environment = SimpleNamespace(
            terminal_state_reason=AsyncMock(return_value="job preempted")
        )
        with self.assertRaisesRegex(RuntimeError, "Benchmark aborted: job preempted"):
            await raise_if_environment_stopped(environment, context="Benchmark")

    async def test_an_unanswered_query_is_not_terminal(self) -> None:
        """Losing the control-plane answer must not void a run that is still making progress."""
        for error in (subprocess.TimeoutExpired(cmd="status", timeout=5), TimeoutError()):
            with self.subTest(error=type(error).__name__):
                environment = SimpleNamespace(terminal_state_reason=AsyncMock(side_effect=error))
                await raise_if_environment_stopped(environment, context="Benchmark")


class TailLogTest(unittest.IsolatedAsyncioTestCase):
    """Driver diagnostics come from the log tail, whichever stream carries it."""

    async def test_stdout_is_returned_and_the_tail_is_bounded(self) -> None:
        environment = ServiceEnvironment()
        environment.respond("tail -c", ExecResult(return_code=0, stdout="driver traceback"))
        self.assertEqual(await tail_log(environment, "gate-driver"), "driver traceback")
        call = environment.commands("tail -c")[0]
        self.assertEqual(call.command, "tail -c 3000 /logs/verifier/gate-driver.log")
        self.assertEqual(call.timeout_sec, LOG_TAIL_TIMEOUT_SEC)
        self.assertEqual(LOG_TAIL_TIMEOUT_SEC, 120)
        self.assertIsNone(call.pod_name)

    async def test_a_per_pod_log_is_read_on_the_pod_that_wrote_it(self) -> None:
        """A worker's log exists only on its own pod, so the read has to be routed there."""
        environment = ServiceEnvironment()
        environment.respond("tail -c", ExecResult(return_code=0, stdout="killed by signal"))

        tail = await tail_log(
            environment, "rank-1", "/workspace/deploy", pod_name="serve-pod-1", timeout_sec=5
        )

        self.assertEqual(tail, "killed by signal")
        call = environment.commands("tail -c")[0]
        self.assertEqual(call.command, "tail -c 3000 /workspace/deploy/rank-1.log")
        self.assertEqual((call.pod_name, call.timeout_sec), ("serve-pod-1", 5))

    async def test_a_read_that_never_answers_ends_on_its_own_budget(self) -> None:
        """A caller inside a bounded phase may not be held by a transport that ignores its own."""

        class SilentEnvironment(ServiceEnvironment):
            async def exec(self, command, cwd=None, timeout_sec=None, user=None, pod_name=None):
                await asyncio.sleep(30)

        with self.assertRaises(TimeoutError):
            await tail_log(SilentEnvironment(), "gate-driver", timeout_sec=0.05)

    async def test_a_custom_logs_directory_is_used(self) -> None:
        environment = ServiceEnvironment()
        await tail_log(environment, "train-driver", "/logs/verifier/train")
        self.assertEqual(environment.commands("tail -c")[0].command,
                         "tail -c 3000 /logs/verifier/train/train-driver.log")

    async def test_stderr_is_used_when_stdout_is_empty(self) -> None:
        environment = ServiceEnvironment()
        environment.respond("tail -c", ExecResult(return_code=1, stdout="", stderr="no such file"))
        self.assertEqual(await tail_log(environment, "gate-driver"), "no such file")

    async def test_a_silent_tail_returns_an_empty_string(self) -> None:
        environment = ServiceEnvironment()
        environment.respond("tail -c", ExecResult(return_code=0, stdout=None, stderr=None))
        self.assertEqual(await tail_log(environment, "gate-driver"), "")


def _raising(error: BaseException):
    """Answer an exec by raising, the way a dropped transport or a deleted pod would."""

    def answer(command: str, pod_name: str | None) -> ExecResult:
        raise error

    return answer


class LogNoteTest(unittest.TestCase):
    """One spelling for a log that carried nothing, wherever the text behind a verdict came from."""

    def test_a_log_that_carried_nothing_says_so(self) -> None:
        """An empty tail interpolated bare ends the verdict at the colon before its explanation."""
        for text in ("", "   ", "\n", " \t\n "):
            with self.subTest(text=text):
                self.assertEqual(log_note(text), "<no log output>")

    def test_the_text_a_log_carried_is_handed_back_stripped(self) -> None:
        self.assertEqual(log_note("  CUDA out of memory\n"), "CUDA out of memory")
        self.assertEqual(log_note("line one\nline two"), "line one\nline two")

    def test_a_value_that_is_not_text_reads_as_no_output(self) -> None:
        """The Ray status is decoded from JSON, and a caller here already holds its exit code."""
        for value in (None, 0, 17, True, [], {}, ["worker failed"]):
            with self.subTest(value=value):
                self.assertEqual(log_note(value), "<no log output>")


class FailureLogTailTest(unittest.IsolatedAsyncioTestCase):
    """A caller that already holds a driver verdict must keep it, whatever the tail fetch does."""

    async def test_an_answered_fetch_returns_the_tail(self) -> None:
        environment = ServiceEnvironment()
        environment.respond("tail -c", ExecResult(return_code=0, stdout="  ValueError: bad step\n"))
        self.assertEqual(await failure_log_tail(environment, "gate-driver"), "ValueError: bad step")
        self.assertEqual(environment.commands("tail -c")[0].command,
                         "tail -c 3000 /logs/verifier/gate-driver.log")

    async def test_a_custom_logs_directory_reaches_the_fetch(self) -> None:
        environment = ServiceEnvironment()
        await failure_log_tail(environment, "curve-preflight", "/logs/verifier/curve-preflight")
        self.assertEqual(
            environment.commands("tail -c")[0].command,
            "tail -c 3000 /logs/verifier/curve-preflight/curve-preflight.log",
        )

    async def test_a_per_pod_fetch_keeps_its_pod_and_its_budget(self) -> None:
        """The liveness check reads one rank's log on that rank's pod, inside its own phase."""
        environment = ServiceEnvironment()
        environment.respond("tail -c", ExecResult(return_code=0, stdout="  CUDA OOM\n"))

        note = await failure_log_tail(
            environment, "rank-0", "/workspace/deploy", pod_name="serve-pod-0", timeout_sec=5
        )

        self.assertEqual(note, "CUDA OOM")
        call = environment.commands("tail -c")[0]
        self.assertEqual(call.command, "tail -c 3000 /workspace/deploy/rank-0.log")
        self.assertEqual((call.pod_name, call.timeout_sec), ("serve-pod-0", 5))

    async def test_the_default_budget_is_the_published_constant(self) -> None:
        """A caller that names no budget must get the one the module publishes, on both helpers."""
        for helper in (tail_log, failure_log_tail):
            with self.subTest(helper=helper.__name__):
                default = inspect.signature(helper).parameters["timeout_sec"].default
                self.assertEqual(default, LOG_TAIL_TIMEOUT_SEC)
                self.assertIsNone(inspect.signature(helper).parameters["pod_name"].default)

    async def test_a_fetch_that_never_answers_becomes_a_note(self) -> None:
        """A hung read is the one way the fetch could still eat the budget behind a verdict."""

        class SilentEnvironment(ServiceEnvironment):
            async def exec(self, command, cwd=None, timeout_sec=None, user=None, pod_name=None):
                await asyncio.sleep(30)

        with self.assertLogs(patch_eval.__name__, level=logging.WARNING) as logs:
            note = await failure_log_tail(
                SilentEnvironment(), "rank-2", "/workspace/deploy",
                pod_name="serve-pod-2", timeout_sec=0.05,
            )

        self.assertTrue(note.startswith("<log tail unavailable: TimeoutError:"))
        self.assertIn("rank-2 on serve-pod-2", logs.records[0].getMessage())

    async def test_an_unroutable_fetch_names_the_pod_it_was_sent_to(self) -> None:
        """A single-node read is named the way every other per-pod diagnostic names its target."""
        for pod, expected in (("serve-pod-1", "serve-pod-1"), (None, "default pod")):
            with self.subTest(pod=pod):
                environment = ServiceEnvironment()
                environment.respond("tail -c", _raising(RuntimeError("pod was recycled")))
                with self.assertLogs(patch_eval.__name__, level=logging.WARNING) as logs:
                    note = await failure_log_tail(
                        environment, "rank-1", "/workspace/deploy", pod_name=pod
                    )
                self.assertEqual(
                    note, "<log tail unavailable: RuntimeError: pod was recycled>"
                )
                self.assertIn(f"rank-1 on {expected}", logs.records[0].getMessage())

    async def test_a_driver_that_logged_nothing_says_so(self) -> None:
        """An empty tail must read as evidence, not as a message the caller forgot to fill in."""
        for stdout, stderr in (("", ""), (None, None), ("   \n", None)):
            with self.subTest(stdout=stdout):
                environment = ServiceEnvironment()
                environment.respond(
                    "tail -c", ExecResult(return_code=0, stdout=stdout, stderr=stderr)
                )
                self.assertEqual(
                    await failure_log_tail(environment, "gate-driver"), "<no log output>"
                )
                # The note is rendered, not spelled here: a second spelling is how the host's own
                # fetch and a rank's returned tail start reading differently.
                self.assertEqual(
                    await failure_log_tail(environment, "gate-driver"), log_note(stdout)
                )

    async def test_a_fetch_that_cannot_run_becomes_a_note_and_never_raises(self) -> None:
        """The verdict belongs to the caller: a failed diagnostics fetch may only annotate it."""
        errors = (
            TimeoutError("exec deadline"),
            subprocess.TimeoutExpired(cmd="tail", timeout=120),
            OSError("transport closed"),
            RuntimeError("pod already deleted"),
            ValueError("platform client refused the request"),
        )
        for error in errors:
            with self.subTest(error=type(error).__name__):
                environment = ServiceEnvironment()
                environment.respond("tail -c", _raising(error))
                with self.assertLogs(patch_eval.__name__, level=logging.WARNING) as logs:
                    note = await failure_log_tail(environment, "gate-driver")
                self.assertTrue(note.startswith(f"<log tail unavailable: {type(error).__name__}:"))
                self.assertTrue(note.endswith(">"))
                self.assertIn("gate-driver", logs.output[0])

    async def test_cancellation_is_not_swallowed_as_a_note(self) -> None:
        """Absorbing cancellation would let a cancelled verifier keep reporting its own verdict."""
        environment = ServiceEnvironment()
        environment.respond("tail -c", _raising(asyncio.CancelledError()))
        with self.assertRaises(asyncio.CancelledError):
            await failure_log_tail(environment, "gate-driver")


class ArchiveDetachedLogTest(unittest.IsolatedAsyncioTestCase):
    """The log behind a driver verdict is copied off the pod, and never speaks over that verdict."""

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.pod = VerifierPod()

    async def test_the_whole_log_is_copied_into_a_directory_the_archive_creates(self) -> None:
        """The tail quoted in a failure is bounded, so the archive has to carry what it cut off."""
        whole = b"step 1\n" * 2000 + b"ValueError: curve identity mismatch\n"
        self.pod.publish("/logs/verifier/gate/sft-gate-driver.log", whole)
        directory = self.root / "verifier" / "gate"

        with self.assertLogs(patch_eval.__name__, level=logging.INFO) as logs:
            await archive_detached_log(
                self.pod, "sft-gate-driver", "/logs/verifier/gate", directory
            )

        archived = directory / "sft-gate-driver.log"
        self.assertEqual(archived.read_bytes(), whole)
        self.assertEqual(self.pod.downloads, ["/logs/verifier/gate/sft-gate-driver.log"])
        self.assertIn(str(archived), logs.output[0])

    async def test_a_log_that_is_not_on_the_pod_leaves_a_warning_and_no_archive(self) -> None:
        """A pod recycled between the exit code and this copy must not void the exit code."""
        directory = self.root / "verifier" / "curve-assets"

        with self.assertLogs(patch_eval.__name__, level=logging.WARNING) as logs:
            await archive_detached_log(
                self.pod, "curve-preflight", "/logs/verifier/curve-preflight", directory
            )

        self.assertFalse((directory / "curve-preflight.log").exists())
        self.assertIn("curve-preflight", logs.output[0])

    async def test_a_transfer_that_outlasts_its_budget_is_abandoned(self) -> None:
        """A driver log is unbounded in size, so the copy may not consume the phase deadline."""

        class SlowPod(VerifierPod):
            async def download_file(self, remote, local, pod_name=None):
                await asyncio.sleep(30)

        with self.assertLogs(patch_eval.__name__, level=logging.WARNING) as logs:
            await archive_detached_log(
                SlowPod(), "sft-gate-driver", "/logs/verifier/gate", self.root, timeout_sec=0.05
            )

        self.assertFalse((self.root / "sft-gate-driver.log").exists())
        self.assertIn("sft-gate-driver", logs.output[0])

    async def test_the_default_budget_is_the_published_constant(self) -> None:
        default = inspect.signature(archive_detached_log).parameters["timeout_sec"].default
        self.assertEqual(default, LOG_ARCHIVE_TIMEOUT_SEC)

    async def test_cancellation_is_not_swallowed(self) -> None:
        """A verifier that lost its own deadline has no verdict left for this copy to protect."""

        class CancelledPod(VerifierPod):
            async def download_file(self, remote, local, pod_name=None):
                raise asyncio.CancelledError()

        with self.assertRaises(asyncio.CancelledError):
            await archive_detached_log(
                CancelledPod(), "sft-gate-driver", "/logs/verifier/gate", self.root
            )


class ExecDetailTest(unittest.TestCase):
    """A failed remote exec is described by whichever stream spoke, else by its exit code."""

    def test_the_stream_that_spoke_is_reported_without_surrounding_space(self) -> None:
        for stdout, stderr, expected in (
            ("", "ImportError: no module named torch\n", "ImportError: no module named torch"),
            ("  rank 0 aborted  ", None, "rank 0 aborted"),
            ("stdout noise", "stderr wins", "stderr wins"),
        ):
            with self.subTest(expected=expected):
                result = ExecResult(return_code=1, stdout=stdout, stderr=stderr)
                self.assertEqual(exec_detail(result), expected)

    def test_a_silent_command_is_named_by_its_exit_code(self) -> None:
        """Interpolating a bare stream left the operator reading the literal word `None` instead."""
        for stdout, stderr in ((None, None), ("", ""), ("  \n", None)):
            with self.subTest(stdout=stdout):
                result = ExecResult(return_code=137, stdout=stdout, stderr=stderr)
                self.assertEqual(exec_detail(result), "rc=137, no output")


class PortOwnershipTransportTest(unittest.IsolatedAsyncioTestCase):
    """A probe that never reached the pod is transient, not a foreign-listener verdict."""

    async def test_a_local_cli_timeout_is_retried(self) -> None:
        results = [
            subprocess.TimeoutExpired(cmd="exec", timeout=180),
            ExecResult(return_code=0, stdout="OWNED"),
        ]

        async def execute(command, cwd=None, timeout_sec=None, user=None, pod_name=None):
            outcome = results.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        environment = SimpleNamespace(
            exec=execute, upload_file=AsyncMock(),
        )
        with patch("harbor_envs.abstract_mlplat.retry.asyncio.sleep", AsyncMock()):
            await assert_port_owned(environment, silent_logger("tests.patch_eval.ownership"),
                                    port=30000)
        self.assertEqual(results, [])


class PortOwnershipVerdictTest(unittest.IsolatedAsyncioTestCase):
    """The probe exit code decides whether this trial failed or the probe itself did.

    `assert_port_owned` runs after readiness, so a wrong verdict either records a foreign listener
    as a healthy service or fails an honest submission over a transport hiccup. A real socket-table
    intersection needs the pod, so every exit code is answered by a double here.
    """

    def setUp(self) -> None:
        self.logger = silent_logger("tests.patch_eval.ownership.verdict")
        self.calls: list[Call] = []
        self.uploads: list[Upload] = []

    def environment(self, *outcomes: Any) -> SimpleNamespace:
        """Answer each probe with the next outcome, repeating the last once they run out."""
        pending = list(outcomes) or [ExecResult(return_code=0, stdout="OWNED")]

        async def execute(command, cwd=None, timeout_sec=None, user=None, pod_name=None):
            self.calls.append(Call(command, cwd, timeout_sec, user, pod_name))
            outcome = pending.pop(0) if len(pending) > 1 else pending[0]
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        async def upload(source, destination, pod_name=None):
            self.uploads.append(Upload(destination, pod_name, Path(source).read_bytes()))

        return SimpleNamespace(exec=execute, upload_file=upload)

    async def assert_owned(self, environment, **kwargs: Any) -> None:
        """Run the assertion with the retry backoff removed, since the delay is not under test."""
        with patch("harbor_envs.abstract_mlplat.retry.asyncio.sleep", AsyncMock()):
            await assert_port_owned(environment, self.logger, port=30000, **kwargs)

    async def test_the_repository_probe_runs_as_root_against_the_launch_pid(self) -> None:
        await self.assert_owned(self.environment())
        self.assertEqual([upload.destination for upload in self.uploads],
                         [f"/logs/verifier/{PORT_PROBE_NAME}"])
        self.assertEqual(self.uploads[0].payload, payload_file(PORT_PROBE_NAME).read_bytes())
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0].command,
                         f"python3 /logs/verifier/{PORT_PROBE_NAME} 30000 {SERVE_PID_PATH}")
        self.assertEqual((self.calls[0].user, self.calls[0].timeout_sec, self.calls[0].cwd),
                         ("root", 180, "/tmp"))

    async def test_an_endpoint_adds_the_nonce_log_arbitration(self) -> None:
        """Without an endpoint there is nothing to arbitrate, so the two flags stay off."""
        await self.assert_owned(self.environment(), endpoint="http://job-pod-0.cluster:30000",
                                pid_path="/workspace/deploy/rank-1.pid",
                                log_path="/workspace/deploy/rank-1.log")
        self.assertEqual(
            self.calls[0].command,
            f"python3 /logs/verifier/{PORT_PROBE_NAME} 30000 /workspace/deploy/rank-1.pid"
            " --endpoint http://job-pod-0.cluster:30000 --log /workspace/deploy/rank-1.log",
        )

    async def test_a_probe_that_never_reached_the_pod_is_retried(self) -> None:
        environment = self.environment(
            ExecResult(return_code=255, stderr="ssh probe failed: connection closed by remote host"),
            ExecResult(return_code=0, stdout="OWNED"),
        )
        await self.assert_owned(environment)
        self.assertEqual(len(self.calls), 2)

    async def test_an_exhausted_transport_probe_is_not_a_listener_verdict(self) -> None:
        """Three failed transports leave ownership unknown; that must not read as a port verdict."""
        environment = self.environment(
            ExecResult(return_code=255, stderr="ssh probe failed: connection closed by remote host")
        )
        with self.assertRaisesRegex(RuntimeError, "failed after 3 attempts") as raised:
            await self.assert_owned(environment)
        self.assertNotIsInstance(raised.exception, ServiceEndpointError)
        self.assertEqual(len(self.calls), 3)

    async def test_each_exit_code_maps_to_its_verdict(self) -> None:
        for code, expected in ((2, ServiceNotListening), (3, ForeignPortOwner),
                               (1, PortProbeError), (4, PortProbeError)):
            with self.subTest(code=code):
                self.calls.clear()
                environment = self.environment(ExecResult(return_code=code, stdout="probe report"))
                with self.assertRaises(expected) as raised:
                    await self.assert_owned(environment)
                self.assertIs(type(raised.exception), expected)
                self.assertIn(f"rc={code}", str(raised.exception))
                self.assertIn("probe report", str(raised.exception))
                # A decided verdict is final; only transport failures are attempted again.
                self.assertEqual(len(self.calls), 1)

    async def test_a_silent_stdout_falls_back_to_the_probe_stderr(self) -> None:
        environment = self.environment(
            ExecResult(return_code=1, stdout="", stderr="  pid file is unreadable  ")
        )
        with self.assertRaisesRegex(PortProbeError, "pid file is unreadable"):
            await self.assert_owned(environment)

    async def test_the_reported_probe_output_is_bounded(self) -> None:
        """A probe that prints a socket table must not be pasted whole into the result record."""
        environment = self.environment(ExecResult(return_code=3, stdout="x" * 4000))
        with self.assertRaises(ForeignPortOwner) as raised:
            await self.assert_owned(environment)
        self.assertEqual(str(raised.exception).count("x"), 900)


# ----------------------------------------------------------------------------
# Detached drivers
# ----------------------------------------------------------------------------


TOKEN = "0123456789abcdef0123456789abcdef"


def fixed_token():
    """Pin the per-invocation driver token so a check can pre-stage receipts and identity files."""
    return patch.object(patch_eval.uuid, "uuid4", return_value=SimpleNamespace(hex=TOKEN))


async def wait_until(predicate, timeout: float = 15.0) -> bool:
    """Poll *predicate* until it holds or the budget expires."""
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.05)
    return predicate()


@dataclass
class Driver:
    """The files one detached invocation leaves in the logs directory."""

    logs_dir: Path
    tag: str
    token: str = TOKEN
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def receipt(self) -> Path:
        return self.logs_dir / f"{self.tag}.rc"

    @property
    def identity(self) -> Path:
        return self.logs_dir / f"{self.tag}.{self.token}.identity"

    @property
    def cancel(self) -> Path:
        return self.logs_dir / f"{self.tag}.{self.token}.cancel"

    @property
    def log(self) -> Path:
        return self.logs_dir / f"{self.tag}.log"

    def fields(self) -> list[str]:
        return self.identity.read_text().split()


class DetachedDriverTest(unittest.IsolatedAsyncioTestCase):
    """Real detached execution: the receipt, its token arbitration, and every abort path."""

    def setUp(self) -> None:
        self.logs_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.environment = LocalShellEnvironment()

    def driver(self, tag: str) -> Driver:
        return Driver(self.logs_dir, tag)

    def reap(self, driver: Driver) -> None:
        """Terminate a group a check deliberately left running."""
        if not driver.identity.exists():
            return
        fields = driver.fields()
        if len(fields) < 2 or not fields[1].isdigit():
            return
        pgid = int(fields[1])
        if pgid > 1:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    async def run_driver(self, command: str, tag: str, **kwargs: Any) -> int:
        return await run_detached(self.environment, command=command, tag=tag,
                                  logs_dir=str(self.logs_dir), poll_interval_sec=0.05, **kwargs)

    async def test_a_successful_command_returns_zero_with_a_token_stamped_receipt(self) -> None:
        with fixed_token():
            self.assertEqual(await self.run_driver("true", "gate-driver", timeout_sec=60), 0)
        driver = self.driver("gate-driver")
        self.assertEqual(driver.receipt.read_text().split(), ["0", TOKEN])
        self.assertTrue(driver.log.exists())

    async def test_the_exit_code_of_the_command_is_returned(self) -> None:
        rc = await self.run_driver("/bin/sh -c 'exit 7'", "gate-driver", timeout_sec=60)
        self.assertEqual(rc, 7)

    async def test_the_wrapper_is_its_own_session_leader(self) -> None:
        """Detaching into a new session is what keeps the driver alive past the launch timeout."""
        with fixed_token():
            await self.run_driver("true", "gate-driver", timeout_sec=60)
        pid, pgid, sid, _birth, token = self.driver("gate-driver").fields()
        self.assertEqual({pid}, {pgid, sid})
        self.assertEqual(token, TOKEN)

    async def test_the_launch_is_detached_and_bounded_separately(self) -> None:
        await self.run_driver("true", "gate-driver", timeout_sec=60)
        launch = self.environment.calls[0]
        self.assertIn("setsid nohup env HARBOR_DRIVER_TOKEN=", launch.command)
        self.assertEqual((launch.cwd, launch.timeout_sec), (str(self.logs_dir), 60))
        self.assertEqual(self.environment.calls[1].timeout_sec, 120)

    async def test_an_invalid_tag_is_rejected(self) -> None:
        for tag in ("gate/driver", "gate driver", "../driver", "", "gate;rm"):
            with self.subTest(tag=tag), self.assertRaisesRegex(ValueError, "Invalid detached tag"):
                await self.run_driver("true", tag, timeout_sec=60)
        self.assertEqual(self.environment.calls, [])

    async def test_a_failed_launch_is_reported(self) -> None:
        self.environment.launch_failure = ExecResult(return_code=1, stderr="no space left")
        with self.assertRaisesRegex(RuntimeError, "gate-driver launch failed: no space left"):
            await self.run_driver("true", "gate-driver", timeout_sec=60)

    async def test_a_cancelled_launch_does_not_start_the_command(self) -> None:
        """The cancel flag of a previous stop must keep a relaunch from starting the driver."""
        driver = self.driver("gate-driver")
        with fixed_token():
            driver.cancel.touch()
            with self.assertRaisesRegex(RuntimeError, "launch failed"):
                await self.run_driver("touch " + shlex.quote(str(self.logs_dir / "started")),
                                      "gate-driver", timeout_sec=60)
        self.assertFalse((self.logs_dir / "started").exists())

    async def test_a_receipt_from_another_invocation_is_ignored(self) -> None:
        """A stale receipt left by an earlier driver must not be read as this run's exit code."""
        driver = self.driver("gate-driver")
        driver.receipt.write_text("0 " + "f" * 32 + "\n")
        with fixed_token():
            rc = await self.run_driver("/bin/sh -c 'exit 5'", "gate-driver", timeout_sec=60)
        self.assertEqual(rc, 5)
        self.assertEqual(driver.receipt.read_text().split(), ["5", TOKEN])

    async def test_an_out_of_range_receipt_is_rejected(self) -> None:
        driver = self.driver("gate-driver")
        with fixed_token():
            driver.receipt.write_text(f"300 {TOKEN}\n")
            self.addCleanup(self.reap, driver)
            with self.assertRaisesRegex(RuntimeError, "invalid terminal receipt: DONE 300"):
                await self.run_driver("sleep 60", "gate-driver", timeout_sec=60)

    async def test_a_non_numeric_receipt_is_rejected(self) -> None:
        driver = self.driver("gate-driver")
        with fixed_token():
            driver.receipt.write_text(f"killed {TOKEN}\n")
            self.addCleanup(self.reap, driver)
            with self.assertRaisesRegex(RuntimeError, "invalid terminal receipt"):
                await self.run_driver("sleep 60", "gate-driver", timeout_sec=60)

    async def test_an_unanswered_poll_is_retried(self) -> None:
        """A lost poll answer is a transport failure, not a finished driver."""
        polls: list[str] = []

        async def poll_status(command):
            polls.append(command)
            if len(polls) == 1:
                raise subprocess.TimeoutExpired(cmd="exec", timeout=120)
            return await self.environment.exec(command, cwd="/tmp", timeout_sec=120)

        rc = await self.run_driver("true", "gate-driver", timeout_sec=60, poll_status=poll_status)
        self.assertEqual(rc, 0)
        self.assertGreaterEqual(len(polls), 2)
        self.assertTrue(all("echo DONE" in command for command in polls))

    async def test_a_timeout_stops_the_detached_group(self) -> None:
        driver = self.driver("gate-driver")
        started = self.logs_dir / "started"
        with fixed_token():
            self.addCleanup(self.reap, driver)
            with self.assertRaisesRegex(RuntimeError, "did not finish within"):
                await self.run_driver(
                    f"/bin/sh -c {shlex.quote(f'touch {started}; sleep 120')}",
                    "gate-driver", timeout_sec=1.5,
                )
        self.assertTrue(started.exists())
        self.assertTrue(driver.cancel.exists())
        leader = int(driver.fields()[0])
        self.assertTrue(await wait_until(lambda: not Path(f"/proc/{leader}").exists()))
        self.assertEqual(self._group_members(driver.fields()[1]), [])

    async def test_a_stopped_dependency_aborts_and_stops_the_driver(self) -> None:
        """A dead agent environment means the measurement is void; the driver must not keep running."""
        dependency = SimpleNamespace(
            terminal_state_reason=AsyncMock(return_value="agent job stopped")
        )
        driver = self.driver("bench-driver")
        with fixed_token():
            self.addCleanup(self.reap, driver)
            with self.assertRaisesRegex(RuntimeError, "bench-driver aborted: agent job stopped"):
                await self.run_driver("sleep 120", "bench-driver", timeout_sec=60,
                                      dependencies=(dependency,))
        self.assertTrue(driver.cancel.exists())
        leader = int(driver.fields()[0])
        self.assertTrue(await wait_until(lambda: not Path(f"/proc/{leader}").exists()))

    async def test_a_terminal_job_is_not_cleaned_up(self) -> None:
        """When the job itself is gone there is nothing to stop, and the pod must not be probed."""
        self.environment.terminal_state_reason = AsyncMock(return_value="job deleted")
        driver = self.driver("gate-driver")
        with fixed_token():
            self.addCleanup(self.reap, driver)
            with self.assertRaisesRegex(RuntimeError, "gate-driver aborted: job deleted"):
                await self.run_driver("sleep 120", "gate-driver", timeout_sec=60)
        self.assertFalse(driver.cancel.exists())
        self.assertTrue(await wait_until(lambda: driver.identity.exists()))
        self.assertTrue(Path(f"/proc/{int(driver.fields()[0])}").exists())

    async def test_cancelling_the_caller_stops_the_driver(self) -> None:
        driver = self.driver("gate-driver")
        with fixed_token():
            self.addCleanup(self.reap, driver)
            task = asyncio.ensure_future(
                self.run_driver("sleep 120", "gate-driver", timeout_sec=60)
            )
            self.assertTrue(await wait_until(lambda: driver.identity.exists()))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue(await wait_until(lambda: driver.cancel.exists()))
        leader = int(driver.fields()[0])
        self.assertTrue(await wait_until(lambda: not Path(f"/proc/{leader}").exists()))

    @staticmethod
    def _group_members(pgid: str) -> list[str]:
        result = subprocess.run(["pgrep", "-g", pgid], capture_output=True, text=True, check=False)
        return result.stdout.split()


class DriverCleanupTest(unittest.IsolatedAsyncioTestCase):
    """`_stop_detached_driver` may only end the process group its own invocation registered."""

    def setUp(self) -> None:
        self.logs_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.environment = LocalShellEnvironment()

    async def _launch(self, tag: str) -> Driver:
        """Start one real detached driver and return once it registered its identity."""
        driver = Driver(self.logs_dir, tag)
        with fixed_token():
            task = asyncio.ensure_future(run_detached(
                self.environment, command="sleep 120", tag=tag, logs_dir=str(self.logs_dir),
                poll_interval_sec=0.05, timeout_sec=60,
            ))
            self.addCleanup(self._reap, driver, task)
            self.assertTrue(await wait_until(lambda: driver.identity.exists()))
        return driver

    def _reap(self, driver: Driver, task) -> None:
        task.cancel()
        if not driver.identity.exists():
            return
        fields = driver.fields()
        if len(fields) < 2 or not fields[1].isdigit():
            return
        pgid = int(fields[1])
        if pgid > 1:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    async def test_a_foreign_token_leaves_the_group_running(self) -> None:
        """A stop issued for another invocation must not reach this driver's group."""
        driver = await self._launch("gate-driver")
        leader = int(driver.fields()[0])
        await patch_eval._stop_detached_driver(
            self.environment, f"{self.logs_dir}/gate-driver", "f" * 32
        )
        self.assertTrue(Path(f"/proc/{leader}").exists())
        self.assertFalse(driver.cancel.exists())

    async def test_the_registered_group_is_terminated(self) -> None:
        driver = await self._launch("gate-driver")
        leader = int(driver.fields()[0])
        await patch_eval._stop_detached_driver(
            self.environment, f"{self.logs_dir}/gate-driver", TOKEN
        )
        self.assertTrue(driver.cancel.exists())
        self.assertFalse(Path(f"/proc/{leader}").exists())

    async def test_an_unconfirmed_cleanup_is_only_warned_about(self) -> None:
        """Cleanup is best effort: a failure must not replace the error that triggered it."""
        environment = ServiceEnvironment()
        environment.respond("touch", ExecResult(return_code=1, stderr="permission denied"))
        with self.assertLogs("verify.delivery.patch_eval", level="WARNING") as captured:
            await patch_eval._stop_detached_driver(environment, "/logs/verifier/gate", TOKEN)
        self.assertIn("driver cleanup unconfirmed", captured.output[0])

    async def test_an_unreachable_pod_is_only_warned_about(self) -> None:
        for error in (OSError("broken pipe"), TimeoutError(),
                      subprocess.SubprocessError("cli failed"), RuntimeError("job gone")):
            with self.subTest(error=type(error).__name__):
                environment = SimpleNamespace(exec=AsyncMock(side_effect=error))
                with self.assertLogs("verify.delivery.patch_eval", level="WARNING") as captured:
                    await patch_eval._stop_detached_driver(environment, "/logs/verifier/gate",
                                                           TOKEN)
                self.assertIn("driver cleanup unconfirmed", captured.output[0])


if __name__ == "__main__":
    unittest.main()
