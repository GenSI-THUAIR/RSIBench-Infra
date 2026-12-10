"""Offline checks for the shared ML-platform lifecycle and its exec-channel file transfer.

`harbor_envs.abstract_mlplat.mlplatform_base` is the one code path every platform
evaluation walks before an agent starts: it waits for the exec channel, waits for the
accelerator topology the job declared, takes an exclusive lock on the pod workdir,
resets the trial directories, and moves every file in and out of the pod through a
single exec primitive. None of it was reachable from this suite, because the only
concrete subclass in the repository needs the optional `modal` extra.

These checks drive the base class through a local double whose exec channel is a real
`bash` inside a temporary pod tree, so base64 chunking, SHA256 verification,
`noclobber` locking, and the tar round-trips run against real coreutils instead of a
mock of them. Readiness loops and fault injection use scripted replies. No platform
job, GPU, credential, or network is involved.

Example:
    python -m pytest tests/test_mlplatform_base.py -q
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
import unittest
from collections import deque
from enum import Enum
from pathlib import Path
from unittest.mock import patch

from harbor.environments.base import ExecResult
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from harbor_envs.abstract_mlplat import mlplatform_base
from harbor_envs.abstract_mlplat.mlplatform_base import MLPlatformEnvironment

_SHELL_TOOLS = ("bash", "base64", "sha256sum", "gzip", "dd", "tar", "stat", "wc", "find")
_MISSING_TOOLS = [tool for tool in _SHELL_TOOLS if shutil.which(tool) is None]

_LOGGER_NAME = "tests.mlplatform_base"
# Keep the double's own records out of the suite output while assertLogs still sees them.
logging.getLogger(_LOGGER_NAME).addHandler(logging.NullHandler())
logging.getLogger(_LOGGER_NAME).propagate = False

# Absolute pod paths the base class invents on its own, rewritten into the temporary
# pod tree. The lookbehind keeps the rewrite to shell word starts (a space, or the
# `if=` of a dd argument), which never occur inside a base64 payload.
_POD_PATH_RE = re.compile(r"(?<![^ =])(/logs|/tests|/solution|/app|/tmp)(?![\w-])")
# A staged base64 chunk is a bare shell word that may itself start with "/tmp": match the
# transfer commands that carry one so the payload is passed through untouched.
_PRINTF_WRITE_RE = re.compile(r"^(.*printf '%[^']*s' )([^ ]+)( > [^ ]+)$")

_real_sleep = asyncio.sleep


async def _instant_sleep(delay: float) -> None:
    """Yield to the loop instead of waiting, so retry and poll paths stay fast."""
    del delay
    await _real_sleep(0)


def _no_delay():
    """Collapse every retry and poll interval for the duration of a check."""
    return patch("asyncio.sleep", _instant_sleep)


def _reaped_pid() -> int:
    """Return the pid of a process that has already been waited for."""
    finished = subprocess.Popen(["true"])  # noqa: S603,S607 - fixed argv, no shell
    finished.wait()
    return finished.pid


class _PodEnvironment(MLPlatformEnvironment):
    """Concrete platform double: the exec channel is a real shell in a temporary pod tree.

    Scripted replies in `replies` take precedence over the shell, and `interceptors`
    can replace a command, answer it directly, or raise, which is how transport faults
    are injected without touching the module under test.
    """

    def __init__(self, root: Path, **kwargs) -> None:
        """Split the temporary root into a pod tree and a host-side trial directory."""
        self.pod = root / "pod"
        (self.pod / "tmp").mkdir(parents=True, exist_ok=True)
        self.commands: list[str] = []
        self.pod_names: list[str | None] = []
        self.replies: deque[ExecResult | BaseException] = deque()
        self.interceptors: list = []
        self.hooks: list[str] = []
        self.topology: tuple[int, int] = (0, 0)
        self.abort_reason: str | None = None
        self.refreshes = 0
        self.stopped = 0
        self.requires_lock = True
        self.resets_workdir = True
        environment_dir = root / "environment"
        environment_dir.mkdir(parents=True, exist_ok=True)
        defaults = {
            "environment_dir": environment_dir,
            "environment_name": "platform-double",
            "session_id": "demo-task__trial__env",
            "trial_paths": TrialPaths(trial_dir=root / "demo-task__trial"),
            "task_env_config": EnvironmentConfig(os="linux", workdir="/app"),
            "logger": logging.getLogger(_LOGGER_NAME),
        }
        super().__init__(**{**defaults, **kwargs})
        self._session_tag = f"{self.session_id}:{os.getpid()}"

    # -- platform contract -------------------------------------------------

    @staticmethod
    def type() -> str:
        return "platform-double"

    def _validate_definition(self) -> None:
        return None

    def create_evaluation_environment(self, **kwargs):
        raise NotImplementedError("the double never serves a model")

    async def service_endpoint(self, port: int) -> str:
        return f"http://platform-double:{port}"

    async def _ensure_job(self) -> None:
        self.hooks.append("ensure-job")

    async def _stop_owned_job(self) -> None:
        self.hooks.append("stop-job")
        self.stopped += 1

    async def _start_cluster(self) -> None:
        self.hooks.append("start-cluster")

    async def _on_environment_started(self) -> None:
        self.hooks.append("started")

    async def _on_environment_stopping(self) -> None:
        self.hooks.append("stopping")

    async def _refresh_exec_target(self) -> None:
        self.refreshes += 1

    async def terminal_state_reason(self) -> str | None:
        return self.abort_reason

    def _expected_cluster_topology(self) -> tuple[int, int]:
        return self.topology

    def _requires_workdir_lock(self) -> bool:
        return self.requires_lock

    def _should_reset_workdir(self) -> bool:
        return self.resets_workdir

    # -- exec channel ------------------------------------------------------

    def _map(self, command: str) -> str:
        """Rewrite pod-absolute paths into the temporary tree, leaving payloads alone."""
        if match := _PRINTF_WRITE_RE.match(command):
            head, payload, tail = match.groups()
            return self._map_paths(head) + payload + self._map_paths(tail)
        return self._map_paths(command)

    def _map_paths(self, text: str) -> str:
        return _POD_PATH_RE.sub(lambda match: f"{self.pod}{match.group(1)}", text)

    async def _exec_cmd_platform(self, command, *, cwd=None, env=None, timeout_sec=None,
                                 user=None, pod_name=None, on_output=None) -> ExecResult:
        """Record the command, then answer it from the script or the real shell."""
        del user  # The double owns the whole pod tree and cannot switch users.
        self.commands.append(command)
        self.pod_names.append(pod_name)
        if self.replies:
            reply = self.replies.popleft()
            if isinstance(reply, BaseException):
                raise reply
            return reply
        for intercept in self.interceptors:
            reply = intercept(command)
            if reply is None:
                continue
            if isinstance(reply, BaseException):
                raise reply
            if isinstance(reply, str):
                command = reply
                break
            return reply
        process = await asyncio.create_subprocess_exec(
            "bash", "-c", self._map(command),
            cwd=self._map(cwd) if cwd else str(self.pod),
            env={**os.environ, **(env or {})},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        result = ExecResult(stdout=stdout.decode(errors="replace"),
                            stderr=stderr.decode(errors="replace"),
                            return_code=process.returncode)
        if on_output is not None:
            for text, stream in ((result.stdout, "stdout"), (result.stderr, "stderr")):
                if text:
                    await on_output(text, stream)
        return result

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        return await self._exec_cmd_platform(command, cwd=cwd, env=env,
                                             timeout_sec=timeout_sec, user=user)

    # -- test helpers ------------------------------------------------------

    def host(self, pod_path: str) -> Path:
        """Host path of a pod-absolute path, for assertions on transferred bytes."""
        return self.pod / pod_path.lstrip("/")

    def remote_file(self, pod_path: str, payload: bytes) -> Path:
        """Place a file in the pod tree and return its host path."""
        target = self.host(pod_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        return target

    def lock_file(self, workdir: str = "/app") -> Path:
        """Host path of the workdir lock the base class would take."""
        return self.host(MLPlatformEnvironment._workdir_lock_path(workdir))


class _PodFixture(unittest.IsolatedAsyncioTestCase):
    """Build one platform double per check in a temporary directory."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.env = self.make_environment()

    def make_environment(self, **kwargs) -> _PodEnvironment:
        kwargs.setdefault("collect_agent_trajectory", False)
        return _PodEnvironment(self.root, **kwargs)


class PlatformHelpersTest(unittest.TestCase):
    """The pure helpers that decide lock identity and read the cluster probe."""

    def test_workdir_lock_path_is_stable_and_outside_the_workdir(self):
        first = MLPlatformEnvironment._workdir_lock_path("/app")
        self.assertEqual(first, MLPlatformEnvironment._workdir_lock_path("/app"))
        self.assertNotEqual(first, MLPlatformEnvironment._workdir_lock_path("/workspace"))
        self.assertTrue(first.startswith("/tmp/.harbor-workdir-"))
        self.assertTrue(first.endswith(".lock"))
        # The lock must survive the workdir reset that start() performs.
        self.assertNotIn("/app", first)
        self.assertIn(hashlib.sha256(b"/app").hexdigest()[:16], first)

    def test_cluster_probe_reads_the_last_json_object(self):
        stdout = (
            "ray warning on stderr mirror\n"
            '{"nodes_alive": 1, "min_devices": 8}\n'
            "not json at all\n"
            "[1, 2]\n"
            '{"nodes_alive": 2, "min_devices": 8}\n'
        )
        self.assertEqual(MLPlatformEnvironment._parse_cluster_probe(stdout),
                         {"nodes_alive": 2, "min_devices": 8})

    def test_cluster_probe_without_json_is_unknown(self):
        for stdout in (None, "", "   ", "no json here", "{broken", "[1, 2]"):
            with self.subTest(stdout=stdout):
                self.assertIsNone(MLPlatformEnvironment._parse_cluster_probe(stdout))

    def test_only_a_definitely_dead_owner_releases_a_lock(self):
        session = "demo-task__trial__env"
        self.assertTrue(MLPlatformEnvironment._owner_process_is_gone(
            f"{session}:{_reaped_pid()}"))
        for owner in (f"{session}:{os.getpid()}", f"{session}:1", f"{session}:0",
                      f"{session}:-5", f"{session}:unknown", "", "  "):
            with self.subTest(owner=owner):
                self.assertFalse(MLPlatformEnvironment._owner_process_is_gone(owner))


class EnvironmentDefinitionTest(_PodFixture):
    """Construction options and the capabilities a platform may leave unimplemented."""

    def test_platform_name_unwraps_an_enum_type(self):
        class _Kind(str, Enum):
            PLATFORM = "enum-platform"

        with patch.object(_PodEnvironment, "type", staticmethod(lambda: _Kind.PLATFORM)):
            self.assertEqual(self.make_environment().platform_name, "enum-platform")
        self.assertEqual(self.env.platform_name, "platform-double")

    def test_profile_file_overrides_the_shared_task_configuration(self):
        (self.root / "environment" / "profiles.json").write_text(
            '{"environment": {"os": "linux", "workdir": "/workspace/profiled"}}\n'
        )
        profiled = self.make_environment(profile_file="profiles.json")
        self.assertEqual(profiled.task_env_config.workdir, "/workspace/profiled")
        self.assertEqual(profiled._profile_file,
                         (self.root / "environment" / "profiles.json").resolve())
        # The task file the profile was read from is untouched for the next instance.
        self.assertEqual(self.make_environment().task_env_config.workdir, "/app")

    def test_unimplemented_capabilities_name_the_platform(self):
        with self.assertRaisesRegex(NotImplementedError, "_PodEnvironment"):
            asyncio.run(self.env.attach())
        for coroutine in (self.env.service_addresses(8000),):
            with self.assertRaisesRegex(NotImplementedError, "platform-double"):
                asyncio.run(coroutine)
        with self.assertRaisesRegex(NotImplementedError, "platform-double"):
            self.env.assert_reference_isolation(task=None, benchmark=None)

    def test_shared_defaults_keep_a_platform_conservative(self):
        plain = MLPlatformEnvironment
        self.assertEqual(plain._expected_cluster_topology(self.env), (0, 0))
        self.assertTrue(plain._requires_workdir_lock(self.env))
        self.assertTrue(plain._should_reset_workdir(self.env))
        self.assertEqual(plain._job_label(self.env), "platform-double")
        self.assertIsNone(asyncio.run(plain.terminal_state_reason(self.env)))
        self.assertIsNone(asyncio.run(plain._refresh_exec_target(self.env)))
        self.assertIsNone(asyncio.run(plain._exec_readiness_abort_reason(self.env)))

    def test_implicit_skill_registries_are_rejected(self):
        env = self.make_environment(install_task_skills=True)
        with self.assertRaisesRegex(ValueError, "implicit registries"):
            asyncio.run(env._install_task_skills())


class ExecReadinessTest(_PodFixture):
    """The wait that decides whether a job is usable at all."""

    async def test_readiness_returns_once_the_probe_answers(self):
        self.env.replies.extend([
            ExecResult(stdout="", stderr="container creating", return_code=1),
            ExecResult(stdout="mlplatform-exec-ready", stderr="", return_code=0),
        ])
        with _no_delay():
            await self.env._wait_for_exec()
        self.assertEqual(len(self.env.commands), 2)
        # A failed probe gets one chance to refresh stale exec metadata.
        self.assertEqual(self.env.refreshes, 1)

    async def test_readiness_rejects_a_truncated_probe_reply(self):
        self.env.replies.extend([
            ExecResult(stdout="mlplatform-exec", stderr="", return_code=0),
            ExecResult(stdout="mlplatform-exec-ready", stderr="", return_code=0),
        ])
        with _no_delay():
            await self.env._wait_for_exec()
        self.assertEqual(len(self.env.commands), 2)

    async def test_readiness_aborts_on_a_terminal_job_state(self):
        self.env.abort_reason = "job entered FAILED"
        self.env.replies.append(ExecResult(stdout="", stderr="gone", return_code=1))
        with self.assertRaisesRegex(RuntimeError, "job entered FAILED"):
            await self.env._wait_for_exec()
        self.assertEqual(len(self.env.commands), 1)

    async def test_readiness_timeout_reports_the_last_failure(self):
        self.env.replies.append(ExecResult(stdout="", stderr="pod pending", return_code=1))
        with patch.object(mlplatform_base, "_EXEC_READY_TIMEOUT_SEC", 0):
            with self.assertRaisesRegex(RuntimeError, "pod pending"):
                await self.env._wait_for_exec()

    async def test_a_probe_timeout_is_not_a_readiness_verdict(self):
        self.env.replies.append(subprocess.TimeoutExpired("probe", 15))
        with patch.object(mlplatform_base, "_EXEC_READY_TIMEOUT_SEC", 0):
            with self.assertRaisesRegex(RuntimeError, r"exec probe timed out after 15s"):
                await self.env._wait_for_exec()


class ClusterReadinessTest(_PodFixture):
    """The wait that holds start() open until the job reaches its declared topology."""

    def _probe(self, nodes: int, devices: int) -> ExecResult:
        return ExecResult(
            stdout=f'{{"nodes_alive": {nodes}, "min_devices": {devices}}}\n',
            stderr="", return_code=0)

    async def test_a_single_pod_job_never_probes(self):
        self.env.topology = (0, 0)
        await self.env._wait_for_cluster_ready()
        self.assertEqual(self.env.commands, [])

    async def test_the_wait_ends_on_the_declared_topology(self):
        self.env.topology = (2, 8)
        self.env.replies.extend([
            ExecResult(stdout='{"probe_error": "no python interpreter with ray available"}',
                       stderr="", return_code=0),
            self._probe(1, 8),
            self._probe(2, 8),
        ])
        with _no_delay():
            await self.env._wait_for_cluster_ready()
        self.assertEqual(len(self.env.commands), 3)

    async def test_a_node_without_its_accelerators_is_not_ready(self):
        self.env.topology = (2, 8)
        self.env.replies.append(self._probe(2, 4))
        with patch.object(mlplatform_base, "_CLUSTER_READY_TIMEOUT_SEC", 0):
            with self.assertRaisesRegex(RuntimeError, r"min_devices=4/8"):
                await self.env._wait_for_cluster_ready()

    async def test_an_unparsed_probe_reply_keeps_the_job_unready(self):
        self.env.topology = (1, 0)
        self.env.replies.append(ExecResult(stdout="", stderr="ray not installed",
                                           return_code=1))
        with patch.object(mlplatform_base, "_CLUSTER_READY_TIMEOUT_SEC", 0):
            with self.assertRaisesRegex(RuntimeError, "ray not installed"):
                await self.env._wait_for_cluster_ready()

    async def test_a_probe_timeout_is_reported_not_swallowed(self):
        self.env.topology = (2, 8)
        self.env.replies.append(subprocess.TimeoutExpired("probe", 120))
        with patch.object(mlplatform_base, "_CLUSTER_READY_TIMEOUT_SEC", 0):
            with self.assertRaisesRegex(RuntimeError, r"cluster probe timed out after 120s"):
                await self.env._wait_for_cluster_ready()

    async def test_a_terminal_job_state_ends_the_wait_early(self):
        self.env.topology = (2, 8)
        self.env.abort_reason = "job entered KILLED"
        self.env.replies.append(self._probe(1, 8))
        with self.assertRaisesRegex(RuntimeError, "cluster readiness aborted: job entered KILLED"):
            await self.env._wait_for_cluster_ready()
        self.assertEqual(len(self.env.commands), 1)


@unittest.skipIf(_MISSING_TOOLS, f"requires {' '.join(_MISSING_TOOLS)}")
class WorkdirLockTest(_PodFixture):
    """Exclusive workdir ownership, run against a real `noclobber` shell.

    start() empties the trial directories, so two runs sharing a job would delete each
    other's files. The lock is the only thing preventing that, and the owner tag is
    `<session>:<pid>`: comparing it by substring would both hand the lock to a stranger
    and let this run delete a stranger's lock.
    """

    async def test_a_free_workdir_is_claimed_with_our_own_tag(self):
        await self.env._acquire_workdir_lock("/app")
        self.assertEqual(self.env.lock_file().read_text().strip(), self.env._session_tag)

    async def test_claiming_twice_is_not_a_conflict_with_ourselves(self):
        await self.env._acquire_workdir_lock("/app")
        await self.env._acquire_workdir_lock("/app")
        self.assertEqual(self.env.lock_file().read_text().strip(), self.env._session_tag)

    async def test_a_live_owner_blocks_the_workdir(self):
        self.env.lock_file().write_text(f"demo-task__trial__env:1\n")
        with self.assertRaisesRegex(RuntimeError, "another run holds"):
            await self.env._acquire_workdir_lock("/app")
        self.assertEqual(self.env.lock_file().read_text().strip(),
                         "demo-task__trial__env:1")

    async def test_an_owner_whose_pid_extends_ours_is_still_a_stranger(self):
        live = str(os.getpid())
        if len(live) < 2:
            self.skipTest("a launcher pid short enough to be its own prefix")
        # Our tag is a strict substring of the owner tag, and the owner is alive.
        self.env._session_tag = f"demo-task__trial__env:{live[:-1]}"
        owner = f"demo-task__trial__env:{live}"
        self.env.lock_file().write_text(f"{owner}\n")
        with self.assertRaisesRegex(RuntimeError, "another run holds"):
            await self.env._acquire_workdir_lock("/app")
        self.assertEqual(self.env.lock_file().read_text().strip(), owner)

    async def test_an_abandoned_lock_is_reclaimed_after_the_stale_window(self):
        lock = self.env.lock_file()
        lock.write_text("demo-task__trial__env:1\n")
        stale = time.time() - mlplatform_base._WORKDIR_LOCK_STALE_SEC - 60
        os.utime(lock, (stale, stale))
        await self.env._acquire_workdir_lock("/app")
        self.assertEqual(lock.read_text().strip(), self.env._session_tag)

    async def test_a_dead_owner_does_not_block_the_pod_for_hours(self):
        owner = f"demo-task__trial__env:{_reaped_pid()}"
        self.env.lock_file().write_text(f"{owner}\n")
        with self.assertLogs(_LOGGER_NAME, "WARNING") as captured:
            await self.env._acquire_workdir_lock("/app")
        self.assertEqual(self.env.lock_file().read_text().strip(), self.env._session_tag)
        self.assertIn("dead owner", "\n".join(captured.output))

    async def test_a_lost_lock_probe_reply_is_retried(self):
        self.env.replies.extend([
            ExecResult(stdout="", stderr="transport reset", return_code=1),
            ExecResult(stdout="ACQUIRED\n", stderr="", return_code=0),
        ])
        with _no_delay():
            await self.env._acquire_workdir_lock("/app")
        self.assertEqual(len(self.env.commands), 2)

    async def test_releasing_removes_only_our_own_lock(self):
        await self.env._acquire_workdir_lock("/app")
        await self.env._release_workdir_lock("/app")
        self.assertFalse(self.env.lock_file().exists())

    async def test_releasing_leaves_a_lock_whose_owner_extends_our_tag(self):
        owner = f"{self.env._session_tag}0"
        self.env.lock_file().write_text(f"{owner}\n")
        await self.env._release_workdir_lock("/app")
        self.assertEqual(self.env.lock_file().read_text().strip(), owner)

    async def test_releasing_a_lock_never_fails_a_finished_trial(self):
        self.env.replies.append(RuntimeError("pod already gone"))
        await self.env._release_workdir_lock("/app")


@unittest.skipIf(_MISSING_TOOLS, f"requires {' '.join(_MISSING_TOOLS)}")
class LifecycleTest(_PodFixture):
    """start() and stop() ordering, directory reset, and rollback of an owned job."""

    def setUp(self) -> None:
        super().setUp()
        self.env.replies.append(
            ExecResult(stdout="mlplatform-exec-ready", stderr="", return_code=0))

    async def test_start_prepares_directories_locks_and_resets_trial_state(self):
        stale = self.env.remote_file("/logs/agent/previous-trial.json", b"{}\n")
        keeper = self.env.remote_file("/app/../keep-me.txt", b"outside the reset\n")
        await self.env.start(False)
        self.assertEqual(self.env.hooks, ["ensure-job", "start-cluster", "started"])
        for pod_path in ("/logs/agent", "/logs/verifier", "/logs/artifacts",
                         "/tests", "/solution", "/app"):
            self.assertTrue(self.env.host(pod_path).is_dir(), pod_path)
        self.assertFalse(stale.exists())
        self.assertTrue(keeper.exists())
        self.assertEqual(self.env.lock_file().read_text().strip(), self.env._session_tag)

        await self.env.stop(True)
        self.assertEqual(self.env.hooks[-2:], ["stopping", "stop-job"])
        self.assertFalse(self.env.lock_file().exists())

    async def test_start_bootstraps_the_workdir_without_the_workdir(self):
        await self.env.start(False)
        # The first command after readiness must not depend on the task workdir,
        # which a freshly created job does not have yet.
        bootstrap = self.env.commands[1]
        self.assertTrue(bootstrap.startswith("mkdir -p "), bootstrap)
        self.assertIn("chmod 777 ", bootstrap)

    async def test_start_honours_a_platform_that_shares_no_workdir(self):
        self.env.requires_lock = False
        self.env.resets_workdir = False
        await self.env.start(False)
        self.assertFalse(self.env.lock_file().exists())
        reset = [command for command in self.env.commands if "-mindepth 1" in command]
        self.assertEqual(len(reset), 1)
        self.assertNotIn("/app", reset[0])
        self.assertIn("/solution", reset[0])

        await self.env.stop(True)
        self.assertTrue(all("harbor-workdir-" not in command
                            for command in self.env.commands))

    async def test_start_retries_directory_initialization(self):
        self.env.replies.append(ExecResult(stdout="", stderr="exec flake", return_code=1))
        with _no_delay():
            await self.env.start(False)
        self.assertTrue(self.env.host("/logs/artifacts").is_dir())

    async def test_start_gives_up_when_directories_stay_unwritable(self):
        self.env.replies.extend(
            ExecResult(stdout="", stderr="read-only pod", return_code=1) for _ in range(3))
        with _no_delay(), self.assertRaisesRegex(Exception, "read-only pod"):
            await self.env.start(False)

    async def test_start_waits_for_the_cluster_before_touching_the_pod(self):
        self.env.topology = (2, 8)
        self.env.replies.append(ExecResult(
            stdout='{"nodes_alive": 2, "min_devices": 8}', stderr="", return_code=0))
        await self.env.start(False)
        probe, bootstrap = self.env.commands[1], self.env.commands[2]
        self.assertIn("import ray", probe)
        self.assertTrue(bootstrap.startswith("mkdir -p "), bootstrap)

    async def test_start_rolls_back_a_job_whose_exec_channel_never_opens(self):
        self.env.replies.clear()
        self.env.abort_reason = "job entered FAILED"
        self.env.replies.append(ExecResult(stdout="", stderr="gone", return_code=1))
        with self.assertRaisesRegex(RuntimeError, "job entered FAILED"):
            await self.env.start(False)
        self.assertEqual(self.env.stopped, 1)

    async def test_start_rolls_back_a_job_when_the_caller_is_cancelled(self):
        async def _cancelled() -> None:
            raise asyncio.CancelledError

        self.env._wait_for_exec = _cancelled
        with self.assertRaises(asyncio.CancelledError):
            await self.env.start(False)
        self.assertEqual(self.env.stopped, 1)

    async def test_stop_releases_the_lock_before_stopping_the_job(self):
        await self.env.start(False)
        self.env.commands.clear()
        await self.env.stop(True)
        self.assertEqual(self.env.hooks[-2:], ["stopping", "stop-job"])
        self.assertIn("rm -f /tmp/.hb-transfer-*", self.env.commands[0])
        self.assertIn("harbor-workdir-", self.env.commands[1])

    async def test_stop_tolerates_an_unreachable_pod(self):
        await self.env.start(False)
        self.env.interceptors.append(
            lambda command: RuntimeError("pod gone") if ".hb-transfer-" in command else None)
        await self.env.stop(True)
        self.assertEqual(self.env.stopped, 1)
        self.assertFalse(self.env.lock_file().exists())

    async def test_the_trajectory_poller_spans_exactly_the_environment(self):
        env = self.make_environment(collect_agent_trajectory=True)
        env.replies.append(
            ExecResult(stdout="mlplatform-exec-ready", stderr="", return_code=0))

        async def _noop(**kwargs) -> None:
            del kwargs

        env._sync_trajectory_once = _noop
        await env.start(False)
        poller = env._trajectory_sync_task
        self.assertIsNotNone(poller)
        self.assertFalse(poller.done())
        await env.stop(True)
        self.assertTrue(poller.done())
        self.assertIsNone(env._trajectory_sync_task)


@unittest.skipIf(_MISSING_TOOLS, f"requires {' '.join(_MISSING_TOOLS)}")
class FileTransferTest(_PodFixture):
    """Chunked base64 transfer in both directions, verified by real coreutils."""

    def setUp(self) -> None:
        super().setUp()
        # Keep the channel probe out of the way; it has a check of its own below.
        self.env._upload_chunk_bytes_cache = 24

    async def test_upload_round_trips_a_multi_chunk_payload(self):
        payload = bytes(range(256)) * 3
        source = self.root / "payload.bin"
        source.write_bytes(payload)
        await self.env.upload_file(source, "/app/payload.bin", pod_name="worker-3")
        self.assertEqual(self.env.host("/app/payload.bin").read_bytes(), payload)
        # Every staged command has to land on the pod the caller named.
        self.assertEqual(set(self.env.pod_names), {"worker-3"})
        self.assertEqual(sorted(self.env.host("/tmp").iterdir()), [])

    async def test_upload_creates_an_empty_file_without_staging(self):
        source = self.root / "empty.bin"
        source.write_bytes(b"")
        await self.env.upload_file(source, "/app/empty.bin")
        self.assertEqual(self.env.host("/app/empty.bin").read_bytes(), b"")
        self.assertEqual(len(self.env.commands), 1)

    async def test_upload_preserves_an_executable_entrypoint(self):
        source = self.root / "solve.sh"
        source.write_text("#!/bin/sh\necho solved\n")
        source.chmod(0o755)
        await self.env.upload_file(source, "/solution/solve.sh")
        self.assertTrue(os.access(self.env.host("/solution/solve.sh"), os.X_OK))

    async def test_upload_rejects_a_source_that_is_not_a_file(self):
        with self.assertRaisesRegex(FileNotFoundError, "Source file not found"):
            await self.env.upload_file(self.root / "absent.bin", "/app/absent.bin")
        with self.assertRaisesRegex(FileNotFoundError, "Source file not found"):
            await self.env.upload_file(self.root, "/app/root")

    async def test_upload_repairs_a_truncated_chunk(self):
        payload = bytes(range(256))
        source = self.root / "payload.bin"
        source.write_bytes(payload)
        truncated = []

        def _truncate_once(command: str):
            if "/000001" in command and "printf '%s'" in command and not truncated:
                truncated.append(command)
                return command.replace("printf '%s'", "printf '%.4s'")
            return None

        self.env.interceptors.append(_truncate_once)
        with _no_delay():
            await self.env.upload_file(source, "/app/payload.bin")
        self.assertEqual(len(truncated), 1)
        self.assertEqual(self.env.host("/app/payload.bin").read_bytes(), payload)

    async def test_a_verified_upload_survives_a_failed_staging_cleanup(self):
        payload = b"verified bytes\n" * 8
        source = self.root / "payload.bin"
        source.write_bytes(payload)
        self.env.interceptors.append(
            lambda command: RuntimeError("pod vanished")
            if command.startswith("rm -rf ") else None)
        with self.assertLogs(_LOGGER_NAME, "WARNING") as captured:
            await self.env.upload_file(source, "/app/payload.bin")
        self.assertEqual(self.env.host("/app/payload.bin").read_bytes(), payload)
        self.assertIn("pod vanished", "\n".join(captured.output))

    async def test_a_corrupted_upload_is_not_reported_as_success(self):
        source = self.root / "payload.bin"
        source.write_bytes(b"original bytes\n" * 4)
        self.env.interceptors.append(
            lambda command: ExecResult(stdout="0" * 64, stderr="", return_code=0)
            if command.startswith("sha256sum ") else None)
        with _no_delay(), self.assertRaises(Exception):
            await self.env.upload_file(source, "/app/payload.bin")

    async def test_the_chunk_size_is_probed_once_and_cached(self):
        env = self.make_environment()
        chosen = await env._resolve_upload_chunk_bytes()
        self.assertEqual(chosen, max(mlplatform_base._FAST_UPLOAD_CHUNK_BYTES,
                                     mlplatform_base._UPLOAD_CHUNK_BYTES))
        probed = len(env.commands)
        self.assertEqual(await env._resolve_upload_chunk_bytes(), chosen)
        self.assertEqual(len(env.commands), probed)
        self.assertEqual(sorted(env.host("/tmp").iterdir()), [])

    async def test_a_lossy_channel_falls_back_to_the_conservative_chunk(self):
        for fault in (ExecResult(stdout="17\n", stderr="", return_code=0),
                      RuntimeError("payload too long")):
            with self.subTest(fault=type(fault).__name__):
                env = self.make_environment()
                env.interceptors.append(
                    lambda command, fault=fault: fault
                    if ".hb-chunk-probe-" in command else None)
                self.assertEqual(await env._resolve_upload_chunk_bytes(),
                                 mlplatform_base._UPLOAD_CHUNK_BYTES)

    async def test_download_round_trips_a_payload_spanning_several_chunks(self):
        payload = os.urandom(600 * 1024)
        self.env.remote_file("/logs/artifacts/result.bin", payload)
        target = self.root / "host" / "result.bin"
        await self.env.download_file("/logs/artifacts/result.bin", target)
        self.assertEqual(target.read_bytes(), payload)
        self.assertEqual(sorted(self.env.host("/tmp").iterdir()), [])

    async def test_download_replaces_the_target_atomically(self):
        self.env.remote_file("/logs/artifacts/result.json", b'{"reward": 1}\n')
        target = self.root / "result.json"
        target.write_bytes(b"stale\n")
        await self.env.download_file("/logs/artifacts/result.json", target)
        self.assertEqual(target.read_bytes(), b'{"reward": 1}\n')
        self.assertEqual(list(target.parent.glob(".*.partial")), [])

    async def test_download_rejects_a_stage_it_cannot_size(self):
        self.env.remote_file("/logs/artifacts/result.bin", b"payload\n")
        self.env.interceptors.append(
            lambda command: command.replace("stat -c %s", "echo not-a-size")
            if command.startswith("gzip -c ") else None)
        with _no_delay(), self.assertRaisesRegex(RuntimeError, "Failed to size staged"):
            await self.env.download_file("/logs/artifacts/result.bin",
                                         self.root / "result.bin")
        self.assertEqual(sorted(self.env.host("/tmp").iterdir()), [])

    async def test_download_rejects_a_short_reassembly(self):
        self.env.remote_file("/logs/artifacts/result.bin", b"payload\n")
        self.env.interceptors.append(
            lambda command: f"{command}; echo 100000"
            if command.startswith("gzip -c ") else None)
        with _no_delay(), self.assertRaisesRegex(RuntimeError, "expected 100000"):
            await self.env.download_file("/logs/artifacts/result.bin",
                                         self.root / "result.bin")
        self.assertFalse((self.root / "result.bin").exists())
        self.assertEqual(sorted(self.env.host("/tmp").iterdir()), [])

    async def test_download_rejects_a_chunk_that_carries_no_payload(self):
        self.env.remote_file("/logs/artifacts/result.bin", b"payload\n")
        self.env.interceptors.append(
            lambda command: f"{command}; echo 600000"
            if command.startswith("gzip -c ") else None)
        with _no_delay(), self.assertRaisesRegex(RuntimeError, "no base64 payload"):
            await self.env.download_file("/logs/artifacts/result.bin",
                                         self.root / "result.bin")


@unittest.skipIf(_MISSING_TOOLS, f"requires {' '.join(_MISSING_TOOLS)}")
class DirectoryTransferTest(_PodFixture):
    """Directory transfer: file-by-file when flat, tar-archived when nested."""

    def setUp(self) -> None:
        super().setUp()
        self.env._upload_chunk_bytes_cache = mlplatform_base._FAST_UPLOAD_CHUNK_BYTES

    def _flat(self) -> Path:
        source = self.root / "flat"
        source.mkdir()
        for name, text in (("a.txt", "first\n"), ("b.txt", "second\n"), ("c.bin", "\x00\x01")):
            (source / name).write_text(text)
        return source

    def _nested(self) -> Path:
        source = self.root / "nested"
        (source / "inner" / "deeper").mkdir(parents=True)
        (source / "top.txt").write_text("top\n")
        (source / "inner" / "mid.txt").write_text("mid\n")
        (source / "inner" / "deeper" / "leaf.txt").write_text("leaf\n")
        return source

    async def test_a_flat_directory_is_uploaded_file_by_file(self):
        await self.env.upload_dir(self._flat(), "/tests")
        self.assertEqual(self.env.host("/tests/a.txt").read_text(), "first\n")
        self.assertEqual(self.env.host("/tests/b.txt").read_text(), "second\n")
        self.assertTrue(all("tar xzf" not in command for command in self.env.commands))

    async def test_an_empty_directory_still_creates_its_target(self):
        source = self.root / "empty"
        source.mkdir()
        await self.env.upload_dir(source, "/tests/empty")
        self.assertTrue(self.env.host("/tests/empty").is_dir())

    async def test_a_nested_directory_is_uploaded_as_one_archive(self):
        await self.env.upload_dir(self._nested(), "/solution")
        self.assertEqual(self.env.host("/solution/top.txt").read_text(), "top\n")
        self.assertEqual(self.env.host("/solution/inner/deeper/leaf.txt").read_text(), "leaf\n")
        # Neither the completion marker nor the staged archive may outlive the upload.
        self.assertEqual(sorted(self.env.host("/solution").glob(".hb-upload-complete-*")), [])
        self.assertEqual(sorted(self.env.host("/tmp").iterdir()), [])

    async def test_upload_dir_rejects_a_missing_source(self):
        with self.assertRaisesRegex(FileNotFoundError, "Source directory not found"):
            await self.env.upload_dir(self.root / "absent", "/tests")

    async def test_an_extraction_that_never_finishes_is_an_error(self):
        self.env.interceptors.append(
            lambda command: ExecResult(stdout="", stderr="no such file", return_code=1)
            if command.startswith("cat ") and ".hb-upload-complete-" in command else None)
        with _no_delay(), self.assertRaisesRegex(RuntimeError, "Failed to extract uploaded dir"):
            await self.env.upload_dir(self._nested(), "/solution")
        self.assertEqual(sorted(self.env.host("/tmp").iterdir()), [])

    async def test_a_remote_tree_round_trips_back_to_the_host(self):
        self.env.remote_file("/logs/artifacts/report.json", b'{"ok": true}\n')
        self.env.remote_file("/logs/artifacts/raw/trace.jsonl", b'{"step": 1}\n')
        target = self.root / "artifacts"
        await self.env.download_dir("/logs/artifacts", target)
        self.assertEqual((target / "report.json").read_bytes(), b'{"ok": true}\n')
        self.assertEqual((target / "raw/trace.jsonl").read_bytes(), b'{"step": 1}\n')
        self.assertEqual(sorted(self.env.host("/tmp").iterdir()), [])

    async def test_a_live_directory_warning_does_not_lose_the_archive(self):
        self.env.remote_file("/logs/artifacts/report.json", b'{"ok": true}\n')
        self.env.interceptors.append(
            lambda command: f"{command}; exit 1" if command.startswith("tar czf ") else None)
        target = self.root / "artifacts"
        with self.assertLogs(_LOGGER_NAME, "WARNING") as captured:
            await self.env.download_dir("/logs/artifacts", target)
        self.assertEqual((target / "report.json").read_bytes(), b'{"ok": true}\n')
        self.assertIn("changed while archiving", "\n".join(captured.output))

    async def test_a_failed_archive_is_not_a_silent_empty_download(self):
        target = self.root / "artifacts"
        with _no_delay(), self.assertRaisesRegex(RuntimeError, "Failed to tar remote dir"):
            await self.env.download_dir("/logs/absent", target)
        self.assertEqual(sorted(target.iterdir()), [])
        self.assertEqual(sorted(self.env.host("/tmp").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
