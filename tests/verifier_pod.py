"""The pod a verifier talks to: answers remote commands and serves what a trusted driver published.

A host-side verifier never measures anything itself. `verify/inference/infer_verifier.py` and
`verify/training/train_verifier.py` start a trusted driver on a pod, hold its exit code as the
verdict, and download the artifacts that driver left under `/logs/verifier`. Every check of that
handoff needs a double on the sandbox side of the transport, and two properties of the real one
decide what such a double may do:

* a driver publishes the same measurement more than once. `verify/inference/clean_benchmark.py`
  writes `gate-result.json` and the `gate` key of `benchmark-summary.json` from one object, for
  every gate kind, and the verifier refuses a run whose two copies disagree. A double that answers
  every path with one document makes that reconciliation unobservable, so artifacts are served by
  remote path here, and `publish_benchmark` derives the gate copy through the same rule the
  result fixture uses, `tests.verifier_artifacts.gate_document`. A gate kind recording evidence of
  its own - the per-case manifest of a video-only run, which the verifier reconciles against the
  gate as well - is derived the same way, so one call publishes everything a run of that kind
  collects and no check has to assemble that set beside the route it stands for;
* an artifact that is not there is not a `FileNotFoundError`. The transport stages a download with
  `gzip -c`, retries the failing exec, and surfaces the `RuntimeError` that `retry_async` raises
  once the attempts are spent; the environment reserves `FileNotFoundError` for a missing local
  source on upload. An optional artifact whose absence the verifier only logs therefore has to be
  absent in that way - see `absent`.

Only the derivation rules are shared with `tests/verifier_artifacts.py`, which writes the result
directory a finished run leaves behind on the host. The two doubles stay separate on purpose: a
check of this transport programs failures - a log tail that cannot be fetched, an artifact that was
never published, a shell that exits without printing - and a written result has no way to express
one.

This module declares no checks of its own; `tests/test_verifier_pod.py` holds it against the write
points above, and the suites that drive a verifier import it.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, cast

from harbor.environments.base import ExecResult

from tests.verifier_artifacts import DERIVED, gate_document, media_payload, video_evidence
from verify.delivery.patch_eval import REMOTE_VERIFIER_DIR


@dataclass(frozen=True)
class Call:
    """One recorded remote command, with the channel arguments it was sent on."""

    command: str
    cwd: str | None = None
    timeout_sec: float | None = None
    pod_name: str | None = None
    env: dict[str, str] | None = None


def remote_path(name: str) -> str:
    """Resolve *name* to an absolute pod path, relative to the verifier log directory."""
    return name if name.startswith("/") else f"{REMOTE_VERIFIER_DIR}/{name}"


def absent(remote: str) -> RuntimeError:
    """Return what the real transport raises for a remote path it cannot read.

    `HarborMLPlatformEnvironment.download_file` stages the file with `gzip -c`, so a path that is
    not on the pod fails that exec, is retried, and reaches the caller as the `RuntimeError` of
    `retry_async` - which is why an optional artifact is collected under a bare `except Exception`.
    """
    return RuntimeError(
        f"stage gzip for {remote} failed after 3 attempts: "
        f"gzip: {remote}: No such file or directory"
    )


def raising(error: BaseException):
    """Answer an exec by raising, the way a dropped transport or a deleted pod would."""

    def answer(command: str) -> ExecResult:
        raise error

    return answer


class VerifierPod:
    """A recording stand-in for a verifier-facing pod.

    Commands are answered by the first handler whose needle appears in the command, so a check
    programs only the evidence it cares about and every other command exits clean. A handler value
    is returned as is, or called with the command when it is callable - the way `raising` answers.
    `publish` registers the bytes a remote path hands back on download, by absolute path or by a
    file name under the verifier log directory; a path nobody published fails the way the real
    transport fails on one.
    """

    service_port = 30000

    def __init__(self) -> None:
        self.calls: list[Call] = []
        self.uploads: dict[str, bytes] = {}
        self.downloads: list[str] = []
        self.completed_downloads: list[str] = []
        self._handlers: list[tuple[str, Any]] = []
        self._files: dict[str, bytes] = {}

    def respond(self, needle: str, result: Any) -> None:
        """Answer every exec containing *needle* with an `ExecResult` or a raising callable."""
        self._handlers.append((needle, result))

    def publish(self, remote: str, payload: object) -> None:
        """Register what a remote path returns on download; mappings are published as JSON."""
        self._files[remote_path(str(remote))] = (
            payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        )

    def publish_benchmark(self, summary: object, *, gate_result: object = DERIVED,
                          evidence: object = DERIVED, media: bool = False) -> None:
        """Publish what a benchmark driver of one gate kind writes beside its summary.

        The gate copy is derived from *summary* the way the driver derives it, so the two copies
        agree unless a check names the edit it wants with `gate_result=`. A summary carrying the
        per-case records of a video-only run also publishes the manifest derived from them, which
        is the evidence that gate kind records on every scored run; `media=True` publishes the file
        each case stands for as well, as a run that returns its media asks for those too. Any
        other gate kind publishes the two documents alone, because that is all its driver writes.
        """
        gate = gate_document(summary, gate_result)
        if summary is not None:
            self.publish("benchmark-summary.json", summary)
        if gate is not None:
            self.publish("gate-result.json", gate)
        manifest = video_evidence(summary, evidence)
        if manifest is None:
            return
        self.publish("video-evidence.json", manifest)
        if media:
            for case in cast(Any, manifest)["cases"]:
                self.publish(case["file"], media_payload(case["id"]))

    def commands(self, needle: str) -> list[Call]:
        return [call for call in self.calls if needle in call.command]

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None, pod_name=None):
        self.calls.append(Call(command, cwd, timeout_sec, pod_name, env))
        for needle, result in self._handlers:
            if needle in command:
                return result(command) if callable(result) else result
        return ExecResult(return_code=0, stdout="", stderr="")

    async def upload_file(self, source, destination, pod_name=None):
        # The real environment refuses a source it cannot read before it reaches the pod, so a
        # check that sends an artifact its own fixture never wrote has to fail here too.
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Source file not found: {source}")
        self.uploads[str(destination)] = path.read_bytes()

    async def download_file(self, remote, local, pod_name=None):
        self.downloads.append(str(remote))
        self._serve(remote, local)

    async def download_completed_file(self, remote, local, pod_name=None):
        """Serve a file the driver has finished writing, on the contract video evidence uses."""
        self.completed_downloads.append(str(remote))
        self._serve(remote, local)

    def _serve(self, remote, local) -> None:
        if str(remote) not in self._files:
            raise absent(str(remote))
        target = Path(local)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self._files[str(remote)])

    async def service_endpoint(self, port):
        return f"http://serve-pod-0.cluster:{port}"

    def published(self) -> set[str]:
        """Name the files published so far, without their directory."""
        return {PurePosixPath(path).name for path in self._files}
