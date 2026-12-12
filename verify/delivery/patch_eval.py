"""Task-agnostic helpers for patch and OCI-layer evaluation pipelines.

Handles uploading trusted verifier bundles, launching patched services in clean
jobs, verifying port ownership, validating baseline trees, and polling detached
benchmark/gate drivers. Task-specific details live in tests/verifier-config.json.

Example:
    endpoint = await start_patched_service(env, python="python3", ...)
    await wait_for_http_ready(endpoint, "/health", 1800, logger, "SGLang")
"""

from __future__ import annotations

from verify.resources import payload_file as verifier_script
import asyncio
import hashlib
import http.client
import json
import logging
import re
import shlex
import subprocess
import tarfile
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, Protocol

from harbor_envs.abstract_mlplat.retry import TransientError, retry_async

METADATA_NAME = "patch-metadata.json"
CONFIG_NAME = "verifier-config.json"
CONTROLLER_NAME = "serve_controller.py"
OCI_LAYER_NAME = "oci_layer.py"
REMOTE_VERIFIER_DIR = "/logs/verifier"
PORT_PROBE_NAME = "serve_port_probe.py"
# Head launch PID and service stdout written by serve_controller._launch.
SERVE_PID_PATH = "/workspace/deploy/rank-0.pid"
SERVE_HEAD_LOG_PATH = "/workspace/deploy/rank-0.log"
# Budget for copying a finished driver log to the host; see archive_detached_log.
LOG_ARCHIVE_TIMEOUT_SEC = 600
# Budget for one log tail read only to explain a verdict already held; see tail_log.
LOG_TAIL_TIMEOUT_SEC = 120


async def upload_trusted_bundle(environment, files: list[Path], output_dir: Path, remote: str) -> None:
    """Archive and upload trusted scripts, then verify every file SHA256 after extraction."""
    names = [path.name for path in files]
    if (not files or len(names) != len(set(names))
            or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", name) for name in names)
            or set(names) & {"record-sources.sha256", "record-sources.tar.gz"}
            or any(path.is_symlink() or not path.is_file() for path in files)):
        raise ValueError("Trusted scripts must be regular files with unique filenames")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "record-sources.sha256"
    manifest.write_text("".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in files))
    bundle = output_dir / "record-sources.tar.gz"
    with tarfile.open(bundle, "w:gz") as archive:
        for path in [*files, manifest]:
            archive.add(path, arcname=path.name, recursive=False)
    await environment.upload_file(bundle, f"{remote}/record-sources.tar.gz")
    result = await environment.exec(
        f'tar -xzf {shlex.quote(remote + "/record-sources.tar.gz")} -C {shlex.quote(remote)} '
        f"&& cd {shlex.quote(remote)} && sha256sum -c record-sources.sha256",
        cwd="/tmp", timeout_sec=30,
    )
    if result.return_code != 0:
        raise RuntimeError(f"Trusted bundle extraction/hash check failed: {result.stderr or result.stdout}")


class ControllerExitError(RuntimeError):
    """Remote controller command exited non-zero (excludes upload, topology, and transport errors)."""


class ServiceEndpointError(RuntimeError):
    """Endpoint identity or probe could not be verified; not a confirmed candidate correctness failure."""


class ServiceNotListening(ServiceEndpointError):
    """Service stopped listening after readiness; distinct from foreign port preemption."""


class PortProbeError(ServiceEndpointError):
    """PID evidence missing or probe failed; port ownership is unknown."""


class ForeignPortOwner(ServiceEndpointError):
    """The listener on the service port does not belong to this trial's launch process tree."""


class PatchEnvironment(Protocol):
    """Minimal Harbor environment protocol used by this module (for offline test doubles)."""

    async def exec(
        self,
        command: str,
        cwd: str = ...,
        timeout_sec: float = ...,
        user: str | int | None = ...,
        pod_name: str | None = ...,
    ): ...

    async def upload_file(self, source: Path, destination: str) -> None: ...

    async def download_file(self, source: str, destination: Path) -> None: ...

    def role_pod_names(self) -> list[str]: ...

    async def service_addresses(self, port: int, *, pod_name: str | None = None): ...


def submission_artifact(raw: Mapping[str, object]) -> str:
    """Return the submission artifact filename (exactly one of layer_artifact or patch_artifact)."""
    layer = raw.get("layer_artifact")
    patch = raw.get("patch_artifact")
    if bool(layer) == bool(patch):
        raise ValueError("verifier-config must declare exactly one of layer_artifact or patch_artifact")
    return str(layer or patch)


def resolve_runtime_adapter(tests_dir: Path, name: object) -> Path | None:
    """Resolve a tests-relative Python runtime adapter; reject escapes, symlinks, and non-files."""
    if name is None:
        return None
    if not isinstance(name, str) or not name:
        raise TypeError("runtime_adapter must be a non-empty tests-relative path or null")
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".py":
        raise ValueError("runtime_adapter must be a relative .py file inside tests/")
    root = tests_dir.resolve(strict=True)
    target = root
    for part in relative.parts:
        target = target / part
        if target.is_symlink():
            raise ValueError("runtime_adapter path cannot contain symlinks")
    target = target.resolve(strict=True)
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError("runtime_adapter is outside trusted tests/")
    return target


async def wait_for_http_ready(
    endpoint: str,
    path: str,
    timeout_sec: int,
    logger: logging.Logger,
    label: str,
    accept_statuses: Iterable[int] = (200,),
    liveness_check: Callable[[], Awaitable[None]] | None = None,
) -> None:
    """Poll the target service readiness endpoint from the Harbor host until an accepted status responds."""
    accepted = frozenset(accept_statuses)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    deadline = time.monotonic() + timeout_sec

    def probe() -> bool:
        request = urllib.request.Request(f"{endpoint}{path}")
        try:
            with opener.open(request, timeout=max(0.001, min(20, deadline - time.monotonic()))) as response:
                return response.status in accepted
        except urllib.error.HTTPError as error:
            return error.code in accepted
        except (OSError, http.client.HTTPException):
            # Treat non-HTTP responses (e.g., BadStatusLine from a foreign listener) as not ready.
            return False

    try:
        async with asyncio.timeout(timeout_sec):
            attempt = 0
            while time.monotonic() < deadline:
                attempt += 1
                if liveness_check is not None:
                    await liveness_check()
                if await asyncio.to_thread(probe):
                    return
                if attempt % 6 == 0:
                    logger.info("Waiting for patched %s service, %.1fs remaining", label, deadline - time.monotonic())
                await asyncio.sleep(min(10, max(0, deadline - time.monotonic())))
    except TimeoutError as exc:
        raise RuntimeError(f"Patched service did not become ready within {timeout_sec}s: {endpoint}{path}") from exc
    raise RuntimeError(f"Patched service did not become ready within {timeout_sec}s: {endpoint}{path}")


async def _ray_probe(environment, pod, operation, target, *, python="python3", rank=0,
                     timeout_sec=30):
    """Run a short per-pod Ray probe bounded by the caller's remaining timeout budget."""
    async with asyncio.timeout(timeout_sec):
        result = await environment.exec(
            f"env HARBOR_SERVE_RANK={rank} RAY_ADDRESS={shlex.quote(str(target))} "
            f"{shlex.quote(python)} {REMOTE_VERIFIER_DIR}/ray_isolation.py "
            f"{operation} {shlex.quote(str(target))}",
            # CLI accepts integer seconds; sub-second bounds are enforced locally by asyncio.timeout.
            cwd="/tmp", timeout_sec=max(1, int(min(30, timeout_sec))), pod_name=pod,
        )
    if result.return_code != 0:
        raise RuntimeError(f"Ray isolation {operation} failed on {pod}: {result.stderr or result.stdout}")
    records = [line.removeprefix("HARBOR_RAY_ISOLATION=")
               for line in (result.stdout or "").splitlines()
               if line.startswith("HARBOR_RAY_ISOLATION=")]
    if len(records) != 1:
        raise RuntimeError(f"Ray isolation {operation} missing unique result on {pod}")
    return json.loads(records[0])


async def _wait_for_ray_membership(environment, pods, address, gpus, timeout_sec):
    """Wait for full Ray membership under one shared deadline; retry only startup-not-ready states."""
    from verify.resources import payload_module
    validate_membership = payload_module("ray_isolation.py").validate_membership

    deadline = time.monotonic() + timeout_sec

    def remaining():
        """Return remaining time from the shared deadline and raise TimeoutError once exhausted."""
        value = deadline - time.monotonic()
        if value <= 0:
            raise TimeoutError("Ray isolation deadline exceeded")
        return value

    try:
        async with asyncio.timeout(timeout_sec):
            while True:
                members = []
                for rank, pod in enumerate(pods):
                    member = await _ray_probe(environment, pod, "member", address,
                                              rank=rank, timeout_sec=min(30, remaining()))
                    remaining()
                    if member["ready"] is not True:
                        if member["ready"] is not False or member.get("reason") not in {
                            "gcs_process_missing", "gcs_listener_missing", "raylet_process_missing",
                        }:
                            raise RuntimeError("Unrecognized Ray startup-not-ready result")
                    members.append(member)
                if all(member["ready"] for member in members):
                    cluster = await _ray_probe(environment, pods[0], "cluster", address,
                                               python=members[0]["python"],
                                               timeout_sec=min(30, remaining()))
                    remaining()
                    if validate_membership([member["node_id"] for member in members],
                                           cluster["nodes"], gpus):
                        remaining()
                        return
                await asyncio.sleep(min(5, remaining()))
    except TimeoutError as exc:
        raise RuntimeError("Ray isolation timed out before complete pod attestation") from exc


async def start_patched_service(
    environment: PatchEnvironment,
    *,
    python: str,
    patch_artifact: str,
    patch_path: Path,
    metadata_path: Path,
    config_path: Path,
    port: int,
    timeout_sec: float = 1200,
    ray_isolation: bool = False,
    runtime_adapter: Path | None = None,
    evaluation_baseline_dir: Path | None = None,
) -> str:
    """Upload trusted controller payloads, apply the submission in a clean job, and return the endpoint URL."""
    config = json.loads(config_path.read_text())
    baseline = config.get('evaluation_baseline')
    if baseline is not None:
        from verify.delivery.evaluation_baseline import build
        if evaluation_baseline_dir is None:
            raise ValueError('Evaluation baseline requires trusted task environment directory')
        manifest = config_path.with_suffix('.baseline.json')
        manifest.write_text(json.dumps(build(evaluation_baseline_dir, baseline)) + '\n')
    node_count = int(config["serve_node_count"])
    adapter_args = ""
    if runtime_adapter is not None:
        if not isinstance(runtime_adapter, Path) or not runtime_adapter.is_absolute():
            raise TypeError("runtime_adapter must be an absolute Path provided by a trusted caller")
        if runtime_adapter.is_symlink() or not runtime_adapter.is_file() or runtime_adapter.suffix != ".py":
            raise ValueError("runtime_adapter must be a non-symlink Python file")
        adapter_sha = hashlib.sha256(runtime_adapter.read_bytes()).hexdigest()
        adapter_args = (f" --runtime-adapter {REMOTE_VERIFIER_DIR}/runtime_adapter.py"
                        f" --runtime-adapter-sha256 {adapter_sha}")

    # Per-pod path avoids relying on platform-managed Ray clusters.
    pods: list[str | None] = [None]
    if node_count > 1 or ray_isolation:
        names = environment.role_pod_names()
        if len(names) < node_count:
            raise RuntimeError(
                f"Job only has {len(names)} pods, fewer than serve_node_count={node_count}"
            )
        pods = list(names[:node_count])
        if ray_isolation:
            head = getattr(environment, "head_pod", None)
            if not head or head not in names or len(set(names)) != node_count or len(names) != node_count:
                raise RuntimeError("Ray isolation requires the actual head and exact platform pod set")
            pods = [head, *(pod for pod in names if pod != head)]
            if {"RAY_PORT", "RAY_ADDRESS"} & config.get("launch_env", {}).keys():
                raise RuntimeError("Static launch_env must not override trusted Ray port/address")

    # /logs is pod-local; upload the trusted controller and frozen inputs to every node.
    for pod in pods:
        if pod is not None:
            prepared = await environment.exec(
                f"mkdir -p {shlex.quote(REMOTE_VERIFIER_DIR)} "
                f"&& chmod 0777 {shlex.quote(REMOTE_VERIFIER_DIR)}",
                cwd="/tmp", timeout_sec=60, user="root", pod_name=pod,
            )
            if prepared.return_code != 0:
                raise RuntimeError(
                    f"Failed to create {REMOTE_VERIFIER_DIR} on pod {pod}: "
                    f"{prepared.stderr or prepared.stdout}"
                )
        await environment.upload_file(
            verifier_script(CONTROLLER_NAME), f"/logs/verifier/{CONTROLLER_NAME}", pod_name=pod,
        )
        await environment.upload_file(
            verifier_script(OCI_LAYER_NAME), f"/logs/verifier/{OCI_LAYER_NAME}", pod_name=pod,
        )
        await environment.upload_file(config_path, f"/logs/verifier/{CONFIG_NAME}", pod_name=pod)
        await environment.upload_file(patch_path, f"/logs/verifier/{patch_artifact}", pod_name=pod)
        await environment.upload_file(metadata_path, f"/logs/verifier/{METADATA_NAME}", pod_name=pod)
        if baseline is not None:
            await environment.upload_file(manifest, f'{REMOTE_VERIFIER_DIR}/evaluation-baseline.json', pod_name=pod)
            await environment.upload_file(verifier_script('evaluation_baseline.py'), f'{REMOTE_VERIFIER_DIR}/evaluation_baseline.py', pod_name=pod)
        if runtime_adapter is not None:
            await environment.upload_file(runtime_adapter, f"{REMOTE_VERIFIER_DIR}/runtime_adapter.py", pod_name=pod)
        if ray_isolation:
            await environment.upload_file(verifier_script("ray_isolation.py"),
                                          f"{REMOTE_VERIFIER_DIR}/ray_isolation.py", pod_name=pod)

    addresses = await environment.service_addresses(port,pod_name=pods[0])
    head_ip, head_ipv4 = addresses.host, addresses.ipv4
    prefix = ""
    if ray_isolation:
        from verify.resources import payload_module
        RAY_PORT_CONTRACT = payload_module("ray_isolation.py").RAY_PORT_CONTRACT
        compatible_ray_port = payload_module("ray_isolation.py").compatible_ray_port

        allocation = await _ray_probe(environment, pods[0], "allocate", port)
        ray_port = allocation["port"]
        source = allocation.get("source", "")
        slot = source.removeprefix("head:PORT") if isinstance(source, str) else ""
        if (not isinstance(source, str) or not source.startswith("head:PORT")
                or not slot.isascii() or not slot.isdecimal()
                or allocation.get("contract") != RAY_PORT_CONTRACT
                or not compatible_ray_port(ray_port, port)):
            raise RuntimeError("Ray isolation received invalid platform port evidence")
        ray_address = f"{head_ipv4}:{ray_port}"
        prefix = (f"env RAY_PORT={ray_port} RAY_ADDRESS={shlex.quote(ray_address)} "
                  f"HARBOR_SERVE_HEAD_IPV4={shlex.quote(head_ipv4)} ")

    # Rank 0 launches first so all ranks share the exact GCS address selected by head.
    for rank, pod in enumerate(pods):
        controller_command = (
            f"{shlex.quote(python)} /logs/verifier/{CONTROLLER_NAME} "
            f"/logs/verifier/{patch_artifact} /logs/verifier/{METADATA_NAME} "
            f"/logs/verifier/{CONFIG_NAME} "
            f"--rank {rank} --head-ip {shlex.quote(head_ip)} "
            f"--head-ipv4 {shlex.quote(head_ipv4)}{adapter_args}"
        )
        # Report controller exit code explicitly to distinguish SSH/CLI transport errors.
        wrapped = (
            f"if {controller_command}; then rc=0; else rc=$?; fi; "
            "printf '\\nHARBOR_CONTROLLER_EXIT=%s\\n' \"$rc\"; exit \"$rc\""
        )
        result = await environment.exec(
            prefix + "bash -c " + shlex.quote(wrapped),
            cwd="/tmp", timeout_sec=timeout_sec, pod_name=pod,
        )
        if result.return_code != 0:
            markers = [line for line in (result.stdout or "").splitlines()
                       if line.startswith("HARBOR_CONTROLLER_EXIT=")]
            error_type = (ControllerExitError
                          if markers == [f"HARBOR_CONTROLLER_EXIT={result.return_code}"]
                          else RuntimeError)
            raise error_type(
                f"Patched job rank {rank} failed to start controller: "
                f"{result.stderr or result.stdout}"
            )
        if runtime_adapter is not None:
            # Read small adapter evidence via per-pod exec since download_file lacks pod_name.
            evidence_path = f"/workspace/deploy/runtime-adapter-rank-{rank}.json"
            read_evidence = (
                "import json;from pathlib import Path;"
                f"value=json.loads(Path({evidence_path!r}).read_text());"
                "print('HARBOR_RUNTIME_ADAPTER='+json.dumps(value,sort_keys=True))"
            )
            result = await environment.exec(
                f"{shlex.quote(python)} -c {shlex.quote(read_evidence)}",
                cwd="/tmp", timeout_sec=30, pod_name=pod,
            )
            if result.return_code != 0:
                raise RuntimeError(result.stderr or result.stdout or "adapter evidence read failed")
            frames = [line.removeprefix("HARBOR_RUNTIME_ADAPTER=")
                      for line in (result.stdout or "").splitlines()
                      if line.startswith("HARBOR_RUNTIME_ADAPTER=")]
            if len(frames) != 1:
                raise RuntimeError("runtime adapter evidence frame missing or ambiguous")
            evidence = json.loads(frames[0])
            if (evidence.get("schema") != "runtime-adapter-evidence/1"
                    or evidence.get("rank") != rank
                    or evidence.get("adapter_sha256") != adapter_sha):
                raise RuntimeError("runtime adapter evidence identity mismatch")
            config_path.with_name(f"{config_path.stem}-runtime-adapter-rank-{rank}.json").write_text(
                json.dumps(evidence, indent=2, sort_keys=True) + "\n"
            )
    if ray_isolation:
        await _wait_for_ray_membership(environment, pods, ray_address,
                                       int(config["serve_gpus_per_node"]), timeout_sec)
    return addresses.endpoint


async def assert_port_owned(
    environment: PatchEnvironment,
    logger: logging.Logger,
    *,
    endpoint: str = "",
    port: int,
    pid_path: str = SERVE_PID_PATH,
    log_path: str = SERVE_HEAD_LOG_PATH,
) -> None:
    """Assert that the responder on *port* belongs to this trial's service process tree.

    Must run after readiness succeeds. Uses verify/delivery/serve_port_probe.py
    (socket-table intersection + nonce log arbitration) and raises ForeignPortOwner
    on foreign listeners while retrying transient transport probe failures.
    """
    await environment.upload_file(
        verifier_script(PORT_PROBE_NAME),
        f"{REMOTE_VERIFIER_DIR}/{PORT_PROBE_NAME}",
    )
    arbitration = ""
    if endpoint:
        arbitration = (
            f" --endpoint {shlex.quote(endpoint)} --log {shlex.quote(log_path)}"
        )

    async def _probe():
        try:
            result = await environment.exec(
                f"python3 {REMOTE_VERIFIER_DIR}/{PORT_PROBE_NAME} "
                f"{port} {shlex.quote(pid_path)}{arbitration}",
                cwd="/tmp",
                timeout_sec=180,
                user="root",
            )
        except subprocess.TimeoutExpired as exc:
            raise TransientError(f"port probe local CLI timeout: {exc}") from exc
        if result.return_code != 0 and "ssh probe failed" in (result.stderr or ""):
            raise TransientError((result.stderr or "").strip()[-300:])
        return result

    result = await retry_async(
        _probe,
        what=f"probe port {port} ownership",
        attempts=3,
        delay_sec=10.0,
        backoff=1.0,
        retry_on=(TransientError,),
        logger=logger,
    )
    if result.return_code != 0:
        error_type = {2: ServiceNotListening, 3: ForeignPortOwner}.get(
            result.return_code, PortProbeError
        )
        raise error_type(
            f"Service port ownership check failed (not verified as this trial; foreign host listener possible; rc={result.return_code}): "
            f"{(result.stdout or result.stderr or '').strip()[:900]}"
        )


async def verify_clean_baseline(
    environment: PatchEnvironment,
    engine_repo: str,
    metadata: Mapping[str, object],
) -> None:
    """Verify that the clean scoring job's engine repo matches the pre-agent baseline commit and tree."""
    repo = shlex.quote(engine_repo)
    commit_result = await environment.exec(
        f"sudo -n git -C {repo} rev-parse HEAD", cwd="/tmp", timeout_sec=30
    )
    actual_commit = (commit_result.stdout or "").strip()
    if commit_result.return_code != 0 or actual_commit != metadata["base_commit"]:
        raise RuntimeError(
            "Scoring job engine base commit mismatch: "
            f"expected={metadata['base_commit']}, actual={actual_commit}"
        )
    tree_result = await environment.exec(
        "set -e\n"
        "index=/tmp/.harbor-benchmark-baseline.index\n"
        "sudo -n rm -f $index\n"
        f"sudo -n env GIT_INDEX_FILE=$index git -C {repo} read-tree HEAD\n"
        f"sudo -n env GIT_INDEX_FILE=$index git -C {repo} add -A -- .\n"
        f"sudo -n env GIT_INDEX_FILE=$index git -C {repo} write-tree\n"
        "sudo -n rm -f $index\n",
        cwd="/tmp",
        timeout_sec=300,
    )
    tree_lines = (tree_result.stdout or "").strip().splitlines()
    actual_tree = tree_lines[-1] if tree_lines else ""
    if tree_result.return_code != 0 or actual_tree != metadata["baseline_tree"]:
        raise RuntimeError(
            "Scoring job initial engine worktree mismatch: "
            f"expected={metadata['baseline_tree']}, actual={actual_tree}"
        )


async def raise_if_environment_stopped(environment, *, context: str) -> None:
    """Read-only check for an authoritative terminal environment state; observation timeouts are not terminal."""
    query = getattr(environment, 'terminal_state_reason', None)
    if query is None:
        return
    try:
        reason = await query()
    except (subprocess.TimeoutExpired, TimeoutError):
        return
    if reason is not None:
        raise RuntimeError(f'{context} aborted: {reason}')


async def run_detached(
    environment: PatchEnvironment,
    *,
    command: str,
    tag: str,
    logs_dir: str = "/logs/verifier",
    poll_interval_sec: float = 60,
    timeout_sec: float = 7200,
    dependencies: tuple[PatchEnvironment, ...] = (),
    poll_status: Callable[[str], Awaitable[object]] | None = None,
) -> int:
    """Run a long command detached and poll its rc file until completion or timeout."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", tag):
        raise ValueError("Invalid detached tag")
    prefix = f"{logs_dir}/{tag}"
    token = uuid.uuid4().hex
    rc_path = f"{prefix}.rc"
    identity = shlex.quote(f"{prefix}.{token}.identity")
    cancelled = shlex.quote(f"{prefix}.{token}.cancel")
    # Detach the wrapper itself so the 60s launch exec timeout never terminates it.
    wrapper = (
        'read -r stat < /proc/$$/stat; stat=${stat##*) }; fields=($stat)\n'
        f'printf "%s %s %s %s %s\\n" "$$" "${{fields[2]}}" "${{fields[3]}}" "${{fields[19]}}" {token} > {identity}\n'
        f"test ! -e {cancelled} || exit 125\n"
        f"if {command}; then rc=0; else rc=$?; fi\n"
        f'printf "%s %s\\n" "$rc" {token} > {shlex.quote(rc_path + "." + token + ".tmp")}\n'
        f"mv {shlex.quote(rc_path + '.' + token + '.tmp')} {shlex.quote(rc_path)}"
    )
    launch_command = (
        "bash -lc "
        + shlex.quote(
            f"set -e\ntest ! -e {cancelled} || exit 125\n"
            f"setsid nohup env HARBOR_DRIVER_TOKEN={token} bash -c {shlex.quote(wrapper)} "
            f"> {shlex.quote(prefix + '.log')} 2>&1 < /dev/null &\n"
            f"printf '%s\\n' $! > {shlex.quote(prefix + '.pid')}"
        )
    )
    terminal_state_reason = getattr(environment, "terminal_state_reason", None)
    job_terminal = False
    try:
        async with asyncio.timeout(timeout_sec):
            # Launching consumes the same timeout budget; launch timeout does not imply no remote start.
            launch = await environment.exec(launch_command, cwd=logs_dir, timeout_sec=60)
            if launch.return_code != 0:
                raise RuntimeError(f"{tag} launch failed: {launch.stderr or launch.stdout}")
            while True:
                await asyncio.sleep(poll_interval_sec)
                for dependency in dependencies:
                    await raise_if_environment_stopped(dependency, context=tag)
                try:
                    poll_command = "bash -lc " \
                        + shlex.quote(
                            f"if test -f {shlex.quote(rc_path)}; then "
                            f"read -r rc token < {shlex.quote(rc_path)}; "
                            f'if [[ "$token" = {token} ]]; then echo DONE "$rc"; else echo RUNNING; fi; '
                            "else echo RUNNING; fi"
                        )
                    if poll_status is None:
                        poll = await environment.exec(poll_command, cwd="/tmp", timeout_sec=120)
                    else:
                        poll = await poll_status(poll_command)
                except (subprocess.TimeoutExpired, TimeoutError):
                    # Local CLI/SSH timeout is not terminal; still query control plane and retry.
                    poll = None
                if poll is not None and poll.return_code == 0:
                    state = (poll.stdout or "").strip().splitlines()
                    marker = next(
                        (line for line in reversed(state) if line.startswith(("DONE", "RUNNING"))),
                        "",
                    )
                    if marker.startswith("DONE"):
                        fields = marker.split()
                        if len(fields) != 2 or not fields[1].isdigit() or not 0 <= int(fields[1]) <= 255:
                            raise RuntimeError(f"{tag} invalid terminal receipt: {marker}")
                        return int(fields[1])
                if terminal_state_reason is not None:
                    reason = await terminal_state_reason()
                    if reason is not None:
                        job_terminal = True
                        raise RuntimeError(f"{tag} aborted: {reason}")
    except TimeoutError as exc:
        await _stop_detached_driver(environment, prefix, token)
        raise RuntimeError(f"{tag} did not finish within {timeout_sec}s") from exc
    except BaseException:
        if not job_terminal:
            await _stop_detached_driver(environment, prefix, token)
        raise


async def _stop_detached_driver(environment, prefix: str, token: str) -> None:
    """Terminate only the process group registered by this invocation whose birth/PGID/SID still match."""
    command = f"""touch {shlex.quote(prefix + '.' + token + '.cancel')} || exit 1
test -s {shlex.quote(prefix + '.' + token + '.identity')} || exit 0
read -r pid pgid sid birth token < {shlex.quote(prefix + '.' + token + '.identity')}
[[ "$token" = {shlex.quote(token)} && "$pid" =~ ^[0-9]+$ && "$pid" -gt 1 ]] || exit 0
[[ "$pid" = "$pgid" && "$pid" = "$sid" ]] || exit 0
matches() {{
  local stat
  local -a fields
  test -r /proc/$pid/stat || return 1
  read -r stat < /proc/$pid/stat || return 1
  stat=${{stat##*) }}; fields=($stat)
  [[ "${{fields[2]}} ${{fields[3]}} ${{fields[19]}}" = "$pgid $sid $birth" ]]
}}
# SIGTERM may end the leader first; snapshot live member birth times and clean only matching PIDs.
members=()
for entry in /proc/[0-9]*/stat; do
  read -r stat < "$entry" 2>/dev/null || continue
  member=${{entry#/proc/}}; member=${{member%/stat}}
  stat=${{stat##*) }}; fields=($stat)
  if [[ "${{fields[2]}} ${{fields[3]}}" = "$pgid $sid" ]]; then
    if matches || grep -zqxF "HARBOR_DRIVER_TOKEN=$token" /proc/$member/environ 2>/dev/null; then
      members+=("$member:${{fields[19]}}")
    fi
  fi
done
(( ${{#members[@]}} )) || exit 0
kill -TERM -- -$pgid 2>/dev/null || true
sleep 2
for entry in "${{members[@]}}"; do
  member=${{entry%:*}}; expected=${{entry#*:}}
  read -r stat < /proc/$member/stat 2>/dev/null || continue
  stat=${{stat##*) }}; fields=($stat)
  if [[ "${{fields[2]}} ${{fields[3]}} ${{fields[19]}}" = "$pgid $sid $expected" ]]; then
    kill -KILL "$member" 2>/dev/null || true
  fi
done
"""
    try:
        async with asyncio.timeout(10):
            result = await environment.exec("bash -c " + shlex.quote(command), cwd="/tmp", timeout_sec=5)
        if result.return_code != 0:
            logging.getLogger(__name__).warning("driver cleanup unconfirmed for %s: %s", prefix, result.stderr)
    except (OSError, RuntimeError, TimeoutError, subprocess.SubprocessError) as exc:
        logging.getLogger(__name__).warning("driver cleanup unconfirmed for %s: %s", prefix, exc)


async def tail_log(
    environment: PatchEnvironment,
    tag: str,
    logs_dir: str = "/logs/verifier",
    *,
    pod_name: str | None = None,
    timeout_sec: float = LOG_TAIL_TIMEOUT_SEC,
) -> str:
    """Fetch the tail of a detached driver log for failure diagnostics.

    A log written per pod only exists on the pod that wrote it, so *pod_name* routes the read the
    way `PatchEnvironment.exec` routes every per-pod command; a single-node topology leaves it
    unset and the platform reads the job's only pod. *timeout_sec* bounds the read twice - on the
    exec itself and on the wait for it - so a transport that ignores its own budget cannot hold a
    caller that is only collecting an explanation. A caller on a tight phase budget lowers it.
    """
    async with asyncio.timeout(timeout_sec):
        tail = await environment.exec(
            f"tail -c 3000 {logs_dir}/{tag}.log", cwd="/tmp", timeout_sec=timeout_sec,
            pod_name=pod_name,
        )
    return tail.stdout or tail.stderr or ""


async def failure_log_tail(
    environment: PatchEnvironment,
    tag: str,
    logs_dir: str = "/logs/verifier",
    *,
    pod_name: str | None = None,
    timeout_sec: float = LOG_TAIL_TIMEOUT_SEC,
) -> str:
    """Return a detached driver log tail for a failure message, or a note saying why it is absent.

    A caller here already holds its verdict - a nonzero driver exit code, or a rank that stopped
    answering - and reads the tail only to explain it. Letting the fetch raise would discard that
    verdict and report the transport error in its place, so every failure of the fetch itself
    becomes a readable note instead: `<log tail unavailable: ...>` for a read that could not run,
    and the `log_note` of an answer that carried nothing. Every caller - the two verifiers and the
    liveness check both routes drive - reports an absent log through these two notes, so one reads
    the same wherever it appears.

    *pod_name* and *timeout_sec* are passed through to `tail_log`, which documents them.
    """
    try:
        tail = await tail_log(
            environment, tag, logs_dir, pod_name=pod_name, timeout_sec=timeout_sec
        )
    except Exception as exc:  # noqa: BLE001 - diagnostics must never replace the driver verdict
        logging.getLogger(__name__).warning(
            "Log tail unavailable for %s on %s: %s", tag, pod_label(pod_name), exc
        )
        return f"<log tail unavailable: {type(exc).__name__}: {exc}>"
    return log_note(tail)


async def archive_detached_log(
    environment: PatchEnvironment,
    tag: str,
    logs_dir: str,
    directory: Path,
    *,
    timeout_sec: float = LOG_ARCHIVE_TIMEOUT_SEC,
) -> None:
    """Copy the whole log of a finished detached run into *directory*, so it outlives the pod.

    `failure_log_tail` quotes the last kilobytes in the failure message; this keeps the evidence
    behind them. The pod is deleted during teardown, so whatever the tail cut off is unreachable by
    the time an operator reads the verdict unless it was copied while the pod was still there.

    The copy follows the same rule as the tail: the caller already holds its verdict, so a transfer
    that fails, or one that outlasts *timeout_sec*, is logged as an unavailable archive instead of
    raising in place of that verdict. Cancellation still propagates: a verifier that lost its own
    deadline has no verdict left to protect. The remote name is built from the *tag* `run_detached`
    validated before the run could produce an exit code, so the archive is one file directly inside
    *directory*.
    """
    destination = directory / f"{tag}.log"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        async with asyncio.timeout(timeout_sec):
            await environment.download_file(f"{logs_dir}/{tag}.log", destination)
    except Exception as exc:  # noqa: BLE001 - archiving evidence must never replace a verdict
        logging.getLogger(__name__).warning("Log archive unavailable for %s: %s", tag, exc)
        return
    logging.getLogger(__name__).info("Archived the %s log to %s", tag, destination)


def exec_detail(result: Any) -> str:
    """Describe a failed remote exec by whichever stream spoke, else by its exit code.

    A silent command must still carry its verdict: interpolating a bare stream leaves an operator
    with the literal word ``None`` where the failure reason belongs.
    """
    detail = (result.stderr or result.stdout or "").strip()
    return detail or f"rc={result.return_code}, no output"


def log_note(text: object) -> str:
    """Render the log text behind a verdict, or say the log carried nothing.

    A log tail reaches an operator two ways, and both can come up empty: `failure_log_tail` reads
    one off a pod, and the Ray status of a rank carries one the trusted actor read for itself. A
    process that died before its first write leaves nothing either way, and interpolating that
    directly ends the message at the colon where its explanation belongs - which reads as if the
    verdict forgot to say anything, not as evidence. Both call sites render through this one
    helper, so ``<no log output>`` means the same thing wherever an operator meets it.

    *text* is typed loosely because one caller passes a value decoded from a JSON payload: a
    caller here already holds its verdict, so a payload carrying something other than text where
    a tail belongs reads as no output rather than raising in place of that verdict.
    """
    return (text if isinstance(text, str) else "").strip() or "<no log output>"


def pod_label(pod: str | None) -> str:
    """Name the pod a per-pod command was sent to, so the message stays routable.

    Every per-pod command carries the optional ``pod_name`` of `PatchEnvironment.exec`, and a
    single-node topology leaves it unset so the platform runs the command on the job's only pod.
    Interpolating that target directly would leave an operator with the literal word ``None``
    where a pod name belongs. Both routes name their pods through this one helper, so a rank
    reported by the shared liveness check reads the same as one reported by a verifier.
    """
    return pod or "default pod"


def load_json_artifact(path: Path) -> Mapping[str, object]:
    """Load a JSON object artifact produced by a trusted script; fail loudly on non-object JSON."""
    value = json.loads(path.read_text())
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must be a JSON object")
    return value
