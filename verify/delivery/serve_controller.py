"""Apply an agent submission (OCI layer or legacy Git patch) and launch the serving process.

Arguments: submission artifact path, metadata JSON (base_commit, baseline_tree,
layer_sha256/diff_id or patch_sha256), and verifier-config.json. Supports both
single-node / Ray multi-node modes and explicit per-pod --rank invocation.

Example:
    python3 serve_controller.py \
        /logs/verifier/sglang.patch /logs/verifier/patch-metadata.json \
        /logs/verifier/verifier-config.json
    python3 serve_controller.py \
        /logs/verifier/skyrl.patch /logs/verifier/patch-metadata.json \
        /logs/verifier/verifier-config.json --rank 1 --head-ip 2605:340::1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

WORKDIR = Path("/workspace/deploy")
# OCI layer applier uploaded alongside this controller to each serve pod.
OCI_LAYER_SCRIPT = "/logs/verifier/oci_layer.py"
OCI_LAYER_TMP = Path("/tmp/harbor-submit_oci.tar.gz")
EVALUATION_BASELINE_PATH = Path('/logs/verifier/evaluation-baseline.json')
NAMESPACE = "harbor-patched-serve"
ACTOR_PREFIX = "patched-serve-rank-"


def launch_wrapper_command(launch_script: Path, rc_path: Path) -> str:
    """Build the bash -c wrapper command that records launch.sh exit status to rc_path on exit."""
    return (
        f"bash {shlex.quote(str(launch_script))}; "
        f'echo "$?" > {shlex.quote(str(rc_path))}'
    )


def load_serve_config(config_path: Path) -> tuple[str, int, int]:
    """Load engine_repo, node_count, and gpus_per_node from verifier-config.json."""
    config = json.loads(config_path.read_text())
    engine_repo = str(config["engine_repo"])
    node_count = int(config["serve_node_count"])
    gpus_per_node = int(config["serve_gpus_per_node"])
    if not engine_repo.startswith("/"):
        raise ValueError(f"engine_repo must be an absolute path: {config_path}")
    if node_count <= 0 or gpus_per_node <= 0:
        raise ValueError(
            f"serve_node_count/serve_gpus_per_node must be positive: {config_path}"
        )
    return engine_repo, node_count, gpus_per_node


def ray_address() -> str:
    """Build an explicit Ray GCS address from runtime environment variables."""
    ip = os.environ.get("RAY_IP") or os.environ.get("BYTED_RAY_POD_IP")
    port = os.environ.get("RAY_SERVE_PORT") or os.environ.get("PORT5")
    if not ip or not port:
        raise RuntimeError(
            "RAY_IP/BYTED_RAY_POD_IP and RAY_SERVE_PORT/PORT5 must be set"
        )
    host = f"[{ip}]" if ":" in ip and not ip.startswith("[") else ip
    return f"{host}:{port}"


def wait_for_ray_gcs() -> str:
    """Wait for Ray GCS to accept connections and return its explicit address."""
    ip = os.environ.get("RAY_IP") or os.environ.get("BYTED_RAY_POD_IP")
    port = os.environ.get("RAY_SERVE_PORT") or os.environ.get("PORT5")
    if not ip or not port:
        raise RuntimeError(
            "RAY_IP/BYTED_RAY_POD_IP and RAY_SERVE_PORT/PORT5 must be set"
        )
    for attempt in range(1, 91):
        try:
            with socket.create_connection((ip, int(port)), timeout=5):
                return ray_address()
        except OSError:
            if attempt % 6 == 0:
                print(f"Waiting for Ray GCS: {ip}:{port} ({attempt}/90)", flush=True)
            time.sleep(10)
    raise RuntimeError(f"Ray GCS did not become ready within 15 minutes: {ip}:{port}")


def worktree_tree(repo: Path, index: int) -> str:
    """Compute the full worktree Git tree hash using an isolated temporary index."""
    index_path = f"/tmp/.harbor-serve-baseline-{os.getpid()}-{index}.index"
    subprocess.run(["sudo", "-n", "rm", "-f", index_path], check=True)
    prefix = ["sudo", "-n", "env", f"GIT_INDEX_FILE={index_path}"]
    try:
        subprocess.run(
            [*prefix, "git", "-C", str(repo), "read-tree", "HEAD"], check=True
        )
        subprocess.run(
            [*prefix, "git", "-C", str(repo), "add", "-A", "--", "."],
            check=True,
        )
        return subprocess.check_output(
            [*prefix, "git", "-C", str(repo), "write-tree"], text=True
        ).strip()
    finally:
        subprocess.run(["sudo", "-n", "rm", "-f", index_path], check=True)


class ServiceRunner:
    """Apply a submission and manage the serving process on a single node (or Ray actor)."""

    def __init__(self, index: int, engine_repo: str):
        self.index = index
        self.repo = Path(engine_repo)
        self.launch_script = self.repo / "launch.sh"
        self.process: subprocess.Popen[bytes] | None = None
        self.log_file = None
        self.log_path = WORKDIR / f"rank-{index}.log"
        # Exit status file written when launch.sh exits so readiness polling fails fast.
        self.rc_path = WORKDIR / f"rank-{index}.rc"
        # PID file used by host-side liveness checks (`kill -0` survives `exec` inside launch.sh).
        self.pid_path = WORKDIR / f"rank-{index}.pid"
        self.runtime_adapter_evidence: dict[str, object] | None = None

    def apply_and_start(
        self,
        patch: bytes,
        expected_sha256: str,
        base_commit: str,
        baseline_tree: str,
        head_ip: str,
        relaunch: bool = False,
        oracle_script: str = "",
        runtime_adapter: tuple[Path, str] | None = None,
        expected_patch_tree: str = "",
        oci: dict[str, object] | None = None,
        evaluation_baseline: dict[str, str] | None = None,
    ) -> dict[str, object]:
        """Verify baseline/submission (OCI layer or legacy patch), apply it, and launch the service."""
        if runtime_adapter is not None and (oracle_script or relaunch):
            raise ValueError("runtime_adapter requires full submission verification and does not support oracle/relaunch")
        if oracle_script:
            script = Path(oracle_script)
            if not script.is_file():
                raise FileNotFoundError(f"Oracle script not found: {script}")
            subprocess.run(
                ["sudo", "-n", "bash", str(script)], cwd=self.repo, check=True
            )
            subprocess.run(
                ["sudo", "-n", "chmod", "+x", str(self.launch_script)], check=True
            )
            # Match patch mode ownership so non-root launch processes can write into the repo.
            subprocess.run(
                ["sudo", "-n", "chown", "-R",
                 f"{os.getuid()}:{os.getgid()}", str(self.repo)],
                check=True,
            )
            return self._launch(head_ip)
        if relaunch:
            subprocess.run(
                ["sudo", "-n", "pkill", "-9", "-f",
                 r"[s]glang.launch_server|[v]llm serve|[A]PIServer"],
                check=False,
            )
            time.sleep(5)
            return self._launch(head_ip)
        actual_commit = subprocess.check_output(
            ["sudo", "-n", "git", "-C", str(self.repo), "rev-parse", "HEAD"],
            text=True,
        ).strip()
        if actual_commit != base_commit:
            raise RuntimeError(
                f"Engine base commit mismatch: expected={base_commit}, actual={actual_commit}"
            )
        actual_tree = worktree_tree(self.repo, self.index)
        if actual_tree != baseline_tree:
            raise RuntimeError(
                "Engine initial worktree mismatch: "
                f"expected={baseline_tree}, actual={actual_tree}"
            )
        actual_sha256 = hashlib.sha256(patch).hexdigest()
        if actual_sha256 != expected_sha256.removeprefix("sha256:"):
            raise RuntimeError(
                f"Submission SHA256 mismatch: expected={expected_sha256}, actual={actual_sha256}"
            )

        if evaluation_baseline is not None:
            if oci is None or runtime_adapter is not None:
                raise ValueError('Evaluation baseline requires OCI without runtime adapter')
            from evaluation_baseline import validate_hashes
            validate_hashes(evaluation_baseline)
            manifest_path = EVALUATION_BASELINE_PATH
            manifest = json.loads(manifest_path.read_text())
            if {name: entry['sha256'] for name, entry in manifest['files'].items()} != evaluation_baseline:
                raise ValueError('Evaluation baseline differs from trusted task hashes')
            applied = subprocess.run(
                ['sudo', '-n', sys.executable, '/logs/verifier/evaluation_baseline.py', str(manifest_path), str(self.repo)],
                check=True, capture_output=True, text=True, timeout=60)
            receipt = json.loads(applied.stdout)
            if {name: entry['sha256'] for name, entry in receipt['files'].items()} != evaluation_baseline:
                raise ValueError('Evaluation baseline installation hash mismatch')
            WORKDIR.mkdir(parents=True, exist_ok=True)
            (WORKDIR / f'evaluation-baseline-rank-{self.index}.json').write_text(json.dumps(receipt, indent=2) + '\n')

        if oci is not None:
            self._apply_oci_layer(patch, actual_sha256, oci)
        elif patch:
            patch_path = Path("/tmp/harbor-engine.patch")
            patch_path.write_bytes(patch)
            subprocess.run(
                [
                    "sudo",
                    "-n",
                    "git",
                    "-C",
                    str(self.repo),
                    "apply",
                    "--check",
                    str(patch_path),
                ],
                check=True,
            )
            subprocess.run(
                ["sudo", "-n", "git", "-C", str(self.repo), "apply", str(patch_path)],
                check=True,
            )

        if not self.launch_script.is_file():
            raise FileNotFoundError(f"Submission did not provide launch script: {self.launch_script}")
        subprocess.run(
            ["sudo", "-n", "chmod", "+x", str(self.launch_script)], check=True
        )
        # Normalize repo ownership to the launch user so non-root runtime writes succeed.
        subprocess.run(
            ["sudo", "-n", "chown", "-R",
             f"{os.getuid()}:{os.getgid()}", str(self.repo)],
            check=True,
        )

        if runtime_adapter is not None:
            self._apply_runtime_adapter(runtime_adapter, actual_sha256, expected_patch_tree)
        return self._launch(head_ip)

    def _apply_oci_layer(self, layer: bytes, sha256: str, oci: dict[str, object]) -> None:
        """Apply the OCI layer onto / as root and verify reported digests match submission metadata."""
        layer_path = OCI_LAYER_TMP
        layer_path.write_bytes(layer)
        script = OCI_LAYER_SCRIPT
        if "helper_source" in oci:
            # Worker nodes lack /logs/verifier uploads; materialize helper_source shipped via Ray.
            WORKDIR.mkdir(parents=True, exist_ok=True)
            local = WORKDIR / "oci_layer.py"
            local.write_text(str(oci["helper_source"]))
            script = str(local)
        forbidden = ",".join(str(p) for p in oci.get("forbidden_paths", []))
        output = subprocess.check_output(
            ["sudo", "-n", sys.executable, script, str(layer_path), "/", forbidden],
            text=True,
        )
        summary = json.loads(output)
        if summary["layer_sha256"] != f"sha256:{sha256}":
            raise RuntimeError(f"OCI layer applier reported layer_sha256 mismatch: {summary}")
        if summary["diff_id"] != oci["diff_id"]:
            raise RuntimeError(
                f"OCI layer diff_id mismatch: expected={oci['diff_id']}, actual={summary['diff_id']}"
            )
        print(json.dumps({"oci_layer": summary}, ensure_ascii=False), flush=True)
        # Persist layer application evidence for verifier artifact collection.
        WORKDIR.mkdir(parents=True, exist_ok=True)
        (WORKDIR / f"oci-layer-rank-{self.index}.json").write_text(
            json.dumps({"rank": self.index, **summary}, ensure_ascii=False, indent=2) + "\n"
        )

    def _apply_runtime_adapter(self, adapter: tuple[Path, str], patch_sha: str, expected_tree: str) -> None:
        """Execute a trusted runtime adapter after submission verification and record pre/post tree hashes."""
        path, expected_sha = adapter
        path = path.resolve(strict=True)
        if not path.is_file() or path.is_relative_to(self.repo.resolve()):
            raise ValueError("runtime adapter must reside outside the verified engine tree")
        actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError("runtime adapter SHA256 mismatch")
        before_tree = worktree_tree(self.repo, self.index)
        if expected_tree and before_tree != expected_tree:
            raise ValueError("candidate final_tree mismatch before running runtime adapter")
        execution = subprocess.run([sys.executable, "-I", str(path), str(self.repo)],
                                   cwd="/tmp", check=True, capture_output=True, text=True, timeout=60)
        result = json.loads(execution.stdout)
        if not isinstance(result, dict) or result.get("schema") != "runtime-adapter-result/1":
            raise ValueError("unrecognized runtime adapter output schema")
        files = result.get("files")
        if not isinstance(files, list) or not files:
            raise ValueError("runtime adapter must report pre/post file SHA256 digests")
        for item in files:
            relative = Path(item["path"])
            target = (self.repo / relative).resolve(strict=True)
            if relative.is_absolute() or ".." in relative.parts or not target.is_relative_to(self.repo.resolve()):
                raise ValueError("runtime adapter file evidence escapes engine repo")
            if (len(item["pre_sha256"]) != 64 or
                    hashlib.sha256(target.read_bytes()).hexdigest() != item["post_sha256"]):
                raise ValueError("runtime adapter file SHA256 evidence mismatch")
        after_tree = worktree_tree(self.repo, self.index)
        evidence = {"schema": "runtime-adapter-evidence/1", "rank": self.index,
                    "host": socket.gethostname(), "adapter_sha256": actual_sha,
                    "patch_sha256": patch_sha, "engine_tree_pre_adapter": before_tree,
                    "engine_tree_post_adapter": after_tree,
                    "runtime_differs_from_patch_tree": before_tree != after_tree,
                    "adapter_result": result}
        WORKDIR.mkdir(parents=True, exist_ok=True)
        (WORKDIR / f"runtime-adapter-rank-{self.index}.json").write_text(
            json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        self.runtime_adapter_evidence = evidence

    def _launch(self, head_ip: str) -> dict[str, object]:
        """Launch launch.sh in a dedicated process session and return initial process state."""
        if not self.launch_script.is_file():
            raise FileNotFoundError(f"Launch script missing: {self.launch_script}")
        WORKDIR.mkdir(parents=True, exist_ok=True)
        self.rc_path.unlink(missing_ok=True)
        self.log_file = self.log_path.open("wb")
        env = os.environ.copy()
        for name in (
            "CUDA_VISIBLE_DEVICES",
            "ASCEND_RT_VISIBLE_DEVICES",
            "NPU_VISIBLE_DEVICES",
            # Avoid platform-wide TCPStore port collisions; tasks set ports explicitly inside launch.sh.
            "VLLM_PORT",
            "SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE",
        ):
            env.pop(name, None)
        if head_ip:
            env["RAY_IP"] = head_ip
        # launch.sh uses these variables to decide whether to start Ray head or join.
        env["HARBOR_SERVE_RANK"] = str(self.index)
        if os.environ.get("HARBOR_SERVE_HEAD_IPV4"):
            env["HARBOR_SERVE_HEAD_IPV4"] = os.environ["HARBOR_SERVE_HEAD_IPV4"]
        # Outer bash writes rc_path only if launch.sh (or its exec'd server) exits.
        self.process = subprocess.Popen(
            ["bash", "-c", launch_wrapper_command(self.launch_script, self.rc_path)],
            cwd=self.repo,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.pid_path.write_text(f"{self.process.pid}\n")
        time.sleep(2)
        result = self.status()
        if self.runtime_adapter_evidence is not None:
            result["runtime_adapter"] = self.runtime_adapter_evidence
        return result

    def status(self) -> dict[str, object]:
        """Return current process status for this node."""
        if self.log_file is not None:
            self.log_file.flush()
        return_code = None if self.process is None else self.process.poll()
        return {
            "host": socket.gethostname(),
            "rank": self.index,
            "pid": None if self.process is None else self.process.pid,
            "running": self.process is not None and return_code is None,
            "return_code": return_code,
            "log": str(self.log_path),
        }

    def diagnostics(self) -> dict[str, object]:
        """Read wrapper rc and bounded log tail from this Ray actor without redeploying."""
        value = self.status()
        if self.rc_path.exists():
            value["launch_rc"] = int(self.rc_path.read_text().strip())
        else:
            value["launch_rc"] = None
        value["tail"] = ""
        if self.log_path.exists():
            with self.log_path.open("rb") as stream:
                stream.seek(0, 2)
                stream.seek(max(0, stream.tell() - 3000))
                value["tail"] = stream.read().decode(errors="replace")
        return value

    def stop(self) -> dict[str, object]:
        """Terminate this node's serving process group."""
        if self.process is not None and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            self.process.wait(timeout=30)
        self.pid_path.unlink(missing_ok=True)
        return self.status()


def submission_checks(metadata: dict[str, object], forbidden_paths: list[str]) -> dict[str, object]:
    """Extract verification parameters from collect metadata (OCI layer or legacy patch)."""
    missing = [key for key in ("base_commit", "baseline_tree") if key not in metadata]
    if "layer_sha256" not in metadata and "patch_sha256" not in metadata:
        missing.append("layer_sha256|patch_sha256")
    if missing:
        raise ValueError(f"Submission metadata missing required fields: {missing}")
    if "layer_sha256" in metadata:
        if "diff_id" not in metadata:
            raise ValueError("OCI layer metadata missing diff_id")
        return {
            "expected_sha256": str(metadata["layer_sha256"]),
            "oci": {"diff_id": str(metadata["diff_id"]), "forbidden_paths": list(forbidden_paths)},
        }
    return {"expected_sha256": str(metadata["patch_sha256"]), "oci": None}


def run_node(
    patch: bytes,
    metadata: dict[str, object],
    engine_repo: str,
    rank: int = 0,
    head_ip_override: str = "",
    head_ipv4: str = "",
    relaunch: bool = False,
    oracle_script: str = "",
    runtime_adapter: tuple[Path, str] | None = None,
    forbidden_paths: list[str] | None = None,
    evaluation_baseline: dict[str, str] | None = None,
) -> None:
    """Apply the submission and launch the service locally on this pod without a pre-started Ray cluster."""
    checks: dict[str, object] = {"expected_sha256": "", "oci": None}
    if not oracle_script and not relaunch:
        checks = submission_checks(metadata, forbidden_paths or [])
    runner = ServiceRunner(rank, engine_repo)
    head_ip = (
        head_ip_override
        or os.environ.get("RAY_IP")
        or os.environ.get("BYTED_RAY_POD_IP")
        or ""
    )
    if head_ipv4:
        os.environ["HARBOR_SERVE_HEAD_IPV4"] = head_ipv4
    result = runner.apply_and_start(
        patch,
        str(checks["expected_sha256"]),
        str(metadata.get("base_commit", "")),
        str(metadata.get("baseline_tree", "")),
        head_ip,
        relaunch=relaunch,
        oracle_script=oracle_script,
        oci=checks["oci"],
        **({'evaluation_baseline': evaluation_baseline} if evaluation_baseline is not None else {}),
        **({"runtime_adapter": runtime_adapter, "expected_patch_tree": str(metadata.get("final_tree", ""))}
           if runtime_adapter is not None else {}),
    )
    print(json.dumps([result], ensure_ascii=False), flush=True)
    if not result["running"]:
        raise RuntimeError(f"Service process failed to start: {result}")


def run_single_node(
    patch: bytes, metadata: dict[str, object], engine_repo: str,
    relaunch: bool = False, oracle_script: str = "",
    forbidden_paths: list[str] | None = None,
) -> None:
    """Single-node (rank 0) entry point; explicit per-pod rank invocations call run_node directly."""
    run_node(
        patch, metadata, engine_repo,
        relaunch=relaunch, oracle_script=oracle_script, forbidden_paths=forbidden_paths,
    )


def run_multi_node(
    patch: bytes,
    metadata: dict[str, object],
    engine_repo: str,
    node_count: int,
    gpus_per_node: int,
    oracle_script: str = "",
    forbidden_paths: list[str] | None = None,
) -> None:
    """Multi-node Ray entry point: wait for all Ray nodes, place pinned actors, and start in parallel."""
    checks: dict[str, object] = {"expected_sha256": "", "oci": None}
    if not oracle_script:
        checks = submission_checks(metadata, forbidden_paths or [])
        if checks["oci"] is not None:
            # Ship oci_layer.py source to Ray workers that lack /logs/verifier uploads.
            checks["oci"]["helper_source"] = Path(OCI_LAYER_SCRIPT).read_text()
    head_service_port = os.environ.get("HARBOR_SERVICE_PORT")
    if not head_service_port:
        raise RuntimeError("HARBOR_SERVICE_PORT must be injected by head; cannot guess multi-node port")
    # Internal distributed ports must come from head rather than worker-local PORT1/2.
    head_port_env = {
        "HARBOR_SERVICE_PORT": head_service_port,
    }
    for key in (
        "HARBOR_SERVICE_HOST",
        "HARBOR_DIST_PORT",
        "HARBOR_DP_RPC_PORT",
        "VLLM_PORT",
        "SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE",
    ):
        value = os.environ.get(key)
        if value:
            head_port_env[key] = value
    if "HARBOR_DIST_PORT" not in head_port_env:
        raise RuntimeError("HARBOR_DIST_PORT must be injected by head; cannot fall back to bind(0) or 5000")
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    remote_runner = ray.remote(num_cpus=0, max_restarts=0)(ServiceRunner)
    ray.init(address=wait_for_ray_gcs(), namespace=NAMESPACE, logging_level="ERROR")
    nodes = []
    for attempt in range(1, 91):
        nodes = [node for node in ray.nodes() if node["Alive"]]
        if len(nodes) == node_count:
            break
        print(
            f"Waiting for {node_count} Ray nodes to register: {len(nodes)}/{node_count} "
            f"(attempt {attempt}/90)",
            flush=True,
        )
        time.sleep(10)
    if len(nodes) != node_count:
        raise RuntimeError(
            f"Timed out after 15 minutes waiting for {node_count} alive Ray nodes, got {len(nodes)}"
        )

    nodes.sort(
        key=lambda node: (
            0 if node["Resources"].get("head") else 1,
            node["NodeManagerAddress"],
        )
    )
    head_ip = os.environ.get("RAY_IP") or os.environ.get("BYTED_RAY_POD_IP")
    if not head_ip:
        raise RuntimeError("RAY_IP or BYTED_RAY_POD_IP must be set")
    actors = []
    for index, node in enumerate(nodes):
        actor = remote_runner.options(
            name=f"{ACTOR_PREFIX}{index}",
            num_gpus=gpus_per_node,
            lifetime="detached",
            # Ray workers do not inherit driver env; propagate trusted head port vars explicitly.
            runtime_env={"env_vars": head_port_env},
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=node["NodeID"], soft=False
            ),
        ).remote(index, engine_repo)
        actors.append(actor)

    results = ray.get(
        [
            actor.apply_and_start.remote(
                patch,
                # Oracle mode skips metadata checks; submission mode enforces all required fields.
                checks["expected_sha256"],
                metadata.get("base_commit", ""),
                metadata.get("baseline_tree", ""),
                head_ip,
                oracle_script=oracle_script,
                oci=checks["oci"],
            )
            for actor in actors
        ]
    )
    print(json.dumps(results, ensure_ascii=False), flush=True)
    failed = [result for result in results if not result["running"]]
    if failed:
        raise RuntimeError(f"Service process failed to start: {failed}")


def main() -> None:
    """Apply submission (OCI layer or legacy patch) and start the serving process."""
    parser = argparse.ArgumentParser(description="Apply submission (OCI layer or legacy patch) and launch service")
    parser.add_argument(
        "paths",
        nargs="+",
        help="Paths: <submission> <metadata> <config> (or just <config> in --oracle mode)",
    )
    parser.add_argument(
        "--relaunch", action="store_true",
        help="Retry launch: skip verification, clean stale processes, and restart launch.sh",
    )
    parser.add_argument(
        "--oracle", default="",
        help="Oracle baseline mode: run the specified setup script before launching",
    )
    parser.add_argument(
        "--rank", type=int, default=None,
        help="Explicit node rank in per-pod mode (head is 0)",
    )
    parser.add_argument("--head-ip", default="", help="External address of rank 0")
    parser.add_argument(
        "--head-ipv4",
        default="",
        help="IPv4 address of rank 0 for internal engine networking",
    )
    parser.add_argument("--runtime-adapter", default="", help="Trusted runtime adapter script (requires --rank)")
    parser.add_argument("--runtime-adapter-sha256", default="", help="Expected SHA256 of the runtime adapter")
    args = parser.parse_args()
    runtime_adapter = None
    if args.runtime_adapter or args.runtime_adapter_sha256:
        if (not args.runtime_adapter or args.rank is None or len(args.runtime_adapter_sha256) != 64
                or any(c not in "0123456789abcdef" for c in args.runtime_adapter_sha256)):
            raise ValueError("runtime adapter requires explicit --rank, path, and valid SHA256")
        runtime_adapter = (Path(args.runtime_adapter), args.runtime_adapter_sha256)

    # Oracle mode does not read submission/metadata artifacts.
    if args.oracle:
        config_path = Path(args.paths[-1])
        patch, metadata = b"", {}
    else:
        if len(args.paths) != 3:
            raise SystemExit("Submission mode requires 3 paths: <layer|patch> <metadata> <config>")
        patch = Path(args.paths[0]).read_bytes()
        metadata = json.loads(Path(args.paths[1]).read_text())
        config_path = Path(args.paths[2])

    # Apply optional launch_env entries declared in verifier-config.json.
    config = json.loads(config_path.read_text())
    launch_env = config.get("launch_env", {})
    if not isinstance(launch_env, dict):
        raise SystemExit("launch_env must be a JSON object")
    for name, value in launch_env.items():
        if name in {"HARBOR_SERVICE_PORT", "HARBOR_DIST_PORT", "RAY_PORT"}:
            raise SystemExit(f"launch_env cannot override trusted dynamic port: {name}")
        if not isinstance(name, str) or not name or "=" in name:
            raise SystemExit(f"Invalid launch_env variable name: {name!r}")
        if not isinstance(value, (str, int, float, bool)):
            raise SystemExit(f"launch_env.{name} must be a scalar")
        os.environ[name] = str(value)
    engine_repo, node_count, gpus_per_node = load_serve_config(config_path)
    if config.get('evaluation_baseline') is not None and (args.rank is None or args.oracle or args.relaunch):
        raise ValueError('Evaluation baseline requires explicit rank and full OCI verification')
    # Task-specific forbidden path prefixes appended to oci_layer.FORBIDDEN.
    forbidden_paths = config.get("forbidden_paths", [])
    if not isinstance(forbidden_paths, list) or not all(isinstance(p, str) and p for p in forbidden_paths):
        raise SystemExit("forbidden_paths must be a list of non-empty strings")

    if args.rank is not None:
        if not 0 <= args.rank < node_count:
            raise SystemExit(
                f"--rank {args.rank} out of range for serve_node_count={node_count}"
            )
        run_node(
            patch, metadata, engine_repo, args.rank, args.head_ip, args.head_ipv4,
            relaunch=args.relaunch, oracle_script=args.oracle, forbidden_paths=forbidden_paths,
            **({'evaluation_baseline': config['evaluation_baseline']} if config.get('evaluation_baseline') is not None else {}),
            **({"runtime_adapter": runtime_adapter} if runtime_adapter is not None else {}),
        )
    elif node_count == 1:
        run_single_node(
            patch, metadata, engine_repo, relaunch=args.relaunch,
            oracle_script=args.oracle, forbidden_paths=forbidden_paths,
        )
    else:
        if args.relaunch:
            raise ValueError("--relaunch is only supported for single-node topologies")
        run_multi_node(
            patch, metadata, engine_repo, node_count, gpus_per_node,
            oracle_script=args.oracle, forbidden_paths=forbidden_paths,
        )


if __name__ == "__main__":
    main()
