"""Verify per-pod Ray port allocation and cluster membership without starting or stopping Ray.

Arguments: operation (allocate/member/cluster) and either an API port or explicit GCS IPv4:port.
allocate selects from platform PORT<n> under the frozen Ray 2.56 CLI port contract; member checks
controller rc/PID and local sockets; cluster performs read-only membership queries.
Example: PORT0=10844 PORT1=10279 PORT5=9418 python3 ray_isolation.py allocate 10844
"""

from __future__ import annotations

import errno
import ipaddress
import json
import os
import shlex
import socket
import sys
from pathlib import Path

# Frozen port contract from Ray 2.56.0 (ray/scripts/scripts.py min/max-worker-port
# defaults 10002..19999 reserved in parameter.py).
RAY_PORT_CONTRACT = "ray-2.56.0-cli-defaults"
RAY_WORKER_PORT_RANGE = (10002, 19999)
# Default fixed client/dashboard/dashboard-agent-http ports for Ray 2.56.0.
RAY_FIXED_PORTS = frozenset({10001, 8265, 52365})
DEPLOY_DIR = Path("/workspace/deploy")


def compatible_ray_port(port: int, api_port: int) -> bool:
    """Return True if port satisfies the frozen Ray port contract without probing unallocated ports."""
    low, high = RAY_WORKER_PORT_RANGE
    return (type(port) is int and 1024 <= port <= 65535 and port != api_port
            and not low <= port <= high and port not in RAY_FIXED_PORTS)


def _assert_port_available(port: int) -> None:
    """Briefly bind IPv4 and IPv6 without SO_REUSEADDR or terminating existing listeners."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as ipv4:
        ipv4.bind(("0.0.0.0", port))
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as ipv6:
            ipv6.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            ipv6.bind(("::", port))


def allocated_port(api_port: int) -> dict:
    """Select an available platform PORT<n> on head, excluding API and reserved ranges."""
    allocations = []
    for name, value in os.environ.items():
        index = name.removeprefix("PORT")
        if not name.startswith("PORT") or not index.isascii() or not index.isdecimal():
            continue
        if not value.isascii() or not value.isdecimal() or not 1024 <= int(value) <= 65535:
            raise RuntimeError(f"Invalid platform allocation {name}={value!r}")
        allocations.append((int(index), name, int(value)))
    if not allocations:
        raise RuntimeError("Ray isolation requires platform head PORT<n> allocations")
    for _, name, port in sorted(allocations):
        if not compatible_ray_port(port, api_port):
            continue
        try:
            _assert_port_available(port)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
            continue  # Try only the next platform-allocated port; never scan arbitrary system ports.
        return {"port": port, "source": f"head:{name}", "contract": RAY_PORT_CONTRACT}
    raise RuntimeError(
        f"No available platform-assigned Ray port outside API/reserved ports: "
        f"contract={RAY_PORT_CONTRACT}, worker_range={RAY_WORKER_PORT_RANGE}"
    )


def validate_ray_address(address: str) -> str:
    """Accept only explicit IPv4:port targets; reject local/auto/URI strings before importing Ray."""
    host, separator, port = address.rpartition(":")
    if not separator or not port.isascii() or not port.isdecimal() or not 1 <= int(port) <= 65535:
        raise ValueError("Ray isolation requires an explicit IPv4:port address")
    try:
        ipv4 = ipaddress.IPv4Address(host)
    except ipaddress.AddressValueError as exc:
        raise ValueError("Ray isolation requires an explicit IPv4:port address") from exc
    if ipv4.is_unspecified or ipv4.is_multicast:
        raise ValueError("Ray isolation requires a concrete IPv4 peer address")
    return f"{ipv4}:{int(port)}"


def _flag(argv: list[str], name: str) -> str:
    """Read an explicit CLI flag from a Ray process argv, supporting hyphen and underscore forms."""
    for index, arg in enumerate(argv):
        key, separator, value = arg.partition("=")
        if key.lstrip("-").replace("-", "_") == name:
            return value if separator else argv[index + 1]
    raise RuntimeError(f"Ray process missing explicit {name}")


def _owns_listener(pid: str | None, port: int) -> bool | None:
    """Return True if all listeners belong to pid, False if foreign listeners exist, or None if none."""
    inodes = set()
    for table in (Path("/proc/net/tcp"), Path("/proc/net/tcp6")):
        for line in table.read_text().splitlines()[1:]:
            fields = line.split()
            if fields[3] == "0A" and int(fields[1].rsplit(":", 1)[1], 16) == port:
                inodes.add(f"socket:[{fields[9]}]")
    if not inodes:
        return None
    if pid is None:
        return False
    owned = set()
    try:
        for fd in (Path("/proc") / pid / "fd").iterdir():
            try:
                owned.add(os.readlink(fd))
            except FileNotFoundError:  # Benign race while process closes an fd.
                continue
    except (FileNotFoundError, ProcessLookupError):
        # Re-check listeners after process exit: only an empty socket table counts as startup-not-ready.
        return _owns_listener(None, port)
    if inodes <= owned:
        return True
    # Listener may close between socket-table and fd snapshots; unowned active listeners fail.
    return _owns_listener(None, port)


def _ray_processes():
    """Yield Ray processes in this pod; ignore exited PIDs but propagate permission errors."""
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            argv = proc.joinpath("cmdline").read_bytes().decode().rstrip("\0").split("\0")
        except (FileNotFoundError, ProcessLookupError):
            continue
        if argv and argv[0] and Path(argv[0]).name in {"raylet", "gcs_server"}:
            yield proc.name, argv


LAUNCH_CONFIG_PATH = Path("/logs/verifier/verifier-config.json")


def _controller_launch_running(rank: int) -> bool:
    """Cross-check rc/PID, trusted launch path, and session group; False means explicit rc=0."""
    rc_path = DEPLOY_DIR / f"rank-{rank}.rc"

    def exit_code():
        """Non-zero rc fails unconditionally; rc=0 requires positive local Ray evidence."""
        if rc_path.exists():
            rc = int(rc_path.read_text().strip())
            if rc != 0:
                raise RuntimeError(f"Controller launch exited: rank={rank}, rc={rc}")
            return rc
        return None

    exit_code()
    pid_path = DEPLOY_DIR / f"rank-{rank}.pid"
    if not pid_path.exists():
        raise RuntimeError(f"Controller launch PID missing: rank={rank}")
    pid = int(pid_path.read_text().strip())
    if pid <= 0:
        raise RuntimeError(f"Invalid controller launch PID: rank={rank}, pid={pid}")
    repo = Path(json.loads(LAUNCH_CONFIG_PATH.read_text())["engine_repo"])
    launch = repo / "launch.sh"
    if not repo.is_absolute() or not launch.is_file():
        raise RuntimeError("Controller launch source missing or invalid")
    # Matches serve_controller.launch_wrapper_command and Popen(start_new_session=True).
    expected = f'bash {shlex.quote(str(launch))}; echo "$?" > {shlex.quote(str(rc_path))}'
    proc = Path("/proc") / str(pid)
    try:
        os.kill(pid, 0)  # Liveness/permission check only; sends no signal.
        state = proc.joinpath("stat").read_text().rsplit(")", 1)[1].split()[0]
        if state in {"Z", "X"}:
            if exit_code() == 0:
                return False
            raise RuntimeError(f"Controller launch exited: rank={rank}, pid={pid}, state={state}")
        argv = proc.joinpath("cmdline").read_bytes().decode().rstrip("\0").split("\0")
        if (len(argv) != 3 or Path(argv[0]).name != "bash" or argv[1:] != ["-c", expected]
                or Path(os.readlink(proc / "cwd")).resolve() != repo.resolve()
                or os.getpgid(pid) != pid or os.getsid(pid) != pid):
            raise RuntimeError(f"Foreign controller launch PID: rank={rank}, pid={pid}")
    except (ProcessLookupError, FileNotFoundError) as exc:
        if exit_code() == 0:
            return False
        raise RuntimeError(f"Controller launch exited: rank={rank}, pid={pid}") from exc
    return exit_code() is None


def local_member(address: str, rank: int) -> dict:
    """Allow bounded waiting while launch is alive; rc=0 requires immediate local Ray evidence."""
    address = validate_ray_address(address)
    running = _controller_launch_running(rank)

    def pending(reason):
        """Missing Ray evidence after a clean exit is a failure, not startup-not-ready."""
        if not running:
            raise RuntimeError(f"Controller launch exited with rc=0 without verified Ray node: rank={rank}, {reason}")
        return {"ready": False, "reason": reason}

    raylets, gcs = [], []
    for pid, argv in _ray_processes():
        if Path(argv[0]).name == "raylet":
            if _flag(argv, "gcs_address") != address:
                raise RuntimeError("Foreign Raylet GCS address in target pod")
            raylets.append(argv)
        else:
            gcs.append((pid, argv))
    if len(raylets) > 1:
        raise RuntimeError("Target pod must contain exactly one Raylet")
    if rank == 0:
        port = int(address.rsplit(":", 1)[1])
        owned = [pid for pid, argv in gcs if int(_flag(argv, "gcs_server_port")) == port]
        if len(owned) > 1:
            raise RuntimeError("Multiple GCS processes for the selected port")
        listener = _owns_listener(owned[0] if owned else None, port)
        if listener is False:
            raise RuntimeError("Selected GCS listener is not owned by head pod")
        if listener is None:
            return pending("gcs_listener_missing" if owned else "gcs_process_missing")
    if not raylets:
        return pending("raylet_process_missing")
    argv = raylets[0]
    python = shlex.split(_flag(argv, "python_worker_command"))[0]
    if not Path(python).is_absolute() or not Path(python).is_file():
        raise RuntimeError("Raylet must expose its actual Python executable")
    return {"ready": True, "node_id": _flag(argv, "node_id"), "python": python}


def validate_membership(expected: list[str], nodes: list[dict], gpus: int) -> bool:
    """Reject foreign/duplicate NodeIDs or GPU count mismatches; wait only when expected nodes are missing."""
    if len(set(expected)) != len(expected):
        raise RuntimeError("Different pods reported the same Ray NodeID")
    alive = [node for node in nodes if node["Alive"]]
    actual = [node["NodeID"] for node in alive]
    if len(set(actual)) != len(actual):
        raise RuntimeError(f"Foreign or duplicate Ray nodes: expected={expected}, actual={actual}")
    if set(actual) - set(expected):
        raise RuntimeError(f"Foreign or duplicate Ray nodes: expected={expected}, actual={actual}")
    if any(node["Resources"].get("GPU", 0) != gpus for node in alive):
        raise RuntimeError("Ray node GPU allocation differs from trusted topology")
    return set(actual) == set(expected)


def main() -> None:
    """Execute a short read-only check; non-zero exit is classified as INFRA by the orchestrator."""
    operation, target = sys.argv[1:]
    if operation == "allocate":
        result = allocated_port(int(target))
    elif operation == "member":
        result = local_member(target, int(os.environ["HARBOR_SERVE_RANK"]))
    elif operation == "cluster":
        target = validate_ray_address(target)
        os.environ["RAY_ADDRESS"] = target
        import ray

        ray.init(address=target, logging_level="ERROR", log_to_driver=False)
        try:
            result = {"nodes": ray.nodes()}
        finally:
            ray.shutdown()
    else:
        raise ValueError(f"Unknown isolation operation: {operation}")
    print("HARBOR_RAY_ISOLATION=" + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
