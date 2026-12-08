"""Assert that the process serving the target port belongs to this trial's launch tree.

Arguments: port (contract port), pid_file (rank-0.pid written by serve_controller),
and optional --endpoint / --log for end-to-end nonce arbitration.

Two-layer verification (either proves OWNED):
1. Process-tree x socket-table intersection: match socket inodes held by rank-0.pid
   and descendants against LISTEN :port rows in /proc/net/tcp{,6} with retries.
2. Nonce arbitration: send a unique path + X-Request-ID request to --endpoint and
   verify the nonce appears in this service's stdout log.

Exit codes: 0=OWNED, 2=no listener & nonce failed, 3=foreign owner, 4=missing pid file.

Example:
    sudo python3 serve_port_probe.py 8000 /workspace/deploy/rank-0.pid \
        --endpoint 'http://[2605:340::1]:8000' --log /workspace/deploy/rank-0.log
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

# Tunable via env vars for fast unit tests; production retries guard against seq_file races.
TABLE_ATTEMPTS = int(os.environ.get("PORT_PROBE_TABLE_ATTEMPTS", "4"))
TABLE_RETRY_SEC = float(os.environ.get("PORT_PROBE_TABLE_RETRY_SEC", "2"))
NONCE_WAIT_SEC = float(os.environ.get("PORT_PROBE_NONCE_WAIT_SEC", "2"))


def listen_rows(port: int | None = None) -> list[tuple[int, str]]:
    """Read TCP_LISTEN rows from /proc/net/tcp{,6} and return (port, inode) pairs."""
    rows: list[tuple[int, str]] = []
    for name in ("tcp", "tcp6"):
        path = Path("/proc/net") / name
        if not path.is_file():
            continue
        for line in path.read_text().splitlines()[1:]:
            fields = line.split()
            if len(fields) < 10:
                continue
            local, state, inode = fields[1], fields[3], fields[9]
            # 0A = TCP_LISTEN; local address ends with ":HEXPORT".
            if state != "0A":
                continue
            row_port = int(local.rsplit(":", 1)[1], 16)
            if port is None or row_port == port:
                rows.append((row_port, inode))
    return rows


def _visible_pids() -> list[int]:
    return sorted(
        int(entry.name) for entry in Path("/proc").iterdir() if entry.name.isdigit()
    )


def descendant_pids(root: int) -> set[int]:
    """Return root and all descendant PIDs reachable via ppid links."""
    children: dict[int, list[int]] = {}
    for pid in _visible_pids():
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            continue
        # comm may contain spaces/parens; ppid is the 2nd field after the last ')'.
        ppid = int(stat.rpartition(")")[2].split()[1])
        children.setdefault(ppid, []).append(pid)
    pids = {root}
    queue = [root]
    while queue:
        for child in children.get(queue.pop(), []):
            if child not in pids:
                pids.add(child)
                queue.append(child)
    return pids


def tree_socket_inodes(pids: set[int]) -> set[str]:
    """Collect all socket inodes held by the given PID set via /proc/<pid>/fd."""
    inodes: set[str] = set()
    for pid in pids:
        fd_dir = Path(f"/proc/{pid}/fd")
        try:
            fds = list(fd_dir.iterdir())
        except OSError:
            continue
        for fd in fds:
            try:
                link = os.readlink(fd)
            except OSError:
                continue
            if link.startswith("socket:["):
                inodes.add(link[8:-1])
    return inodes


def nonce_hits_log(endpoint: str, log_path: Path) -> tuple[bool, str]:
    """Send a unique probe request to endpoint and check whether the nonce is logged."""
    nonce = f"harbor-port-probe-{uuid.uuid4().hex}"
    # Place nonce in both URL path and X-Request-ID header so uvicorn/sglang and Ray Serve both log it.
    request = urllib.request.Request(f"{endpoint}/{nonce}", headers={"X-Request-ID": nonce})
    # Connect directly without proxy environment variables.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=15):
            pass
    except urllib.error.HTTPError:
        pass  # 404/405 responses are expected as long as the process logged the request.
    except OSError as exc:
        return False, f"nonce request failed: {exc}"
    time.sleep(NONCE_WAIT_SEC)
    try:
        logged = nonce in log_path.read_text(errors="replace")
    except OSError as exc:
        return False, f"failed to read service log: {exc}"
    return logged, f"nonce={nonce}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("port", type=int)
    parser.add_argument("pid_file", type=Path)
    parser.add_argument("--endpoint", default="", help="Service endpoint URL for nonce arbitration")
    parser.add_argument("--log", type=Path, default=None, help="Service stdout log path")
    args = parser.parse_args()

    if not args.pid_file.is_file():
        print(f"NOPIDFILE {args.pid_file} (serve_controller has not started a service)")
        return 4
    root = int(args.pid_file.read_text().split()[0])

    port_rows: list[tuple[int, str]] = []
    ours: set[str] = set()
    tree: set[int] = set()
    for attempt in range(1, TABLE_ATTEMPTS + 1):
        tree = descendant_pids(root)
        ours = tree_socket_inodes(tree)
        port_rows = listen_rows(args.port)
        if any(inode in ours for _, inode in port_rows):
            print(f"OWNED port={args.port} via=socket-table attempt={attempt}")
            return 0
        time.sleep(TABLE_RETRY_SEC)

    nonce_detail = "disabled (missing --endpoint/--log)"
    if args.endpoint and args.log is not None:
        hit, nonce_detail = nonce_hits_log(args.endpoint, args.log)
        if hit:
            print(f"OWNED port={args.port} via=nonce (socket table missed; see diagnostics)")
            _print_diag(args.port, port_rows, tree, ours)
            return 0

    _print_diag(args.port, port_rows, tree, ours)
    if not port_rows:
        print(f"NOLISTENER port={args.port} and nonce arbitration failed ({nonce_detail})")
        return 2
    print(
        f"FOREIGN port={args.port} nonce={nonce_detail}"
        " (listener/responder is outside this service process tree; likely a foreign job on the same host)"
    )
    return 3


def _print_diag(port: int, port_rows: list, tree: set[int], ours: set[str]) -> None:
    """Print two-sided diagnostics: socket table :port rows and this process tree's LISTEN ports."""
    our_listen_ports = sorted(
        {p for p, inode in listen_rows() if inode in ours}
    )
    print(
        f"DIAG rows(:{port})={port_rows[:5]} tree_pids={len(tree)} "
        f"tree_sockets={len(ours)} tree_listen_ports={our_listen_ports[:10]}"
    )


if __name__ == "__main__":
    sys.exit(main())
