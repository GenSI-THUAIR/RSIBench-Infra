"""Offline coverage of the Ray isolation probe's port contract, launch cross-check, and CLI dispatch.

`verify/delivery/ray_isolation.py` is the per-pod probe that decides where a trusted multi-node
service may put its Ray GCS and whether the cluster it joined contains only this trial's pods. It
runs on every pod of the two training tasks that set `ray_isolation: true`, and it is the only
reason a foreign Ray cluster cannot be reused as scoring infrastructure. The checks below exercise
it with real kernel state instead of a cloud job:

* the frozen Ray 2.56 port contract is pinned value by value, and `_assert_port_available` is
  answered by real IPv4 and IPv6-only listeners, so the second bind that an IPv4-only check would
  skip is observed rather than assumed;
* the ports handed to the probe are reserved from the gaps around the kernel's ephemeral window
  instead of being recycled from a `bind(0)` the check just closed, so a busy host cannot hand the
  same port to an unrelated process between the reservation and the assertion that depends on it;
* `allocated_port` reads a hermetic platform environment, so the numeric `PORT<n>` ordering, the
  fail-closed reaction to a malformed allocation, the ports the contract excludes, and the
  "step to the next allocation, never scan the system" rule are decided by the module under test;
* the Ray process table, the listener-ownership verdict, and `local_member` run against real
  processes whose `argv[0]` carries a Ray program name and, for the head rank, a real listening
  socket, so `/proc` parsing is covered by the kernel rather than by a stub;
* `_controller_launch_running` is handed the exact `bash -c` wrapper `serve_controller` launches
  (same builder, same session semantics) plus the mutations a foreign or exited launch produces:
  a non-zero rc file, a missing or invalid PID file, an untrusted engine repository, a wrong
  working directory, a process that is not its own session leader, a zombie, and a reaped PID;
* `main` is dispatched in-process with a read-only `ray` stub, so the allocate, member, cluster, and
  unknown-operation branches are observed, and one real subprocess proves the evidence frame a
  `patch_eval` Ray probe parses.

Arguments: none. Example: python -m pytest tests/test_ray_isolation_contract.py -q
"""

from __future__ import annotations

import contextlib
import errno
import io
import json
import os
import random
import select
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from verify.resources import payload_module

guard = payload_module("ray_isolation.py")
controller = payload_module("serve_controller.py")
PROBE = Path(guard.__file__)
PID_MAX = int(Path("/proc/sys/kernel/pid_max").read_text().strip())

# Binds every port named by a `--gcs_server_port=` flag so a renamed process can own a real
# listener, then idles until the test terminates it.
RAY_PROCESS_HELPER = (
    "import socket, sys, time\n"
    "held = []\n"
    "for arg in sys.argv:\n"
    "    if arg.startswith('--gcs_server_port='):\n"
    "        sock = socket.socket()\n"
    "        sock.bind(('0.0.0.0', int(arg.split('=', 1)[1])))\n"
    "        sock.listen()\n"
    "        held.append(sock)\n"
    "print('READY', flush=True)\n"
    "time.sleep(300)\n"
)
# launch.sh stands in for the engine launcher: it execs a short sleep so the wrapper has the same
# shape as a real deployment and leaves nothing behind if a test is interrupted.
LAUNCH_SCRIPT = "#!/bin/bash\nexec sleep 30\n"


# A port read back from `bind(0)` is free only until the kernel hands the same ephemeral port to an
# unrelated process, so a check that closes the socket and then expects the port to still be its own
# flakes on a busy host. Reservations therefore come from the gaps around the ephemeral window, which
# `bind(0)` never draws from, and nothing takes them unless it binds that exact port on purpose.
EPHEMERAL_RANGE_PATH = Path("/proc/sys/net/ipv4/ip_local_port_range")
# The pool starts above the worker range the Ray contract reserves, so every candidate is eligible.
RESERVATION_FLOOR = 20000
# Ports already handed out in this session, so two reservations never name the same port.
RESERVED_PORTS: set[int] = set()
# A per-process walk order, so two concurrent runs of this module rarely try the same port first.
POOL_ORDER = random.Random(os.getpid())


def ephemeral_port_range() -> tuple[int, int]:
    """Read the window the kernel draws from for `bind(0)`, so a reservation can stay outside it."""
    low, high = (int(field) for field in EPHEMERAL_RANGE_PATH.read_text().split())
    return low, high


def reservable_ports(api_port: int = 0) -> list[int]:
    """List unreserved, contract-compatible ports that the kernel never assigns on its own."""
    low, high = ephemeral_port_range()
    pool = [port for port in (*range(RESERVATION_FLOOR, low), *range(high + 1, 65536))
            if port not in RESERVED_PORTS and guard.compatible_ray_port(port, api_port)]
    POOL_ORDER.shuffle(pool)
    return pool


def port_is_free(port: int) -> bool:
    """Decide availability with the probe's dual-stack bind, kept independent of the module.

    Only an address conflict means taken; any other error, such as a host without an IPv6 stack,
    is raised instead of silently emptying the pool and blaming an exhausted reservation.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as ipv4:
            ipv4.bind(("0.0.0.0", port))
            with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as ipv6:
                ipv6.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                ipv6.bind(("::", port))
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE:
            raise
        return False
    return True


def platform_port(api_port: int = 0) -> int:
    """Reserve a free port that satisfies the frozen Ray port contract for the rest of the run."""
    for port in reservable_ports(api_port):
        if port_is_free(port):
            RESERVED_PORTS.add(port)
            return port
    raise AssertionError("no free contract-compatible port outside the ephemeral window "
                         f"{ephemeral_port_range()} is left to reserve")


def reaped_pid() -> str:
    """Return a PID that no process holds, for the branch where a launch has already been reaped."""
    for candidate in range(PID_MAX - 1, PID_MAX - 2000, -1):
        if not Path(f"/proc/{candidate}").exists():
            return str(candidate)
    raise AssertionError("no free PID available for the reaped-launch check")


@contextlib.contextmanager
def held_listener(*, family: int = socket.AF_INET, api_port: int = 0):
    """Hold a real listening socket on a contract-compatible port, keeping rejected offers bound."""
    host = "0.0.0.0" if family == socket.AF_INET else "::"
    with contextlib.ExitStack() as stack:
        for _ in range(50):
            sock = stack.enter_context(socket.socket(family, socket.SOCK_STREAM))
            if family == socket.AF_INET6:
                sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            sock.bind((host, 0))
            if guard.compatible_ray_port(sock.getsockname()[1], api_port):
                sock.listen()
                yield sock
                return
        raise AssertionError("the kernel never offered a contract-compatible ephemeral port")


@contextlib.contextmanager
def ray_process(program: str, *flags: str):
    """Start a local idle process whose argv[0] is *program*, as the Ray process table sees it."""
    command = ["bash", "-c", f'exec -a {shlex.quote(program)} "$@"', "bash",
               sys.executable, "-u", "-c", RAY_PROCESS_HELPER, *flags]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          stdin=subprocess.DEVNULL, text=True) as child:
        try:
            if not select.select([child.stdout], [], [], 10)[0]:
                raise AssertionError(f"{program} double never reported ready")
            if child.stdout.readline().strip() != "READY":
                raise AssertionError(f"{program} double failed: {child.stderr.read()}")
            yield child
        finally:
            if child.poll() is None:
                child.kill()
            child.communicate(timeout=10)


def kill_tree(pid: int) -> None:
    """Kill a process and every descendant the kernel still reports, newest first."""
    pids, pending = [], [pid]
    while pending:
        current = pending.pop()
        pids.append(current)
        children = Path(f"/proc/{current}/task/{current}/children")
        with contextlib.suppress(OSError):
            pending.extend(int(entry) for entry in children.read_text().split())
    for victim in reversed(pids):
        with contextlib.suppress(OSError):
            os.kill(victim, signal.SIGKILL)


class LaunchFixture:
    """A deploy directory, a trusted engine repository, and the launch wrapper they describe."""

    def __init__(self, case: unittest.TestCase):
        self.deploy = Path(case.enterContext(tempfile.TemporaryDirectory()))
        self.repo = self.deploy / "engine"
        self.repo.mkdir()
        self.launch = self.repo / "launch.sh"
        self.launch.write_text(LAUNCH_SCRIPT)
        self.launch.chmod(0o755)
        self.config = self.deploy / "verifier-config.json"
        self.write_config(str(self.repo))
        case.enterContext(patch.object(guard, "DEPLOY_DIR", self.deploy))
        case.enterContext(patch.object(guard, "LAUNCH_CONFIG_PATH", self.config))

    def write_config(self, engine_repo: str) -> None:
        """Point the probe's launch configuration at *engine_repo*."""
        self.config.write_text(json.dumps({"engine_repo": engine_repo}) + "\n")

    def rc_path(self, rank: int = 0) -> Path:
        """Return the exit-status file the launch wrapper writes for *rank*."""
        return self.deploy / f"rank-{rank}.rc"

    def record_pid(self, pid: object, rank: int = 0) -> None:
        """Write the PID file the controller publishes for host-side liveness checks."""
        (self.deploy / f"rank-{rank}.pid").write_text(f"{pid}\n")

    def wrapper_command(self, rank: int = 0) -> str:
        """Build the wrapper command with the production builder, so drift fails these checks."""
        return controller.launch_wrapper_command(self.launch, self.rc_path(rank))

    @contextlib.contextmanager
    def launched(self, *, rank: int = 0, session: bool = True, command: str | None = None,
                 cwd: Path | None = None, record: bool = True):
        """Run the controller's own wrapper command and publish its PID, as a real deploy does."""
        child = subprocess.Popen(["bash", "-c", command or self.wrapper_command(rank)],
                                 cwd=cwd or self.repo, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 start_new_session=session)
        try:
            if record:
                self.record_pid(child.pid, rank)
            yield child
        finally:
            kill_tree(child.pid)
            child.wait(timeout=10)


class PortReservationTest(unittest.TestCase):
    """The ports these checks hand to the probe must stay theirs for the length of the check."""

    def test_a_reservation_is_outside_the_window_the_kernel_assigns_from(self):
        """Nothing receives this port from `bind(0)`, so only an explicit bind can take it."""
        low, high = ephemeral_port_range()
        self.assertLess(low, high)
        reservations = [platform_port(), platform_port(), platform_port()]
        self.assertEqual(len(set(reservations)), len(reservations))
        for port in reservations:
            with self.subTest(port=port):
                self.assertFalse(low <= port <= high)
                self.assertGreaterEqual(port, RESERVATION_FLOOR)
                self.assertTrue(guard.compatible_ray_port(port, 30000))
                self.assertIsNone(guard._assert_port_available(port))

    def test_a_reservation_survives_the_ephemeral_churn_that_made_these_checks_flake(self):
        """The kernel keeps assigning ports to other sockets without ever offering this one."""
        port = platform_port()
        with contextlib.ExitStack() as churn:
            assigned = set()
            for _ in range(64):
                sock = churn.enter_context(socket.socket())
                sock.bind(("127.0.0.1", 0))
                assigned.add(sock.getsockname()[1])
            self.assertNotIn(port, assigned)
            self.assertIsNone(guard._assert_port_available(port))

    def test_a_busy_candidate_is_stepped_over_and_only_a_free_port_is_reserved(self):
        """A pool entry something already holds is skipped, so a reservation is never shared."""
        with held_listener() as sock:
            busy = sock.getsockname()[1]
            self.assertFalse(port_is_free(busy))
            spare = platform_port()
            RESERVED_PORTS.discard(spare)
            with patch.object(sys.modules[__name__], "reservable_ports",
                              return_value=[busy, spare]):
                self.assertEqual(platform_port(), spare)
        self.assertIn(spare, RESERVED_PORTS)
        self.assertTrue(port_is_free(spare))

    def test_an_exhausted_pool_says_so_instead_of_recycling_an_ephemeral_port(self):
        """The remaining failure mode names the window, so it reads as a host limit, not a flake."""
        with patch.object(sys.modules[__name__], "reservable_ports", return_value=[]):
            with self.assertRaisesRegex(AssertionError, "outside the ephemeral window"):
                platform_port()

    def test_the_pool_excludes_reserved_ports_and_everything_the_contract_rejects(self):
        """An offered candidate is always usable: unreserved, allowed, and not the API port."""
        platform_port()  # One reservation exists, so the reserved filter has something to exclude.
        api_port = reservable_ports()[0]  # A pool port, so only the API filter can remove it.
        pool = reservable_ports(api_port)
        self.assertTrue(pool)
        self.assertNotIn(api_port, pool)
        self.assertFalse(set(pool) & RESERVED_PORTS)
        self.assertFalse(set(pool) & guard.RAY_FIXED_PORTS)
        low, high = guard.RAY_WORKER_PORT_RANGE
        self.assertFalse([port for port in pool if low <= port <= high])
        self.assertFalse([port for port in pool if port < RESERVATION_FLOOR])

    def test_a_bind_failure_other_than_a_conflict_is_raised_rather_than_counted_as_busy(self):
        """A host that cannot answer the question fails loudly instead of exhausting the pool."""
        for number in (errno.EACCES, errno.EAFNOSUPPORT):
            with self.subTest(errno=errno.errorcode[number]):
                failure = OSError(number, os.strerror(number))
                with patch.object(socket, "socket", side_effect=failure):
                    with self.assertRaises(OSError) as caught:
                        port_is_free(20001)
                self.assertEqual(caught.exception.errno, number)


class PortContractTest(unittest.TestCase):
    """The frozen Ray 2.56 CLI port contract and the dual-stack availability probe."""

    def test_contract_excludes_api_worker_and_fixed_ports(self):
        """Every rejected class is named explicitly so a widened contract cannot pass silently."""
        api_port = 30000
        for port, allowed in ((1023, False), (1024, True), (65535, True), (65536, False),
                              (api_port, False), (10001, False), (8265, False), (52365, False),
                              (10001 - 1, True), (10002, False), (19999, False), (20000, True),
                              (15000, False), (True, False)):
            with self.subTest(port=port):
                self.assertIs(guard.compatible_ray_port(port, api_port), allowed)

    def test_worker_range_and_fixed_ports_match_the_frozen_defaults(self):
        """The excluded ranges are the Ray 2.56.0 defaults the contract name promises."""
        self.assertEqual(guard.RAY_PORT_CONTRACT, "ray-2.56.0-cli-defaults")
        self.assertEqual(guard.RAY_WORKER_PORT_RANGE, (10002, 19999))
        self.assertEqual(guard.RAY_FIXED_PORTS, frozenset({10001, 8265, 52365}))

    def test_a_free_port_is_probed_and_released(self):
        """The probe binds and gives the port back, so the launch it precedes can still use it."""
        port = platform_port()
        self.assertIsNone(guard._assert_port_available(port))
        with socket.socket() as sock:
            sock.bind(("0.0.0.0", port))

    def test_an_ipv4_listener_is_reported_in_use(self):
        """An existing IPv4 listener fails the probe with EADDRINUSE instead of being displaced."""
        with held_listener() as sock:
            with self.assertRaises(OSError) as caught:
                guard._assert_port_available(sock.getsockname()[1])
            self.assertEqual(caught.exception.errno, errno.EADDRINUSE)
            with socket.create_connection(("127.0.0.1", sock.getsockname()[1]), timeout=5):
                pass

    def test_an_ipv6_only_listener_an_ipv4_check_would_miss_is_reported_in_use(self):
        """The IPv6 half of the probe is load-bearing: the IPv4 bind alone succeeds on this port."""
        with held_listener(family=socket.AF_INET6) as sock:
            port = sock.getsockname()[1]
            with socket.socket() as ipv4:
                ipv4.bind(("0.0.0.0", port))
            with self.assertRaises(OSError) as caught:
                guard._assert_port_available(port)
            self.assertEqual(caught.exception.errno, errno.EADDRINUSE)


class PlatformAllocationTest(unittest.TestCase):
    """`allocated_port` may only hand back a platform-assigned port, and must fail closed."""

    def allocate(self, environment: dict[str, str], api_port: int):
        """Run the allocation against a hermetic environment, so host PORT variables cannot leak."""
        with patch.dict(os.environ, environment, clear=True):
            return guard.allocated_port(api_port)

    def test_lowest_numeric_slot_wins_over_lexicographic_order(self):
        """PORT2 is selected before PORT10, which a string sort would reverse."""
        low, high = platform_port(), platform_port()
        self.assertEqual(self.allocate({"PORT10": str(high), "PORT2": str(low)}, 30000),
                         {"port": low, "source": "head:PORT2",
                          "contract": guard.RAY_PORT_CONTRACT})

    def test_api_worker_and_fixed_ports_are_stepped_over(self):
        """Allocations the contract excludes are skipped, and the API port is never reused."""
        api_port, usable = platform_port(), platform_port()
        allocation = self.allocate({"PORT0": str(api_port), "PORT1": "10001", "PORT2": "15000",
                                    "PORT3": "8265", "PORT4": "52365", "PORT5": str(usable)},
                                   api_port)
        self.assertEqual(allocation["port"], usable)
        self.assertEqual(allocation["source"], "head:PORT5")

    def test_a_busy_allocation_steps_to_the_next_slot_and_leaves_the_listener_alone(self):
        """An occupied platform port is skipped without scanning or disturbing its listener."""
        with held_listener() as sock:
            busy = sock.getsockname()[1]
            usable = platform_port()
            allocation = self.allocate({"PORT0": str(busy), "PORT1": str(usable)}, 30000)
            self.assertEqual(allocation, {"port": usable, "source": "head:PORT1",
                                          "contract": guard.RAY_PORT_CONTRACT})
            with socket.create_connection(("127.0.0.1", busy), timeout=5):
                pass

    def test_a_non_address_bind_failure_is_not_swallowed(self):
        """Only EADDRINUSE means "try the next slot"; any other OSError must surface."""
        denied = OSError(errno.EACCES, "permission denied")
        with patch.object(guard, "_assert_port_available", side_effect=denied):
            with self.assertRaises(OSError) as caught:
                self.allocate({"PORT0": str(platform_port())}, 30000)
        self.assertEqual(caught.exception.errno, errno.EACCES)

    def test_no_platform_allocation_is_an_error_rather_than_a_guess(self):
        """Names that merely start with PORT are not allocations, and no allocation is fatal."""
        for environment in ({}, {"PORT": "20001", "PORTX": "20002", "PORT_1": "20003",
                                 "PORTABLE": "20004"}):
            with self.subTest(environment=environment):
                with self.assertRaisesRegex(RuntimeError, "platform head PORT"):
                    self.allocate(environment, 30000)

    def test_a_malformed_allocation_fails_closed_even_next_to_a_usable_one(self):
        """A platform allocation that is not a plain decimal port rejects the whole selection."""
        usable = str(platform_port())
        for value in ("", "junk", "80", "1023", "65536", "+1234", " 1234", "0x10",
                      # Fullwidth digits U+FF11..U+FF15: isdecimal() accepts them, a port must not.
                      "\uff11\uff12\uff13\uff14\uff15"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(RuntimeError, "Invalid platform allocation"):
                    self.allocate({"PORT0": usable, "PORT1": value}, 30000)

    def test_exhausted_allocations_report_the_contract_instead_of_scanning(self):
        """When nothing allocated is usable the error names the contract and the reserved range."""
        with held_listener() as sock:
            for environment in ({"PORT0": str(sock.getsockname()[1])}, {"PORT0": "15000"}):
                with self.subTest(environment=environment):
                    with self.assertRaisesRegex(RuntimeError, "No available platform-assigned"):
                        self.allocate(environment, 30000)

    def test_the_evidence_frame_carries_the_fields_the_deployer_gates_on(self):
        """`patch_eval` accepts a head allocation only with a PORT slot and the frozen contract."""
        api_port = 30000
        allocation = self.allocate({"PORT7": str(platform_port(api_port))}, api_port)
        slot = allocation["source"].removeprefix("head:PORT")
        self.assertEqual(slot, "7")
        self.assertTrue(slot.isascii() and slot.isdecimal())
        self.assertEqual(allocation["contract"], guard.RAY_PORT_CONTRACT)
        self.assertTrue(guard.compatible_ray_port(allocation["port"], api_port))


class AddressContractTest(unittest.TestCase):
    """Only an explicit, concrete IPv4 peer may be handed to Ray."""

    def test_accepted_addresses_are_normalized(self):
        """A zero-padded port is normalized, so the same GCS is never described two ways."""
        for address, expected in (("127.0.0.1:12345", "127.0.0.1:12345"),
                                  ("10.0.0.5:00080", "10.0.0.5:80"),
                                  ("192.168.1.2:1", "192.168.1.2:1"),
                                  ("172.16.0.1:65535", "172.16.0.1:65535")):
            with self.subTest(address=address):
                self.assertEqual(guard.validate_ray_address(address), expected)

    def test_implicit_and_non_ipv4_targets_are_rejected(self):
        """Auto-discovery forms, hostnames, URIs, IPv6, and out-of-range ports never reach Ray."""
        for address in ("local", "auto", "", "127.0.0.1", ":12345", "localhost:12345",
                        "ray://127.0.0.1:12345", "[::1]:12345", "::1:12345",
                        "127.000.000.001:12345", "127.0.0.1:0", "127.0.0.1:65536",
                        "127.0.0.1:-1", "127.0.0.1:12a45",
                        # Fullwidth digits U+FF11..U+FF15: int() accepts them, a port must not.
                        "127.0.0.1:\uff11\uff12\uff13\uff14\uff15"):
            with self.subTest(address=address):
                with self.assertRaisesRegex(ValueError, "explicit IPv4:port"):
                    guard.validate_ray_address(address)

    def test_wildcard_and_multicast_peers_are_rejected_as_non_concrete(self):
        """A bind-any or multicast address is syntactically fine but is not a reachable peer."""
        for address in ("0.0.0.0:12345", "224.0.0.1:12345", "239.255.255.250:1900"):
            with self.subTest(address=address):
                with self.assertRaisesRegex(ValueError, "concrete IPv4 peer"):
                    guard.validate_ray_address(address)


class RayProcessTableTest(unittest.TestCase):
    """The `/proc` scan and the flag reader behind every membership verdict."""

    def setUp(self):
        """A Ray cluster already running on this host would be indistinguishable from a double."""
        if list(guard._ray_processes()):
            self.skipTest("a Ray process is already running on this host")

    def test_only_ray_programs_are_collected_from_a_real_proc_scan(self):
        """The real scan walks `/proc`, skips non-numeric entries, and matches on program name."""
        with ray_process("/opt/ray/raylet", "--node_id=owned") as raylet, \
                ray_process("gcs_server", f"--gcs_server_port={platform_port()}") as gcs, \
                ray_process("python", "--node_id=unrelated") as other:
            collected = dict(guard._ray_processes())
        self.assertEqual(set(collected), {str(raylet.pid), str(gcs.pid)})
        self.assertNotIn(str(other.pid), collected)
        self.assertEqual(collected[str(raylet.pid)][0], "/opt/ray/raylet")
        self.assertIn("--node_id=owned", collected[str(raylet.pid)])

    def test_a_process_that_exits_during_the_scan_is_skipped(self):
        """A PID that disappears between listing and reading is not a scan failure."""
        with patch.object(Path, "iterdir", return_value=iter([Path(f"/proc/{reaped_pid()}")])):
            self.assertEqual(list(guard._ray_processes()), [])

    def test_flags_are_read_in_both_separator_and_naming_forms(self):
        """Ray writes hyphens and underscores, inline values and separate words; all are read."""
        argv = ["raylet", "--gcs-address=1.2.3.4:5", "--node_id", "n-1",
                "-python_worker_command=/usr/bin/python3 worker.py"]
        self.assertEqual(guard._flag(argv, "gcs_address"), "1.2.3.4:5")
        self.assertEqual(guard._flag(argv, "node_id"), "n-1")
        self.assertEqual(guard._flag(argv, "python_worker_command"),
                         "/usr/bin/python3 worker.py")

    def test_a_missing_or_valueless_flag_fails_instead_of_guessing(self):
        """Exact names only: a near-miss or a trailing flag must not produce a value."""
        for name in ("node_ids", "gcs", "gcs_server_port"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(RuntimeError, f"missing explicit {name}"):
                    guard._flag(["raylet", "--node_id=n-1"], name)
        with self.assertRaises(IndexError):
            guard._flag(["raylet", "--node_id"], "node_id")


class ListenerOwnershipTest(unittest.TestCase):
    """Listener ownership is read from this process' own sockets, not from a stub."""

    def test_this_process_is_recognized_as_the_owner_of_its_listener(self):
        """A listener held by the inspected PID is owned; an unowned port is not yet started."""
        with held_listener() as sock:
            port = sock.getsockname()[1]
            self.assertIs(guard._owns_listener(str(os.getpid()), port), True)
            self.assertIs(guard._owns_listener(None, port), False)
        self.assertIsNone(guard._owns_listener(str(os.getpid()), port))

    def test_a_listener_whose_claimed_owner_is_gone_is_foreign_not_pending(self):
        """A reaped owner cannot excuse an active listener: the port belongs to someone else."""
        with held_listener() as sock:
            self.assertIs(guard._owns_listener(reaped_pid(), sock.getsockname()[1]), False)

    def test_a_silent_port_is_startup_not_ready(self):
        """No listener at all is the one state the deployer is allowed to keep waiting on."""
        self.assertIsNone(guard._owns_listener(None, platform_port()))


class ControllerLaunchContractTest(unittest.TestCase):
    """The launch cross-check accepts only this trial's wrapper process."""

    def setUp(self):
        """Each check gets its own deploy directory, engine repository, and launch configuration."""
        self.fixture = LaunchFixture(self)

    def test_the_production_wrapper_process_is_accepted_and_left_running(self):
        """The real `serve_controller` wrapper counts as running, and the check sends no signal."""
        with self.fixture.launched() as child:
            self.assertIs(guard._controller_launch_running(0), True)
            self.assertIsNone(child.poll())

    def test_a_zero_rc_while_alive_reports_a_finished_launch(self):
        """An explicit rc=0 ends the wait even though the wrapper has not been reaped yet."""
        with self.fixture.launched():
            self.fixture.rc_path().write_text("0\n")
            self.assertIs(guard._controller_launch_running(0), False)

    def test_a_non_zero_rc_fails_before_any_process_inspection(self):
        """A failed launch is fatal even if a PID file was never written."""
        self.fixture.rc_path(1).write_text("3\n")
        with self.assertRaisesRegex(RuntimeError, "Controller launch exited: rank=1, rc=3"):
            guard._controller_launch_running(1)

    def test_a_missing_or_impossible_pid_file_is_rejected(self):
        """Without a usable PID there is no evidence to cross-check, so the probe fails."""
        with self.assertRaisesRegex(RuntimeError, "PID missing: rank=0"):
            guard._controller_launch_running(0)
        for pid in ("0", "-1"):
            with self.subTest(pid=pid):
                self.fixture.record_pid(pid)
                with self.assertRaisesRegex(RuntimeError, "Invalid controller launch PID"):
                    guard._controller_launch_running(0)

    def test_an_untrusted_engine_repository_is_rejected(self):
        """A relative repository or a missing launch.sh cannot describe a trusted launch."""
        with self.fixture.launched():
            for engine_repo in ("engine", str(self.fixture.deploy / "absent")):
                with self.subTest(engine_repo=engine_repo):
                    self.fixture.write_config(engine_repo)
                    with self.assertRaisesRegex(RuntimeError, "launch source missing or invalid"):
                        guard._controller_launch_running(0)

    def test_a_foreign_command_working_directory_or_session_is_rejected(self):
        """Command text, working directory, and session leadership are all part of the identity."""
        cases = {
            "command": {"command": "sleep 30"},
            "cwd": {"cwd": self.fixture.deploy},
            "session": {"session": False},
        }
        for name, options in cases.items():
            with self.subTest(difference=name):
                with self.fixture.launched(**options):
                    with self.assertRaisesRegex(RuntimeError, "Foreign controller launch PID"):
                        guard._controller_launch_running(0)

    def test_a_reaped_launch_is_read_from_its_recorded_exit_status(self):
        """Once the wrapper is gone, rc=0 means finished and a missing rc means it was killed."""
        pid = reaped_pid()
        self.fixture.record_pid(pid)
        with self.assertRaisesRegex(RuntimeError, f"Controller launch exited: rank=0, pid={pid}"):
            guard._controller_launch_running(0)
        self.fixture.rc_path().write_text("0\n")
        self.assertIs(guard._controller_launch_running(0), False)

    def test_a_zombie_launch_is_read_from_its_recorded_exit_status(self):
        """A not-yet-reaped wrapper is never "still running": only its rc file decides."""
        # The PID is reported only once the kernel shows the child as reaped-pending, so the
        # check below cannot race a child that has not finished exiting yet.
        maker = ("import os, time\n"
                 "from pathlib import Path\n"
                 "pid = os.fork()\n"
                 "if pid == 0:\n"
                 "    os._exit(0)\n"
                 "stat = Path(f'/proc/{pid}/stat')\n"
                 "deadline = time.monotonic() + 10\n"
                 "while time.monotonic() < deadline:\n"
                 "    if stat.read_text().rsplit(')', 1)[1].split()[0] == 'Z':\n"
                 "        break\n"
                 "    time.sleep(0.01)\n"
                 "print(pid, flush=True)\n"
                 "time.sleep(300)\n")
        with subprocess.Popen([sys.executable, "-u", "-c", maker], stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True) as parent:
            try:
                if not select.select([parent.stdout], [], [], 10)[0]:
                    raise AssertionError("zombie double never reported its child")
                zombie = parent.stdout.readline().strip()
                self.fixture.record_pid(zombie)
                with self.assertRaisesRegex(RuntimeError, f"pid={zombie}, state=Z"):
                    guard._controller_launch_running(0)
                self.fixture.rc_path().write_text("0\n")
                self.assertIs(guard._controller_launch_running(0), False)
            finally:
                kill_tree(parent.pid)
                parent.wait(timeout=10)


class LocalMemberEvidenceTest(unittest.TestCase):
    """A pod reports ready only with its own Raylet, and the head also with its own GCS listener."""

    def setUp(self):
        """A Ray cluster already running on this host would be indistinguishable from a double."""
        if list(guard._ray_processes()):
            self.skipTest("a Ray process is already running on this host")
        self.fixture = LaunchFixture(self)

    def raylet_flags(self, address: str, *, node_id: str = "owned-node",
                     python: str | None = None) -> tuple[str, ...]:
        """Build the Raylet argv flags the probe reads, defaulting to this interpreter."""
        worker = f"{python or sys.executable} worker.py"
        return (f"--gcs_address={address}", f"--node_id={node_id}",
                f"--python_worker_command={worker}")

    def test_a_worker_pod_reports_its_own_raylet(self):
        """The ready verdict carries the NodeID and the interpreter the Raylet actually exposes."""
        address = f"127.0.0.1:{platform_port()}"
        with patch.object(guard, "_controller_launch_running", return_value=True), \
                ray_process("raylet", *self.raylet_flags(address)):
            self.assertEqual(guard.local_member(address, 1),
                             {"ready": True, "node_id": "owned-node", "python": sys.executable})

    def test_a_head_pod_requires_a_gcs_process_that_owns_the_selected_port(self):
        """Head readiness needs the GCS process, its listener, and the Raylet pointing at it."""
        port = platform_port()
        address = f"127.0.0.1:{port}"
        with patch.object(guard, "_controller_launch_running", return_value=True), \
                ray_process("gcs_server", f"--gcs_server_port={port}"), \
                ray_process("raylet", *self.raylet_flags(address)):
            self.assertEqual(guard.local_member(address, 0)["node_id"], "owned-node")

    def test_a_second_raylet_in_the_pod_is_rejected(self):
        """Two Raylets mean a foreign node shares the pod, which no retry may absorb."""
        address = f"127.0.0.1:{platform_port()}"
        with patch.object(guard, "_controller_launch_running", return_value=True), \
                ray_process("raylet", *self.raylet_flags(address)), \
                ray_process("raylet", *self.raylet_flags(address, node_id="second-node")):
            with self.assertRaisesRegex(RuntimeError, "exactly one Raylet"):
                guard.local_member(address, 1)

    def test_a_raylet_without_a_real_interpreter_is_rejected(self):
        """The worker command must name an actual executable, not a PATH lookup or a stale path."""
        address = f"127.0.0.1:{platform_port()}"
        for python in ("python3", str(self.fixture.deploy / "absent-python")):
            with self.subTest(python=python):
                with patch.object(guard, "_controller_launch_running", return_value=True), \
                        ray_process("raylet", *self.raylet_flags(address, python=python)):
                    with self.assertRaisesRegex(RuntimeError, "actual Python executable"):
                        guard.local_member(address, 1)

    def test_a_clean_launch_exit_without_ray_evidence_is_a_failure(self):
        """Once the launch reports rc=0, a missing Raylet is a failed deployment, not startup."""
        address = f"127.0.0.1:{platform_port()}"
        with self.fixture.launched(rank=1):
            self.fixture.rc_path(1).write_text("0\n")
            with self.assertRaisesRegex(RuntimeError, "rc=0 without verified Ray node: rank=1"):
                guard.local_member(address, 1)

    def test_startup_not_ready_is_still_allowed_while_the_launch_runs(self):
        """With the wrapper alive and no Ray process yet, the head pod may keep waiting."""
        address = f"127.0.0.1:{platform_port()}"
        with self.fixture.launched():
            self.assertEqual(guard.local_member(address, 0),
                             {"ready": False, "reason": "gcs_process_missing"})


class MembershipVerdictTest(unittest.TestCase):
    """Cluster membership is complete, exclusive, and matched to the trusted GPU topology."""

    def node(self, node_id: str, *, alive: bool = True, gpus: float = 8) -> dict:
        """Build one `ray.nodes()` entry as the cluster query returns it."""
        return {"NodeID": node_id, "Alive": alive, "Resources": {"GPU": gpus}}

    def test_full_membership_is_accepted_and_partial_membership_keeps_waiting(self):
        """Only the complete expected set returns True; a missing pod is not yet a failure."""
        expected = ["head", "worker"]
        self.assertIs(guard.validate_membership(expected, [self.node("head")], 8), False)
        self.assertIs(guard.validate_membership(expected, [], 8), False)
        self.assertIs(guard.validate_membership(
            expected, [self.node("head"), self.node("worker")], 8), True)

    def test_duplicate_expected_node_ids_are_rejected(self):
        """Two pods reporting one NodeID would let a single node satisfy the whole topology."""
        with self.assertRaisesRegex(RuntimeError, "same Ray NodeID"):
            guard.validate_membership(["head", "head"], [self.node("head")], 8)

    def test_foreign_or_duplicated_live_nodes_are_rejected(self):
        """A node outside the expected set, or a repeated one, fails without retrying."""
        for nodes in ([self.node("head"), self.node("intruder")],
                      [self.node("head"), self.node("head")]):
            with self.subTest(nodes=[node["NodeID"] for node in nodes]):
                with self.assertRaisesRegex(RuntimeError, "Foreign or duplicate Ray nodes"):
                    guard.validate_membership(["head", "worker"], nodes, 8)

    def test_a_gpu_count_that_differs_from_the_trusted_topology_is_rejected(self):
        """Every live node must expose exactly the per-node GPU count the task declares."""
        for node in (self.node("head", gpus=4), self.node("head", gpus=16),
                     {"NodeID": "head", "Alive": True, "Resources": {}}):
            with self.subTest(resources=node["Resources"]):
                with self.assertRaisesRegex(RuntimeError, "GPU allocation differs"):
                    guard.validate_membership(["head", "worker"], [node, self.node("worker")], 8)

    def test_dead_nodes_are_ignored_by_every_rule(self):
        """A pod that already left cannot block membership or contribute a foreign NodeID."""
        nodes = [self.node("head"), self.node("worker"),
                 self.node("intruder", alive=False, gpus=1), self.node("head", alive=False)]
        self.assertIs(guard.validate_membership(["head", "worker"], nodes, 8), True)


class CommandLineDispatchTest(unittest.TestCase):
    """The CLI prints exactly one evidence frame per operation, or fails with a non-zero exit."""

    def run_main(self, *argv: str, environment: dict[str, str] | None = None, clear: bool = False):
        """Dispatch the probe's entry point in-process and return its parsed evidence frame."""
        stream = io.StringIO()
        with patch.object(sys, "argv", ["ray_isolation.py", *argv]), \
                patch.dict(os.environ, environment or {}, clear=clear), \
                contextlib.redirect_stdout(stream):
            guard.main()
        lines = stream.getvalue().splitlines()
        self.assertEqual(len(lines), 1, stream.getvalue())
        return json.loads(lines[0].removeprefix("HARBOR_RAY_ISOLATION="))

    def test_allocate_prints_the_platform_allocation(self):
        """The allocate operation reports the selected port, its slot, and the frozen contract."""
        port = platform_port(30000)
        result = self.run_main("allocate", "30000",
                               environment={"PORT3": str(port)}, clear=True)
        self.assertEqual(result, {"port": port, "source": "head:PORT3",
                                  "contract": guard.RAY_PORT_CONTRACT})

    def test_member_reads_the_rank_from_the_environment(self):
        """The member operation inspects the rank the serve environment exports, not argv."""
        if list(guard._ray_processes()):
            self.skipTest("a Ray process is already running on this host")
        address = f"127.0.0.1:{platform_port()}"
        flags = (f"--gcs_address={address}", "--node_id=owned-node",
                 f"--python_worker_command={sys.executable} worker.py")
        with patch.object(guard, "_controller_launch_running", return_value=True), \
                ray_process("raylet", *flags):
            result = self.run_main("member", address, environment={"HARBOR_SERVE_RANK": "1"})
        self.assertEqual(result["node_id"], "owned-node")

    def test_cluster_queries_the_validated_address_and_always_shuts_down(self):
        """Ray is reached only through the validated address, and the session is always closed."""
        calls = []
        stub = SimpleNamespace(
            init=lambda **kwargs: calls.append(("init", kwargs, os.environ["RAY_ADDRESS"])),
            nodes=lambda: [{"NodeID": "head", "Alive": True, "Resources": {"GPU": 8}}],
            shutdown=lambda: calls.append(("shutdown",)),
        )
        with patch.dict(sys.modules, {"ray": stub}):
            result = self.run_main("cluster", "127.0.0.1:00012345",
                                   environment={"RAY_ADDRESS": "local"})
        self.assertEqual(result["nodes"][0]["NodeID"], "head")
        self.assertEqual(calls[0][1], {"address": "127.0.0.1:12345", "logging_level": "ERROR",
                                       "log_to_driver": False})
        self.assertEqual(calls[0][2], "127.0.0.1:12345")
        self.assertEqual(calls[-1], ("shutdown",))

    def test_a_failed_cluster_query_still_shuts_down_the_session(self):
        """A query error must not leave a driver attached to the cluster under measurement."""
        calls = []

        def nodes():
            """Fail the way an unreachable or rejecting GCS does."""
            raise RuntimeError("gcs unreachable")

        stub = SimpleNamespace(init=lambda **kwargs: None, nodes=nodes,
                               shutdown=lambda: calls.append("shutdown"))
        with patch.dict(sys.modules, {"ray": stub}), \
                patch.object(sys, "argv", ["ray_isolation.py", "cluster", "127.0.0.1:12345"]), \
                patch.dict(os.environ, {}):
            with self.assertRaisesRegex(RuntimeError, "gcs unreachable"):
                guard.main()
        self.assertEqual(calls, ["shutdown"])

    def test_an_unknown_operation_or_argument_count_is_rejected(self):
        """The probe runs one of three named operations with exactly one target."""
        for argv in (("restart", "127.0.0.1:12345"), ("shutdown", "127.0.0.1:12345")):
            with self.subTest(argv=argv):
                with self.assertRaisesRegex(ValueError, "Unknown isolation operation"):
                    self.run_main(*argv)
        for argv in (("member",), ("member", "127.0.0.1:12345", "extra")):
            with self.subTest(argv=argv):
                with self.assertRaises(ValueError):
                    self.run_main(*argv)

    def test_the_real_subprocess_prints_a_frame_the_deployer_can_parse(self):
        """Run as a command, the probe emits one line the Ray probe in `patch_eval` accepts."""
        port = platform_port(30000)
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith("PORT")} | {"PORT0": str(port)}
        with subprocess.Popen([sys.executable, str(PROBE), "allocate", "30000"], env=environment,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as child:
            stdout, stderr = child.communicate(timeout=30)
        self.assertEqual(child.returncode, 0, stderr)
        frames = [line.removeprefix("HARBOR_RAY_ISOLATION=") for line in stdout.splitlines()
                  if line.startswith("HARBOR_RAY_ISOLATION=")]
        self.assertEqual(len(frames), 1, stdout)
        self.assertEqual(json.loads(frames[0]), {"port": port, "source": "head:PORT0",
                                                 "contract": guard.RAY_PORT_CONTRACT})


if __name__ == "__main__":
    unittest.main()
