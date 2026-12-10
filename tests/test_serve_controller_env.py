"""Verify that the trusted head port of the controller reaches every Ray worker.

Arguments: none. Imitates the isolated environment of a Ray actor (which does not inherit the
driver env) while really running ServiceRunner, Popen, and a temporary launch.sh; Git, sudo, and
Ray scheduling are stubs, so no platform is reached, no model starts, and no compiled task
artifact is read or written.
Example: python3 -B tests/test_serve_controller_env.py -v
"""

from verify.resources import payload_file
import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from test_serve_controller_oracle import load_module


class ControllerEnvironmentTest(unittest.TestCase):
    """Validate the port, head IP, and rank through the output of a real child shell instead of only inspecting command strings."""

    def setUp(self) -> None:
        """Build an isolated source tree and Ray worker environment; every subprocess is registered and cleaned up by process group."""
        temp = tempfile.TemporaryDirectory(prefix="controller-env-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        (self.repo / "launch.sh").write_text(
            '#!/bin/bash\nset -eu\n'
            'printf "%s\\n" "${HARBOR_SERVICE_PORT:?HARBOR_SERVICE_PORT was not injected}" '
            '"$RAY_IP" "$HARBOR_SERVE_RANK" "$PORT0" > "$HARBOR_CAPTURE"\n'
            'exec sleep 30\n'
        )
        self.oracle = self.root / "oracle.sh"
        self.oracle.write_text("#!/bin/bash\ntrue\n")
        self.module = load_module()
        self.runner_class = self.module.ServiceRunner
        self.runners = []
        self.addCleanup(self._stop_runners)
        self.metadata = {
            "patch_sha256": hashlib.sha256(b"").hexdigest(),
            "base_commit": "fixture-commit",
            "baseline_tree": "fixture-tree",
        }
        self.enterContext(patch.object(self.module, "WORKDIR", self.root / "work"))
        # Only the external preparation steps are stubbed; _launch, Popen, and the launch wrapper really run.
        self.prepares = self.enterContext(patch.object(
            self.module.subprocess, "run",
            return_value=subprocess.CompletedProcess([], 0),
        ))
        self.enterContext(patch.object(
            self.module.subprocess, "check_output", return_value="fixture-commit\n"
        ))
        self.enterContext(patch.object(
            self.module, "worktree_tree", return_value="fixture-tree"
        ))
        self.enterContext(patch.object(
            self.module, "wait_for_ray_gcs", return_value="[fd00::1]:15000"
        ))
        owner = self

        class FakeRemoteRunner:
            def options(self, **options):
                """Record the Ray actor options; the environment is loaded only from runtime_env."""
                self.actor_options = options
                return self

            def remote(self, rank, repo):
                """Build a worker with a missing or stale port, without copying the driver environment."""
                runner = owner._new_runner(rank, repo)
                worker_env = owner._worker_env(rank)
                if rank % 2:
                    worker_env["HARBOR_SERVICE_PORT"] = "65000"
                worker_env.update(
                    self.actor_options.get("runtime_env", {}).get("env_vars", {})
                )

                def invoke(*args, **kwargs):
                    """Run the real apply_and_start and child shell inside the worker environment."""
                    with patch.dict(os.environ, worker_env, clear=True):
                        return runner.apply_and_start(*args, **kwargs)

                return SimpleNamespace(apply_and_start=SimpleNamespace(remote=invoke))

        nodes = [
            {"NodeID": f"node-{rank}", "Alive": True,
             "NodeManagerAddress": f"fd00::{rank + 1}",
             "Resources": {"head": 1} if rank == 0 else {"worker": 1}}
            for rank in (2, 0, 3, 1)
        ]
        self.ray_init = Mock()
        fake_ray = SimpleNamespace(
            remote=lambda **kwargs: lambda cls: FakeRemoteRunner(),
            init=self.ray_init, nodes=lambda: nodes, get=lambda results: results,
        )
        self.enterContext(patch.dict(sys.modules, {
            "ray": fake_ray,
            "ray.util": SimpleNamespace(),
            "ray.util.scheduling_strategies": SimpleNamespace(
                NodeAffinitySchedulingStrategy=lambda **kwargs: kwargs
            ),
        }))

    def _new_runner(self, rank, repo):
        """Create and register a real runner so that started subprocesses are reclaimed even when the test fails."""
        runner = self.runner_class(rank, repo)
        self.runners.append(runner)
        return runner

    def _worker_env(self, rank):
        """Every worker has its own PORT0, stale head IP, and stale rank, none of which may be used to guess the port."""
        return {
            "PATH": os.defpath, "PORT0": str(41000 + rank),
            "RAY_IP": "fd00::dead", "HARBOR_SERVE_RANK": "99",
            "HARBOR_CAPTURE": str(self.root / f"capture-{rank}"),
        }

    def _stop_runners(self) -> None:
        """Stop only the process groups registered by this test and close their log handles."""
        for runner in self.runners:
            runner.stop()
            if runner.log_file is not None:
                runner.log_file.close()
        self.runners.clear()

    def _assert_captures(self, count, port) -> None:
        """Read the real shell output and verify that every rank uses the same trusted service port."""
        for rank in range(count):
            self.assertEqual(
                (self.root / f"capture-{rank}").read_text().splitlines(),
                [port, "fd00::1", str(rank), str(41000 + rank)],
            )

    def test_multinode_patch_and_oracle_use_trusted_head_port(self) -> None:
        """Four workers (including rank 0) start from a missing or stale environment; both the patch and the oracle must succeed."""
        for oracle in (False, True):
            with self.subTest(oracle=oracle), patch.dict(os.environ, {
                "PATH": os.defpath, "RAY_IP": "fd00::1",
                "HARBOR_SERVICE_PORT": "23456", "HARBOR_DIST_PORT": "23457",
                "PORT0": "12000",
            }, clear=True):
                try:
                    self.module.run_multi_node(
                        b"", {} if oracle else self.metadata, str(self.repo), 4, 16,
                        oracle_script=str(self.oracle) if oracle else "",
                    )
                    self._assert_captures(4, "23456")
                finally:
                    self._stop_runners()

    def test_multinode_oci_layer_ships_helper_to_every_worker(self) -> None:
        """Ray multi-node in OCI mode: a worker has no /logs/verifier upload, so the applier source
        ships with the actor arguments and is written on every node."""
        import gzip
        import json

        layer = gzip.compress(b"layer-bytes")
        metadata = {
            "layer_sha256": "sha256:" + hashlib.sha256(layer).hexdigest(),
            "diff_id": "sha256:" + hashlib.sha256(b"layer-bytes").hexdigest(),
            "base_commit": "fixture-commit", "baseline_tree": "fixture-tree",
        }
        real_helper = payload_file('oci_layer.py')
        helper_calls = []

        def check_output(argv, **kwargs):
            if "rev-parse" in argv:
                return "fixture-commit\n"
            helper_calls.append(argv)
            return json.dumps({"layer_sha256": metadata["layer_sha256"], "diff_id": metadata["diff_id"]})

        with patch.dict(os.environ, {
            "PATH": os.defpath, "RAY_IP": "fd00::1",
            "HARBOR_SERVICE_PORT": "23456", "HARBOR_DIST_PORT": "23457",
            "PORT0": "12000",
        }, clear=True), patch.object(self.module, "OCI_LAYER_SCRIPT", str(real_helper)), patch.object(
            self.module, "OCI_LAYER_TMP", self.root / "submit_oci.tar.gz",
        ), patch.object(self.module.subprocess, "check_output", side_effect=check_output):
            try:
                self.module.run_multi_node(layer, metadata, str(self.repo), 4, 16)
                self._assert_captures(4, "23456")
            finally:
                self._stop_runners()
        local_helper = self.root / "work/oci_layer.py"
        self.assertEqual(local_helper.read_text(), real_helper.read_text())
        self.assertEqual(len(helper_calls), 4)
        for argv in helper_calls:
            self.assertEqual(argv[:4], ["sudo", "-n", sys.executable, str(local_helper)])
        for rank in range(4):
            self.assertTrue((self.root / f"work/oci-layer-rank-{rank}.json").is_file())
        self.assertFalse(any("apply" in call.args[0] for call in self.prepares.call_args_list))

    def test_missing_head_port_fails_before_ray_even_with_port0(self) -> None:
        """A missing or empty trusted port rejects the deployment instead of falling back to PORT0 or 8000."""
        for oracle in (False, True):
            for port in (None, ""):
                env = {"RAY_IP": "fd00::1", "PORT0": "12000", "HARBOR_DIST_PORT": "23457"}
                if port is not None:
                    env["HARBOR_SERVICE_PORT"] = port
                with self.subTest(oracle=oracle, port=port), patch.dict(
                    os.environ, env, clear=True
                ), patch.object(self.module, "wait_for_ray_gcs", side_effect=AssertionError(
                    "Ray must not be contacted when the trusted port is missing"
                )):
                    with self.assertRaisesRegex(RuntimeError, "HARBOR_SERVICE_PORT"):
                        self.module.run_multi_node(
                            b"", {} if oracle else self.metadata, str(self.repo), 4, 16,
                            oracle_script=str(self.oracle) if oracle else "",
                        )
        self.ray_init.assert_not_called()
        self.assertEqual(self.runners, [])

    def test_missing_dist_port_fails_before_ray(self) -> None:
        """A missing HARBOR_DIST_PORT rejects the multi-node deployment instead of falling back to 5000."""
        with patch.dict(os.environ, {
            "RAY_IP": "fd00::1", "PORT0": "12000", "HARBOR_SERVICE_PORT": "23456",
        }, clear=True), patch.object(self.module, "wait_for_ray_gcs", side_effect=AssertionError(
            "Ray must not be contacted when the distributed port is missing"
        )):
            with self.assertRaisesRegex(RuntimeError, "HARBOR_DIST_PORT"):
                self.module.run_multi_node(b"", self.metadata, str(self.repo), 4, 16)
        self.ray_init.assert_not_called()
        self.assertEqual(self.runners, [])

    def test_single_node_patch_and_oracle_keep_inherited_port(self) -> None:
        """A single node still uses the service port injected by this process, without Ray and without rewriting it to PORT0."""
        for oracle in (False, True):
            env = self._worker_env(0)
            env.update(HARBOR_SERVICE_PORT="34567", RAY_IP="fd00::1")
            with self.subTest(oracle=oracle), patch.dict(os.environ, env, clear=True), \
                    patch.object(self.module, "ServiceRunner", self._new_runner):
                try:
                    self.module.run_single_node(
                        b"", {} if oracle else self.metadata, str(self.repo),
                        oracle_script=str(self.oracle) if oracle else "",
                    )
                    self._assert_captures(1, "34567")
                finally:
                    self._stop_runners()
        self.ray_init.assert_not_called()


if __name__ == "__main__":
    unittest.main()
