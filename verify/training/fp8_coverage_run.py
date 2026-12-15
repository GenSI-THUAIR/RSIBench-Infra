"""Prepare the trusted FP8 observer and collect per-rank receipts for an isolated training branch.

No CLI entrypoint; created by TrainVerifier before candidate launch and collected after the driver finishes.
Per-run nonce binding prevents stale receipt reuse and complements GRM code review.
"""
import hashlib
import json
import secrets
import shlex
import tarfile

from verify.resources import payload_file
from verify.training.fp8_coverage import read_coverage_archive, validate_fp8_coverage
# The gate branch counts its steps out of the gate policy block, named by the constant every curve
# protocol binds it to rather than spelled again here. Only the name is wanted, so it is imported by
# package path rather than off the protocol this run is handed: a contract pinning any curve version
# reaches this file through the same gate profile, and the PPO protocols name the block through the
# base module instead of rebinding it.
from verify.training.rl.rl_curve_protocol import POLICY_BLOCK

REMOTE_AUDIT = "/logs/verifier/fp8-audit"


class FP8CoverageRun:
    def __init__(self, payload, profile, directory, patch_sha256, protocol, modules):
        self.modules = modules
        if profile.nodes != 1:
            raise ValueError("FP8 coverage currently requires a single training node")
        self.ranks = profile.nodes * profile.gpus_per_node
        self.steps = (payload[POLICY_BLOCK]["schedule"]["batch_count"] if profile.name == "gate"
                      else payload["workload"]["warmup_steps"] + payload["workload"]["timed_steps"])
        self.directory = directory / f"{profile.name}-fp8-audit"
        self.directory.mkdir(parents=True, exist_ok=False)
        self.source = payload_file("fp8_module_audit.py")
        if payload.get("launch_env", {}).get("HARBOR_FP8_AUDIT_CONFIG") != f"{REMOTE_AUDIT}/config.json":
            raise ValueError("FP8 launch must declare the trusted observer config path")
        self.binding = {"nonce": secrets.token_hex(32), "patch_sha256": patch_sha256,
                        "candidate_config_sha256": protocol.candidate_config_fingerprint(payload),
                        "audit_sha256": hashlib.sha256(self.source.read_bytes()).hexdigest(),
                        "recipe": payload["workload"]["fp8"]["recipe"]}
        self.remote = REMOTE_AUDIT
        self.config = self.directory / "config.json"
        self.config.write_text(json.dumps({**self.binding, "steps": self.steps, "ranks": self.ranks}) + "\n")

    async def prepare(self, environment):
        result = await environment.exec(
            f"mkdir -p {shlex.quote(self.remote)}/fp8-coverage", cwd="/tmp", timeout_sec=60)
        if result.return_code != 0:
            raise RuntimeError(result.stderr or result.stdout)
        await environment.upload_file(self.source, f"{self.remote}/fp8_module_audit.py")
        await environment.upload_file(self.config, f"{self.remote}/config.json")

    async def collect(self, environment):
        receipts = []
        failures = []
        result = await environment.exec(
            f"tar -czf {self.remote}/receipts.tar.gz -C {self.remote}/fp8-coverage .",
            cwd="/tmp", timeout_sec=120)
        if result.return_code != 0:
            raise RuntimeError(result.stderr or result.stdout)
        archive = self.directory / "receipts.tar.gz"
        await environment.download_file(f"{self.remote}/receipts.tar.gz", archive)
        try:
            receipts.extend(read_coverage_archive(archive, ranks=self.ranks))
        except (ValueError, tarfile.TarError, EOFError) as exc:
            failures.append(f"FP8 receipt archive invalid: {exc}")
        failures.extend(validate_fp8_coverage(receipts, expected=self.binding, modules=self.modules,
                                               steps=self.steps, ranks=self.ranks))
        (self.directory / "result.json").write_text(json.dumps({"binding": self.binding,
                "steps": self.steps, "ranks": self.ranks, "failures": failures}, indent=2) + "\n")
        return failures
