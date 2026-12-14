"""Compare FP8 and BF16 SFT recordings across the full admission window (loss, MTP, grad norm).

Args: FP8 recording directory and BF16 recording directory.
Example: python3 scripts/calibration/compare_sft_precision.py jobs/fp8-baseline jobs/bf16-baseline
Writes bf16-quality-comparison.json in the FP8 directory requiring <2% loss/MTP and <15%
grad-norm relative error; exits non-zero on failure without admitting or modifying task assets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from verify.resources import payload_module
from verify.training.fp8_coverage import ROLES, load_module_inventory, read_coverage_archive, validate_fp8_coverage

protocol = payload_module("train_curve_protocol.py")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_run(run: Path, precision: str, *, frozen_path: Path | None = None):
    config = protocol.read_json(run / "gate-verifier-config.json")
    identity, schedule = protocol.validate_config(config, admitted=False)
    if identity.precision != precision or identity.auxiliary_losses == "disabled":
        raise ValueError(f"{precision}: incorrect precision or missing MTP identity")
    summary = protocol.read_json(run / "run-summary.json")
    signal_path = run / "record/curve-signals.json"
    frozen_path = frozen_path or run / "record/curve-frozen.json"
    frozen = protocol.Frozen.model_validate(protocol.read_json(frozen_path))
    if frozen.identity != identity or frozen.schedule != schedule:
        raise ValueError(f"{precision}: frozen input identity differs from the actual configuration")
    signals = protocol.validate_signals(protocol.read_json(signal_path), frozen, digest(frozen_path))
    if (summary["status"] != "CAPTURED" or summary["signals_sha256"] != digest(signal_path)
            or summary["patch_sha256"] != signals.patch_sha256):
        raise ValueError(f"{precision}: successful run receipt does not bind the signals")
    if signals.candidate_config_sha256 != protocol.candidate_config_fingerprint(config):
        raise ValueError(f"{precision}: measured configuration identity differs")
    task_paths = list((run / "task").glob("*/tests"))
    if len(task_paths) != 1:
        raise ValueError("Expected exactly one frozen task snapshot")
    modules = load_module_inventory(task_paths[0], config)
    audit_dir = run / "gate-fp8-audit"
    audit_config = protocol.read_json(audit_dir / "config.json")
    expected_recipe = identity.fp8.recipe if precision == "fp8" else "bf16"
    if audit_config["recipe"] != expected_recipe:
        raise ValueError(f"{precision}: observer recipe differs from the declared precision")
    ranks, steps = audit_config["ranks"], audit_config["steps"]
    if ranks != config["serve_node_count"] * config["serve_gpus_per_node"] or steps != len(signals.steps):
        raise ValueError(f"{precision}: observer topology or step count differs")
    if audit_config["patch_sha256"] != signals.patch_sha256 or audit_config["candidate_config_sha256"] != signals.candidate_config_sha256:
        raise ValueError(f"{precision}: observer is bound to another candidate")
    rows = read_coverage_archive(audit_dir / "receipts.tar.gz", ranks=ranks)
    binding = {key: audit_config[key] for key in
               ("nonce", "patch_sha256", "candidate_config_sha256", "audit_sha256", "recipe")}
    if precision == "fp8":
        failures = validate_fp8_coverage(rows, expected=binding, modules=modules, steps=steps, ranks=ranks)
        if failures:
            raise ValueError(f"FP8 actual-operand coverage failed: {failures[:10]}")
    else:
        if len(rows) != ranks or {row["rank"] for row in rows} != set(range(ranks)):
            raise ValueError("BF16 observer rank set differs")
        for row in rows:
            if any(row[key] != value for key, value in binding.items()) or set(row["modules"]) != set(modules):
                raise ValueError("BF16 observer binding or module inventory differs")
            if len(row["steps"]) != steps or {step["step"] for step in row["steps"]} != set(range(steps)):
                raise ValueError("BF16 observer step set differs")
            for step in row["steps"]:
                expected = {(name, role) for name in modules for role in ROLES}
                actual = {(call["module"], call["role"]) for call in step["gemms"]}
                if step["frozen_parameters"] or actual != expected:
                    raise ValueError("BF16 run froze parameters or omitted linear training operations")
                if any(call["a_dtype"] != "torch.bfloat16" or call["b_dtype"] != "torch.bfloat16"
                       or type(call["count"]) is not int or call["count"] <= 0 for call in step["gemms"]):
                    raise ValueError("BF16 run did not execute BF16 training operands")
    mtp = {}
    for row in rows:
        for step in row["steps"]:
            values = step["auxiliary_metrics"]["mtp_microbatch_losses"]
            if not values or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in values):
                raise ValueError(f"Invalid {precision} MTP observations")
            key = row["rank"], step["step"]
            if key in mtp:
                raise ValueError("Duplicate MTP rank/step")
            mtp[key] = values
    if set(mtp) != {(rank, step) for rank in range(ranks) for step in range(steps)}:
        raise ValueError("Missing MTP rank/step")
    evidence = {str(path.relative_to(run)): digest(path) for path in (
        signal_path, run / "run-summary.json", run / "gate-verifier-config.json",
        audit_dir / "config.json", audit_dir / "receipts.tar.gz")}
    evidence["record/curve-frozen.json"] = digest(frozen_path)
    return {"config": config, "identity": identity, "signals": signals,
            "mtp": mtp, "ranks": ranks, "modules": modules, "evidence_sha256": evidence,
            "audit_sha256": audit_config["audit_sha256"]}


def metric_result(actual: float, reference: float, threshold: float) -> dict:
    if not math.isfinite(actual) or not math.isfinite(reference) or reference <= 0:
        raise ValueError("Invalid quality measurement")
    relative = abs(actual - reference) / reference
    return {"fp8": actual, "bf16": reference, "relative_error": relative,
            "threshold": threshold, "passed": relative < threshold}


def compare(fp8_run: Path, bf16_run: Path) -> dict:
    fp8, bf16 = load_run(fp8_run, "fp8"), load_run(bf16_run, "bf16")
    if fp8["ranks"] != bf16["ranks"] or set(fp8["modules"]) != set(bf16["modules"]):
        raise ValueError("Precision controls use different topologies or linear modules")
    if fp8["audit_sha256"] != bf16["audit_sha256"]:
        raise ValueError("Precision controls use different observers")
    identities, workloads = [], []
    for run in (fp8, bf16):
        identity = run["identity"].model_dump()
        for key in ("precision", "fp8", "attention_mode", "source_sha256", "workload_sha256"):
            identity.pop(key, None)
        identities.append(identity)
        workload = dict(run["config"]["workload"])
        workload.pop("precision", None)
        workload.pop("fp8", None)
        workloads.append(workload)
    if identities[0] != identities[1] or workloads[0] != workloads[1]:
        raise ValueError("Precision controls differ in model initialization, optimizer, MTP or workload")
    for key in ("dataset", "model_path", "serve_node_count", "serve_gpus_per_node"):
        if fp8["config"][key] != bf16["config"][key]:
            raise ValueError(f"Precision controls changed {key}")
    comparison = []
    for actual, reference in zip(fp8["signals"].steps, bf16["signals"].steps, strict=True):
        for key in protocol.StepInput.model_fields:
            if getattr(actual, key) != getattr(reference, key):
                raise ValueError(f"Input mismatch: step {actual.step}/{key}")
        row = {"step": actual.step,
               "loss": metric_result(actual.loss, reference.loss, .02),
               "global_grad_norm": metric_result(actual.global_grad_norm, reference.global_grad_norm, .15)}
        losses = {"fp8": [], "bf16": []}
        counts = []
        for rank in range(fp8["ranks"]):
            a, b = fp8["mtp"][rank, actual.step], bf16["mtp"][rank, actual.step]
            if len(a) != len(b):
                raise ValueError(f"Different MTP microbatch schedules: {rank}/{actual.step}")
            counts.append(len(a))
            losses["fp8"].extend(a)
            losses["bf16"].extend(b)
        a, b = (math.fsum(losses[name]) / len(losses[name]) for name in ("fp8", "bf16"))
        row["mtp_loss"] = {**metric_result(a, b, .02), "microbatches_per_rank": counts}
        comparison.append(row)
    metrics = ("loss", "global_grad_norm", "mtp_loss")
    return {"schema": "precision-quality-comparison/1", "formal_admission": False,
            "all_observed_within_tolerance": all(row[key]["passed"] for row in comparison for key in metrics),
            "steps": comparison,
            "max_relative_errors": {key: max(row[key]["relative_error"] for row in comparison) for key in metrics},
            "evidence_sha256": {"fp8": fp8["evidence_sha256"], "bf16": bf16["evidence_sha256"]}}


def main(argv=None) -> int:
    """Publish the comparison of one recorded pair and report whether it stayed within tolerance.

    The status is returned rather than raised, so the decision this entry point makes - a comparison
    that was published but failed its tolerances exits non-zero - is one a caller can drive and read.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fp8", type=Path)
    parser.add_argument("bf16", type=Path)
    args = parser.parse_args(argv)
    report = compare(args.fp8, args.bf16)
    (args.fp8 / "bf16-quality-comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key not in {"steps", "evidence_sha256"}}, indent=2))
    return 0 if report["all_observed_within_tolerance"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
