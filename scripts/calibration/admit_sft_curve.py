"""Recompute FP8 SFT reference and independent control receipts, writing new reference assets.

Args: task directory, run manifest JSON, and a fresh asset output directory.
Example: python3 scripts/calibration/admit_sft_curve.py tasks/train-mimo-7b-sft-fp8 runs.json assets/new-curve
The manifest contains calibration_id, mount_prefix, bf16_control, and run lists for baseline
(at least two independent runs), known_good, no_update, wrong_lr, and no_mtp.
Admission checks only the FP8 reference and task gate_policy; BF16 cross-precision diffs are
saved as diagnostics without gating admission, and source tasks are never modified in place.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from schemas.build import _materialize, emit_verifier_config, load_yaml
from scripts.calibration.compare_sft_precision import compare, digest, load_run, protocol
from verify.training.rl_gate import evaluate_curve

GROUPS = {"baseline": "PASS", "known_good": "PASS", "no_update": "FAIL",
          "wrong_lr": "FAIL", "no_mtp": "FAIL"}


def asset(path: Path, prefix: str) -> dict:
    return {"path": f"{prefix.rstrip('/')}/{path.name}", "sha256": digest(path), "bytes": path.stat().st_size}


def admit(task: Path, manifest_path: Path, destination: Path) -> dict:
    config = json.loads(emit_verifier_config(_materialize(load_yaml(task / "task.yaml"))))
    identity, schedule = protocol.validate_config(config, admitted=False)
    if identity.precision != "fp8" or identity.auxiliary_losses == "disabled":
        raise ValueError("This admission tool requires FP8 MTP SFT")
    manifest = protocol.read_json(manifest_path)
    if set(manifest) != {*GROUPS, "calibration_id", "mount_prefix", "bf16_control"}:
        raise ValueError("Calibration manifest fields differ from the documented contract")
    if not isinstance(manifest["mount_prefix"], str) or not manifest["mount_prefix"].startswith("/"):
        raise ValueError("Asset mount prefix must be absolute")
    groups = {}
    for name in GROUPS:
        values = manifest[name]
        if not isinstance(values, list) or len(values) < (2 if name == "baseline" else 1):
            raise ValueError(f"Missing independent {name} runs")
        if any(not isinstance(value, str) or not value for value in values):
            raise ValueError(f"Invalid {name} run path")
        groups[name] = [(manifest_path.parent / value).resolve() for value in values]
    paths = [path for entries in groups.values() for path in entries]
    if len(set(paths)) != len(paths):
        raise ValueError("A run cannot be reused as an independent control")
    anchor = groups["baseline"][0]
    bf16_diagnostic = compare(anchor, (manifest_path.parent / manifest["bf16_control"]).resolve())
    frozen_path = anchor / "record/curve-frozen.json"
    frozen = protocol.Frozen.model_validate(protocol.read_json(frozen_path))
    if frozen.identity != identity or frozen.schedule != schedule:
        raise ValueError("Reference inputs were recorded with a different task identity or schedule")
    reference_path = anchor / "record/curve-reference.json"
    reference = protocol.Reference.model_validate(protocol.read_json(reference_path))
    frozen_sha = digest(frozen_path)
    protocol.validate_signals(reference.signals.model_dump(), frozen, frozen_sha)
    if reference.signals != load_run(anchor, "fp8")["signals"]:
        raise ValueError("Reference differs from the anchor run's actual measurements")
    policy = copy.deepcopy(config[protocol.POLICY_BLOCK])
    policy["assets"] = {"frozen": {"path": str(frozen_path), "sha256": frozen_sha, "bytes": frozen_path.stat().st_size}}
    receipts, run_jobs, verdicts = {}, {}, {}
    modes = {"baseline": {"baseline", "replay"}, "known_good": {"known_good", "replay"},
             "no_update": {"no_update"}, "wrong_lr": {"wrong_lr"}, "no_mtp": {"replay"}}
    for label, runs in groups.items():
        receipts[label], run_jobs[label], verdicts[label] = [], [], []
        for run in runs:
            observed = load_run(run, "fp8", frozen_path=frozen_path)
            if observed["identity"] != identity:
                raise ValueError(f"{label}: configuration identity differs from the canonical task")
            signals = observed["signals"]
            summary = protocol.read_json(run / "run-summary.json")
            if summary["mode"] not in modes[label]:
                raise ValueError(f"{label}: run mode does not match the requested control")
            if label in {"known_good", "no_mtp"} and signals.patch_sha256 == reference.signals.patch_sha256:
                raise ValueError(f"{label}: requires a genuinely different candidate artifact")
            result = evaluate_curve(signals.model_dump(), reference, frozen, policy, protocol)
            if result["status"] != GROUPS[label]:
                raise ValueError(f"{label}: expected {GROUPS[label]}, observed {result['status']}; {result['evidence']}")
            signal_sha = digest(run / "record/curve-signals.json")
            receipts[label].append(signal_sha)
            run_jobs[label].append({"driver_job_id": summary["jobs"]["driver"],
                                    "train_job_id": summary["jobs"]["gate-train"],
                                    "signals_sha256": signal_sha,
                                    "run_summary_sha256": digest(run / "run-summary.json")})
            verdicts[label].append({"status": result["status"], "evidence": result["evidence"],
                                    "evidence_sha256": observed["evidence_sha256"]})
    calibration = protocol.Calibration.model_validate({
        "schema": "train-curve-calibration/1", "status": "admitted",
        "calibration_id": manifest["calibration_id"], "identity_sha256": frozen.identity_sha256,
        "frozen_sha256": frozen_sha, "reference_sha256": digest(reference_path),
        "policy_sha256": protocol.policy_fingerprint(policy), "run_jobs": run_jobs,
        **{name + "_runs": values for name, values in receipts.items()},
    })
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(frozen_path, destination / "frozen.json")
    shutil.copyfile(reference_path, destination / "reference.json")
    (destination / "calibration.json").write_text(json.dumps(calibration.model_dump(), indent=2) + "\n")
    assets = {name: asset(destination / f"{name}.json", manifest["mount_prefix"])
              for name in ("frozen", "reference", "calibration")}
    admitted = copy.deepcopy(config)
    admitted[protocol.POLICY_BLOCK].update(
        {"admission": {"status": "admitted", "calibration_id": manifest["calibration_id"]},
         "reference": assets["reference"]["path"], "assets": assets})
    admitted["gate"]["frozen_trajectories"] = assets["frozen"]["path"]
    protocol.load_curve_assets(admitted, {name: destination / f"{name}.json" for name in assets})
    (destination / "verdicts.json").write_text(json.dumps({
        "bf16_diagnostic": bf16_diagnostic, "controls": verdicts,
    }, indent=2) + "\n")
    updates = {protocol.POLICY_BLOCK: {key: admitted[protocol.POLICY_BLOCK][key]
                                       for key in ("admission", "reference", "assets")},
               "gate": {"frozen_trajectories": assets["frozen"]["path"]}}
    (destination / "task-updates.json").write_text(json.dumps(updates, indent=2) + "\n")
    return updates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(admit(args.task, args.manifest, args.destination), indent=2))


if __name__ == "__main__":
    main()
