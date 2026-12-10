#!/usr/bin/env python3
"""Bind raw measurements to the compiled verifier config as a reproducible receipt.

Numeric JSON types are preserved; nothing is uploaded and no historical receipt is overwritten.

Arguments: the verifier-config.json produced by schemas.build, the directory holding the 12
<run_id>/measurement.json files, and a brand-new output directory.
Example: python tasks/infer-wan2p2ti2v-5b/prepare/package_calibration.py \
  tasks/infer-wan2p2ti2v-5b/tests/verifier-config.json /path/to/calibration-inputs .agents/workdir/new-receipt
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

# Like the other prepare scripts, reuse the shared trusted video_eval instead of copying the scoring code.
from video_eval import VIDEO_NEGATIVE_FAMILIES, _json_sha256, _quality_checks

RUNS = ("baseline-1", "baseline-2", "baseline-3", "known-good", "static-repeat",
        "frame-padding", "downscale-upscale", "reduced-steps", "cfg-disabled",
        "prompt-ignored", "seed-ignored", "prerecorded-replay")


def package(config_path: Path, measurements: Path, output: Path) -> dict:
    """Take the compiled config and the raw measurements; verify protocol, hashes, and verdicts, then write the 13-file receipt."""
    benchmark = json.loads(config_path.read_text())["video_benchmark"]
    # No jq or similar tool is involved, so values such as 5.0 and 1.0 keep their raw JSON type and feed the same production canonical hash.
    protocol = _json_sha256({key: value for key, value in benchmark.items() if key != "calibration"})
    common = {key: benchmark[key] for key in (
        "identity", "request", "warmup", "case_ids", "warmup_num_inference_steps", "endpoint_path", "timeout_sec"
    )}
    common["media_contract"] = {key: value for key, value in benchmark["quality"].items()
                                if key.startswith("expected_") or key in ("duration_tolerance_sec", "timestamp_tolerance_sec")}
    ready = []
    for run_id in RUNS:
        original = json.loads((measurements / run_id / "measurement.json").read_text())
        family = "baseline" if run_id.startswith("baseline-") else run_id
        if original["run_id"] != run_id or original["family"] != family:
            raise ValueError(f"run or family does not match the frozen mapping: {run_id}")
        prior = original["measurement_protocol"]
        if _json_sha256(prior) != original["measurement_protocol_sha256"]:
            raise ValueError(f"raw measurement protocol hash mismatch: {run_id}")
        if prior != common or original["reference_manifest_sha256"] != benchmark["reference_manifest_sha256"]:
            raise ValueError(f"a historical measurement cannot bind a different workload, software, or reference: {run_id}")
        if [case["id"] for case in original["cases"]] != benchmark["case_ids"]:
            raise ValueError(f"incomplete cases or wrong case order: {run_id}")
        perf = original["performance"]
        if perf["completed"] != len(benchmark["case_ids"]) or perf["request_success_rate"] != 1:
            raise ValueError(f"a partial workset cannot be admitted: {run_id}")
        passed = all(case["contract"]["passed"] is True and all(_quality_checks(case["video"], benchmark["quality"]).values())
                     for case in original["cases"])
        if family in ("baseline", "known-good"):
            if not passed:
                raise ValueError(f"raw positive control did not pass: {run_id}")
        elif family not in VIDEO_NEGATIVE_FAMILIES or passed:
            raise ValueError(f"negative control was not rejected by the real metrics: {run_id}")
        report = {**original, "protocol_sha256": protocol}
        ready.append((run_id, family, (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()))
    output.mkdir(parents=True, exist_ok=False)
    runs = []
    for run_id, family, payload in ready:
        report_path = output / run_id / "report.json"
        report_path.parent.mkdir()
        report_path.write_bytes(payload)
        runs.append({"run_id": run_id, "family": family, "report": f"{run_id}/report.json",
                     "sha256": hashlib.sha256(payload).hexdigest()})
    receipt = {"schema": "video-calibration/1", "protocol_sha256": protocol, "runs": runs}
    destination = output / "calibration.json"
    destination.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    identity = {"protocol_sha256": protocol, "receipt_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(), "reports": len(runs)}
    print(json.dumps(identity), flush=True)
    return identity


def main() -> None:
    """Accept exactly three path arguments; missing data or an existing destination fails immediately."""
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    package(*(Path(value).resolve() for value in sys.argv[1:]))


if __name__ == "__main__":
    main()
