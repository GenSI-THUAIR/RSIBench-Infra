"""Explicit train-curve/1 SFT curve recorder writing fresh, unadmitted reference artifacts.

Args: verified clean endpoint, new output_dir, standalone gate-profile config copy, and
--patch-sha256 (verified canonical OCI layer SHA256).
  Without --frozen: builds batch_size x N Datums from frozen data, writes curve-frozen.json,
    and replays them to write curve-reference.json (admission=unadmitted) and curve-signals.json.
  With --frozen <path>: replays an existing frozen file (for known_good or negative controls)
    and writes curve-signals.json.
  With --control no_update|wrong_lr: overrides only request LR to 0 or 10x.
Example:
  python3 scripts/calibration/train_record_curve.py http://server:8000 /logs/record config.json --patch-sha256 <sha>
Never modifies task.yaml or publishes admission thresholds or rewards.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if (HERE / "train_curve_driver.py").is_file():
    # Clean driver receives a flat, hash-checked payload without the host repository.
    sys.path.insert(0, str(HERE))
else:
    sys.path.insert(0, str(HERE.parent.parent))
    from verify.resources import payload_dir

    sys.path.insert(0, str(payload_dir()))

from rl_curve_transport import curve_service
from sft_train_driver import write_json
from train_curve_driver import run_curve, training_client_for
from train_curve_protocol import (
    Frozen,
    Reference,
    read_json,
    validate_config,
)

CONTROL_LEARNING_RATE = {"no_update": lambda lr: 0.0, "wrong_lr": lambda lr: lr * 10.0}


def frozen_from_datum(datum_id: str, datum: Any) -> dict[str, Any]:
    """Convert a Tinker Datum into a train-curve/1 FrozenDatum dict of token-level inputs."""
    from sft_train_driver import datum_payload

    inputs = datum.loss_fn_inputs
    payload = {
        "id": datum_id,
        **datum_payload(datum),
    }
    if "advantages" in inputs:
        payload["logprobs"] = [float(value) for value in inputs["logprobs"].data]
        payload["advantages"] = [float(value) for value in inputs["advantages"].data]
    return payload


def capture_sft(endpoint: str, config: Mapping[str, Any], service: Any, output: Path):
    """Build SFT frozen batches in dataset order using the trusted cookbook renderer."""
    del output  # SFT capture emits no extra side logs
    from sft_train_driver import SFTDriver, load_records, sha256_file, start_index

    identity, schedule = validate_config(config, admitted=False)
    dataset = config["dataset"]
    path = Path(str(dataset["path"]))
    actual = sha256_file(path)
    if actual != str(dataset["sha256"]):
        raise ValueError(f"dataset SHA256 mismatch: {actual}")
    total = schedule.batch_count * schedule.datums_per_batch
    # Resolve the window through the same rule the trusted driver replays it with: a start index
    # it would refuse must never be coerced into a frozen asset here, because the recorded
    # reference is compared against datum digests of whatever window was frozen.
    start = start_index(dataset)
    records = load_records(path)[start : start + total]
    if len(records) != total:
        raise ValueError("Frozen SFT dataset does not have enough records for curve schedule")
    # The window is settled before the training client exists, so a dataset that cannot be frozen
    # is named without occupying the endpoint that was reserved for the recording.
    driver = SFTDriver(endpoint, config, service_client=service)
    datums = driver.build_datums(records)
    driver.validate_datums(datums)
    size = schedule.datums_per_batch
    batches = [
        [frozen_from_datum(f"batch-{index}/datum-{offset}", datum) for offset, datum in enumerate(datums[index * size : (index + 1) * size])]
        for index in range(schedule.batch_count)
    ]
    return driver.training_client, identity, schedule, batches


def main(argv: Sequence[str] | None = None) -> None:
    """Record into a brand-new output directory; generated references stay unadmitted."""
    parser = argparse.ArgumentParser(description="Explicit train-curve/1 record; never admits or publishes")
    parser.add_argument("endpoint")
    parser.add_argument("output_dir")
    parser.add_argument("config_path")
    parser.add_argument("--patch-sha256", required=True)
    parser.add_argument("--frozen", help="Replay an existing curve-frozen.json; default captures a new one")
    parser.add_argument("--control", choices=sorted(CONTROL_LEARNING_RATE), help="Negative control overriding request LR only")
    args = parser.parse_args(argv)
    config = read_json(Path(args.config_path))
    identity, _ = validate_config(config, admitted=False)
    if identity.training_kind != "sft":
        parser.error("This recorder only supports SFT tasks")
    if not re.fullmatch(r"[0-9a-f]{64}", args.patch_sha256):
        parser.error("--patch-sha256 must be the verified canonical layer SHA256")
    if args.control and not args.frozen:
        # Refuse here rather than after the directory exists: an aborted control run that leaves an
        # empty output directory behind makes the corrected invocation fail on a brand-new path.
        parser.error("Negative controls must replay an existing --frozen asset")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("TINKER_API_KEY", str(config.get("api_key", "tml-harbor-dummy")))
    import tinker

    learning_rate = None
    if args.control:
        learning_rate = CONTROL_LEARNING_RATE[args.control](float(config["workload"]["adam"]["learning_rate"]))
    with curve_service(args.endpoint) as service:
        if args.frozen:
            frozen_path = Path(args.frozen)
            frozen = Frozen.model_validate(read_json(frozen_path))
            client = training_client_for(service, config)
        else:
            client, identity, schedule, batches = capture_sft(args.endpoint, config, service, output)
            frozen = Frozen.model_validate({
                "schema": "train-curve-frozen/1", "identity": identity.model_dump(),
                "schedule": schedule.model_dump(), "batches": batches,
            })
            frozen_path = write_json(output, "curve-frozen.json", frozen.model_dump())
        sha = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
        signals = run_curve(client, tinker, config, frozen, sha, args.patch_sha256, learning_rate)
        write_json(output, "curve-signals.json", signals)
        if not args.frozen:
            reference = Reference.model_validate({"schema": "train-curve-reference/1", "admission": "unadmitted", "signals": signals})
            write_json(output, "curve-reference.json", reference.model_dump())


if __name__ == "__main__":
    main()
