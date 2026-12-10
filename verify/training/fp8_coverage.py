"""Validate per-rank, per-step FP8 linear coverage receipts against a trusted run binding.

Callers supply the reference module list, step count, and per-run nonce rather than inferring
requirements from candidate receipts. Returns failure reasons; an empty list proves receipt
compliance only and does not replace the quality gate or GRM.
Example: validate_fp8_coverage(receipts, expected=binding, modules=names, steps=116, ranks=8)
"""
from collections.abc import Mapping, Sequence
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tarfile


SCHEMA = "train-fp8-coverage/1"
ROLES = ("forward", "input_gradient", "weight_gradient")
BINDING_KEYS = ("nonce", "patch_sha256", "candidate_config_sha256", "audit_sha256", "recipe")
RECIPE_CLASSES = {"delayed": "DelayedScaling", "tensorwise": "Float8CurrentScaling"}
RECIPE_SETTINGS = {
    "delayed": {"fp8_dpa": False, "fp8_mha": False, "backward_override": None,
                "margin": 0, "amax_history_len": 1024, "amax_compute_algo": "max",
                "reduce_amax": True, "scaling_factor_compute_algo": None},
    "tensorwise": {"fp8_dpa": False, "fp8_mha": False, "backward_override": None,
                   "use_power_2_scales": False, "fprop_split_accumulator": False,
                   "dgrad_split_accumulator": True, "wgrad_split_accumulator": True},
}


def load_module_inventory(tests_dir, config):
    policy = config.get("fp8_coverage")
    if not isinstance(policy, dict) or set(policy) != {"modules_asset", "modules_sha256"}:
        raise ValueError("FP8 requires a trusted module inventory")
    name = policy["modules_asset"]
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".json"):
        raise ValueError("FP8 module inventory must be a tests JSON filename")
    path = Path(tests_dir) / name
    if path.is_symlink() or not path.is_file():
        raise ValueError("FP8 module inventory must be a regular trusted file")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != policy["modules_sha256"]:
        raise ValueError("FP8 module inventory hash mismatch")
    inventory = json.loads(raw)
    if (inventory.get("schema") != "train-fp8-modules/1"
            or inventory.get("model_config_sha256") != config["model_config_sha256"]):
        raise ValueError("FP8 module inventory model identity mismatch")
    modules = inventory.get("modules")
    if (not isinstance(modules, list) or not modules
            or any(not isinstance(name, str) or not name for name in modules)
            or len(set(modules)) != len(modules)):
        raise ValueError("FP8 module inventory is empty or malformed")
    return tuple(modules)


def read_coverage_archive(path, *, ranks):
    """Stream-read compressed receipts without extracting candidate paths, bounding member count and size."""
    receipts = []
    total = 0
    names = set()
    with tarfile.open(path, mode="r|gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name).as_posix()
            if name == "." and member.isdir():
                continue
            if (not member.isfile() or not re.fullmatch(r"rank-[0-9]+\.jsonl", name)
                    or name in names or len(names) >= ranks):
                raise ValueError("Invalid FP8 receipt archive member")
            names.add(name)
            total += member.size
            if member.size > 32 * 1024 * 1024 or total > ranks * 32 * 1024 * 1024:
                raise ValueError("FP8 receipt archive exceeds size limit")
            with archive.extractfile(member) as stream:
                rows = [json.loads(line) for line in stream]
            if not rows or not isinstance(rows[0], dict) or rows[0].get("kind") != "header":
                raise ValueError("FP8 receipt header missing")
            if any(not isinstance(row, dict) or row.get("kind") != "step" for row in rows[1:]):
                raise ValueError("FP8 receipt contains an invalid step record")
            receipt = rows[0]
            if name != f"rank-{receipt.get('rank')}.jsonl":
                raise ValueError("FP8 receipt filename/rank mismatch")
            receipt["steps"] = rows[1:]
            receipts.append(receipt)
    return receipts


def validate_fp8_coverage(receipts, *, expected, modules, steps, ranks):
    if (not isinstance(expected, Mapping) or set(expected) != set(BINDING_KEYS)
            or any(not isinstance(expected[key], str) or not expected[key] for key in BINDING_KEYS)
            or expected["recipe"] not in RECIPE_CLASSES):
        raise ValueError("Invalid trusted FP8 coverage binding")
    if any(type(value) is not int or value <= 0 for value in (steps, ranks)):
        raise ValueError("FP8 coverage requires positive step/rank counts")
    if (not isinstance(modules, Sequence) or isinstance(modules, str) or not modules
            or any(not isinstance(name, str) or not name for name in modules)
            or len(set(modules)) != len(modules)):
        raise ValueError("FP8 coverage requires a unique trusted module inventory")
    module_set = set(modules)
    failures = []
    if not isinstance(receipts, list) or len(receipts) != ranks:
        return ["FP8 coverage rank receipt count mismatch"]
    seen_ranks = set()
    for receipt in receipts:
        if not isinstance(receipt, Mapping):
            failures.append("FP8 coverage receipt is not an object")
            continue
        rank = receipt.get("rank")
        if type(rank) is not int or rank not in range(ranks) or rank in seen_ranks:
            failures.append("FP8 coverage rank is invalid or duplicated")
            continue
        seen_ranks.add(rank)
        prefix = f"FP8 rank {rank}"
        if receipt.get("schema") != SCHEMA:
            failures.append(f"{prefix}: schema mismatch")
        for key, value in expected.items():
            if receipt.get(key) != value:
                failures.append(f"{prefix}: {key} mismatch")
        actual_modules = receipt.get("modules")
        if (not isinstance(actual_modules, list) or len(actual_modules) != len(modules)
                or any(not isinstance(name, str) for name in actual_modules)
                or set(actual_modules) != module_set):
            failures.append(f"{prefix}: module inventory mismatch")
        records = receipt.get("steps")
        if not isinstance(records, list) or len(records) != steps:
            failures.append(f"{prefix}: incomplete step coverage")
            continue
        seen_steps = set()
        for record in records:
            if not isinstance(record, Mapping):
                failures.append(f"{prefix}: step record is not an object")
                continue
            step = record.get("step")
            if type(step) is not int or step not in range(steps) or step in seen_steps:
                failures.append(f"{prefix}: invalid or duplicated step")
                continue
            seen_steps.add(step)
            label = f"{prefix}/step {step}"
            expected_recipe = {"family": expected["recipe"], "format": "HYBRID",
                               "settings": RECIPE_SETTINGS[expected["recipe"]]}
            if json.dumps(record.get("recipes"), sort_keys=True) != json.dumps([expected_recipe], sort_keys=True):
                failures.append(f"{label}: observed recipe mismatch")
            if record.get("frozen_parameters") != []:
                failures.append(f"{label}: missing trainability evidence or frozen parameters")
            calls = record.get("gemms")
            if not isinstance(calls, list):
                failures.append(f"{label}: missing GEMM observations")
                continue
            counts = {}
            for call in calls:
                if not isinstance(call, Mapping):
                    failures.append(f"{label}: GEMM record is not an object")
                    continue
                module, role, count = call.get("module"), call.get("role"), call.get("count")
                if (not isinstance(module, str) or module not in module_set
                        or not isinstance(role, str) or role not in ROLES
                        or type(count) is not int or count <= 0):
                    failures.append(f"{label}: invalid GEMM module/role/count")
                    continue
                key = module, role
                if key in counts:
                    failures.append(f"{label}/{module}/{role}: duplicate GEMM observation")
                counts[key] = count
                expected_b = "DType.kFloat8E4M3" if role == "forward" else "DType.kFloat8E5M2"
                if call.get("a_dtype") != "DType.kFloat8E4M3" or call.get("b_dtype") != expected_b:
                    failures.append(f"{label}/{module}/{role}: actual operands are not hybrid FP8")
            for module in modules:
                if any((module, role) not in counts for role in ROLES):
                    failures.append(f"{label}/{module}: incomplete forward/backward coverage")
                elif (counts[module, "input_gradient"] != counts[module, "weight_gradient"]
                      or counts[module, "forward"] < counts[module, "input_gradient"]):
                    failures.append(f"{label}/{module}: inconsistent forward/backward counts")
    return failures
