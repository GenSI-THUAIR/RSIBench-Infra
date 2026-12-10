"""Verify FP8 coverage rejection rules for fallback, warmup-only FP8, missing layers/ranks, and stale receipts."""
import copy
import asyncio
import hashlib
import io
import json
import tarfile
import shlex
import shutil
import subprocess
from dataclasses import dataclass, replace
import sys
from types import SimpleNamespace

import pytest

from verify.training.fp8_coverage import (
    RECIPE_SETTINGS, SCHEMA, load_module_inventory, read_coverage_archive, validate_fp8_coverage,
)
from verify.training.fp8_coverage_run import FP8CoverageRun, REMOTE_AUDIT
from verify.training.fp8_module_audit import describe_recipe


BINDING = {"nonce": "this-run", "patch_sha256": "a" * 64,
           "candidate_config_sha256": "b" * 64, "audit_sha256": "c" * 64,
           "recipe": "delayed"}
MODULES = ["trunk.linear", "mtp.linear"]


def recipe(name):
    return {"family": name, "format": "HYBRID", "settings": copy.deepcopy(RECIPE_SETTINGS[name])}


def receipts():
    result = []
    for rank in range(2):
        steps = []
        for step in range(3):
            calls = [{"module": module, "role": role,
                      "a_dtype": "DType.kFloat8E4M3",
                      "b_dtype": "DType.kFloat8E4M3" if role == "forward" else "DType.kFloat8E5M2",
                      "count": 2 if role == "forward" else 1}
                     for module in MODULES for role in ("forward", "input_gradient", "weight_gradient")]
            steps.append({"step": step, "recipes": [recipe("delayed")], "gemms": calls,
                          "frozen_parameters": []})
        result.append({"schema": SCHEMA, **BINDING, "rank": rank,
                       "modules": list(MODULES), "steps": steps})
    return result


def validate(rows, **kwargs):
    return validate_fp8_coverage(rows, expected=BINDING, modules=MODULES, steps=3, ranks=2, **kwargs)


def test_complete_coverage_allows_checkpoint_recomputation():
    assert validate(receipts()) == []


@pytest.mark.parametrize("mode", ["bf16", "timed_bf16", "missing_mtp", "missing_wgrad",
                                  "duplicate_rank", "duplicate_step", "short_run", "wrong_recipe"])
def test_incomplete_or_wrong_precision_rejected(mode):
    rows = receipts()
    if mode in {"bf16", "timed_bf16"}:
        for row in rows:
            for step in row["steps"]:
                if mode == "bf16" or step["step"] >= 1:
                    for call in step["gemms"]:
                        call["a_dtype"] = call["b_dtype"] = "torch.bfloat16"
    elif mode == "missing_mtp":
        rows[0]["steps"][1]["gemms"] = rows[0]["steps"][1]["gemms"][:3]
    elif mode == "missing_wgrad":
        rows[0]["steps"][1]["gemms"].pop()
    elif mode == "duplicate_rank":
        rows[1]["rank"] = 0
    elif mode == "duplicate_step":
        rows[0]["steps"][1]["step"] = 0
    elif mode == "short_run":
        rows[0]["steps"].pop()
    elif mode == "wrong_recipe":
        rows[0]["steps"][1]["recipes"] = [recipe("tensorwise")]
    assert validate(rows)


@pytest.mark.parametrize("key", list(BINDING))
def test_receipts_bound_to_current_run(key):
    rows = receipts()
    rows[0][key] = "stale"
    assert validate(rows)


@pytest.mark.parametrize("bad_count", [0, -1, True, 1.5, "1"])
def test_invalid_counts_rejected(bad_count):
    rows = receipts()
    rows[0]["steps"][0]["gemms"][0]["count"] = bad_count
    assert validate(rows)


@pytest.mark.parametrize("bad", [None, {}, [None], [None, None]])
def test_malformed_receipts_rejected(bad):
    assert validate(bad)


def test_tensorwise_has_distinct_runtime_recipe_binding():
    rows = receipts()
    binding = {**BINDING, "recipe": "tensorwise"}
    for row in rows:
        row.update(binding)
        for step in row["steps"]:
            step["recipes"] = [recipe("tensorwise")]
    assert not validate_fp8_coverage(rows, expected=binding, modules=MODULES, steps=3, ranks=2)
    assert validate(rows)


@pytest.fixture
def current_recipe(monkeypatch):
    @dataclass(frozen=True)
    class QParams:
        power_2_scale: bool = False
        amax_epsilon: float = 0.0
        random_hadamard_transform: bool = False
        stochastic_rounding: bool = False
        fp4_2d_quantization: bool = False

    class CurrentScaling:
        fp8_format = SimpleNamespace(name="HYBRID")
        fp8_dpa = fp8_mha = use_power_2_scales = False
        backward_override = None
        fp8_quant_fwd_inp = fp8_quant_fwd_weight = fp8_quant_bwd_grad = QParams()
        fp8_gemm_fprop = SimpleNamespace(use_split_accumulator=False)
        fp8_gemm_dgrad = fp8_gemm_wgrad = SimpleNamespace(use_split_accumulator=True)

    monkeypatch.setitem(sys.modules, "transformer_engine.common.recipe", SimpleNamespace(
        QParams=QParams, Float8CurrentScaling=CurrentScaling, DelayedScaling=type("DelayedScaling", (), {})))
    return CurrentScaling()


def test_default_tensorwise_quantizers_preserve_recipe_receipt(current_recipe):
    assert describe_recipe(current_recipe) == recipe("tensorwise")


@pytest.mark.parametrize("name", ["fp8_quant_fwd_inp", "fp8_quant_fwd_weight", "fp8_quant_bwd_grad"])
@pytest.mark.parametrize("change", [{"power_2_scale": True}, {"amax_epsilon": 0.5},
                                   {"random_hadamard_transform": True}, {"stochastic_rounding": True},
                                   {"fp4_2d_quantization": True}])
def test_independent_quantizer_override_rejected(current_recipe, name, change):
    setattr(current_recipe, name, replace(getattr(current_recipe, name), **change))
    with pytest.raises(ValueError, match=name):
        describe_recipe(current_recipe)


def test_inventory_is_trusted_not_inferred_from_receipt():
    rows = receipts()
    rows[0]["modules"].pop()
    assert validate(rows)
    with pytest.raises(ValueError, match="trusted module"):
        validate_fp8_coverage(rows, expected=BINDING, modules=[], steps=3, ranks=2)


def test_duplicate_and_unbalanced_gemms_rejected():
    rows = receipts()
    rows[0]["steps"][0]["gemms"].append(copy.deepcopy(rows[0]["steps"][0]["gemms"][0]))
    assert validate(rows)
    rows = receipts()
    rows[0]["steps"][0]["gemms"][2]["count"] = 2
    assert validate(rows)


def test_changed_scaling_or_frozen_parameters_rejected():
    rows = receipts()
    rows[0]["steps"][1]["recipes"][0]["settings"]["margin"] = 1
    assert validate(rows)
    rows = receipts()
    rows[0]["steps"][1]["frozen_parameters"] = ["mtp.norm.weight"]
    assert validate(rows)


def write_archive(path, rows):
    with tarfile.open(path, "w:gz") as archive:
        for row in rows:
            header = {key: value for key, value in row.items() if key != "steps"}
            lines = [{"kind": "header", **header}, *({"kind": "step", **step} for step in row["steps"])]
            data = ("\n".join(json.dumps(line) for line in lines) + "\n").encode()
            member = tarfile.TarInfo(f"./rank-{row['rank']}.jsonl")
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))


def test_compressed_receipts_preserve_full_coverage(tmp_path):
    path = tmp_path / "receipts.tar.gz"
    write_archive(path, receipts())
    assert not validate(read_coverage_archive(path, ranks=2))
    write_archive(path, [receipts()[0], receipts()[0]])
    with pytest.raises(ValueError, match="archive member"):
        read_coverage_archive(path, ranks=2)


@pytest.mark.parametrize("name,kind,size", [
    ("../rank-0.jsonl", tarfile.REGTYPE, 0),
    ("rank-0.jsonl", tarfile.SYMTYPE, 0),
    ("rank-0.jsonl", tarfile.REGTYPE, 33 * 1024 * 1024),
])
def test_receipt_archive_rejects_paths_links_and_oversized_entries(tmp_path, name, kind, size):
    path = tmp_path / "bad.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        member = tarfile.TarInfo(name)
        member.type, member.size = kind, size
        member.linkname = "/etc/passwd" if kind == tarfile.SYMTYPE else ""
        archive.addfile(member)
    with pytest.raises(ValueError):
        read_coverage_archive(path, ranks=2)


def test_inventory_requires_matching_hash_and_model(tmp_path):
    path = tmp_path / "modules.json"
    raw = json.dumps({"schema": "train-fp8-modules/1", "model_config_sha256": "a" * 64,
                      "modules": MODULES}).encode()
    path.write_bytes(raw)
    config = {"model_config_sha256": "a" * 64,
              "fp8_coverage": {"modules_asset": path.name, "modules_sha256": hashlib.sha256(raw).hexdigest()}}
    assert load_module_inventory(tmp_path, config) == tuple(MODULES)
    config["model_config_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="model identity"):
        load_module_inventory(tmp_path, config)
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_module_inventory(tmp_path, config)


@pytest.mark.parametrize("mode", ["valid", "bf16_after_warmup", "missing", "stale"])
def test_observer_bundle_and_real_tar_roundtrip(tmp_path, mode):
    payload = {"workload": {"warmup_steps": 1, "timed_steps": 2, "fp8": {"recipe": "delayed"}},
               "launch_env": {"HARBOR_FP8_AUDIT_CONFIG": f"{REMOTE_AUDIT}/config.json"}}
    original = copy.deepcopy(payload)
    profile = SimpleNamespace(name="performance", nodes=1, gpus_per_node=2)
    protocol = SimpleNamespace(candidate_config_fingerprint=lambda data: hashlib.sha256(
        json.dumps(data, sort_keys=True).encode()).hexdigest())
    run = FP8CoverageRun(payload, profile, tmp_path, "a" * 64, protocol, MODULES)
    assert payload == original
    assert run.binding["candidate_config_sha256"] == protocol.candidate_config_fingerprint(payload)
    remote = tmp_path / "remote"

    class Environment:
        async def exec(self, command, *, cwd, timeout_sec):
            result = subprocess.run(shlex.split(command.replace(REMOTE_AUDIT, str(remote))),
                                    capture_output=True, text=True, check=False, timeout=timeout_sec)
            return SimpleNamespace(return_code=result.returncode, stdout=result.stdout, stderr=result.stderr)

        async def upload_file(self, source, destination):
            shutil.copyfile(source, destination.replace(REMOTE_AUDIT, str(remote)))

        async def download_file(self, source, destination):
            shutil.copyfile(source.replace(REMOTE_AUDIT, str(remote)), destination)

    environment = Environment()
    asyncio.run(run.prepare(environment))
    assert hashlib.sha256((remote / "fp8_module_audit.py").read_bytes()).hexdigest() == run.binding["audit_sha256"]
    rows = receipts() if mode != "missing" else []
    for row in rows:
        row.update(run.binding)
        if mode == "stale":
            row["nonce"] = "previous-run"
        if mode == "bf16_after_warmup":
            for step in row["steps"][1:]:
                for call in step["gemms"]:
                    call["a_dtype"] = call["b_dtype"] = "torch.bfloat16"
        steps = row.pop("steps")
        lines = [{"kind": "header", **row}, *({"kind": "step", **step} for step in steps)]
        (remote / "fp8-coverage" / f"rank-{row['rank']}.jsonl").write_text(
            "\n".join(json.dumps(line) for line in lines) + "\n")
    failures = asyncio.run(run.collect(environment))
    assert bool(failures) == (mode != "valid")
    assert json.loads((run.directory / "result.json").read_text())["failures"] == failures
