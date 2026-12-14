#!/usr/bin/env python3
"""Build a standalone verifier bundle for one task so it can be scored outside Modal and Harbor Hub.

The bundle reproduces the `/tests` layout that `verify/standalone/run_eval.py` expects: trusted
evaluator payloads, the compiled verifier contract, frozen model/data manifests, and the optional
analytical SOL reference. Mount the bundle inside the task's pinned engine image on a Docker host,
a Kubernetes Job, or a Slurm step, submit an OCI layer, and run `test.sh`.

Arguments:
  task_dir       Task directory containing task.yaml (for example tasks/infer-glm5p3-744b)
  --output       Destination bundle directory (default: build/standalone/<task-id>)
  --data-source  Directory holding this task's frozen evaluation data
  --copy-data    Copy evaluation data into the bundle instead of symlinking it
  --hardware     SOL hardware key (default: derived from the task GPU type)
  --baseline     JSON file whose `performance_baseline` replaces the task.yaml denominator
  --no-sol       Skip the analytical SOL reference even when a preset is available
  --force        Rebuild over a previously built bundle in --output

Everything the bundle needs comes from task.yaml and the repository evaluator sources; no cloud
credentials, task.toml, or generated instruction files are read. Only inference tasks can be
bundled: a training task is graded by TrainVerifier over a training curve rather than a served
endpoint, so it is rejected with an explicit error instead of a partial bundle. Every rejection
happens before --output is touched, so a failed build never leaves a half-written bundle behind
and never destroys the bundle a --force rebuild was meant to replace. See docs/standalone.md for
the per-environment run procedure and troubleshooting notes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from schemas.build import _materialize, emit_verifier_config, is_training_scoring, load_yaml
from schemas.modal_recipe import input_mounts
from schemas.sol_presets import sol_reference
from verify.inference.sol_score import validate_reference
from verify.resources import PAYLOADS, source_file

BUNDLE_SCHEMA = "rsibench-standalone-bundle/1"
REWARDKIT_REQUIREMENT = "harbor-rewardkit==0.1.7"
GRM_MODULES = ("__init__.py", "grm.py", "rewardkit_runtime.py")
HARDWARE_KEYS = {"NVIDIA_H20": "H20", "NVIDIA_H200": "H200"}
EVALUATOR_FILES = {
    "run_eval.py": "verify/standalone/run_eval.py",
    "prepare_assets.py": "verify/standalone/prepare_assets.py",
    "run_grm.py": "verify/standalone/run_grm.py",
    "sol_score.py": "verify/inference/sol_score.py",
    "sandbox_bootstrap.py": "harbor_envs/modal/sandbox_bootstrap.py",
    # Delivery-protocol collector: the submission side needs it to emit patch-metadata.json.
    "collect_oci_layer.py": "verify/delivery/collect_oci_layer.py",
}
EXECUTABLE_FILES = ("test.sh", "container-prepare.sh", "run_eval.py", "run_grm.py", "prepare_assets.py")

TEST_SH = """#!/usr/bin/env bash
# Score the OCI layer in the submission directory and write reward.json to the output directory.
# Override RSIBENCH_PYTHON, RSIBENCH_SUBMISSION_DIR, or RSIBENCH_OUTPUT_DIR as needed; extra
# arguments (for example --serve-rank) are forwarded to run_eval.py.
set -euo pipefail
BUNDLE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${RSIBENCH_PYTHON:-python3}" "$BUNDLE/run_eval.py" \\
  --tests-dir "$BUNDLE" \\
  --submission-dir "${RSIBENCH_SUBMISSION_DIR:-/logs/submission}" \\
  --output-dir "${RSIBENCH_OUTPUT_DIR:-/logs/verifier}" "$@"
"""


def copy_grm_bundle(dest_dir: Path) -> None:
    """Bundle verify.grading modules and rubrics for optional standalone GRM judging."""
    grading_dst = dest_dir / "verify" / "grading"
    grading_dst.mkdir(parents=True, exist_ok=True)
    (dest_dir / "verify" / "__init__.py").write_text("")
    for name in GRM_MODULES:
        shutil.copy2(ROOT / "verify/grading" / name, grading_dst / name)
    rubric_dst = grading_dst / "grm_rubric"
    if rubric_dst.exists():
        shutil.rmtree(rubric_dst)
    shutil.copytree(ROOT / "verify/grading/grm_rubric", rubric_dst)


def _read_manifest(task_dir: Path, descriptor: dict, label: str) -> tuple[bytes, dict]:
    """Read a frozen manifest and reject any drift from the SHA-256 pinned in task.yaml."""
    raw = (task_dir / str(descriptor["manifest"])).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != descriptor["manifest_sha256"]:
        raise ValueError(
            f"{label}: manifest SHA-256 differs from task.yaml: "
            f"expected {descriptor['manifest_sha256']}, got {digest}"
        )
    return raw, json.loads(raw)


def _mount_slug(mount: str) -> str:
    """Turn an absolute mount path into a stable file name component."""
    return mount.strip("/").replace("/", "-") or "root"


def _safe_relative(path_text: str) -> Path:
    relative = Path(path_text)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"Manifest entry path must be safe and relative: {path_text!r}")
    return relative


def _manifest_entries(manifest: dict) -> list[tuple[Path, int]]:
    """Read the (relative path, size) pairs of a frozen manifest, naming any malformed entry."""
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("Evaluation data manifest has no files")
    entries: list[tuple[Path, int]] = []
    for index, item in enumerate(files):
        if not isinstance(item, dict):
            raise ValueError(f"Manifest entry {index} is not an object: {item!r}")
        if "path" not in item or "bytes" not in item:
            raise ValueError(f"Manifest entry {index} needs both 'path' and 'bytes': {item!r}")
        relative = _safe_relative(str(item["path"]))
        try:
            size = int(item["bytes"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Manifest entry {relative.as_posix()} declares a non-integer size "
                f"{item['bytes']!r}"
            ) from exc
        if size < 0:
            raise ValueError(
                f"Manifest entry {relative.as_posix()} declares a negative size {size}"
            )
        entries.append((relative, size))
    return entries


def plan_data_staging(manifest: dict, source_dir: Path) -> dict:
    """Pre-flight staged evaluation data by path and size, before the bundle directory exists.

    Only presence and size are checked here so bundling stays fast; run_eval.py recomputes the
    SHA-256 of every file against data-manifest.json before any measurement starts.
    """
    entries = _manifest_entries(manifest)
    missing: list[str] = []
    mismatched: list[str] = []
    total = 0
    for relative, expected in entries:
        source = source_dir / relative
        if not source.is_file():
            missing.append(relative.as_posix())
            continue
        size = source.stat().st_size
        if size != expected:
            mismatched.append(f"{relative.as_posix()} ({size} bytes, expected {expected})")
            continue
        total += size
    if missing or mismatched:
        detail = "".join(
            f"\n  missing: {name}" for name in missing[:10]
        ) + "".join(f"\n  size: {name}" for name in mismatched[:10])
        raise ValueError(
            f"Staged evaluation data in {source_dir} does not match the frozen manifest "
            f"({len(missing)} missing, {len(mismatched)} wrong size):{detail}"
        )
    return {"source": source_dir, "files": [relative for relative, _ in entries], "bytes": total}


def materialize_data(plan: dict, bundle_dir: Path, *, copy: bool) -> dict:
    """Link or copy pre-flighted evaluation data into a bundle and return the staging receipt."""
    source_dir, files = plan["source"], plan["files"]
    target = bundle_dir / "data"
    if copy:
        for relative in files:
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_dir / relative, destination)
    else:
        target.symlink_to(source_dir)
    return {
        "mode": "copied" if copy else "linked",
        "source": str(source_dir),
        "files": len(files),
        "bytes": plan["bytes"],
    }


def stage_data(manifest: dict, source_dir: Path, bundle_dir: Path, *, copy: bool) -> dict:
    """Pre-flight staged evaluation data, then link or copy it into an existing bundle directory."""
    return materialize_data(plan_data_staging(manifest, source_dir), bundle_dir, copy=copy)


def _read_baseline(baseline_file: Path, task_id: str) -> dict:
    """Read a calibrated `performance_baseline` block, rejecting payloads a bundle cannot score.

    Every refusal here leads with the clause naming what is wrong and interpolates the path after
    it, so the sentence an operator reads first is the one a case can be named for.
    """
    path = Path(baseline_file)
    if not path.is_file():
        raise ValueError(f"{task_id}: baseline file does not exist: {path}")
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"{task_id}: baseline file {path} is not valid JSON ({exc})") from exc
    block = payload.get("performance_baseline") if isinstance(payload, dict) else None
    if not isinstance(block, dict):
        raise ValueError(
            f"{task_id}: {path} declares no performance_baseline object; pass a calibration in the "
            "runtimes/*.json shape, whose 'performance_baseline' carries 'unit' and "
            "'output_throughput'"
        )
    for key in ("unit", "output_throughput"):
        if key not in block:
            raise ValueError(f"{task_id}: the performance_baseline declares no {key!r} in {path}")
    try:
        throughput = float(block["output_throughput"])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{task_id}: the performance_baseline in {path} declares a non-numeric "
            f"output_throughput {block['output_throughput']!r}"
        ) from exc
    if throughput <= 0:
        raise ValueError(
            f"{task_id}: the performance_baseline in {path} declares a non-positive "
            f"output_throughput {throughput}; the measured throughput is divided by it"
        )
    return block


def _container_prepare_sh(engine_repo: str, setup_script: str | None) -> str:
    """Render the one-time in-container preparation script for a standalone run."""
    setup_lines = (
        f'echo "[prepare] applying task runtime setup"\nbash "$BUNDLE/{setup_script}"\n'
        if setup_script
        else ""
    )
    return f"""#!/usr/bin/env bash
# One-time preparation inside the task engine container before a standalone verifier run:
# install the few tools the evaluator needs, apply the task runtime setup, and freeze the clean
# engine git baseline that the OCI layer contract is checked against.
# Re-running is safe; satisfied steps are skipped. Set RSIBENCH_GRM_VENV=1 to also create the
# isolated {REWARDKIT_REQUIREMENT} environment used by optional GRM compliance judging.
set -euo pipefail
BUNDLE="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
ENGINE_REPO="{engine_repo}"

missing=()
for tool in git curl; do
  command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
done
if [ "${{#missing[@]}}" -gt 0 ]; then
  apt-get update
  apt-get install -y --no-install-recommends ca-certificates "${{missing[@]}}"
  rm -rf /var/lib/apt/lists/*
fi
python3 -c 'import huggingface_hub' 2>/dev/null || python3 -m pip install --no-cache-dir huggingface_hub
{setup_lines}python3 "$BUNDLE/sandbox_bootstrap.py" "$ENGINE_REPO"
if [ "${{RSIBENCH_GRM_VENV:-0}}" = "1" ] && [ ! -x /opt/rsibench-grm/bin/python3 ]; then
  python3 -m venv /opt/rsibench-grm
  /opt/rsibench-grm/bin/pip install --no-cache-dir {REWARDKIT_REQUIREMENT}
fi
printf 'standalone bundle ready: %s (engine repo %s)\\n' "$BUNDLE" "$ENGINE_REPO"
"""


def _render_readme(meta: dict, *, data_receipt: dict | None, video_calibration: bool) -> str:
    """Render task-specific standalone instructions shipped inside the bundle."""
    model = meta["model"]
    baseline = meta["performance_baseline"]
    mounts = "\n".join(f"- `{mount}`" for mount in meta["mounts"]) or "- (none declared)"
    node_count = meta["serve_node_count"]
    pythonpath = f" \\\n  -e PYTHONPATH={meta['engine_repo']}" if meta["setup_script"] else ""
    weight_volumes = "".join(
        f"  -v /path/to/{_mount_slug(mount)}:{mount}:ro \\\n"
        for mount in [meta["model_mount"], *(entry["mount"] for entry in meta["extra_models"])]
    )
    common_run = (
        "docker run --rm --gpus all --shm-size 32g --network host \\\n"
        "  -v /path/to/bundle:/tests:ro \\\n"
        f"{weight_volumes}"
        "  -v /path/to/submission:/logs/submission:ro \\\n"
        f"  -v /path/to/results:/logs/verifier{pythonpath} \\\n"
        f"  {meta['image']} \\\n"
        "  bash -lc 'bash /tests/container-prepare.sh && bash /tests/test.sh'"
    )
    if node_count > 1:
        worker_ranks = "1" if node_count == 2 else f"1..{node_count - 1}"
        run_section = (
            f"This task serves one engine process per node ({node_count} nodes x "
            f"{meta['serve_gpus_per_node']} GPUs, launch mode `per-pod`). Start the same command on "
            "every node with a distinct rank and the rank-0 address; rank 0 runs the correctness gate "
            "and the benchmark, other ranks keep their service alive until it exits.\n\n"
            "```bash\n"
            f"# On every node: RANK is 0 on the head node and {worker_ranks} elsewhere, and\n"
            "# HEAD_ADDR is an address of the rank-0 node reachable from every other node.\n"
            "docker run --rm --gpus all --shm-size 32g --network host \\\n"
            "  -e HARBOR_SERVE_RANK=\"$RANK\" -e HARBOR_MASTER_ADDR=\"$HEAD_ADDR\" \\\n"
            "  -e HARBOR_SERVICE_PORT=8000 -e HARBOR_DIST_PORT=29500 \\\n"
            "  -v /path/to/bundle:/tests:ro \\\n"
            f"{weight_volumes}"
            "  -v /path/to/submission:/logs/submission:ro \\\n"
            f"  -v /path/to/results-rank-$RANK:/logs/verifier{pythonpath} \\\n"
            f"  {meta['image']} \\\n"
            "  bash -lc 'bash /tests/container-prepare.sh && bash /tests/test.sh'\n"
            "```\n"
        )
    else:
        run_section = f"```bash\n{common_run}\n```\n"
    extra = "".join(
        f"- `{entry['repository']}@{entry['revision']}` -> `{entry['mount']}` "
        f"(manifest `{entry['manifest']}`)\n"
        for entry in meta["extra_models"]
    )
    extra_section = f"Additional pinned models:\n\n{extra}\n" if extra else ""
    data_line = (
        f"Evaluation data is {data_receipt['mode']} into `data/` "
        f"({data_receipt['files']} files, {data_receipt['bytes']} bytes)."
        if data_receipt
        else "Evaluation data is **not** included: stage the files listed in `data-manifest.json` "
        "and place or mount them at `<bundle>/data` before running."
    )
    sol_line = (
        "`sol-reference.json` is bundled, so `reward.json` also reports `sol_score`."
        if meta["sol_reference"]
        else "No analytical SOL preset exists for this task and hardware, so `reward.json` reports "
        "`reward` and `performance_score` without `sol_score`."
    )
    calibration_line = (
        "\nThis task also ships a separately calibrated video reference under "
        "`platforms.modal.video_calibration`. The standalone bundle intentionally keeps the "
        "task.yaml reference protocol and does not bind that calibration.\n"
        if video_calibration
        else ""
    )
    return f"""# Standalone verifier bundle: {meta['task_id']}

Generated by `scripts/release/build_standalone_bundle.py` from `tasks/{meta['task_id']}/task.yaml`.

| Property | Value |
| --- | --- |
| Hardware | {meta['gpu_type']} ({meta['serve_node_count']} node(s) x {meta['serve_gpus_per_node']} GPU(s)) |
| Engine image | `{meta['image']}` |
| Engine repository | `{meta['engine_repo']}` |
| Service python | `{meta['service_python']}` |
| Model | `{model['repository']}@{model['revision']}` -> `{meta['model_mount']}` |
| Correctness gate | `{meta['gate_kind']}` |
| Baseline denominator | {baseline['output_throughput']:.6f} {baseline['unit']} |
| Submission artifact | `{meta['layer_artifact']}` |

{extra_section}## Required mounts

{mounts}

`{meta['data_mount']}` must be **writable**: the evaluator verifies `data/` against
`data-manifest.json` and links the verified files into that mount. Model mounts may stay
read-only once the weights match their manifest; otherwise set `RSIBENCH_MODEL_CACHE_DIR` to a
writable cache so the pinned revision can be downloaded and verified once.

{data_line}

{sol_line}
{calibration_line}
## Run

{run_section}
`/logs/submission` must contain `{meta['layer_artifact']}` plus `patch-metadata.json`. In the agent
container, `container-prepare.sh` records the clean engine tree in `/tmp/.harbor-git-baseline-tree`
before any edits; after the layer is built, generate its metadata against that baseline with:

```bash
{meta['service_python']} /tests/collect_oci_layer.py \\
  {meta['engine_repo']} /logs/submission /tmp/.harbor-git-baseline-tree {meta['layer_artifact']}
```

Results are written to the output directory: `reward.json`, `eval-summary.json`,
`benchmark-summary.json`, `inputs.json`, and the service log. On a multi-node task, non-head ranks
write `serve-worker.json` instead of `reward.json`.

## Verifying this bundle

`bundle-manifest.json` lists the SHA-256 of every bundled evaluator file (excluding `data/`, which
`data-manifest.json` covers). Recompute it to confirm the trusted evaluator was not modified.

The full procedure for Docker, Kubernetes, and Slurm, the environment-variable reference, and
troubleshooting notes live in `docs/standalone.md` in the RSIBench-Infra repository.
"""


def build_bundle(
    task_dir: Path,
    *,
    output_dir: Path,
    data_source: Path | None = None,
    copy_data: bool = False,
    hardware: str | None = None,
    baseline_file: Path | None = None,
    include_sol: bool = True,
    force: bool = False,
) -> dict:
    """Materialize a standalone verifier bundle for one task and return a build receipt."""
    task_dir = Path(task_dir).resolve()
    task_id = task_dir.name
    cfg = load_yaml(task_dir / "task.yaml")
    if is_training_scoring(cfg.get("verifier", {}).get("scoring") or {}):
        raise ValueError(
            f"{task_id}: this is a training task graded by TrainVerifier over a training curve, "
            "not a served endpoint, so it declares no platforms section and cannot be packaged as "
            "a standalone inference bundle; compile it with schemas/training_run.py and run it on "
            "an H20-capable cluster provider (see the training section of README.md)"
        )
    platform = cfg["platforms"]["modal"]
    scoring_text = emit_verifier_config(_materialize(cfg))
    if scoring_text is None:
        raise ValueError(f"{task_id}: task.yaml declares no verifier scoring contract")
    scoring = json.loads(scoring_text)

    declared_gpu = str(cfg["environment"]["gpu_types"][0])
    if declared_gpu not in HARDWARE_KEYS:
        raise ValueError(f"{task_id}: unsupported GPU type {declared_gpu!r}")
    hardware = hardware or HARDWARE_KEYS[declared_gpu]
    video_calibration = "video_calibration" in platform
    if video_calibration and hardware != HARDWARE_KEYS[declared_gpu]:
        raise ValueError(
            f"{task_id}: the {hardware} video calibration in platforms.modal.video_calibration "
            "binds a separate reference dataset that this task's frozen data manifest does not "
            f"cover, so a standalone bundle keeps the task.yaml reference protocol; build for "
            f"{HARDWARE_KEYS[declared_gpu]} or score this hardware through the Modal run path"
        )

    if baseline_file is not None:
        replacement = _read_baseline(baseline_file, task_id)
        current = scoring["performance_baseline"]
        if replacement.get("unit") != current.get("unit"):
            raise ValueError(
                f"{task_id}: baseline unit {replacement.get('unit')!r} differs from the task unit "
                f"{current.get('unit')!r}"
            )
        scoring["performance_baseline_reference"] = current
        scoring["performance_baseline"] = replacement
    baseline = scoring["performance_baseline"]

    node_count = int(scoring["serve_node_count"])
    gpus_per_node = int(scoring["serve_gpus_per_node"])
    sol_ref = None
    if include_sol:
        try:
            candidate = sol_reference(task_id, hardware, root=ROOT)
        except (KeyError, ValueError):
            candidate = None
        if candidate is not None:
            try:
                validate_reference(candidate, baseline, hardware, gpus_per_node * node_count)
            except ValueError as exc:
                raise ValueError(
                    f"{task_id}: the {hardware} SOL reference does not match the selected baseline "
                    f"({exc}); pass --baseline for the matching calibration or --no-sol"
                ) from exc
            sol_ref = candidate

    # Read every frozen input and pre-flight the staged data before --output is touched: an
    # operator who only checks the exit code cannot tell a half-written bundle from a complete one,
    # and --force has already deleted whatever bundle was there before.
    model_raw, _ = _read_manifest(task_dir, platform["model"], "model")
    data_raw, data_manifest = _read_manifest(task_dir, platform["data"], "evaluation data")
    extra_manifests: list[tuple[str, bytes]] = []
    extra_models: list[dict] = []
    for descriptor in platform.get("extra_models", []):
        raw, _ = _read_manifest(task_dir, descriptor, f"extra model {descriptor['repository']}")
        relative = f"extra-models/{_mount_slug(str(descriptor['mount']))}.json"
        extra_manifests.append((relative, raw))
        extra_models.append(
            {
                "manifest": relative,
                "mount": str(descriptor["mount"]),
                "repository": str(descriptor["repository"]),
                "revision": str(descriptor["revision"]),
            }
        )
    setup_source = None
    setup_script = None
    if platform.get("setup"):
        setup_script = "runtime-setup.sh"
        setup_source = task_dir / str(platform["setup"])
        if not setup_source.is_file():
            raise ValueError(
                f"{task_id}: platforms.modal.setup names {platform['setup']}, which this task "
                "directory does not contain"
            )
    data_plan = None
    if data_source is not None:
        data_plan = plan_data_staging(data_manifest, Path(data_source).resolve())

    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        if not force:
            raise FileExistsError(f"{output_dir} is not empty; pass --force to rebuild it")
        if not (output_dir / "task-meta.json").is_file():
            raise FileExistsError(
                f"{output_dir} is not empty and was not built by this tool; choose another --output"
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, relative in EVALUATOR_FILES.items():
        shutil.copy2(ROOT / relative, output_dir / name)
    payloads_dir = output_dir / "payloads"
    payloads_dir.mkdir()
    for flat_name in sorted(PAYLOADS):
        shutil.copy2(source_file(flat_name), payloads_dir / flat_name)
    copy_grm_bundle(output_dir)

    (output_dir / "verifier-config.json").write_text(
        json.dumps(scoring, indent=2, ensure_ascii=False) + "\n"
    )
    if sol_ref is not None:
        (output_dir / "sol-reference.json").write_text(
            json.dumps(sol_ref, indent=2, ensure_ascii=False) + "\n"
        )
    (output_dir / "model-manifest.json").write_bytes(model_raw)
    (output_dir / "data-manifest.json").write_bytes(data_raw)
    for relative, raw in extra_manifests:
        (output_dir / relative).parent.mkdir(parents=True, exist_ok=True)
        (output_dir / relative).write_bytes(raw)
    if setup_source is not None:
        shutil.copy2(setup_source, output_dir / setup_script)

    declared_mounts = input_mounts(platform, scoring)
    data_mount, model_mount = declared_mounts["data"], declared_mounts["model"]
    # environment.mounts covers the cloud volumes of a platform run; the standalone run also needs
    # every asset path the evaluator writes to, so report the union instead of either source alone.
    mounts = sorted(
        {data_mount, model_mount}
        | {str(entry["mount"]) for entry in extra_models}
        | {str(mount) for mount in cfg["environment"].get("mounts", [])}
    )

    meta = {
        "schema": BUNDLE_SCHEMA,
        "task_id": task_id,
        "hardware": hardware,
        "gpu_type": declared_gpu,
        "data_mount": data_mount,
        "model_mount": model_mount,
        "extra_models": extra_models,
        "model": {
            "repository": str(platform["model"]["repository"]),
            "revision": str(platform["model"]["revision"]),
        },
        "image": str(platform["image"]),
        "engine_repo": str(scoring["engine_repo"]),
        "service_label": str(scoring["service_label"]),
        "service_python": str(scoring.get("python", "python3")),
        "serve_node_count": node_count,
        "serve_gpus_per_node": gpus_per_node,
        "serve_launch_mode": scoring.get("serve_launch_mode"),
        "mounts": mounts,
        "setup_script": setup_script,
        "layer_artifact": str(scoring["layer_artifact"]),
        "gate_kind": str(scoring["gate"]["kind"]),
        "performance_baseline": {
            "output_throughput": float(baseline["output_throughput"]),
            "unit": str(baseline["unit"]),
        },
        "sol_reference": sol_ref is not None,
    }
    (output_dir / "task-meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    (output_dir / "test.sh").write_text(TEST_SH)
    (output_dir / "container-prepare.sh").write_text(
        _container_prepare_sh(meta["engine_repo"], setup_script)
    )

    data_receipt = None
    if data_plan is not None:
        data_receipt = materialize_data(data_plan, output_dir, copy=copy_data)
    (output_dir / "README.md").write_text(
        _render_readme(meta, data_receipt=data_receipt, video_calibration=video_calibration)
    )
    for name in EXECUTABLE_FILES:
        path = output_dir / name
        if path.is_file():
            path.chmod(0o755)
    if setup_script is not None:
        (output_dir / setup_script).chmod(0o755)

    files = bundle_files(output_dir)
    (output_dir / "bundle-manifest.json").write_text(
        json.dumps(
            {
                "schema": BUNDLE_SCHEMA,
                "task_id": task_id,
                "bundle_sha256": bundle_digest(files),
                "files": files,
            },
            indent=2,
        )
        + "\n"
    )
    return {
        "task_id": task_id,
        "output": str(output_dir),
        "hardware": hardware,
        "serve_node_count": node_count,
        "serve_gpus_per_node": gpus_per_node,
        "performance_baseline": meta["performance_baseline"],
        "sol_reference": sol_ref is not None,
        "evaluator_files": len(files),
        "bundle_sha256": bundle_digest(files),
        "data": data_receipt,
    }


def bundle_files(bundle_dir: Path) -> list[dict]:
    """List bundled evaluator files with sizes and digests, excluding evaluation data."""
    entries: list[dict] = []
    for current, directories, names in os.walk(bundle_dir, followlinks=False):
        current_path = Path(current)
        if current_path == bundle_dir:
            directories[:] = [name for name in directories if name != "data"]
        directories.sort()
        for name in sorted(names):
            path = current_path / name
            if path.is_symlink() or not path.is_file():
                continue
            relative = path.relative_to(bundle_dir).as_posix()
            if relative == "bundle-manifest.json":
                continue
            payload = path.read_bytes()
            entries.append(
                {
                    "path": relative,
                    "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
    entries.sort(key=lambda entry: entry["path"])
    return entries


def bundle_digest(files: list[dict]) -> str:
    """Fingerprint a bundle from its file paths and content digests."""
    return hashlib.sha256(
        b"".join(f"{entry['path']}\0{entry['sha256']}\n".encode() for entry in files)
    ).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data-source", type=Path)
    parser.add_argument("--copy-data", action="store_true")
    parser.add_argument("--hardware", choices=sorted(set(HARDWARE_KEYS.values())))
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--no-sol", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    task_dir = args.task_dir
    if not (task_dir / "task.yaml").is_file():
        parser.error(f"{task_dir} does not contain task.yaml")
    output = args.output or ROOT / "build/standalone" / task_dir.resolve().name
    try:
        receipt = build_bundle(
            task_dir,
            output_dir=output,
            data_source=args.data_source,
            copy_data=args.copy_data,
            hardware=args.hardware,
            baseline_file=args.baseline,
            include_sol=not args.no_sol,
            force=args.force,
        )
    except (ValueError, OSError) as exc:
        # Contract violations are expected operator errors; report them without a traceback.
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 2
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
