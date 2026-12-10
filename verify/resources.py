"""Locate trusted evaluation payloads and materialize a flat runtime bundle preserving remote filenames.

Source modules are organized by domain; the published bundle exposes only manifest-listed scripts and fixtures.
Example: payload_file("clean_benchmark.py"); payload_module("video_eval.py")
"""
from __future__ import annotations

import fcntl
import hashlib
import importlib
from pathlib import Path
import sys
import tempfile
import threading
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = Path(__file__).resolve().parent
_GROUPS = {
    "delivery": "serve_controller oci_layer serve_port_probe ray_isolation modal_inputs ray_service_probe evaluation_baseline",
    "inference": "clean_benchmark fixed_window_benchmark run_official_bench vendored_bench_serving",
    "text": "gsm8k_eval gpqa_eval longbench_eval",
    "vision": "mmmu_eval",
    "video": "video_eval realtime_video_eval",
    "action": "action_eval",
    "tts": "tts_c1_protocol tts_c1_eval",
    "training": "train_curve_protocol train_curve_driver fp8_module_audit",
    "training/sft": "sft_multimodal sft_train_driver sft_perf_driver",
    "training/rl": (
        "rl_curve_protocol rl_curve_transport rl_ppo_curve_protocol "
        "rl_ppo_curve_preflight rl_ppo_kl_curve_protocol rl_curve_driver "
        "rl_perf_driver rl_train_driver rl_performance_contract rl_math_dapo "
        "rl_objective rl_rewards rl_validation tinker_extensions trusted_source"
    ),
}
PAYLOADS = {
    f"{name}.py": f"{domain}/{name}.py"
    for domain, names in _GROUPS.items() for name in names.split()
}
PAYLOADS.update({
    "gsm8k-official-test.jsonl": "text/gsm8k-official-test.jsonl",
})
_PINNED: tuple[Path, dict[str, bytes]] | None = None
_PIN_LOCK = threading.RLock()


def source_file(name: str) -> Path:
    """Resolve a manifest-listed flat payload filename; raise KeyError for unknown names."""
    path = SOURCE_ROOT / PAYLOADS[name]
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def evaluator_sha256() -> str:
    """Return the SHA-256 fingerprint of Python payloads pinned by the current process."""
    payload_dir()
    assert _PINNED is not None
    return hashlib.sha256(b"".join(
        name.encode() + b"\0" + data
        for name, data in _PINNED[1].items() if name.endswith(".py")
    )).hexdigest()


def payload_dir() -> Path:
    """Pin the complete payload bundle on first use while verifying on-disk integrity on every access."""
    global _PINNED
    with _PIN_LOCK:
        if _PINNED is None:
            files = {name: source_file(name).read_bytes() for name in sorted(PAYLOADS)}
            _PINNED = (_publish(files), files)
        destination, files = _PINNED
        for name, data in files.items():
            if (destination / name).read_bytes() != data:
                raise ValueError(f"Trusted evaluation bundle content mismatch: {destination / name}")
        return destination


def _publish(files: dict[str, bytes]) -> Path:
    digest = hashlib.sha256(b"".join(
        name.encode() + b"\0" + data for name, data in files.items()
    )).hexdigest()
    cache = REPO_ROOT / ".agents/workdir/verify-payloads"
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / digest
    with (cache / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not destination.exists():
            with tempfile.TemporaryDirectory(dir=cache, prefix=".building-") as temporary:
                bundle = Path(temporary) / "payload"
                bundle.mkdir()
                for name, data in files.items():
                    (bundle / name).write_bytes(data)
                bundle.rename(destination)
        for name, data in files.items():
            if (destination / name).read_bytes() != data:
                raise ValueError(f"Trusted evaluation bundle content mismatch: {destination / name}")
    return destination


def payload_file(name: str) -> Path:
    if name not in PAYLOADS:
        raise KeyError(name)
    return payload_dir() / name


def payload_module(name: str) -> ModuleType:
    """Import a payload using its flat remote module name so cross-domain imports and types match remote execution."""
    if name not in PAYLOADS:
        raise KeyError(name)
    if not name.endswith(".py"):
        raise ValueError(f"Not a Python payload: {name}")
    bundle = payload_dir()
    # Verify already-loaded payloads so dependencies are not shadowed by third-party modules.
    for filename in PAYLOADS:
        module = sys.modules.get(Path(filename).stem) if filename.endswith(".py") else None
        if module is not None and Path(module.__file__).resolve() != bundle / filename:
            raise ImportError(f"Evaluation module name collision: {filename}: {module.__file__}")
    if str(bundle) in sys.path:
        sys.path.remove(str(bundle))
    sys.path.insert(0, str(bundle))
    return importlib.import_module(Path(name).stem)
