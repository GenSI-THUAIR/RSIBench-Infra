"""Verify compilation, manifest completeness, and dual-stack health probing of the eight extended H20 open tasks."""
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import socket
import threading

import pytest

from harbor_envs.modal.asset_verify import validate_manifest
from schemas.build import build_task, load_yaml
from scripts.release.export_source import findings
from verify.inference.infer_verifier import _load_verifier_config
from verify.standalone import run_eval

ROOT = Path(__file__).resolve().parents[1]
H20_OPEN_TASKS = [
    "infer-pi0p5libero-3p3b",
    "infer-qwen3ttsbase-1p7b",
    "infer-minimaxh3-64b",
    "infer-lingbotworld2p0-14b",
    "infer-inkling-975b",
    "infer-nemotron3ultra-550a55b",
    "infer-glm5p3-744b",
    "infer-kimik3-2p8t",
]


@pytest.mark.parametrize("task_id", H20_OPEN_TASKS)
def test_h20_open_task_compiles_and_has_clean_assets(task_id):
    task_dir = ROOT / "tasks" / task_id
    assert build_task(task_dir, check=True) == []
    cfg = load_yaml(task_dir / "task.yaml")
    platform = cfg["platforms"]["modal"]
    assert platform["image"].startswith(("docker.io/", "nvcr.io/", "ghcr.io/", "quay.io/"))
    for key in ("model", "data"):
        desc = platform[key]
        raw = (task_dir / desc["manifest"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == desc["manifest_sha256"]
        validate_manifest(json.loads(raw))
    for extra in platform.get("extra_models", []):
        raw = (task_dir / extra["manifest"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == extra["manifest_sha256"]
        validate_manifest(json.loads(raw))
    config = _load_verifier_config(task_dir / "tests")
    assert config.baseline_output_throughput > 0
    instruction = (task_dir / "instruction.md").read_text()
    assert len(instruction) > 4000
    assert "submit_oci.tar.gz" in instruction
    for path in sorted(task_dir.rglob("*")):
        if path.is_file():
            rel = path.relative_to(ROOT).as_posix()
            assert findings(rel, path.read_bytes()) == []


def test_wait_for_health_falls_back_across_candidate_endpoints():
    class OkHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()

        def log_message(self, *args):
            pass

    class Ipv6Server(HTTPServer):
        address_family = socket.AF_INET6

    try:
        server = Ipv6Server(("::1", 0), OkHandler)
    except OSError as exc:
        pytest.skip(f"IPv6 loopback unavailable: {exc}")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        chosen = run_eval._wait_for_health(
            [f"http://127.0.0.1:{port}", f"http://[::1]:{port}"],
            timeout_sec=10,
            label="ipv6-only-stub",
        )
        assert chosen == f"http://[::1]:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_standalone_build_rewards_supports_tts_c1_wer():
    scoring = json.loads((ROOT / "tasks/infer-qwen3ttsbase-1p7b/tests/verifier-config.json").read_text())
    baseline = scoring["performance_baseline"]["output_throughput"]
    seconds = 1210.4
    duration = seconds / baseline
    summary = {
        "protocol": "tts-c1-wer/1",
        "gate": {
            "passed": True,
            "accuracy": 1,
            "wer_percent": 0.91,
            "wer_limit_percent": 1.4,
            "count": 202,
        },
        "performance": {
            "throughput_unit": "reference-audio-seconds/s",
            "output_throughput": seconds / duration,
            "reference_audio_seconds": seconds,
            "wall_time_sec": duration,
            "actual_audio_seconds": 1185.0,
            "request_success_rate": 1,
            "completed": 202,
            "concurrency": 1,
            "rounds": 1,
            "ttfp_ms_p50": 120.0,
            "ttfp_ms_p99": 170.0,
            "e2e_ms_p50": 600.0,
            "e2e_ms_p99": 850.0,
            "rtf_p50": 0.10,
            "rtf_p99": 0.12,
        },
    }
    rewards = run_eval._build_rewards(summary, scoring)
    assert rewards["reward"] == pytest.approx(1.0)
    assert rewards["deploy_success"] == 1
    assert rewards["accuracy_within_tolerance"] == 1
