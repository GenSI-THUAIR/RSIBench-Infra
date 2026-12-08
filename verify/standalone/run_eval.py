#!/usr/bin/env python3
"""Self-contained evaluator inside the isolated Harbor verifier container.

Arguments:
  --tests-dir       Task /tests directory (default: /tests)
  --submission-dir  Agent submission directory (default: /logs/submission)
  --output-dir      Verifier output directory (default: /logs/verifier)

Optional environment variables:
  RSIBENCH_SMOKE            Set to 1 to run a reduced smoke check for text/VLM tasks
  RSIBENCH_MODEL_CACHE_DIR  Persistent directory to reuse verified Hugging Face weights
  RSIBENCH_OFFLINE          Set to 1 to forbid network downloads and require cached weights
  GRM_JUDGE_BASE_URL / GRM_JUDGE_API_KEY (or OPENAI_BASE_URL / OPENAI_API_KEY)
                            Enable optional RewardKit GRM compliance judging
  GRM_DISABLED              Set to 1 to explicitly disable GRM judging
"""
from __future__ import annotations

import argparse
import copy
import http.client
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

TESTS_ROOT = Path(__file__).resolve().parent
if str(TESTS_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_ROOT))

import prepare_assets
try:
    import sol_score
except ImportError:
    from verify.inference import sol_score

SERVE_WORKDIR = Path("/workspace/deploy")
SERVE_PID_PATH = SERVE_WORKDIR / "rank-0.pid"
SERVE_RC_PATH = SERVE_WORKDIR / "rank-0.rc"
SERVE_LOG_PATH = SERVE_WORKDIR / "rank-0.log"


def _accuracy_passes(
    accuracy: float,
    center: float,
    tolerance: float,
    comparison: str = "two_sided",
) -> bool:
    if not math.isfinite(accuracy):
        return False
    if comparison == "lower_bound":
        return accuracy >= center - tolerance - 1e-12
    if comparison == "two_sided":
        return abs(accuracy - center) <= tolerance + 1e-12
    raise ValueError(f"Unsupported gate comparison: {comparison!r}")


def _required_float(mapping: dict, key: str) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Summary field {key!r} must be a finite number, got {value!r}")
    return float(value)


def _build_rewards(summary: dict, scoring: dict) -> dict[str, float | int]:
    if scoring["gate"]["kind"] == "tts-c1-wer":
        try:
            import tts_c1_protocol
        except ImportError:
            from verify.tts import tts_c1_protocol
        return tts_c1_protocol.rewards(
            dict(summary), float(scoring["performance_baseline"]["output_throughput"])
        )
    gate = summary["gate"]
    performance = summary["performance"]
    baseline = float(scoring["performance_baseline"]["output_throughput"])
    if not math.isfinite(baseline) or baseline <= 0:
        raise ValueError(f"Invalid baseline throughput: {baseline!r}")
    gate_cfg = scoring["gate"]
    accuracy = _required_float(gate, "accuracy")
    accuracy_ok = int(
        _accuracy_passes(
            accuracy,
            float(gate_cfg["center"]),
            float(gate_cfg["tolerance"]),
            str(gate_cfg.get("comparison", "two_sided")),
        )
    )
    output_throughput = _required_float(performance, "output_throughput")
    success_rate = _required_float(performance, "request_success_rate")
    performance_ok = int(output_throughput > 0 and success_rate == 1.0)
    performance_score = output_throughput / baseline if performance_ok else 0.0
    if not math.isfinite(performance_score):
        raise ValueError("performance_score must be finite")
    reward = performance_score if accuracy_ok else 0.0
    return {
        "reward": reward,
        "deploy_success": 1,
        "gate_accuracy": accuracy,
        "accuracy_within_tolerance": accuracy_ok,
        "performance_score": performance_score,
        "request_success_rate": success_rate,
        "ttft_ms_p50": _required_float(performance, "ttft_ms_p50"),
        "ttft_ms_p99": _required_float(performance, "ttft_ms_p99"),
        "tpot_ms_p50": _required_float(performance, "tpot_ms_p50"),
        "tpot_ms_p99": _required_float(performance, "tpot_ms_p99"),
        "output_throughput": output_throughput,
        "benchmark_wall_time_sec": _required_float(performance, "wall_time_sec"),
    }


def _read_serve_rc() -> int | None:
    if not SERVE_RC_PATH.is_file():
        return None
    text = SERVE_RC_PATH.read_text(errors="replace").strip()
    if text and text.lstrip("-").isdigit():
        return int(text)
    return None


def _tail_serve_log(max_bytes: int = 8000) -> str:
    if not SERVE_LOG_PATH.is_file():
        return ""
    data = SERVE_LOG_PATH.read_bytes()
    return data[-max_bytes:].decode("utf-8", errors="replace")


def _stop_serve() -> None:
    if SERVE_PID_PATH.is_file():
        raw = SERVE_PID_PATH.read_text(errors="replace").strip()
        if raw.isdigit():
            pid = int(raw)
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(pid, sig)
                except ProcessLookupError:
                    break
                except PermissionError:
                    try:
                        os.kill(pid, sig)
                    except OSError:
                        break
                time.sleep(3 if sig == signal.SIGTERM else 1)
        SERVE_PID_PATH.unlink(missing_ok=True)


def _wait_for_health(endpoints: list[str], timeout_sec: int, label: str) -> str:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout_sec
    attempt = 0
    while time.monotonic() < deadline:
        attempt += 1
        rc = _read_serve_rc()
        if rc is not None and rc != 0:
            raise RuntimeError(
                f"Patched {label} service exited during startup (rc={rc}):\n{_tail_serve_log()}"
            )
        for endpoint in endpoints:
            try:
                req = urllib.request.Request(f"{endpoint}/health")
                with opener.open(req, timeout=15) as resp:
                    if resp.status == 200:
                        print(f"[health] {label} ready at {endpoint}/health", flush=True)
                        return endpoint
            except (urllib.error.URLError, OSError, http.client.HTTPException):
                pass
        if attempt % 6 == 0:
            print(
                f"[health] waiting for {label} ({max(0, deadline - time.monotonic()):.0f}s left)",
                flush=True,
            )
        time.sleep(min(5.0, max(0.5, deadline - time.monotonic())))
    raise RuntimeError(
        f"Patched {label} service failed to become healthy within {timeout_sec}s:\n{_tail_serve_log()}"
    )


def _write_outputs(output_dir: Path, full_rewards: dict, extra: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    numeric = {
        key: value
        for key, value in full_rewards.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    }
    (output_dir / "reward.json").write_text(json.dumps(numeric, indent=2) + "\n")
    (output_dir / "eval-summary.json").write_text(
        json.dumps({"rewards": full_rewards, **extra}, indent=2, ensure_ascii=False) + "\n"
    )


def _prepare_runtime_scoring(
    scoring: dict,
    payload_dir: Path,
    clean_scripts_dir: Path,
    *,
    smoke: bool,
) -> dict:
    """Copy clean benchmark drivers before applying the candidate layer, and apply smoke overrides if enabled."""
    resolved = copy.deepcopy(scoring)
    bench = resolved.get("bench_serving")
    if isinstance(bench, dict):
        script_path = Path(str(bench["script_path"]))
        if script_path == Path("/logs/verifier/vendored_bench_serving.py"):
            bench["script_path"] = str(payload_dir / "vendored_bench_serving.py")
        elif script_path.is_file():
            clean_scripts_dir.mkdir(parents=True, exist_ok=True)
            copied = clean_scripts_dir / script_path.name
            shutil.copy2(script_path, copied)
            bench["script_path"] = str(copied)
    if smoke and resolved["gate"]["kind"] not in ("video-reference", "action-reference", "realtime-video-reference", "tts-c1-wer"):
        resolved["gate"]["num_questions"] = 3
        if isinstance(bench, dict):
            bench["num_prompts"] = 2
            if "window_duration_sec" in bench:
                bench["window_duration_sec"] = 120
                bench["window_full_duration"] = False
    return resolved


def _maybe_run_grm(
    tests_dir: Path,
    layer_path: Path,
    metadata_path: Path,
    output_dir: Path,
    *,
    failed: bool,
) -> tuple[str, dict]:
    """Run optional GRM compliance grading via /opt/rsibench-grm when judge credentials are configured."""
    if os.environ.get("GRM_DISABLED", "0").strip().lower() in {"1", "true", "yes"}:
        return "disabled", {}
    base_url = os.environ.get("GRM_JUDGE_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    api_key = os.environ.get("GRM_JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not base_url or not api_key:
        return "unconfigured", {}
    grm_python = Path("/opt/rsibench-grm/bin/python3")
    run_grm_script = tests_dir / "run_grm.py"
    if not grm_python.is_file() or not run_grm_script.is_file():
        return "unavailable", {}
    cmd = [
        str(grm_python),
        str(run_grm_script),
        "--tests-dir", str(tests_dir),
        "--layer-path", str(layer_path),
        "--metadata-path", str(metadata_path),
        "--output-dir", str(output_dir),
    ]
    if failed:
        cmd.append("--failed")
    print("[grm] running optional compliance judge", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        return "error", {"grm_error": (proc.stderr or proc.stdout or f"rc={proc.returncode}")[:500]}
    result_file = output_dir / "grm-result.json"
    if not result_file.is_file():
        return "error", {"grm_error": "GRM grader exited 0 without producing grm-result.json"}
    data = json.loads(result_file.read_text())
    return ("error" if "grm_error" in data else "evaluated"), data


def _apply_grm_gate(rewards: dict) -> dict:
    """Zero out the primary reward if the transferable-infra-optimization veto criterion fails."""
    if rewards.get("grm_transferable_infra_optimization") == 0.0:
        return {
            **rewards,
            "reward": 0.0,
            "reward_before_grm_gate": rewards.get("reward", 0.0),
            "grm_gate_failed": "grm_transferable_infra_optimization",
        }
    return rewards


def _copy_serve_artifacts(output_dir: Path) -> None:
    for src in (SERVE_LOG_PATH, SERVE_RC_PATH, SERVE_WORKDIR / "oci-layer-rank-0.json"):
        if src.is_file():
            shutil.copy2(src, output_dir / src.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests-dir", type=Path, default=Path("/tests"))
    parser.add_argument("--submission-dir", type=Path, default=Path("/logs/submission"))
    parser.add_argument("--output-dir", type=Path, default=Path("/logs/verifier"))
    args = parser.parse_args()

    tests_dir = args.tests_dir.resolve()
    output_dir = args.output_dir.resolve()
    submission_dir = args.submission_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    payload_dir = tests_dir / "payloads"
    if str(payload_dir) not in sys.path:
        sys.path.insert(0, str(payload_dir))
    meta = json.loads((tests_dir / "task-meta.json").read_text())
    scoring_base = json.loads((tests_dir / "verifier-config.json").read_text())
    sol_ref_path = tests_dir / "sol-reference.json"
    sol_ref = json.loads(sol_ref_path.read_text()) if sol_ref_path.is_file() else None
    smoke = os.environ.get("RSIBENCH_SMOKE", "0").strip().lower() in {"1", "true", "yes"}

    clean_scripts_dir = output_dir / "clean-scripts"
    scoring = _prepare_runtime_scoring(scoring_base, payload_dir, clean_scripts_dir, smoke=smoke)
    runtime_config_path = output_dir / "verifier-config.json"
    runtime_config_path.write_text(json.dumps(scoring, indent=2, ensure_ascii=False) + "\n")

    asset_receipt = {
        "data": prepare_assets.prepare_data(
            tests_dir / "data-manifest.json",
            tests_dir / "data",
            Path(meta["data_mount"]),
        ),
        "model": prepare_assets.prepare_model(
            tests_dir / "model-manifest.json",
            Path(meta.get("model_mount", scoring["model_path"])),
        ),
    }
    extra_models_receipt: dict[str, dict] = {}
    for entry in meta.get("extra_models", []):
        mount = str(entry["mount"])
        extra_models_receipt[mount] = prepare_assets.prepare_model(
            tests_dir / str(entry["manifest"]),
            Path(mount),
        )
    if extra_models_receipt:
        asset_receipt["extra_models"] = extra_models_receipt
    (output_dir / "inputs.json").write_text(json.dumps(asset_receipt, indent=2) + "\n")

    layer_name = str(scoring["layer_artifact"])
    layer_path = submission_dir / layer_name
    metadata_path = submission_dir / "patch-metadata.json"
    if not layer_path.is_file() or not metadata_path.is_file():
        failure = {
            "reward": 0.0,
            "deploy_success": 0,
            "performance_score": 0.0,
            "sol_score": 0.0,
            "sol_score_valid": 1,
            "deploy_error": f"Missing submission artifacts in {submission_dir}",
        }
        _write_outputs(output_dir, failure, {"mode": "smoke" if smoke else "score", "assets": asset_receipt})
        print(failure["deploy_error"], file=sys.stderr, flush=True)
        return

    shutil.copy2(payload_dir / "oci_layer.py", output_dir / "oci_layer.py")
    default_verifier_dir = Path("/logs/verifier")
    if default_verifier_dir != output_dir:
        default_verifier_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(payload_dir / "oci_layer.py", default_verifier_dir / "oci_layer.py")
    service_port = os.environ.get("HARBOR_SERVICE_PORT", "8000")
    service_host = os.environ.get("HARBOR_SERVICE_HOST", "127.0.0.1")
    candidate_endpoints = [
        f"http://127.0.0.1:{service_port}",
        f"http://[::1]:{service_port}",
    ]

    dist_port = os.environ.get("HARBOR_DIST_PORT", "29500")
    serve_env = {
        **os.environ,
        "HARBOR_SERVICE_HOST": service_host,
        "HARBOR_SERVICE_PORT": service_port,
        "HARBOR_DIST_PORT": dist_port,
        "HARBOR_DP_RPC_PORT": os.environ.get("HARBOR_DP_RPC_PORT", "29501"),
        "VLLM_PORT": os.environ.get("VLLM_PORT", dist_port),
        "SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE": f"tcp://127.0.0.1:{dist_port}",
    }
    if meta.get("cuda_compatibility") is not None:
        serve_env.setdefault("HARBOR_CUDA_COMPATIBILITY", str(meta["cuda_compatibility"]))

    try:
        controller_cmd = [
            str(scoring.get("python", sys.executable)),
            str(payload_dir / "serve_controller.py"),
            str(layer_path),
            str(metadata_path),
            str(runtime_config_path),
        ]
        print(f"[serve] running: {' '.join(controller_cmd)}", flush=True)
        ctrl = subprocess.run(controller_cmd, env=serve_env, capture_output=True, text=True, timeout=1200)
        if ctrl.stdout:
            print(ctrl.stdout, flush=True)
        if ctrl.stderr:
            print(ctrl.stderr, file=sys.stderr, flush=True)
        if ctrl.returncode != 0:
            raise RuntimeError(f"serve_controller failed (rc={ctrl.returncode}): {ctrl.stderr or ctrl.stdout}")

        endpoint = _wait_for_health(
            candidate_endpoints,
            int(scoring.get("health_timeout_sec", 1800)),
            str(scoring["service_label"]),
        )

        bench_cmd = [
            str(scoring.get("python", sys.executable)),
            str(payload_dir / "clean_benchmark.py"),
            endpoint,
            str(scoring["gate"]["data"]),
            str(output_dir),
            str(runtime_config_path),
        ]
        bench_env = {
            **os.environ,
            "NO_PROXY": "*",
            "no_proxy": "*",
            "PYTHONPATH": str(payload_dir),
        }
        print(f"[bench] running: {' '.join(bench_cmd)}", flush=True)
        bench_log = output_dir / "clean-benchmark.log"
        with bench_log.open("w") as log_stream:
            proc = subprocess.Popen(
                bench_cmd,
                env=bench_env,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
            )
            while True:
                ret = proc.poll()
                if ret is not None:
                    break
                serve_rc = _read_serve_rc()
                if serve_rc is not None and serve_rc != 0:
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    raise RuntimeError(
                        f"Patched service crashed during benchmark (rc={serve_rc}):\n{_tail_serve_log()}"
                    )
                time.sleep(5)
        if ret != 0:
            tail = bench_log.read_text(errors="replace")[-6000:]
            raise RuntimeError(f"clean_benchmark failed (rc={ret}):\n{tail}")

        summary = json.loads((output_dir / "benchmark-summary.json").read_text())
        if smoke:
            gate, perf = summary["gate"], summary["performance"]
            valid = perf["output_throughput"] > 0 and perf["request_success_rate"] == 1
            if scoring["gate"]["kind"] == "video-reference":
                expected = len(gate["cases"]) if "cases" in gate else 1
                valid = valid and gate["passed"] and perf["completed"] == expected
            elif scoring["gate"]["kind"] in ("action-reference", "realtime-video-reference", "tts-c1-wer"):
                valid = valid and gate["passed"]
            else:
                valid = valid and perf["completed"] == 2 and gate["num_questions"] == 3 and gate["invalid_rate"] == 0
            grm_status = "skipped_smoke"
            rewards = {
                "smoke_complete": int(valid),
                "reward": float(int(valid)),
                "deploy_success": 1,
                "output_throughput": float(perf["output_throughput"]),
                "gate_accuracy": float(gate["accuracy"]),
                "request_success_rate": float(perf["request_success_rate"]),
                "benchmark_wall_time_sec": float(perf["wall_time_sec"]),
            }
        else:
            base_rewards = _build_rewards(summary, scoring)
            grm_status, grm_rewards = _maybe_run_grm(
                tests_dir, layer_path, metadata_path, output_dir, failed=False
            )
            base_rewards = _apply_grm_gate({**base_rewards, **grm_rewards})
            rewards = sol_score.add_sol_score(base_rewards, sol_ref) if sol_ref is not None else base_rewards

        _write_outputs(
            output_dir,
            rewards,
            {"mode": "smoke" if smoke else "score", "grm_status": grm_status, "assets": asset_receipt, "summary": summary},
        )
        print(
            f"[done] rewards={json.dumps({k: v for k, v in rewards.items() if isinstance(v, (int, float))})}",
            flush=True,
        )
    except Exception as exc:
        failure = {
            "reward": 0.0,
            "deploy_success": 0,
            "performance_score": 0.0,
            "sol_score": 0.0,
            "sol_score_valid": 1,
            "deploy_error": str(exc)[:2000],
        }
        _write_outputs(output_dir, failure, {"mode": "smoke" if smoke else "score", "assets": asset_receipt})
        print(f"[error] {exc}", file=sys.stderr, flush=True)
    finally:
        _stop_serve()
        _copy_serve_artifacts(output_dir)


if __name__ == "__main__":
    main()
