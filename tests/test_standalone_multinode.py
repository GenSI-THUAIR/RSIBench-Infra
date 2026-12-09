"""Per-node behaviour of the standalone evaluator: rank topology, worker holds, and receipts."""
from __future__ import annotations

import json
from pathlib import Path
import time

import pytest

from scripts.release.build_standalone_bundle import build_bundle
from verify.standalone import run_eval

ROOT = Path(__file__).resolve().parents[1]
MULTI_NODE_TASK = "infer-glm5p3-744b"
SINGLE_NODE_TASK = "infer-qwen3p8-27b"


def scoring_of(task_id: str) -> dict:
    return json.loads((ROOT / "tasks" / task_id / "tests/verifier-config.json").read_text())


def serve_workdir(monkeypatch, tmp_path: Path, rank: int = 0) -> run_eval.ServePaths:
    """Point the module at a temporary serve work directory and return one rank's paths."""
    workdir = tmp_path / "deploy"
    workdir.mkdir(exist_ok=True)
    monkeypatch.setattr(run_eval, "SERVE_WORKDIR", workdir)
    return run_eval.serve_paths(rank)


def test_serve_paths_are_distinct_per_rank(monkeypatch, tmp_path):
    head = serve_workdir(monkeypatch, tmp_path, 0)
    worker = serve_workdir(monkeypatch, tmp_path, 3)

    assert head.rank == 0 and worker.rank == 3
    assert head.pid.name == "rank-0.pid" and worker.pid.name == "rank-3.pid"
    assert worker.log.name == "rank-3.log" and worker.rc.name == "rank-3.rc"
    assert worker.layer.name == "oci-layer-rank-3.json"
    assert len({*head, *worker} & {head.rank, worker.rank}) == 2
    assert all(path.parent == tmp_path / "deploy" for path in (head.pid, worker.layer))


def test_single_node_task_only_accepts_rank_zero():
    scoring = scoring_of(SINGLE_NODE_TASK)
    assert run_eval._serve_topology(scoring, 0, "") == (1, [])

    with pytest.raises(ValueError, match="this task serves on a single node"):
        run_eval._serve_topology(scoring, 1, "head.example")


@pytest.mark.parametrize("rank", [0, 1])
def test_per_pod_task_passes_rank_and_head_to_the_controller(rank):
    scoring = scoring_of(MULTI_NODE_TASK)
    node_count, extra = run_eval._serve_topology(scoring, rank, "head.example")

    assert node_count == 2
    assert extra == ["--rank", str(rank), "--head-ip", "head.example"]


def test_per_pod_task_rejects_an_unusable_topology():
    scoring = scoring_of(MULTI_NODE_TASK)

    with pytest.raises(ValueError, match="out of range for serve_node_count=2"):
        run_eval._serve_topology(scoring, 2, "head.example")
    with pytest.raises(ValueError, match="HARBOR_MASTER_ADDR"):
        run_eval._serve_topology(scoring, 1, "")
    with pytest.raises(ValueError, match="only supports 'per-pod' serving"):
        run_eval._serve_topology({**scoring, "serve_launch_mode": "ray"}, 1, "head.example")
    with pytest.raises(ValueError, match="only supports 'per-pod' serving"):
        run_eval._serve_topology({"serve_node_count": 2}, 1, "head.example")
    with pytest.raises(ValueError, match="serve_node_count must be at least 1"):
        run_eval._serve_topology({"serve_node_count": 0}, 0, "head.example")


def test_worker_hold_budget_covers_health_gate_and_benchmark():
    scoring = scoring_of(MULTI_NODE_TASK)
    assert run_eval._worker_hold_budget(scoring) == (
        10800 + run_eval.DEFAULT_GATE_TIMEOUT_SEC + 3600 + run_eval.WORKER_HOLD_MARGIN_SEC
    )
    assert run_eval._worker_hold_budget(
        {"health_timeout_sec": 600, "gate_timeout_sec": 1200, "bench_serving": {"window_duration_sec": 60}}
    ) == 600 + 1200 + 60 + run_eval.WORKER_HOLD_MARGIN_SEC
    assert run_eval._worker_hold_budget({}) == (
        1800
        + run_eval.DEFAULT_GATE_TIMEOUT_SEC
        + run_eval.DEFAULT_BENCH_WINDOW_SEC
        + run_eval.WORKER_HOLD_MARGIN_SEC
    )


@pytest.mark.parametrize(
    ("rc", "waited", "expected"),
    [
        (None, 900.0, "timeout"),
        (1, 12.0, "error"),
        (137, 12.0, "error"),
        (1, 600.0, "exited"),
        (0, 3.0, "exited"),
        (0, 600.0, "exited"),
    ],
)
def test_worker_exit_classification(rc, waited, expected):
    assert run_eval._classify_worker_exit(rc, waited, startup_window_sec=120) == expected


def test_hold_returns_as_soon_as_the_service_exits(monkeypatch, tmp_path):
    paths = serve_workdir(monkeypatch, tmp_path, 1)
    paths.rc.write_text("0\n")

    rc, waited = run_eval._hold_worker_service(paths, budget_sec=600, poll_sec=0.01)
    assert rc == 0 and waited < 5


def test_hold_gives_up_when_the_budget_expires(monkeypatch, tmp_path):
    paths = serve_workdir(monkeypatch, tmp_path, 1)
    started = time.monotonic()

    rc, waited = run_eval._hold_worker_service(paths, budget_sec=1, poll_sec=0.01)
    assert rc is None
    assert 1 <= waited <= time.monotonic() - started + 1


def test_worker_receipt_records_a_startup_failure(monkeypatch, tmp_path):
    paths = serve_workdir(monkeypatch, tmp_path, 1)
    paths.rc.write_text("1\n")
    paths.log.write_text("CUDA error: peer mapping resources exhausted\n")
    output_dir = tmp_path / "out"

    with pytest.raises(SystemExit) as exit_info:
        run_eval._serve_as_worker(
            scoring_of(MULTI_NODE_TASK),
            paths,
            output_dir,
            "head.example",
            budget_sec=5,
            assets={"model": {"verified": 1}},
        )

    assert exit_info.value.code == 1
    receipt = json.loads((output_dir / "serve-worker.json").read_text())
    assert receipt["schema"] == run_eval.WORKER_SCHEMA
    assert (receipt["rank"], receipt["status"], receipt["service_exit_code"]) == (1, "error", 1)
    assert receipt["head_addr"] == "head.example"
    assert receipt["hold_budget_sec"] == 5
    assert "peer mapping resources exhausted" in receipt["error"]
    assert receipt["assets"] == {"model": {"verified": 1}}
    assert not (output_dir / "reward.json").exists()


def test_worker_receipt_records_a_normal_teardown(monkeypatch, tmp_path):
    paths = serve_workdir(monkeypatch, tmp_path, 1)
    paths.rc.write_text("0\n")
    output_dir = tmp_path / "out"

    with pytest.raises(SystemExit) as exit_info:
        run_eval._serve_as_worker(
            scoring_of(MULTI_NODE_TASK), paths, output_dir, "head.example", budget_sec=0, assets={}
        )

    assert exit_info.value.code == 0
    receipt = json.loads((output_dir / "serve-worker.json").read_text())
    assert receipt["status"] == "exited" and "error" not in receipt
    # budget_sec=0 means "derive the budget from the task timeouts".
    assert receipt["hold_budget_sec"] == run_eval._worker_hold_budget(scoring_of(MULTI_NODE_TASK))


def test_serve_artifacts_are_collected_per_rank(monkeypatch, tmp_path):
    paths = serve_workdir(monkeypatch, tmp_path, 2)
    paths.log.write_text("service log\n")
    paths.rc.write_text("0\n")
    paths.layer.write_text("{}\n")
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    run_eval._copy_serve_artifacts(output_dir, paths)
    assert {path.name for path in output_dir.iterdir()} == {
        "rank-2.log",
        "rank-2.rc",
        "oci-layer-rank-2.json",
    }


def test_stop_serve_clears_a_stale_pid_file(monkeypatch, tmp_path):
    paths = serve_workdir(monkeypatch, tmp_path, 0)
    # A non-numeric pid file cannot be signalled, but it must not survive the run either.
    paths.pid.write_text("not-a-pid\n")

    run_eval._stop_serve(paths)
    assert not paths.pid.exists()
    run_eval._stop_serve(paths)


def bundle_for(tmp_path: Path, task_id: str) -> Path:
    return Path(build_bundle(ROOT / "tasks" / task_id, output_dir=tmp_path / "bundle")["output"])


def run_main(monkeypatch, tests_dir: Path, submission_dir: Path, output_dir: Path, *extra: str) -> None:
    """Run the evaluator entry point with asset verification stubbed out."""
    monkeypatch.setattr(run_eval.prepare_assets, "prepare_model", lambda *a, **k: {"stub": "model"})
    monkeypatch.setattr(run_eval.prepare_assets, "prepare_data", lambda *a, **k: {"stub": "data"})
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_eval.py",
            "--tests-dir",
            str(tests_dir),
            "--submission-dir",
            str(submission_dir),
            "--output-dir",
            str(output_dir),
            *extra,
        ],
    )
    run_eval.main()


def test_head_node_reports_a_missing_submission_and_still_collects_artifacts(monkeypatch, tmp_path):
    paths = serve_workdir(monkeypatch, tmp_path, 0)
    paths.log.write_text("no service was started\n")
    output_dir = tmp_path / "out"

    run_main(
        monkeypatch,
        bundle_for(tmp_path, MULTI_NODE_TASK),
        tmp_path / "submission",
        output_dir,
        "--head-addr",
        "head.example",
    )

    reward = json.loads((output_dir / "reward.json").read_text())
    assert reward["deploy_success"] == 0 and reward["reward"] == 0.0
    summary = json.loads((output_dir / "eval-summary.json").read_text())
    assert "Missing submission artifacts" in summary["rewards"]["deploy_error"]
    assert summary["assets"]["data"] == {"stub": "data"}
    # The run must reach the cleanup path, which copies this rank's service artifacts.
    assert (output_dir / "rank-0.log").read_text() == "no service was started\n"
    assert json.loads((output_dir / "inputs.json").read_text())["model"] == {"stub": "model"}


def test_worker_node_reports_a_missing_submission_with_a_worker_receipt(monkeypatch, tmp_path):
    serve_workdir(monkeypatch, tmp_path, 1)
    output_dir = tmp_path / "out"

    with pytest.raises(SystemExit) as exit_info:
        run_main(
            monkeypatch,
            bundle_for(tmp_path, MULTI_NODE_TASK),
            tmp_path / "submission",
            output_dir,
            "--serve-rank",
            "1",
            "--head-addr",
            "head.example",
        )

    assert exit_info.value.code == 1
    receipt = json.loads((output_dir / "serve-worker.json").read_text())
    assert receipt["schema"] == run_eval.WORKER_SCHEMA
    assert (receipt["rank"], receipt["status"]) == (1, "error")
    assert "Missing submission artifacts" in receipt["error"]
    assert not (output_dir / "reward.json").exists()
    # A non-head node never reads the evaluation inputs.
    assert json.loads((output_dir / "inputs.json").read_text())["data"] != {"stub": "data"}
