"""Boundary behaviour of the standalone evaluator.

Three areas that only show up on self-hosted clusters are covered here: the dual-stack health
probe of `run_eval.py`, installing the trusted layer applier when results go to a custom
`--output-dir`, and the concurrent SHA-256 verification of frozen assets in `prepare_assets.py`.
Everything runs offline: the HTTP stubs bind loopback, and no manifest resolves to a real model.
"""
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import socket
import threading

import pytest

from scripts.release.build_standalone_bundle import build_bundle
from verify.standalone import prepare_assets, run_eval

ROOT = Path(__file__).resolve().parents[1]
SINGLE_NODE_TASK = "infer-qwen3p8-27b"
MULTI_NODE_TASK = "infer-glm5p3-744b"
REPO_ID = "rsibench/demo-model"
REVISION = "a" * 40


@pytest.fixture(autouse=True)
def clean_asset_environment(monkeypatch):
    """Keep every case independent of the asset knobs a developer may have exported."""
    for name in (
        "RSIBENCH_VERIFY_WORKERS",
        "RSIBENCH_MODEL_CACHE_DIR",
        "RSIBENCH_OFFLINE",
        "RSIBENCH_HF_WORKERS",
    ):
        monkeypatch.delenv(name, raising=False)


# --------------------------------------------------------------------------------------------
# Health probing
# --------------------------------------------------------------------------------------------


def free_port() -> int:
    """Return a loopback port that nothing listens on."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture
def health_endpoint():
    """Start loopback HTTP stubs that answer /health with a chosen status code."""
    running: list[tuple[HTTPServer, threading.Thread]] = []

    def start(status: int = 200) -> str:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(status if self.path == "/health" else 404)
                self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        running.append((server, thread))
        return f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server, thread in running:
        server.shutdown()
        server.server_close()
        thread.join()


def serve_workdir(monkeypatch, tmp_path: Path, rank: int = 0) -> run_eval.ServePaths:
    """Point the module at a temporary serve work directory and return one rank's paths."""
    workdir = tmp_path / "deploy"
    workdir.mkdir(exist_ok=True)
    monkeypatch.setattr(run_eval, "SERVE_WORKDIR", workdir)
    return run_eval.serve_paths(rank)


def test_health_probe_returns_the_first_reachable_endpoint(health_endpoint, monkeypatch, tmp_path):
    paths = serve_workdir(monkeypatch, tmp_path)
    live = health_endpoint()
    dead = f"http://[::1]:{free_port()}"

    assert run_eval._wait_for_health([live, dead], 10, "stub", paths) == live
    assert run_eval._wait_for_health([dead, live], 10, "stub", paths) == live


def test_health_probe_ignores_proxy_environment(health_endpoint, monkeypatch, tmp_path):
    paths = serve_workdir(monkeypatch, tmp_path)
    live = health_endpoint()
    blackhole = f"http://127.0.0.1:{free_port()}"
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, blackhole)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)

    # The probe builds its own opener with an empty ProxyHandler, so a dead proxy cannot hide
    # a healthy service on loopback.
    assert run_eval._wait_for_health([live], 10, "stub", paths) == live


def test_health_probe_rejects_a_service_that_answers_with_an_error(health_endpoint, monkeypatch, tmp_path):
    paths = serve_workdir(monkeypatch, tmp_path)
    paths.log.write_text("engine is still loading weights\n")
    unhealthy = health_endpoint(status=503)

    with pytest.raises(RuntimeError) as failure:
        run_eval._wait_for_health([unhealthy], 1, "stub", paths)

    assert "failed to become healthy within 1s" in str(failure.value)
    assert "engine is still loading weights" in str(failure.value)


@pytest.mark.parametrize("rc", ["3", "-9"])
def test_health_probe_fails_fast_when_the_service_exits(rc, monkeypatch, tmp_path):
    paths = serve_workdir(monkeypatch, tmp_path)
    paths.rc.write_text(f"{rc}\n")
    paths.log.write_text("CUDA error: out of memory\n")

    with pytest.raises(RuntimeError) as failure:
        run_eval._wait_for_health([f"http://127.0.0.1:{free_port()}"], 600, "stub", paths)

    assert f"exited during startup (rc={int(rc)})" in str(failure.value)
    assert "CUDA error: out of memory" in str(failure.value)


def test_health_probe_defaults_to_the_rank_zero_artifacts(monkeypatch, tmp_path):
    paths = serve_workdir(monkeypatch, tmp_path, 0)
    paths.rc.write_text("4\n")

    # No ServePaths argument: the probe has to fall back to rank 0 of the serve work directory.
    with pytest.raises(RuntimeError, match=r"exited during startup \(rc=4\)"):
        run_eval._wait_for_health([f"http://127.0.0.1:{free_port()}"], 600, "stub")


@pytest.mark.parametrize(
    ("text", "expected"),
    [(None, None), ("", None), ("   \n", None), ("not-a-code\n", None), (" 7\n", 7), ("-9", -9)],
)
def test_serve_exit_code_is_read_only_from_an_integer_receipt(text, expected, monkeypatch, tmp_path):
    paths = serve_workdir(monkeypatch, tmp_path)
    if text is not None:
        paths.rc.write_text(text)

    assert run_eval._read_serve_rc(paths) == expected


def test_serve_log_tail_is_bounded_and_decodes_defensively(monkeypatch, tmp_path):
    paths = serve_workdir(monkeypatch, tmp_path)
    assert run_eval._tail_serve_log(paths) == ""

    paths.log.write_bytes(b"x" * 9000 + b"\xff\xfe" + b"tail marker")
    tail = run_eval._tail_serve_log(paths)
    assert tail.endswith("tail marker")
    # Undecodable bytes are replaced instead of raising, and only the last 8000 bytes are kept.
    assert "�" in tail
    assert tail.count("x") == 8000 - len(b"\xff\xfe") - len("tail marker")
    assert run_eval._tail_serve_log(paths, max_bytes=11) == "tail marker"


# --------------------------------------------------------------------------------------------
# Installing the trusted layer applier
# --------------------------------------------------------------------------------------------


def payload_with_helper(tmp_path: Path, body: str = "print('applier')\n") -> Path:
    payload_dir = tmp_path / "payloads"
    payload_dir.mkdir(parents=True, exist_ok=True)
    (payload_dir / "oci_layer.py").write_text(body)
    return payload_dir


def test_layer_helper_lands_in_the_output_and_the_fixed_controller_directory(monkeypatch, tmp_path):
    payload_dir = payload_with_helper(tmp_path)
    fixed = tmp_path / "logs/verifier"
    monkeypatch.setattr(run_eval, "DEFAULT_VERIFIER_DIR", fixed)
    output_dir = tmp_path / "results/rank-0"

    installed = run_eval._install_layer_helper(payload_dir, output_dir)

    assert installed == [output_dir / "oci_layer.py", fixed / "oci_layer.py"]
    source = (payload_dir / "oci_layer.py").read_bytes()
    assert all(target.read_bytes() == source for target in installed)


def test_layer_helper_is_installed_once_for_the_default_output_directory(monkeypatch, tmp_path):
    payload_dir = payload_with_helper(tmp_path)
    fixed = tmp_path / "logs/verifier"
    monkeypatch.setattr(run_eval, "DEFAULT_VERIFIER_DIR", fixed)

    assert run_eval._install_layer_helper(payload_dir, fixed) == [fixed / "oci_layer.py"]
    assert (fixed / "oci_layer.py").is_file()


def test_layer_helper_install_reports_a_blocked_controller_directory(monkeypatch, tmp_path):
    payload_dir = payload_with_helper(tmp_path)
    blocked = tmp_path / "read-only-mount"
    blocked.write_text("a regular file where the verifier directory is expected\n")
    monkeypatch.setattr(run_eval, "DEFAULT_VERIFIER_DIR", blocked / "verifier")
    output_dir = tmp_path / "results"

    with pytest.raises(RuntimeError) as failure:
        run_eval._install_layer_helper(payload_dir, output_dir)

    message = str(failure.value)
    assert str(blocked / "verifier/oci_layer.py") in message
    assert "serve_controller.py applies the submitted layer from" in message
    assert "custom --output-dir" in message


def test_layer_helper_install_reports_a_missing_payload(monkeypatch, tmp_path):
    payload_dir = tmp_path / "payloads"
    payload_dir.mkdir()
    monkeypatch.setattr(run_eval, "DEFAULT_VERIFIER_DIR", tmp_path / "logs/verifier")

    with pytest.raises(RuntimeError, match="Cannot install the trusted layer applier"):
        run_eval._install_layer_helper(payload_dir, tmp_path / "results")


@pytest.fixture(scope="module")
def bundles(tmp_path_factory) -> dict[str, Path]:
    """Build the standalone bundles used by the entry-point cases once per module."""
    root = tmp_path_factory.mktemp("bundles")
    return {
        task: Path(build_bundle(ROOT / "tasks" / task, output_dir=root / task)["output"])
        for task in (SINGLE_NODE_TASK, MULTI_NODE_TASK)
    }


def stage_submission(bundle: Path, directory: Path) -> Path:
    """Write a placeholder layer and metadata so the evaluator gets past the submission check."""
    scoring = json.loads((bundle / "verifier-config.json").read_text())
    directory.mkdir(parents=True, exist_ok=True)
    (directory / str(scoring["layer_artifact"])).write_bytes(b"placeholder layer")
    (directory / "patch-metadata.json").write_text(json.dumps({"layer_sha256": "0" * 64}) + "\n")
    return directory


def run_main(monkeypatch, tests_dir: Path, submission_dir: Path, output_dir: Path, *extra: str) -> None:
    """Run the evaluator entry point with asset verification and subprocesses stubbed out."""
    monkeypatch.setattr(run_eval.prepare_assets, "prepare_model", lambda *a, **k: {"stub": "model"})
    monkeypatch.setattr(run_eval.prepare_assets, "prepare_data", lambda *a, **k: {"stub": "data"})

    def no_subprocess(*args, **kwargs):
        raise AssertionError("the evaluator must not start a service before the applier is installed")

    monkeypatch.setattr(run_eval.subprocess, "run", no_subprocess)
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_eval.py",
            "--tests-dir", str(tests_dir),
            "--submission-dir", str(submission_dir),
            "--output-dir", str(output_dir),
            *extra,
        ],
    )
    run_eval.main()


def block_controller_dir(monkeypatch, tmp_path: Path) -> Path:
    blocked = tmp_path / "read-only-mount"
    blocked.write_text("a regular file where the verifier directory is expected\n")
    monkeypatch.setattr(run_eval, "DEFAULT_VERIFIER_DIR", blocked / "verifier")
    return blocked / "verifier"


def test_blocked_applier_install_is_scored_as_a_deploy_failure(bundles, monkeypatch, tmp_path):
    paths = serve_workdir(monkeypatch, tmp_path)
    paths.log.write_text("service was never started\n")
    block_controller_dir(monkeypatch, tmp_path)
    output_dir = tmp_path / "out"

    run_main(
        monkeypatch,
        bundles[SINGLE_NODE_TASK],
        stage_submission(bundles[SINGLE_NODE_TASK], tmp_path / "submission"),
        output_dir,
    )

    reward = json.loads((output_dir / "reward.json").read_text())
    assert (reward["deploy_success"], reward["reward"]) == (0, 0.0)
    summary = json.loads((output_dir / "eval-summary.json").read_text())
    assert "Cannot install the trusted layer applier" in summary["rewards"]["deploy_error"]
    # The applier still reached the output directory, and cleanup collected the service artifacts.
    assert (output_dir / "oci_layer.py").is_file()
    assert (output_dir / "rank-0.log").read_text() == "service was never started\n"


def test_blocked_applier_install_is_reported_in_a_worker_receipt(bundles, monkeypatch, tmp_path):
    serve_workdir(monkeypatch, tmp_path, 1)
    block_controller_dir(monkeypatch, tmp_path)
    output_dir = tmp_path / "out"

    with pytest.raises(SystemExit) as exit_info:
        run_main(
            monkeypatch,
            bundles[MULTI_NODE_TASK],
            stage_submission(bundles[MULTI_NODE_TASK], tmp_path / "submission"),
            output_dir,
            "--serve-rank", "1",
            "--head-addr", "head.example",
        )

    assert exit_info.value.code == 1
    receipt = json.loads((output_dir / "serve-worker.json").read_text())
    assert (receipt["rank"], receipt["status"]) == (1, "error")
    assert "Cannot install the trusted layer applier" in receipt["error"]
    assert not (output_dir / "reward.json").exists()


def test_vendored_benchmark_driver_is_resolved_against_the_bundle_payloads(bundles, tmp_path):
    scoring = json.loads((bundles[SINGLE_NODE_TASK] / "verifier-config.json").read_text())
    scoring = {
        **scoring,
        "bench_serving": {
            **scoring["bench_serving"],
            "script_path": str(run_eval.DEFAULT_VERIFIER_DIR / "vendored_bench_serving.py"),
        },
    }
    payload_dir = tmp_path / "payloads"

    resolved = run_eval._prepare_runtime_scoring(
        scoring, payload_dir, tmp_path / "clean-scripts", smoke=False
    )

    assert resolved["bench_serving"]["script_path"] == str(payload_dir / "vendored_bench_serving.py")
    assert scoring["bench_serving"]["script_path"].startswith(str(run_eval.DEFAULT_VERIFIER_DIR))


# --------------------------------------------------------------------------------------------
# Concurrent manifest verification
# --------------------------------------------------------------------------------------------


def build_tree(directory: Path, contents: dict[str, bytes]) -> dict:
    """Materialize files under a directory and return the frozen manifest describing them."""
    files = []
    for rel, data in contents.items():
        target = directory / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        files.append(
            {"path": rel, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        )
    return {"files": files, "total_bytes": sum(len(data) for data in contents.values())}


def sample_contents(count: int) -> dict[str, bytes]:
    return {f"shard-{index:02d}.bin": f"payload-{index:02d}".encode() for index in range(count)}


def write_manifest(path: Path, manifest: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def manifest_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_streaming_digest_matches_a_single_shot_digest(tmp_path):
    # Larger than the 4 MiB read window, so the chunked loop runs more than once.
    data = b"\x5a" * (4 * 1024 * 1024 + 7)
    target = tmp_path / "large.bin"
    target.write_bytes(data)

    assert prepare_assets.sha256_file(target) == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("workers", ["1", "4"])
def test_manifest_verification_accepts_a_matching_tree(workers, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("RSIBENCH_VERIFY_WORKERS", workers)
    manifest = build_tree(tmp_path / "data", sample_contents(25))

    prepare_assets.verify_manifest_dir(manifest, tmp_path / "data", label="data")

    out = capsys.readouterr().out
    assert "[data] verified 20/25" in out
    assert "[data] verified 25/25" in out


@pytest.mark.parametrize("workers", ["1", "4"])
def test_manifest_verification_detects_a_corrupt_file(workers, monkeypatch, tmp_path):
    monkeypatch.setenv("RSIBENCH_VERIFY_WORKERS", workers)
    manifest = build_tree(tmp_path / "data", sample_contents(6))
    # Same length, different bytes: only the digest can catch this.
    (tmp_path / "data/shard-03.bin").write_bytes(b"PAYLOAD-03")

    with pytest.raises(ValueError, match=r"model: SHA-256 mismatch for shard-03.bin"):
        prepare_assets.verify_manifest_dir(manifest, tmp_path / "data", label="model")


@pytest.mark.parametrize("workers", ["1", "4"])
def test_manifest_verification_detects_a_size_drift(workers, monkeypatch, tmp_path):
    monkeypatch.setenv("RSIBENCH_VERIFY_WORKERS", workers)
    manifest = build_tree(tmp_path / "data", sample_contents(6))
    (tmp_path / "data/shard-04.bin").write_bytes(b"short")

    with pytest.raises(ValueError, match=r"size mismatch for shard-04.bin: expected 10, got 5"):
        prepare_assets.verify_manifest_dir(manifest, tmp_path / "data", label="data")


@pytest.mark.parametrize("workers", ["1", "4"])
def test_manifest_verification_detects_a_missing_file(workers, monkeypatch, tmp_path):
    monkeypatch.setenv("RSIBENCH_VERIFY_WORKERS", workers)
    manifest = build_tree(tmp_path / "data", sample_contents(6))
    (tmp_path / "data/shard-05.bin").unlink()

    with pytest.raises(FileNotFoundError, match=r"data-source: missing file .*shard-05.bin"):
        prepare_assets.verify_manifest_dir(manifest, tmp_path / "data", label="data-source")


@pytest.mark.parametrize(
    ("configured", "files", "expected"),
    [("64", 3, 3), ("2", 12, 2), (None, 12, 8), (None, 3, 3), ("0", 3, None), ("-5", 3, None)],
)
def test_manifest_verification_clamps_the_worker_count(
    configured, files, expected, monkeypatch, tmp_path
):
    if configured is not None:
        monkeypatch.setenv("RSIBENCH_VERIFY_WORKERS", configured)
    pool_sizes: list[int | None] = []
    real_pool = prepare_assets.ThreadPoolExecutor

    class RecordingPool(real_pool):
        def __init__(self, max_workers=None, **kwargs):
            pool_sizes.append(max_workers)
            super().__init__(max_workers=max_workers, **kwargs)

    monkeypatch.setattr(prepare_assets, "ThreadPoolExecutor", RecordingPool)
    manifest = build_tree(tmp_path / "data", sample_contents(files))

    prepare_assets.verify_manifest_dir(manifest, tmp_path / "data", label="data")

    # A single worker takes the serial path and never builds a pool.
    assert pool_sizes == ([] if expected is None else [expected])


@pytest.mark.parametrize("unsafe", ["/etc/passwd", "../escape.bin", "nested/../../escape.bin", ""])
def test_manifest_verification_rejects_an_unsafe_entry_path(unsafe, tmp_path):
    manifest = {"files": [{"path": unsafe, "bytes": 1, "sha256": "0" * 64}]}

    with pytest.raises(ValueError, match="must be safe and relative"):
        prepare_assets.verify_manifest_dir(manifest, tmp_path, label="data")


@pytest.mark.parametrize("manifest", [{}, {"files": []}, {"files": "shard-00.bin"}, {"files": {}}])
def test_manifest_verification_requires_a_file_list(manifest, tmp_path):
    with pytest.raises(ValueError, match="data: manifest has no files"):
        prepare_assets.verify_manifest_dir(manifest, tmp_path, label="data")


# --------------------------------------------------------------------------------------------
# Staging evaluation inputs
# --------------------------------------------------------------------------------------------


def staged_data(tmp_path: Path, contents: dict[str, bytes] | None = None) -> tuple[Path, Path, Path]:
    """Return the manifest path, the bundled source directory, and the mount destination."""
    source = tmp_path / "bundle/data"
    manifest = build_tree(source, contents if contents is not None else sample_contents(4))
    return write_manifest(tmp_path / "bundle/data-manifest.json", manifest), source, tmp_path / "mnt/data"


def test_prepare_data_links_verified_inputs_and_records_a_marker(tmp_path):
    manifest_path, source, mount = staged_data(tmp_path)

    receipt = prepare_assets.prepare_data(manifest_path, source, mount)

    assert receipt == {
        "status": "linked",
        "mount": str(mount),
        "manifest_sha256": manifest_digest(manifest_path),
    }
    staged = sorted(path.name for path in mount.glob("shard-*.bin"))
    assert staged == sorted(sample_contents(4))
    assert all((mount / name).is_symlink() for name in staged)
    assert (mount / "shard-00.bin").resolve() == (source / "shard-00.bin").resolve()
    marker = json.loads((mount / ".rsibench-ready.json").read_text())
    assert marker == {"verified": True, "manifest_sha256": manifest_digest(manifest_path)}


def test_prepare_data_reports_a_ready_mount_but_still_rehashes_it(tmp_path):
    manifest_path, source, mount = staged_data(tmp_path)
    assert prepare_assets.prepare_data(manifest_path, source, mount)["status"] == "linked"

    receipt = prepare_assets.prepare_data(manifest_path, source, mount)
    assert receipt["status"] == "ready"

    # Silent corruption that preserves the file size must still fail the ready path.
    (source / "shard-01.bin").write_bytes(b"PAYLOAD-01")
    with pytest.raises(ValueError, match="data: SHA-256 mismatch for shard-01.bin"):
        prepare_assets.prepare_data(manifest_path, source, mount)


@pytest.mark.parametrize("damage", ["stale-marker", "corrupt-marker", "deleted-file", "size-drift"])
def test_prepare_data_relinks_an_unusable_mount(damage, tmp_path):
    manifest_path, source, mount = staged_data(tmp_path)
    prepare_assets.prepare_data(manifest_path, source, mount)
    marker = mount / ".rsibench-ready.json"

    if damage == "stale-marker":
        marker.write_text(json.dumps({"verified": True, "manifest_sha256": "0" * 64}) + "\n")
    elif damage == "corrupt-marker":
        marker.write_text("{not json")
    elif damage == "deleted-file":
        (mount / "shard-02.bin").unlink()
    else:
        (mount / "shard-02.bin").unlink()
        (mount / "shard-02.bin").write_bytes(b"truncated")

    receipt = prepare_assets.prepare_data(manifest_path, source, mount)

    assert receipt["status"] == "linked"
    assert (mount / "shard-02.bin").read_bytes() == (source / "shard-02.bin").read_bytes()
    assert json.loads(marker.read_text())["manifest_sha256"] == manifest_digest(manifest_path)


def test_prepare_data_replaces_a_conflicting_destination(tmp_path):
    manifest_path, source, mount = staged_data(tmp_path)
    mount.mkdir(parents=True)
    (mount / "shard-00.bin").write_bytes(b"stale copy")

    prepare_assets.prepare_data(manifest_path, source, mount)

    assert (mount / "shard-00.bin").resolve() == (source / "shard-00.bin").resolve()
    assert (mount / "shard-00.bin").read_bytes() == (source / "shard-00.bin").read_bytes()


def test_prepare_data_keeps_an_already_correct_link(tmp_path):
    manifest_path, source, mount = staged_data(tmp_path)
    prepare_assets.prepare_data(manifest_path, source, mount)
    (mount / ".rsibench-ready.json").unlink()
    before = (mount / "shard-00.bin").readlink()

    assert prepare_assets.prepare_data(manifest_path, source, mount)["status"] == "linked"
    assert (mount / "shard-00.bin").readlink() == before


def test_prepare_data_copies_when_symlinks_are_unavailable(monkeypatch, tmp_path):
    manifest_path, source, mount = staged_data(tmp_path)

    def no_symlinks(*args, **kwargs):
        raise OSError("symlinks are not supported on this filesystem")

    monkeypatch.setattr(prepare_assets.os, "symlink", no_symlinks)

    receipt = prepare_assets.prepare_data(manifest_path, source, mount)

    assert receipt["status"] == "linked"
    for name, data in sample_contents(4).items():
        assert not (mount / name).is_symlink()
        assert (mount / name).read_bytes() == data


def test_prepare_data_rejects_an_unsafe_manifest_before_touching_the_mount(tmp_path):
    manifest_path, source, mount = staged_data(tmp_path)
    manifest = json.loads(manifest_path.read_text())
    manifest["files"][0]["path"] = "../escape.bin"
    write_manifest(manifest_path, manifest)

    with pytest.raises(ValueError, match="must be safe and relative"):
        prepare_assets.prepare_data(manifest_path, source, mount)
    assert not mount.exists()


# --------------------------------------------------------------------------------------------
# Staging model weights without downloading anything
# --------------------------------------------------------------------------------------------


def model_manifest(path: Path, contents: dict[str, bytes], directory: Path, *, revision: str = REVISION) -> Path:
    manifest = {"repository": REPO_ID, "revision": revision, **build_tree(directory, contents)}
    return write_manifest(path, manifest)


def ready_marker(directory: Path, manifest_path: Path, *, digest: str | None = None) -> None:
    (directory / ".rsibench-ready.json").write_text(
        json.dumps(
            {"verified": True, "manifest_sha256": digest or manifest_digest(manifest_path)},
            sort_keys=True,
        )
        + "\n"
    )


def cache_dir_for(cache_root: Path) -> Path:
    return cache_root / f"{REPO_ID.replace('/', '--')}--{REVISION[:12]}"


@pytest.mark.parametrize("revision", ["main", "a" * 39, "A" * 40, "", "a" * 41])
def test_prepare_model_requires_a_pinned_commit_revision(revision, tmp_path):
    manifest_path = model_manifest(
        tmp_path / "model-manifest.json", sample_contents(2), tmp_path / "weights", revision=revision
    )

    with pytest.raises(ValueError, match="must be a 40-char commit SHA"):
        prepare_assets.prepare_model(manifest_path, tmp_path / "mnt/model")


def test_prepare_model_reuses_a_verified_target_directory(tmp_path):
    target = tmp_path / "mnt/model"
    manifest_path = model_manifest(tmp_path / "model-manifest.json", sample_contents(3), target)

    receipt = prepare_assets.prepare_model(manifest_path, target)

    assert receipt == {
        "status": "existing",
        "repository": REPO_ID,
        "revision": REVISION,
        "path": str(target),
        "manifest_sha256": manifest_digest(manifest_path),
    }
    # Reusing weights in place neither writes a readiness marker nor replaces the directory.
    assert not (target / ".rsibench-ready.json").exists()
    assert target.is_dir() and not target.is_symlink()


@pytest.mark.parametrize("damage", ["corrupt", "missing"])
def test_prepare_model_refuses_an_offline_download_for_a_mismatched_target(damage, monkeypatch, tmp_path):
    target = tmp_path / "mnt/model"
    manifest_path = model_manifest(tmp_path / "model-manifest.json", sample_contents(3), target)
    if damage == "corrupt":
        (target / "shard-01.bin").write_bytes(b"PAYLOAD-01")
    else:
        (target / "shard-01.bin").unlink()
    monkeypatch.setenv("RSIBENCH_OFFLINE", "1")

    with pytest.raises(RuntimeError) as failure:
        prepare_assets.prepare_model(manifest_path, target)

    message = str(failure.value)
    assert "RSIBENCH_OFFLINE is enabled" in message
    assert f"{REPO_ID}@{REVISION}" in message
    assert str(target) in message


def test_prepare_model_reuses_a_cache_directory_and_links_the_target(monkeypatch, tmp_path, capsys):
    cache_root = tmp_path / "cache"
    cache_dir = cache_dir_for(cache_root)
    manifest_path = model_manifest(tmp_path / "model-manifest.json", sample_contents(3), cache_dir)
    ready_marker(cache_dir, manifest_path)
    monkeypatch.setenv("RSIBENCH_MODEL_CACHE_DIR", str(cache_root))
    # A download attempt would raise instead of silently reaching the network.
    monkeypatch.setenv("RSIBENCH_OFFLINE", "1")
    target = tmp_path / "mnt/model"

    receipt = prepare_assets.prepare_model(manifest_path, target)

    # Reusing a cache is reported as such: an offline run never claims to have downloaded weights.
    assert receipt["status"] == "cached"
    assert receipt["path"] == str(target)
    assert target.is_symlink() and target.resolve() == cache_dir.resolve()
    assert "[model-cache] verified 3/3" in capsys.readouterr().out


@pytest.mark.parametrize("existing", ["directory", "symlink", "file"])
def test_prepare_model_replaces_an_unusable_target_with_the_cache_link(existing, monkeypatch, tmp_path):
    cache_root = tmp_path / "cache"
    cache_dir = cache_dir_for(cache_root)
    manifest_path = model_manifest(tmp_path / "model-manifest.json", sample_contents(3), cache_dir)
    ready_marker(cache_dir, manifest_path)
    monkeypatch.setenv("RSIBENCH_MODEL_CACHE_DIR", str(cache_root))
    monkeypatch.setenv("RSIBENCH_OFFLINE", "1")

    target = tmp_path / "mnt/model"
    target.parent.mkdir(parents=True)
    if existing == "directory":
        build_tree(target, {"shard-00.bin": b"stale weights"})
    elif existing == "symlink":
        other = tmp_path / "other-weights"
        other.mkdir()
        target.symlink_to(other)
    else:
        target.write_bytes(b"stale weights")

    receipt = prepare_assets.prepare_model(manifest_path, target)

    assert receipt["status"] == "cached"
    assert target.is_symlink() and target.resolve() == cache_dir.resolve()


@pytest.mark.parametrize("defect", ["empty", "stale-marker", "no-marker", "size-drift"])
def test_prepare_model_requires_a_complete_cache_when_offline(defect, monkeypatch, tmp_path):
    cache_root = tmp_path / "cache"
    cache_dir = cache_dir_for(cache_root)
    staging = tmp_path / "staging"
    manifest_path = model_manifest(tmp_path / "model-manifest.json", sample_contents(3), staging)
    cache_dir.mkdir(parents=True)
    if defect != "empty":
        build_tree(cache_dir, sample_contents(3))
        if defect == "stale-marker":
            ready_marker(cache_dir, manifest_path, digest="0" * 64)
        elif defect == "size-drift":
            ready_marker(cache_dir, manifest_path)
            (cache_dir / "shard-02.bin").write_bytes(b"truncated")
    monkeypatch.setenv("RSIBENCH_MODEL_CACHE_DIR", str(cache_root))
    monkeypatch.setenv("RSIBENCH_OFFLINE", "1")
    target = tmp_path / "mnt/model"

    with pytest.raises(RuntimeError) as failure:
        prepare_assets.prepare_model(manifest_path, target)

    message = str(failure.value)
    assert "RSIBENCH_OFFLINE is enabled" in message
    assert str(cache_dir) in message
    assert not target.exists()
