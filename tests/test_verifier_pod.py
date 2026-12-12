"""The shared verifier pod double is held against the transport and the driver it stands in for.

`tests/verifier_pod.py` answers the sandbox side of every check that drives a host-side verifier:
it records the remote commands it was sent, serves what a trusted driver published, and fails where
the real environment fails. A double that drifts from any of those turns a check of the verifier
into a check of the double, so each property is read from production here.

* `publish_benchmark` has to publish every artifact `InferVerifier._collect_clean_benchmark`
  downloads for every run, under the names `verify/inference/clean_benchmark.py` writes beside each
  other, and its two copies of the gate must pass the scoring-time reconciliation - a double whose
  copies disagreed, or that answered both paths with one document, would make that reconciliation
  unobservable;
* an artifact nobody published has to fail the way the real transport fails on one. The expected
  error is not asserted as a literal: `MLPlatformEnvironment.download_file` is driven against a
  staging exec that cannot read the path, and what it raises is what the double must raise;
* a local upload source that does not exist has to be refused the way `upload_file` refuses one.
  That is the single direction where a `FileNotFoundError` belongs, and a check that confuses it
  with an absent remote artifact would pass against a verifier that mishandles either.

The two artifact scans the fixtures read the route through are held here as well, because this is
where a collection can be driven. `tests.test_verifier_artifacts.unconditional_artifacts` sees only
a direct `download_file` call inside the collection step, so a required fetch delegated to a helper
would shrink the set both this double and the Harbor result fixture are measured against without
failing either. A passing collection is therefore driven against the double, and every artifact it
asked for has to be named by that scan or by the optional one.
"""
from __future__ import annotations

import ast
import asyncio
import inspect
import json
import logging
import textwrap
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from harbor.environments.base import ExecResult

from harbor_envs.abstract_mlplat.mlplatform_base import MLPlatformEnvironment
from tests.test_verifier_artifacts import unconditional_artifacts
from tests.verifier_pod import Call, VerifierPod, absent, raising, remote_path
from verify.inference.infer_verifier import InferVerifier, _published_gate_matches

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / 'verify/inference/clean_benchmark.py'
GATE = {'accuracy': 1.0, 'passed': True, 'count': 8}
SUMMARY = {'gate': GATE, 'performance': {'output_throughput': 420.0}}
PLAIN_CONFIG = SimpleNamespace(gate_kind='gsm8k-openai-chat', collect_video_outputs=False)


async def instant_sleep(delay, result=None):
    """Collapse the staging retry interval, so a spent retry is reached without waiting for it."""
    return result


def driver_artifacts() -> set[str]:
    """Name the files the trusted benchmark driver writes into its output directory.

    Read from the source of `verify/inference/clean_benchmark.py`: the double publishes artifacts
    under the names that driver wrote them, so a renamed artifact is a name no verifier downloads.
    """
    tree = ast.parse(DRIVER.read_text())
    return {node.right.value for node in ast.walk(tree)
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
            and isinstance(node.left, ast.Name) and node.left.id == 'output_dir'
            and isinstance(node.right, ast.Constant) and isinstance(node.right.value, str)}


def optional_artifacts() -> list[str]:
    """Name the artifacts the collection step only logs the absence of, for a plain gate kind."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(InferVerifier._collect_clean_benchmark)))
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == 'optional_names'):
            return [element.value for element in node.value.elts]
    return []


def collect(root: Path, pod: VerifierPod, logged: list[str]):
    """Drive one plain-gate collection against *pod*, recording the artifacts it reports missing."""
    verifier = SimpleNamespace(
        environment=pod,
        trial_paths=SimpleNamespace(verifier_dir=root),
        logger=SimpleNamespace(info=lambda *args: logged.append(args[-1])),
    )
    return asyncio.run(
        InferVerifier._collect_clean_benchmark(verifier, 0, {}, PLAIN_CONFIG)
    )


def requested(pod: VerifierPod) -> set[str]:
    """Name every artifact a driven collection asked *pod* for, on either download contract."""
    return {PurePosixPath(remote).name
            for remote in (*pod.downloads, *pod.completed_downloads)}


def served(pod: VerifierPod, remote: str, root: Path) -> bytes:
    """Download one remote path through the double and return the bytes it handed back."""
    local = root / PurePosixPath(remote).name
    asyncio.run(pod.download_file(remote_path(remote), local))
    return local.read_bytes()


def test_a_published_benchmark_carries_every_artifact_the_route_downloads_for_every_run():
    required = unconditional_artifacts()
    assert required, 'the collection step downloads no fixed artifact name; the scan is stale'
    pod = VerifierPod()
    pod.publish_benchmark(SUMMARY)
    assert pod.published() == required


def test_a_published_benchmark_uses_the_names_the_trusted_driver_writes():
    written = driver_artifacts()
    assert 'benchmark-summary.json' in written, 'the driver scan found no summary; it is stale'
    pod = VerifierPod()
    pod.publish_benchmark(SUMMARY)
    assert pod.published() <= written


def test_the_two_published_copies_reconcile_the_way_scoring_reconciles_them(tmp_path):
    pod = VerifierPod()
    pod.publish_benchmark(SUMMARY)
    summary = json.loads(served(pod, 'benchmark-summary.json', tmp_path))
    gate = json.loads(served(pod, 'gate-result.json', tmp_path))
    # The verifier refuses a run whose two copies disagree, so a double they would reject could
    # never stand in for a driver that published them.
    assert _published_gate_matches(summary['gate'], gate)
    assert gate == GATE


def test_a_check_may_omit_or_edit_the_gate_copy_it_names(tmp_path):
    edited = VerifierPod()
    edited.publish_benchmark(SUMMARY, gate_result={**GATE, 'accuracy': 0.5})
    assert not _published_gate_matches(SUMMARY['gate'],
                                       json.loads(served(edited, 'gate-result.json', tmp_path)))
    omitted = VerifierPod()
    omitted.publish_benchmark(SUMMARY, gate_result=None)
    assert omitted.published() == {'benchmark-summary.json'}
    # A run that measured nothing published no summary, and no gate document derived from one.
    unmeasured = VerifierPod()
    unmeasured.publish_benchmark(None)
    assert unmeasured.published() == set()


def test_an_artifact_is_served_by_its_own_remote_path(tmp_path):
    pod = VerifierPod()
    pod.publish('benchmark-summary.json', SUMMARY)
    pod.publish('video-outputs/case-1.mp4', b'media-bytes')
    pod.publish('/tmp/clean-benchmark.log', b'log-bytes')
    assert json.loads(served(pod, 'benchmark-summary.json', tmp_path)) == SUMMARY
    assert served(pod, 'video-outputs/case-1.mp4', tmp_path) == b'media-bytes'
    # An absolute path is published where it was named, not under the verifier log directory.
    assert served(pod, '/tmp/clean-benchmark.log', tmp_path) == b'log-bytes'
    assert pod.downloads == ['/logs/verifier/benchmark-summary.json',
                             '/logs/verifier/video-outputs/case-1.mp4',
                             '/tmp/clean-benchmark.log']
    assert pod.completed_downloads == []


def test_the_resumable_download_contract_is_recorded_apart_from_the_plain_one(tmp_path):
    pod = VerifierPod()
    pod.publish('video-evidence.json', {'cases': []})
    asyncio.run(pod.download_completed_file(remote_path('video-evidence.json'),
                                            tmp_path / 'video-evidence.json'))
    # Media and other finished files travel on their own contract, so a check can tell which one
    # a route used; both read from the same published bytes.
    assert pod.completed_downloads == ['/logs/verifier/video-evidence.json']
    assert pod.downloads == []
    assert json.loads((tmp_path / 'video-evidence.json').read_text()) == {'cases': []}


def test_an_unpublished_artifact_fails_the_way_the_real_transport_fails(tmp_path):
    remote = remote_path('performance.log')

    async def staging_cannot_read(command, timeout_sec=None, user=None):
        if command.startswith('rm -f'):
            # The staged copy is removed in a finally block, whether staging succeeded or not.
            return ExecResult(return_code=0, stdout='', stderr='')
        assert remote in command, 'the real transport stages the requested path'
        return ExecResult(return_code=1, stdout='',
                          stderr=f'gzip: {remote}: No such file or directory')

    transport = SimpleNamespace(_exec_cmd_platform=staging_cannot_read,
                                logger=logging.getLogger(__name__))
    with patch('asyncio.sleep', instant_sleep), pytest.raises(RuntimeError) as real:
        asyncio.run(MLPlatformEnvironment.download_file(transport, remote,
                                                        tmp_path / 'performance.log'))

    pod = VerifierPod()
    with pytest.raises(RuntimeError) as double:
        asyncio.run(pod.download_file(remote, tmp_path / 'performance.log'))
    assert str(double.value) == str(real.value) == str(absent(remote))
    # The staging retry is spent, not a missing local file: a verifier that reported the absence of
    # a remote artifact as a FileNotFoundError would be reporting the opposite direction.
    assert not isinstance(real.value, FileNotFoundError)
    assert not isinstance(double.value, FileNotFoundError)
    assert not (tmp_path / 'performance.log').exists()


def test_a_missing_local_upload_source_is_refused_the_way_the_environment_refuses_one(tmp_path):
    source = tmp_path / 'submission.tar.gz'
    destination = '/logs/verifier/submission.tar.gz'
    # The refusal happens before any pod attribute is read, so an empty stand-in reaches it.
    with pytest.raises(FileNotFoundError) as real:
        asyncio.run(MLPlatformEnvironment.upload_file(SimpleNamespace(), source, destination))
    pod = VerifierPod()
    with pytest.raises(FileNotFoundError) as double:
        asyncio.run(pod.upload_file(source, destination))
    assert str(double.value) == str(real.value)
    assert pod.uploads == {}

    source.write_bytes(b'submission-layer')
    asyncio.run(pod.upload_file(source, destination))
    # A readable source is recorded by destination, with the bytes that were sent.
    assert pod.uploads == {destination: b'submission-layer'}


def test_each_absent_optional_artifact_is_logged_while_the_run_still_collects(tmp_path):
    optional = optional_artifacts()
    assert optional, 'the collection step names no optional artifact; the scan is stale'
    logged: list[str] = []
    pod = VerifierPod()
    pod.publish_benchmark(SUMMARY)

    assert collect(tmp_path, pod, logged) == SUMMARY

    # Each optional artifact is attempted and its absence noted; none of them voids the run.
    assert logged == optional
    assert pod.downloads == ['/logs/verifier/gate-result.json',
                             *[remote_path(name) for name in optional],
                             '/logs/verifier/benchmark-summary.json']


def test_the_two_scans_account_for_every_artifact_a_passing_run_asks_for(tmp_path):
    logged: list[str] = []
    pod = VerifierPod()
    pod.publish_benchmark(SUMMARY)

    assert collect(tmp_path, pod, logged) == SUMMARY

    # The required scan reads direct `download_file` calls out of the collection step, so a fetch
    # delegated to a helper is invisible to it - and to the two fixture checks that measure a
    # published set against it. Holding the run that actually happened against both scans is what
    # keeps that gap closed: an artifact neither scan names is a download the fixtures were never
    # asked to carry, whether it arrived as a new required fetch or as a required one moved behind
    # a helper. Either way it belongs in the collection step as a direct download, or in the
    # optional list whose absence is only logged.
    unaccounted = requested(pod) - unconditional_artifacts() - set(optional_artifacts())
    assert unaccounted == set(), f'neither scan names {sorted(unaccounted)}'
    # And the required scan names nothing the run does not ask for, so a stale name cannot sit in
    # the set a fixture is obliged to publish.
    assert unconditional_artifacts() <= requested(pod)


def test_a_withheld_mandatory_artifact_is_not_absorbed_as_an_optional_one(tmp_path):
    logged: list[str] = []
    pod = VerifierPod()
    pod.publish_benchmark(SUMMARY, gate_result=None)
    with pytest.raises(RuntimeError, match='No such file or directory'):
        collect(tmp_path, pod, logged)
    assert logged == []


def test_a_command_is_answered_by_the_first_matching_handler_and_recorded_whole():
    pod = VerifierPod()
    pod.respond('tail -c', ExecResult(return_code=0, stdout='engine ready\n'))
    pod.respond('tail', ExecResult(return_code=9, stdout='unreachable'))
    pod.respond('rank-0.rc', raising(RuntimeError('pod already deleted')))

    answered = asyncio.run(pod.exec('tail -c 3000 /logs/verifier/clean-benchmark.log',
                                    cwd='/tmp', timeout_sec=120, pod_name='worker-0',
                                    env={'OMP_NUM_THREADS': '1'}))
    assert (answered.return_code, answered.stdout) == (0, 'engine ready\n')
    # A command no handler names exits clean, so a check programs only the evidence it cares about.
    assert asyncio.run(pod.exec('mkdir -p /logs/verifier')) == ExecResult(
        return_code=0, stdout='', stderr='')
    with pytest.raises(RuntimeError, match='pod already deleted'):
        asyncio.run(pod.exec('cat /logs/verifier/rank-0.rc'))

    assert pod.commands('tail -c') == [Call('tail -c 3000 /logs/verifier/clean-benchmark.log',
                                            '/tmp', 120, 'worker-0', {'OMP_NUM_THREADS': '1'})]
    assert [call.command for call in pod.calls] == [
        'tail -c 3000 /logs/verifier/clean-benchmark.log',
        'mkdir -p /logs/verifier',
        'cat /logs/verifier/rank-0.rc',
    ]
