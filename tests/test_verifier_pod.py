"""The shared verifier pod double is held against the transport and the driver it stands in for.

`tests/verifier_pod.py` answers the sandbox side of every check that drives a host-side verifier:
it records the remote commands it was sent, serves what a trusted driver published, and fails where
the real environment fails. A double that drifts from any of those turns a check of the verifier
into a check of the double, so each property is read from production here.

* `publish_benchmark` has to publish every artifact `InferVerifier._collect_clean_benchmark`
  downloads for a run of the gate kind it stands for, under the names
  `verify/inference/clean_benchmark.py` writes beside each other, and its two copies of the gate
  must pass the scoring-time reconciliation - a double whose copies disagreed, or that answered
  both paths with one document, would make that reconciliation unobservable;
* an artifact nobody published has to fail the way the real transport fails on one. The expected
  error is not asserted as a literal: `MLPlatformEnvironment.download_file` is driven against a
  staging exec that cannot read the path, and what it raises is what the double must raise;
* a local upload source that does not exist has to be refused the way `upload_file` refuses one.
  That is the single direction where a `FileNotFoundError` belongs, and a check that confuses it
  with an absent remote artifact would pass against a verifier that mishandles either.

The artifact scans the fixtures read the route through are held here as well, because this is where
a collection can be driven. `tests/collection_artifacts.py` reads the route's own source, so a
fetch it cannot see would shrink the set both this double and the Harbor result fixture are
measured against without failing either: a run is therefore driven for every gate kind that
collects an artifact of its own, and what it asked for has to be exactly what the scans name for
that kind - no more, so a stale name cannot sit in the obligation a fixture carries, and no less,
so a new fetch cannot arrive unaccounted for.
"""
from __future__ import annotations

import ast
import asyncio
import functools
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from harbor.environments.base import ExecResult

from harbor_envs.abstract_mlplat.mlplatform_base import MLPlatformEnvironment
from tests.collection_artifacts import gate_kinds, optional_artifacts, required_artifacts
from tests.verifier_artifacts import video_cases
from tests.verifier_pod import Call, VerifierPod, absent, raising, remote_path
from verify.inference.infer_verifier import GATE_KINDS, InferVerifier, _published_gate_matches

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / 'verify/inference/clean_benchmark.py'
GATE = {'accuracy': 1.0, 'passed': True, 'count': 8}
SUMMARY = {'gate': GATE, 'performance': {'output_throughput': 420.0}}
# The contract of a video-only task, as `tasks/infer-wan2p2ti2v-5b` declares it: a case list the
# driver publishes one file and one evidence record for. A video task that declares no mode - the
# shape `tasks/infer-minimaxh3-64b` carries - publishes a single file and no per-case manifest.
CASE_IDS = ['case-1', 'case-2']
VIDEO_CASES = video_cases(CASE_IDS)
VIDEO_ONLY = {'video_benchmark': {'mode': 'video-only', 'case_ids': CASE_IDS}}
SINGLE_FILE = {'video_benchmark': {}}
VIDEO_SUMMARY = {'gate': {'accuracy': 1.0, 'passed': True, 'mode': 'video-only',
                          'cases': VIDEO_CASES},
                 'performance': {'output_throughput': 6.6}}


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


@dataclass(frozen=True)
class Scenario:
    """One scored run as the collection step meets it: a gate kind, and the contract that reached it.

    A run is driven for each gate kind that collects an artifact of its own, because the artifacts
    of one kind are invisible on the route of another. Where a kind collects a different set in
    each of its modes - a video task returns either a per-case manifest or a single file - both
    modes are driven, and `withheld` names what the other one records, so the run is measured
    against the artifacts its own contract selects rather than against the union of the two.
    """

    label: str
    gate_kind: str
    summary: dict
    raw_cfg: dict = field(default_factory=dict)
    media: bool = False
    withheld: frozenset[str] = frozenset()

    @property
    def config(self) -> SimpleNamespace:
        """Return the verifier config this run is scored under."""
        return SimpleNamespace(gate_kind=self.gate_kind, collect_video_outputs=self.media)

    def optional(self) -> list[str]:
        """Name the artifacts this run attempts and only logs the absence of, in fetch order."""
        return [name for name in optional_artifacts(self.gate_kind) if name not in self.withheld]

    def expected(self) -> set[str]:
        """Name every artifact this run asks for, read from the scans and its own contract."""
        names = (required_artifacts(self.gate_kind) | set(self.optional())) - self.withheld
        if self.media:
            # One file per declared case, under a remote path built from the case ID: a fetch no
            # source scan can name, which is why `tests/test_clean_artifact_budget.py` prices that
            # transfer and drives it.
            names |= {PurePosixPath(case['file']).name for case in VIDEO_CASES}
        return names


PLAIN = Scenario('plain', 'gsm8k-openai-chat', SUMMARY)
VIDEO_ONLY_RUN = Scenario('video-only', 'video-reference', VIDEO_SUMMARY, raw_cfg=VIDEO_ONLY,
                          withheld=frozenset({'video-output.mp4'}))
SCENARIOS = (
    PLAIN,
    VIDEO_ONLY_RUN,
    Scenario('video-only with media', 'video-reference', VIDEO_SUMMARY, raw_cfg=VIDEO_ONLY,
             media=True, withheld=frozenset({'video-output.mp4'})),
    Scenario('single video file', 'video-reference', SUMMARY, raw_cfg=SINGLE_FILE,
             withheld=frozenset({'video-evidence.json'})),
    Scenario('action reference', 'action-reference', SUMMARY),
    Scenario('realtime video', 'realtime-video-reference', SUMMARY),
    Scenario('speech WER', 'tts-c1-wer', SUMMARY),
)


def collect(root: Path, pod: VerifierPod, logged: list[str], scenario: Scenario = PLAIN):
    """Drive one collection of *scenario* against *pod*, recording what it reports missing."""
    verifier = SimpleNamespace(
        environment=pod,
        trial_paths=SimpleNamespace(verifier_dir=root),
        logger=SimpleNamespace(info=lambda *args: logged.append(args[-1])),
    )
    # The manifest of a video-only run is fetched by a method of the verifier, so the real one is
    # bound to the stand-in: an artifact the step collects through a helper has to reach the pod
    # here, the way the scan follows it in the source.
    verifier._download_video_evidence = functools.partial(
        InferVerifier._download_video_evidence, verifier)
    root.mkdir(parents=True, exist_ok=True)
    return asyncio.run(
        InferVerifier._collect_clean_benchmark(verifier, 0, scenario.raw_cfg, scenario.config)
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


def test_a_published_benchmark_carries_every_artifact_a_run_of_its_kind_records():
    required = required_artifacts()
    assert required, 'the collection step downloads no fixed artifact name; the scan is stale'
    pod = VerifierPod()
    pod.publish_benchmark(SUMMARY)
    assert pod.published() == required
    # A gate kind that records evidence of its own publishes it from the same call, derived from
    # the summary the way its driver derives it, so a check driving such a run has nothing left to
    # assemble beside the route it stands for.
    video = VerifierPod()
    video.publish_benchmark(VIDEO_SUMMARY)
    assert video.published() == required_artifacts('video-reference')
    assert video.published() == required | {'video-evidence.json'}
    # Media is published per declared case, as a run that returns its files asks for those too.
    media = VerifierPod()
    media.publish_benchmark(VIDEO_SUMMARY, media=True)
    assert media.published() == video.published() | {
        PurePosixPath(case['file']).name for case in VIDEO_CASES}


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
    optional = PLAIN.optional()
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


@pytest.mark.parametrize('scenario', SCENARIOS, ids=lambda scenario: scenario.label)
def test_a_run_of_each_gate_kind_asks_for_exactly_what_the_scans_name_for_it(scenario, tmp_path):
    logged: list[str] = []
    pod = VerifierPod()
    pod.publish_benchmark(scenario.summary, media=scenario.media)

    assert collect(tmp_path, pod, logged, scenario) == scenario.summary

    # The scans read the route's source; this is the run that actually happened. An artifact they
    # do not name is a download the fixtures were never asked to carry - a new fetch, or one moved
    # behind a helper - and a name they hold that no run asks for is a stale obligation on every
    # fixture. Either direction is a drift between the route and what stands in for it.
    assert requested(pod) == scenario.expected()
    # Each optional artifact is attempted in the order the route lists it, and its absence noted;
    # none of them voids the run, which returned its summary above.
    assert logged == scenario.optional()


def test_a_run_is_driven_for_every_gate_kind_the_route_collects_an_artifact_for(tmp_path):
    kinds = gate_kinds()
    assert set(kinds) <= set(GATE_KINDS), 'the scan read a kind no verifier config can declare'
    # A gate kind the scans name but no scenario drives is the gap this table exists to close: its
    # artifacts would be read out of the source and never asked of the double, so a renamed or
    # withdrawn one would fail nothing. A new kind therefore belongs in `SCENARIOS`.
    driven: dict[str, set[str]] = {}
    for index, scenario in enumerate(SCENARIOS):
        pod = VerifierPod()
        pod.publish_benchmark(scenario.summary, media=scenario.media)
        collect(tmp_path / str(index), pod, [], scenario)
        driven.setdefault(scenario.gate_kind, set()).update(requested(pod))
    assert set(kinds) <= set(driven), f'no run is driven for {sorted(set(kinds) - set(driven))}'
    for kind in kinds:
        named = required_artifacts(kind) | set(optional_artifacts(kind))
        missing = named - driven[kind]
        assert missing == set(), f'no driven run of {kind} asks for {sorted(missing)}'


def test_a_withheld_mandatory_artifact_is_not_absorbed_as_an_optional_one(tmp_path):
    logged: list[str] = []
    pod = VerifierPod()
    pod.publish_benchmark(SUMMARY, gate_result=None)
    with pytest.raises(RuntimeError, match='No such file or directory'):
        collect(tmp_path / 'plain', pod, logged)
    assert logged == []
    # An artifact only one gate kind records is required just as firmly: the manifest of a
    # video-only run is fetched through a helper, and its absence raises there rather than being
    # logged like an optional one. A route that lost it would void every run of that kind.
    assert 'video-evidence.json' in required_artifacts('video-reference')
    withheld = VerifierPod()
    withheld.publish_benchmark(VIDEO_SUMMARY, evidence=None)
    with pytest.raises(RuntimeError, match='No such file or directory'):
        collect(tmp_path / 'video-only', withheld, logged, VIDEO_ONLY_RUN)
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
