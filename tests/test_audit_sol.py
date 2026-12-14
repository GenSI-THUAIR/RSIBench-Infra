"""Offline audit of recorded results: recomputed speedup, gates, and SOL identity.

The audit refuses nothing it can price: it files a verdict per check and hands a reviewer the
report, so the failing row is what a submission is held up by and the detail beside it is the whole
of what that reviewer is given. Each failure the tool can file is therefore driven below by a case
named for the receipt it plants, and the branches that file one name are held apart by the sentence
each one renders, so a reworded or newly added failure cannot ship with nothing reaching it.

An input it cannot price at all is raised instead, because there is no result to file a verdict
about: a path holding no recorded result, a reward record that is not an object, a receipt that
recorded no measurement, and a frozen contract naming neither a denominator quantity nor a gate are
turned down before any check is filed, and the command line prints that one sentence and exits 2.
The reading by filed failure accounts for none of them, which is how a refusal added beside them
ships driven by nothing, so they are driven here by cases of their own and read back the same way.
"""
import ast
import json
from pathlib import Path
import re

import pytest

from schemas.build import load_yaml
from schemas.sol_presets import sol_reference
from scripts.analysis import audit_sol
from tests.guide_tables import (Guide, driven, filed, filings, named_cases, rejections, stem,
                                verdicts)
from tests.verifier_artifacts import (DERIVED, write_documents, write_harbor_trial,
                                      write_standalone_output)
from verify.inference.infer_verifier import _build_rewards, _build_rollout_rewards
from verify.inference.sol_score import add_sol_score, reference_digest
from verify.training.rl_gate import evaluate_semantic_families, infra_error_result
from verify.training.train_verifier import _build_rewards as _build_training_rewards

ROOT = Path(__file__).resolve().parents[1]
AUDIT = 'scripts/analysis/audit_sol.py'
SUITE = 'tests/test_audit_sol.py'
GUIDE = Guide('docs/sol-audit.md')
LITE_TASK = 'infer-qwen3p8-27b'
H20_TASK = 'infer-glm5p3-744b'
TRAIN_TASK = 'train-mimo-7b-sft-fp8'
PRESET_TASKS = {
    'infer-qwen3p8-27b', 'infer-museglimmer-30b', 'infer-qwen3vl-32b',
    'infer-llada2p1mini-16b', 'infer-wan2p2ti2v-5b',
}
# The gate kind a curve result is reported under, taken from the task's own policy.
CURVE_KIND = load_yaml(
    ROOT / 'tasks' / TRAIN_TASK / 'task.yaml')['verifier']['scoring']['gate_policy']['version']


def statuses(record: dict) -> dict[str, str]:
    return {item['name']: item['status'] for item in record['checks']}


def failures(record: dict) -> list[str]:
    return [item['name'] for item in record['checks'] if item['status'] == audit_sol.FAILED]


def details(record: dict) -> dict[str, str]:
    return {item['name']: item['detail'] for item in record['checks']}


def gate_row(record: dict) -> str:
    """Return the correctness-gate row the report renders for one audited result."""
    [row] = [line.strip() for line in audit_sol.format_report([record]).splitlines()
             if line.strip().startswith('correctness gate')]
    return row


def contract_baseline(task_id: str) -> float:
    scoring = load_yaml(ROOT / 'tasks' / task_id / 'task.yaml')['verifier']['scoring']
    baseline = scoring['performance_baseline']
    return float(baseline.get('output_throughput', baseline.get('steps_per_hour')))


def scored_contract(task_id: str = LITE_TASK, hardware: str = 'H200') -> tuple[dict, dict]:
    """Rebuild the frozen contract and SOL reference that a score-mode run carries."""
    source = ROOT / 'tasks' / task_id
    config = load_yaml(source / 'task.yaml')
    scoring = config['verifier']['scoring']
    baseline_path = source / config['platforms']['modal']['baseline']
    reference = sol_reference(task_id, hardware, root=ROOT, baseline_path=baseline_path)
    scoring['performance_baseline'] = json.loads(baseline_path.read_text())['performance_baseline']
    scoring['sol_reference'] = reference
    return scoring, reference


def benchmark_summary(throughput: float, accuracy: float, success_rate: float = 1.0) -> dict:
    return {
        'gate': {'accuracy': accuracy},
        'performance': {
            'output_throughput': throughput, 'request_success_rate': success_rate,
            'ttft_ms_p50': 90.0, 'ttft_ms_p99': 140.0, 'tpot_ms_p50': 9.0,
            'tpot_ms_p99': 12.0, 'wall_time_sec': 3600.0,
        },
    }


def score_rewards(scoring: dict, reference: dict, summary: dict) -> dict:
    """Produce rewards with the verifier's own scoring and SOL-normalization code."""
    gate = scoring['gate']
    rewards = _build_rewards(
        summary, float(scoring['performance_baseline']['output_throughput']),
        float(gate['center']), float(gate['tolerance']),
        gate.get('comparison', 'two_sided'), gate_kind=gate['kind'])
    return add_sol_score(rewards, reference)


def rollout_rewards(scoring: dict, reference: dict, summary: dict, *, solved: int = 1,
                    n_tasks: int = 4, min_solved: int = 3) -> dict:
    """Produce rollout rewards with the verifier's own scoring and SOL-normalization code."""
    gate = scoring['gate']
    verdict = {'solved': solved, 'n_tasks': n_tasks, 'perf': {
        'output_throughput': summary['performance']['output_throughput'],
        'requests_200': n_tasks, 'ttft_ms_p50': 80.0, 'ttft_ms_p99': 130.0, 'span_sec': 600.0}}
    rewards = _build_rollout_rewards(
        summary['gate'], verdict, float(scoring['performance_baseline']['output_throughput']),
        float(gate['center']), float(gate['tolerance']), min_solved,
        gate_comparison=gate.get('comparison', 'two_sided'))
    return add_sol_score(rewards, reference)


def harbor_result(tmp_path: Path, scoring: dict, rewards: dict, summary: object,
                  runtime: dict, task_id: str = LITE_TASK, *,
                  gate_result: object = DERIVED) -> Path:
    """Write a Harbor trial verifier directory; the task name comes from the trial path.

    The gate document is derived from the summary, the way the benchmark driver publishes it; a
    check holding a receipt against a missing or edited copy passes `gate_result` itself.
    """
    return write_harbor_trial(tmp_path / 'jobs' / 'job' / task_id / 'trial-1' / 'verifier',
                              scoring, rewards, summary, runtime, gate_result=gate_result)


def standalone_result(tmp_path: Path, scoring: dict, rewards: dict, summary: object,
                      task_id: str = LITE_TASK, mode: str = 'score', *,
                      published: object = DERIVED, gate_result: object = DERIVED) -> Path:
    """Write a standalone verifier output directory, whose own writer filters its reward.json."""
    return write_standalone_output(tmp_path / 'out' / task_id, scoring, rewards, summary,
                                   mode=mode, published=published, gate_result=gate_result)


def curve_gate_result(task_id: str = TRAIN_TASK, *, drifted: bool = False) -> dict:
    """Evaluate a replayed curve against the task's own published semantic families."""
    policy = load_yaml(ROOT / 'tasks' / task_id / 'task.yaml')['verifier']['scoring']['gate_policy']
    steps = [(2.0, 1.0), (1.5, 0.8), (1.0, 0.6)]
    signals = {'steps': [{'step': index, 'loss': loss, 'global_grad_norm': norm}
                         for index, (loss, norm) in enumerate(steps)]}
    measured = json.loads(json.dumps(signals))
    if drifted:
        # 1.9 is 5% away from the reference loss, past the published 2% tolerance.
        measured['steps'][0]['loss'] = 1.9
    return evaluate_semantic_families(measured, signals, policy['semantic_families'],
                                      quarantined=policy['quarantined'])


def training_result(tmp_path: Path, *, gate_result: object, rewards: dict | None = None,
                    task_id: str = TRAIN_TASK, speedup: float = 1.5) -> Path:
    """Write a training trial directory the way TrainVerifier does, with real rewards.

    The training route records no benchmark summary and no runtime snapshot: the reward
    record carries the measured steps/hour, and `gate-result.json` carries the gate
    verdict the reward record was derived from.
    """
    scoring = load_yaml(ROOT / 'tasks' / task_id / 'task.yaml')['verifier']['scoring']
    baseline = float(scoring['performance_baseline']['steps_per_hour'])
    steps = int(scoring['performance_baseline']['timed_step_count'])
    summary = {'timed_step_count': steps, 'timed_steps_sec': steps * 3600 / (baseline * speedup)}
    if rewards is None:
        rewards = _build_training_rewards(summary, gate_result, baseline)
    documents = {'verifier-config.json': scoring, 'reward.json': rewards}
    if gate_result is not None:
        documents['gate-result.json'] = gate_result
    return write_documents(tmp_path / 'jobs' / 'job' / task_id / 'trial-1' / 'verifier',
                           documents)


def complete_score_run(tmp_path: Path, *, speedup: float = 1.5, hardware: str = 'H200'):
    scoring, reference = scored_contract(hardware=hardware)
    baseline = float(scoring['performance_baseline']['output_throughput'])
    summary = benchmark_summary(baseline * speedup, float(scoring['gate']['center']))
    rewards = score_rewards(scoring, reference, summary)
    runtime = {'backend': 'modal', 'gpu': hardware, 'gpus': 1,
               'sol_reference_sha256': reference_digest(reference)}
    return scoring, reference, summary, rewards, runtime


def snapshot_root(directory: Path, task_id: str, config: dict) -> Path:
    """Write a one-task repository snapshot for `--root` to price against.

    A reviewer audits against their own checkout, so a contract the published tasks do not
    exhibit -- one that pins no GPU type, or a baseline that is not `higher_is_better` --
    is written here rather than into the repository. The preset catalog is copied verbatim,
    so whether a task publishes a SOL reference is decided the way it is in the checkout;
    the evidence and baseline files the catalog cites are not copied, which is how a preset
    that is published and cannot be read reaches the audit.
    """
    (directory / 'assets').mkdir(parents=True, exist_ok=True)
    (directory / 'assets' / 'sol-presets.json').write_bytes(
        (ROOT / 'assets' / 'sol-presets.json').read_bytes())
    task_directory = directory / 'tasks' / task_id
    task_directory.mkdir(parents=True, exist_ok=True)
    (task_directory / 'task.yaml').write_text(json.dumps(config))
    return directory


def test_every_published_task_prices_against_its_own_repository_baseline():
    tasks = audit_sol.task_ids()
    assert len(tasks) == 15
    for task_id in tasks:
        expected = (sol_reference(task_id, 'H20', root=ROOT)['baseline_throughput']
                    if task_id in PRESET_TASKS else contract_baseline(task_id))
        record = audit_sol.audit(task_id, expected * 2)
        # Every task declares its model service on H20 hardware in task.yaml.
        assert record['hardware'] == 'H20'
        assert record['repository_baseline'] == pytest.approx(expected)
        assert record['speedup'] == pytest.approx(2.0)
        assert failures(record) == []
        if task_id in PRESET_TASKS:
            assert statuses(record)['sol_evidence_sha256'] == audit_sol.OK
            assert record['sol_score'] > 0.5
        else:
            assert statuses(record)['sol_evidence_sha256'] == audit_sol.SKIPPED
            assert record['sol_score'] is None and record['sol_throughput_estimate'] is None


def test_lite_tasks_price_against_the_calibrated_h200_denominator():
    for task_id in sorted(PRESET_TASKS):
        reference = sol_reference(task_id, 'H200', root=ROOT)
        record = audit_sol.audit(task_id, reference['baseline_throughput'], hardware='NVIDIA_H200')
        assert record['hardware'] == 'H200'
        assert 'runtimes/' in record['baseline_origin']
        assert record['speedup'] == pytest.approx(1.0)
        # An Oracle-equivalent measurement is the paper's 0.5 anchor.
        assert record['sol_score'] == pytest.approx(0.5)
        assert failures(record) == []
    h20_baseline = sol_reference(LITE_TASK, 'H20', root=ROOT)['baseline_throughput']
    assert h20_baseline != sol_reference(LITE_TASK, 'H200', root=ROOT)['baseline_throughput']
    assert 'task.yaml' in audit_sol.audit(LITE_TASK, h20_baseline)['baseline_origin']


def test_prices_against_the_hardware_the_task_contract_names(tmp_path):
    """Hardware selects the denominator, so an unstated one is refused, never guessed.

    Compilation derives the model service allocation from `environment`; the verifier block
    describes the trusted benchmark driver, which may be CPU-only. A contract that pins the
    service hardware in the verifier block alone is still priced from it, and one that pins
    it nowhere names the option a reviewer must supply.
    """
    config = load_yaml(ROOT / 'tasks' / H20_TASK / 'task.yaml')
    baseline = contract_baseline(H20_TASK)
    del config['environment']['gpu_types']
    config['verifier']['environment'] = {'gpu_types': ['NVIDIA_H20']}
    verifier_side = snapshot_root(tmp_path / 'verifier-side', H20_TASK, config)
    record = audit_sol.audit(H20_TASK, baseline * 2, root=verifier_side)
    assert record['hardware'] == 'H20' and record['speedup'] == pytest.approx(2.0)
    assert failures(record) == []

    config['verifier']['environment'] = {'gpu_types': []}
    silent = snapshot_root(tmp_path / 'silent', H20_TASK, config)
    with pytest.raises(ValueError, match='declares no GPU type; pass --hardware'):
        audit_sol.audit(H20_TASK, baseline * 2, root=silent)
    # The hardware a reviewer names is read in its Harbor spelling and prices the run.
    priced = audit_sol.audit(H20_TASK, baseline * 2, hardware='NVIDIA_H20', root=silent)
    assert priced['hardware'] == 'H20' and priced['speedup'] == pytest.approx(2.0)


def test_rejects_a_contract_baseline_that_is_not_higher_is_better(tmp_path):
    """Speedup is measured over baseline, which only scores an optimization when more is better."""
    config = load_yaml(ROOT / 'tasks' / H20_TASK / 'task.yaml')
    baseline = config['verifier']['scoring']['performance_baseline']
    for direction in (False, None):
        baseline['higher_is_better'] = direction
        if direction is None:
            del baseline['higher_is_better']
        root = snapshot_root(tmp_path / f'direction-{direction}', H20_TASK, config)

        record = audit_sol.audit(H20_TASK, contract_baseline(H20_TASK) * 2, root=root)
        assert failures(record) == ['baseline_direction']
        assert details(record)['baseline_direction'] == (
            'task contract baseline is not higher_is_better')
        # The measurement is still priced, so a reviewer sees what the contract claimed.
        assert record['speedup'] == pytest.approx(2.0)


def test_names_a_published_sol_reference_this_checkout_cannot_resolve(tmp_path):
    """A preset that is published and does not resolve is an integrity failure, not an absence.

    Both cases leave the SOL columns unavailable, so they are reported apart: hardware the
    catalog publishes no preset for is a skip, while a preset whose evidence cannot be read
    is a finding -- when a reviewer prices by hand, and again when a recorded result carries
    the frozen reference it was normalized against.
    """
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path, speedup=1.5)
    config = load_yaml(ROOT / 'tasks' / LITE_TASK / 'task.yaml')
    # The snapshot prices against the same calibrated denominator the result was scored on,
    # so the reference itself is the only thing it cannot reproduce.
    config['verifier']['scoring']['performance_baseline'] = scoring['performance_baseline']
    root = snapshot_root(tmp_path / 'snapshot', LITE_TASK, config)

    priced = audit_sol.audit(LITE_TASK, 1.0, hardware='H200', root=root)
    assert priced['sol_reference_status'].startswith('SOL reference rejected: ')
    assert failures(priced) == ['sol_reference_resolved']
    assert details(priced)['sol_evidence_sha256'] == priced['sol_reference_status']
    assert priced['sol_throughput_estimate'] is None and priced['sol_score'] is None

    directory = harbor_result(tmp_path, scoring, rewards, summary, runtime)
    [record] = audit_sol.collect_results(directory, root=root)
    assert sorted(failures(record)) == ['sol_reference_identity', 'sol_reference_resolved']
    assert details(record)['sol_reference_identity'] == (
        f'result carries a frozen SOL reference but {record["sol_reference_status"]}')
    # The measurement is still priced, and the recorded score still reproduces from the
    # reference the result froze.
    assert record['speedup'] == pytest.approx(1.5)
    assert statuses(record)['sol_score_recomputed'] == audit_sol.OK

    # Hardware the catalog publishes no preset for is not an integrity failure.
    absent = audit_sol.audit(LITE_TASK, 1.0, hardware='A100', root=root)
    assert absent['sol_reference_status'] == f'no published A100 SOL reference for {LITE_TASK}'
    assert 'sol_reference_resolved' not in statuses(absent)
    assert failures(absent) == []


def test_correctness_gate_decides_reward_and_sol_score():
    gate = load_yaml(ROOT / 'tasks' / LITE_TASK / 'task.yaml')['verifier']['scoring']['gate']
    limit = float(gate['center']) - float(gate['tolerance'])
    baseline = sol_reference(LITE_TASK, 'H200', root=ROOT)['baseline_throughput']
    passing = audit_sol.audit(LITE_TASK, baseline * 2, hardware='H200', accuracy=limit)
    assert passing['gate']['passed'] is True
    assert passing['reward'] == pytest.approx(2.0) and passing['sol_score'] > 0.5
    failing = audit_sol.audit(LITE_TASK, baseline * 2, hardware='H200', accuracy=limit - 1e-6)
    assert failing['gate']['passed'] is False
    assert failing['speedup'] == pytest.approx(2.0)
    assert failing['reward'] == 0.0 and failing['sol_score'] == 0.0

    # The multimodal gate is two-sided: deviation in either direction fails.
    vl_gate = load_yaml(ROOT / 'tasks/infer-qwen3vl-32b/task.yaml')['verifier']['scoring']['gate']
    center, tolerance = float(vl_gate['center']), float(vl_gate['tolerance'])
    above = audit_sol.audit('infer-qwen3vl-32b', 1.0, accuracy=center + tolerance * 2)
    assert above['gate']['passed'] is False and above['reward'] == 0.0


def test_audits_a_complete_harbor_score_result_without_findings(tmp_path, capsys):
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path, speedup=1.5)
    directory = harbor_result(tmp_path, scoring, rewards, summary, runtime)

    [record] = audit_sol.collect_results(directory.parents[2], root=ROOT)
    assert record['task'] == LITE_TASK and record['hardware'] == 'H200'
    assert record['mode'] == 'score'
    assert record['speedup'] == pytest.approx(1.5)
    assert record['sol_score'] == pytest.approx(rewards['sol_score'])
    assert failures(record) == []
    for name in ('baseline_denominator', 'baseline_unit', 'correctness_gate',
                 'sol_evidence_sha256', 'sol_reference_identity', 'sol_reference_sha256',
                 'performance_score_recomputed', 'reward_recomputed', 'sol_score_recomputed',
                 'formal_score_eligible'):
        assert statuses(record)[name] == audit_sol.OK, name

    assert audit_sol.main(['--result-dir', str(directory)]) == 0
    assert 'PASS: 1 result(s)' in capsys.readouterr().out
    assert audit_sol.main(['--result-dir', str(directory), '--json']) == 0
    assert json.loads(capsys.readouterr().out)[0]['task'] == LITE_TASK


def test_audits_a_standalone_result_without_a_runtime_snapshot(tmp_path):
    scoring, reference, summary, rewards, _ = complete_score_run(tmp_path, speedup=1.25)
    directory = standalone_result(tmp_path, scoring, rewards, summary)

    [record] = audit_sol.collect_results(directory, root=ROOT)
    # No runtime.json: the frozen SOL reference still names the scored hardware.
    assert record['hardware'] == 'H200'
    assert record['speedup'] == pytest.approx(1.25)
    assert statuses(record)['sol_reference_identity'] == audit_sol.OK
    assert statuses(record)['sol_reference_sha256'] == audit_sol.SKIPPED
    assert failures(record) == []


def test_rejects_a_result_whose_denominator_was_replaced(tmp_path):
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path, speedup=1.5)
    scoring['performance_baseline'] = {**scoring['performance_baseline'],
                                       'output_throughput': reference['baseline_throughput'] / 2}
    directory = harbor_result(tmp_path, scoring, rewards, summary, runtime)

    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert 'baseline_denominator' in failures(record)
    assert 'performance_score_recomputed' in failures(record)
    assert audit_sol.main(['--result-dir', str(directory)]) == 1


def test_rejects_a_result_priced_in_a_unit_the_task_contract_does_not_name(tmp_path):
    """A speedup is a ratio of two throughputs, which only means something in one unit.

    The denominator itself is untouched here, so the arithmetic still reproduces; what the
    receipt no longer agrees with the contract on is what the numbers count.
    """
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path, speedup=1.5)
    contract = load_yaml(ROOT / 'tasks' / LITE_TASK / 'task.yaml')['verifier']['scoring']
    declared = contract['performance_baseline']['unit']
    scoring['performance_baseline'] = {**scoring['performance_baseline'],
                                       'unit': f'{declared}/gpu'}
    directory = harbor_result(tmp_path, scoring, rewards, summary, runtime)

    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert failures(record) == ['baseline_unit']
    assert details(record)['baseline_unit'] == (
        f"run unit {declared + '/gpu'!r} vs contract {declared!r}")
    # The report still prices the measurement, in the unit the audited run recorded.
    assert record['unit'] == f'{declared}/gpu'
    assert record['speedup'] == pytest.approx(1.5)
    assert audit_sol.main(['--result-dir', str(directory)]) == 1


def test_rejects_a_frozen_sol_reference_that_differs_from_the_repository(tmp_path):
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path, speedup=1.5)
    tampered = {**reference,
                'sol_throughput_estimate': reference['sol_throughput_estimate'] * 0.8}
    rewards = {**rewards, 'sol_reference': tampered}
    scoring['sol_reference'] = tampered

    consistent = harbor_result(
        tmp_path / 'consistent', scoring, rewards, summary,
        {**runtime, 'sol_reference_sha256': reference_digest(tampered)})
    [record] = audit_sol.collect_results(consistent, root=ROOT)
    assert 'sol_reference_identity' in failures(record)
    # The detail names the field that drifted, which is the whole of what a reviewer can act
    # on: the digest below agrees, so the receipt is internally consistent and only the
    # repository disagrees with it.
    assert details(record)['sol_reference_identity'] == (
        'frozen SOL reference differs from the current repository preset in '
        'sol_throughput_estimate')
    assert statuses(record)['sol_reference_sha256'] == audit_sol.OK
    assert 'sol_score_recomputed' in failures(record)

    stale = harbor_result(tmp_path / 'stale', scoring, rewards, summary, runtime)
    [record] = audit_sol.collect_results(stale, root=ROOT)
    assert 'sol_reference_sha256' in failures(record)


def test_refuses_to_normalize_a_sol_estimate_that_does_not_exceed_the_denominator(tmp_path):
    """Normalization is defined above the baseline only, so this may never fold into a score."""
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path, speedup=1.5)
    # A denominator raised to the SOL estimate itself leaves the ratio at exactly one, the
    # boundary normalization is undefined at.
    estimate = float(reference['sol_throughput_estimate'])
    scoring['performance_baseline'] = {**scoring['performance_baseline'],
                                       'output_throughput': estimate}
    directory = harbor_result(tmp_path, scoring, rewards, summary, runtime)

    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert 'sol_ratio_above_baseline' in failures(record)
    assert details(record)['sol_ratio_above_baseline'] == (
        f'SOL estimate {estimate:.6f} does not exceed the denominator '
        f"{estimate:.6f} {record['unit']}")
    assert record['sol_baseline_ratio'] == pytest.approx(1.0)
    # No score is computed at all, so the recorded one is reported as unreproducible rather
    # than compared against a number the audit declined to derive.
    assert record['sol_score'] is None
    assert 'sol_score_recomputed' in failures(record)
    assert details(record)['sol_score_recomputed'] == (
        f"recomputed None vs recorded {rewards['sol_score']}")
    assert audit_sol.main(['--result-dir', str(directory)]) == 1


def test_rejects_a_recorded_gate_verdict_that_contradicts_the_threshold(tmp_path):
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path, speedup=1.5)
    limit = float(scoring['gate']['center']) - float(scoring['gate']['tolerance'])
    rewards = {**rewards, 'gate_accuracy': limit - 0.1, 'accuracy_within_tolerance': 1}
    directory = harbor_result(tmp_path, scoring, rewards, summary, runtime)

    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert 'correctness_gate' in failures(record)
    # The detail names both verdicts and the threshold they were judged against, so a
    # reviewer can see which of the two the receipt got wrong.
    gate = scoring['gate']
    assert details(record)['correctness_gate'] == (
        'recomputed fail vs recorded accuracy_within_tolerance=1 for '
        f"{gate['kind']} center {float(gate['center'])} "
        f"tolerance {float(gate['tolerance'])} ({gate.get('comparison', 'two_sided')})")
    assert record['gate']['passed'] is False and record['reward'] == 0.0


def test_audits_a_recorded_training_result_against_its_own_gate_result(tmp_path):
    passing = training_result(tmp_path / 'passing', gate_result=curve_gate_result())
    [record] = audit_sol.collect_results(passing, root=ROOT)
    assert record['task'] == TRAIN_TASK and record['hardware'] == 'H20'
    assert record['unit'] == 'step/hour' and record['sol_score'] is None
    assert record['speedup'] == pytest.approx(1.5) and record['reward'] == pytest.approx(1.5)
    assert record['gate']['passed'] is True
    assert statuses(record)['correctness_gate'] == audit_sol.OK
    assert statuses(record)['gate_failure_count'] == audit_sol.OK
    # A curve gate document is the only copy a training run publishes; the checks that
    # reconcile the copies of an inference gate document are not reported for it.
    assert 'gate_accuracy_evidence' not in statuses(record)
    assert 'gate_document_copies' not in statuses(record)
    assert failures(record) == []
    assert audit_sol.main(['--result-dir', str(passing)]) == 0

    failing = training_result(tmp_path / 'failing', gate_result=curve_gate_result(drifted=True))
    [record] = audit_sol.collect_results(failing, root=ROOT)
    assert record['gate']['passed'] is False
    # A failed curve gate still publishes the measured speedup, and scores zero.
    assert record['speedup'] == pytest.approx(1.5) and record['reward'] == 0.0
    assert record['recorded']['gate_failure_count'] == 1
    assert statuses(record)['reward_recomputed'] == audit_sol.OK
    assert failures(record) == []


def test_rejects_a_training_receipt_that_contradicts_its_gate_result(tmp_path):
    counted = training_result(tmp_path / 'count', gate_result=curve_gate_result(drifted=True))
    scored = json.loads((counted / 'reward.json').read_text())
    (counted / 'reward.json').write_text(json.dumps({**scored, 'gate_failure_count': 0}))
    [record] = audit_sol.collect_results(counted, root=ROOT)
    assert failures(record) == ['gate_failure_count']
    assert details(record)['gate_failure_count'] == 'recomputed 1 vs recorded 0'
    assert statuses(record)['correctness_gate'] == audit_sol.OK
    assert audit_sol.main(['--result-dir', str(counted)]) == 1

    # A failing verdict that names nothing is not reviewable, however it is counted.
    silent = {**curve_gate_result(drifted=True), 'fail_families': []}
    directory = training_result(tmp_path / 'silent', gate_result=silent)
    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert failures(record) == ['gate_failure_count']
    assert details(record)['gate_failure_count'] == 'gate status FAIL names 0 failure(s)'

    directory = training_result(tmp_path / 'verdict', gate_result=curve_gate_result())
    (directory / 'gate-result.json').write_text(json.dumps(curve_gate_result(drifted=True)))
    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert record['gate']['passed'] is False and record['reward'] == 0.0
    assert sorted(failures(record)) == ['correctness_gate', 'gate_failure_count',
                                        'reward_recomputed']
    assert details(record)['correctness_gate'] == (
        f'recomputed curve gate {CURVE_KIND} -> FAIL '
        "vs recorded gate_passed=1, gate_status='PASS'")

    # Neither status is scorable: the verifier retries instead of publishing a score.
    for gate_result in (infra_error_result('node lost before readiness'),
                        evaluate_semantic_families({}, {}, {})):
        status = str(gate_result['status'])
        directory = training_result(tmp_path / status, gate_result=gate_result, rewards=scored)
        [record] = audit_sol.collect_results(directory, root=ROOT)
        assert 'correctness_gate' in failures(record)
        assert details(record)['correctness_gate'] == (
            f'gate status {status} cannot be scored and must be retried')


def test_prices_a_training_result_that_published_no_usable_gate_result(tmp_path):
    directory = training_result(tmp_path / 'absent', gate_result=curve_gate_result())
    scored = json.loads((directory / 'reward.json').read_text())
    (directory / 'gate-result.json').unlink()
    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert statuses(record)['correctness_gate'] == audit_sol.SKIPPED
    assert statuses(record)['gate_failure_count'] == audit_sol.SKIPPED
    # The recorded verdict still prices the reward, as a missing gate accuracy does.
    assert record['gate']['passed'] is True and record['reward'] == pytest.approx(1.5)
    assert statuses(record)['reward_recomputed'] == audit_sol.OK
    assert failures(record) == []

    manual = audit_sol.audit(TRAIN_TASK, contract_baseline(TRAIN_TASK))
    assert 'assuming pass' in details(manual)['correctness_gate']
    assert failures(manual) == []

    broken = training_result(tmp_path / 'broken', gate_result=['not an object'], rewards=scored)
    [record] = audit_sol.collect_results(broken, root=ROOT)
    assert sorted(failures(record)) == ['correctness_gate', 'gate_failure_count']
    # Neither quantity can be recomputed from a document that is not the published object,
    # so both rows name the same reason rather than one of them reading as a disagreement.
    unverifiable = (f'gate result is not a JSON object; curve gate {CURVE_KIND} '
                    'is unverifiable')
    assert details(record)['correctness_gate'] == unverifiable
    assert details(record)['gate_failure_count'] == unverifiable


def test_prices_a_training_receipt_that_recorded_no_failure_count(tmp_path):
    """A count the receipt never published is named as absent, not reconciled against zero."""
    directory = training_result(tmp_path, gate_result=curve_gate_result(drifted=True))
    scored = json.loads((directory / 'reward.json').read_text())
    assert scored['gate_failure_count'] == 1
    (directory / 'reward.json').write_text(json.dumps(
        {key: value for key, value in scored.items() if key != 'gate_failure_count'}))

    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert statuses(record)['gate_failure_count'] == audit_sol.SKIPPED
    assert details(record)['gate_failure_count'] == (
        'gate result names 1 failure(s); none recorded')
    # The verdict itself is still recomputed from the gate result the run published.
    assert record['gate']['status'] == 'FAIL' and record['gate']['failure_count'] == 1
    assert statuses(record)['correctness_gate'] == audit_sol.OK
    assert record['reward'] == 0.0 and failures(record) == []


def test_reports_a_curve_gate_by_its_status_and_failure_count(tmp_path):
    """A curve gate measures no accuracy, so the row must not print three empty fields."""
    passing = training_result(tmp_path / 'passing', gate_result=curve_gate_result())
    [record] = audit_sol.collect_results(passing, root=ROOT)
    assert record['gate']['status'] == 'PASS' and record['gate']['failure_count'] == 0
    assert gate_row(record) == f'correctness gate   {CURVE_KIND} status=PASS failures=0 -> pass'
    # The scalar quantities a curve gate does not define are no longer rendered at all.
    assert 'accuracy=' not in gate_row(record) and 'tolerance=' not in gate_row(record)

    failing = training_result(tmp_path / 'failing', gate_result=curve_gate_result(drifted=True))
    [record] = audit_sol.collect_results(failing, root=ROOT)
    assert record['gate']['status'] == 'FAIL' and record['gate']['failure_count'] == 1
    assert gate_row(record) == f'correctness gate   {CURVE_KIND} status=FAIL failures=1 -> fail'

    # A status scoring never publishes is named as itself, not folded into a plain `fail`.
    scored = json.loads((failing / 'reward.json').read_text())
    retried = training_result(tmp_path / 'retried', rewards=scored,
                              gate_result=infra_error_result('node lost before readiness'))
    [record] = audit_sol.collect_results(retried, root=ROOT)
    assert gate_row(record) == (f'correctness gate   {CURVE_KIND} status=INFRA_ERROR '
                                'failures=0 -> fail')


def test_reports_an_unverified_curve_gate_when_the_gate_result_is_unusable(tmp_path):
    """Nothing recomputed from a gate result may be reported when none was published."""
    unverified = f'status={audit_sol.UNVERIFIED} failures={audit_sol.UNVERIFIED}'
    directory = training_result(tmp_path / 'absent', gate_result=curve_gate_result())
    scored = json.loads((directory / 'reward.json').read_text())
    (directory / 'gate-result.json').unlink()
    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert record['gate']['status'] is None and record['gate']['failure_count'] is None
    # The recorded verdict still prices the reward, so the row reports it as a pass.
    assert gate_row(record) == f'correctness gate   {CURVE_KIND} {unverified} -> pass'

    broken = training_result(tmp_path / 'broken', gate_result=['not an object'], rewards=scored)
    [record] = audit_sol.collect_results(broken, root=ROOT)
    assert gate_row(record) == f'correctness gate   {CURVE_KIND} {unverified} -> pass'

    manual = audit_sol.audit(TRAIN_TASK, contract_baseline(TRAIN_TASK))
    assert gate_row(manual) == f'correctness gate   {CURVE_KIND} {unverified} -> assumed pass'


def test_reports_a_scalar_gate_by_its_accuracy_and_threshold(tmp_path):
    """The scalar gate row keeps the quantities a measured accuracy is judged against."""
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path, speedup=1.5)
    directory = harbor_result(tmp_path, scoring, rewards, summary, runtime)
    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert 'status' not in record['gate'] and 'failure_count' not in record['gate']
    assert gate_row(record) == (
        f"correctness gate   {scoring['gate']['kind']} "
        f"accuracy={summary['gate']['accuracy']} center={float(scoring['gate']['center'])} "
        f"tolerance={float(scoring['gate']['tolerance'])} -> pass")


def test_an_inference_gate_result_is_not_read_as_a_curve_verdict(tmp_path):
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path, speedup=1.5)
    # The inference route publishes a same-named file carrying the measured gate accuracy.
    directory = harbor_result(tmp_path, scoring, rewards, summary, runtime)

    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert statuses(record)['correctness_gate'] == audit_sol.OK
    assert 'gate_failure_count' not in statuses(record)
    # The scored accuracy is derived from the same object the benchmark published, so the
    # two copies must agree exactly.
    assert rewards['gate_accuracy'] == summary['gate']['accuracy']
    assert statuses(record)['gate_accuracy_evidence'] == audit_sol.OK
    assert details(record)['gate_accuracy_evidence'] == (
        f"scored accuracy {summary['gate']['accuracy']} matches gate-result.json and "
        'the benchmark-summary.json gate')
    assert failures(record) == []


def test_rejects_an_inference_receipt_that_contradicts_its_gate_result(tmp_path):
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path, speedup=1.5)
    scored = float(summary['gate']['accuracy'])

    # A receipt edited in reward.json and benchmark-summary.json but not in the gate
    # document the benchmark driver published is no longer self-consistent.
    directory = harbor_result(tmp_path / 'edited', scoring, rewards, summary, runtime,
                              gate_result={**summary['gate'], 'accuracy': scored - 0.05})
    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert failures(record) == ['gate_accuracy_evidence', 'gate_document_copies']
    assert details(record)['gate_accuracy_evidence'] == (
        f'gate-result.json accuracy {scored - 0.05} vs scored accuracy {scored}')
    # The copies no longer agree with each other either, which names the edited field.
    assert details(record)['gate_document_copies'] == (
        'the benchmark-summary.json gate differs from gate-result.json on accuracy')
    # The verdict itself is unchanged: the recomputed gate still agrees with the record.
    assert statuses(record)['correctness_gate'] == audit_sol.OK
    assert audit_sol.main(['--result-dir', str(directory)]) == 1

    # Evidence that cannot corroborate an inference gate, including a curve gate document,
    # which publishes a verdict and failure families but no accuracy.
    for index, (gate_result, expected) in enumerate((
            (['not an object'], 'gate-result.json is not a JSON object'),
            (curve_gate_result(), 'gate-result.json publishes no accuracy to reconcile'),
            ({'accuracy': 'high'}, "gate-result.json accuracy 'high' is not a finite number"),
            ({'accuracy': True}, 'gate-result.json accuracy True is not a finite number'))):
        directory = harbor_result(tmp_path / f'malformed-{index}', scoring, rewards, summary,
                                  runtime, gate_result=gate_result)
        [record] = audit_sol.collect_results(directory, root=ROOT)
        assert failures(record) == ['gate_accuracy_evidence', 'gate_document_copies'], expected
        assert details(record)['gate_accuracy_evidence'] == expected
        copies = details(record)['gate_document_copies']
        assert copies.startswith('the benchmark-summary.json gate differs from gate-result.json')
        # Diverging fields are named only when both copies are objects to compare.
        assert (' on ' in copies) is isinstance(gate_result, dict), copies

    # Measured gate evidence beside a scoring receipt that published no accuracy at all.
    silent = {key: value for key, value in rewards.items() if key != 'gate_accuracy'}
    directory = harbor_result(tmp_path / 'silent', scoring, silent,
                              {'performance': summary['performance']}, runtime,
                              gate_result=summary['gate'])
    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert statuses(record)['correctness_gate'] == audit_sol.SKIPPED
    assert failures(record) == ['gate_accuracy_evidence']
    assert details(record)['gate_accuracy_evidence'] == (
        f'gate-result.json records accuracy {scored} but the result published none')


def test_rejects_an_inference_receipt_whose_benchmark_summary_was_edited(tmp_path):
    """The summary copy is the one a reviewer reads, so it is reconciled like the others."""
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path, speedup=1.5)
    scored = float(summary['gate']['accuracy'])

    # The gate document and the reward record still agree; only the summary was edited,
    # which leaves the published score untouched and the receipt no longer reproducible.
    edited = {**summary, 'gate': {**summary['gate'], 'accuracy': scored - 0.05}}
    directory = harbor_result(tmp_path / 'edited', scoring, rewards, edited, runtime,
                              gate_result=summary['gate'])
    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert failures(record) == ['gate_accuracy_evidence', 'gate_document_copies']
    assert details(record)['gate_accuracy_evidence'] == (
        f'the benchmark-summary.json gate accuracy {scored - 0.05} vs scored accuracy {scored}')
    assert statuses(record)['correctness_gate'] == audit_sol.OK
    assert audit_sol.main(['--result-dir', str(directory)]) == 1

    # A standalone run records a third copy inside eval-summary.json; every copy must
    # agree, and the detail names each one that corroborated the scored accuracy.
    standalone = standalone_result(tmp_path / 'standalone', scoring, rewards, summary)
    [record] = audit_sol.collect_results(standalone, root=ROOT)
    assert failures(record) == []
    assert details(record)['gate_accuracy_evidence'] == (
        f'scored accuracy {scored} matches gate-result.json, the benchmark-summary.json '
        'gate and the eval-summary.json summary gate')

    drifted = standalone_result(tmp_path / 'drifted', scoring, rewards, edited,
                                published=summary)
    [record] = audit_sol.collect_results(drifted, root=ROOT)
    assert failures(record) == ['gate_accuracy_evidence', 'gate_document_copies']
    assert details(record)['gate_accuracy_evidence'] == (
        f'the eval-summary.json summary gate accuracy {scored - 0.05} vs scored accuracy '
        f'{scored}')
    assert details(record)['gate_document_copies'] == (
        'the eval-summary.json summary gate differs from gate-result.json on accuracy')


def test_rejects_a_published_gate_copy_edited_outside_its_accuracy(tmp_path):
    """Every field a gate publishes is reconciled, not only the accuracy that was priced."""
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path, speedup=1.5)
    scored = float(summary['gate']['accuracy'])
    # A reference gate derives its accuracy from per-case verdicts and may publish a
    # metric it could not compute as a non-finite number.
    gate = {'accuracy': scored, 'passed': True,
            'cases': [{'case': 'clip-1', 'passed': True, 'score': 0.91},
                      {'case': 'clip-2', 'passed': True, 'score': float('nan')}]}
    measured = {**summary, 'gate': gate}

    # Identical copies agree. Python `==` would agree here too, but only because the JSON
    # decoder hands every parsed NaN one shared constant: the same document rebuilt in
    # Python is not equal to its parsed copy, so the comparison is canonical JSON instead.
    assert gate != json.loads(json.dumps(gate))
    assert audit_sol._canonical(gate) == audit_sol._canonical(json.loads(json.dumps(gate)))
    directory = harbor_result(tmp_path / 'intact', scoring, rewards, measured, runtime)
    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert failures(record) == []
    assert details(record)['gate_document_copies'] == (
        'gate-result.json and the benchmark-summary.json gate publish the same gate document')

    # One case verdict rewritten in the summary copy: the accuracy still matches the
    # scored one, so only the whole-document comparison can see the edit.
    flipped = json.loads(json.dumps(gate))
    flipped['cases'][1]['passed'] = False
    directory = harbor_result(tmp_path / 'flipped', scoring, rewards,
                              {**summary, 'gate': flipped}, runtime, gate_result=gate)
    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert failures(record) == ['gate_document_copies']
    assert statuses(record)['gate_accuracy_evidence'] == audit_sol.OK
    assert details(record)['gate_document_copies'] == (
        'the benchmark-summary.json gate differs from gate-result.json on cases')
    assert audit_sol.main(['--result-dir', str(directory)]) == 1

    # A field present in one copy only, which carries no differing value to compare.
    directory = harbor_result(tmp_path / 'appended', scoring, rewards,
                              {**summary, 'gate': {**gate, 'invalid_rate': 0.0}}, runtime,
                              gate_result=gate)
    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert failures(record) == ['gate_document_copies']
    assert details(record)['gate_document_copies'] == (
        'the benchmark-summary.json gate differs from gate-result.json on invalid_rate')

    # A standalone run records three copies; all of them are compared.
    drifted = standalone_result(tmp_path / 'drifted', scoring, rewards,
                                {**summary, 'gate': flipped}, published=measured)
    [record] = audit_sol.collect_results(drifted, root=ROOT)
    assert failures(record) == ['gate_document_copies']
    assert details(record)['gate_document_copies'] == (
        'the eval-summary.json summary gate differs from gate-result.json on cases')

    # One copy corroborates nothing on its own, and a non-scoring run publishes no
    # document a reviewer can hold the receipt to.
    single = harbor_result(tmp_path / 'single', scoring, rewards,
                           {'performance': summary['performance']}, runtime, gate_result=gate)
    [record] = audit_sol.collect_results(single, root=ROOT)
    assert statuses(record)['gate_document_copies'] == audit_sol.SKIPPED
    assert details(record)['gate_document_copies'] == (
        'gate-result.json is the only published copy recorded')

    failed = add_sol_score({'reward': 0.0, 'deploy_success': 0}, reference)
    directory = harbor_result(tmp_path / 'failed', scoring, failed, {'gate': flipped}, runtime,
                              gate_result=gate)
    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert statuses(record)['gate_document_copies'] == audit_sol.SKIPPED
    assert details(record)['gate_document_copies'] == 'result records a failed deployment'
    assert failures(record) == ['formal_score_eligible']


def test_prices_an_inference_result_that_published_no_gate_result(tmp_path):
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path, speedup=1.5)
    directory = harbor_result(tmp_path / 'absent', scoring, rewards, summary, runtime,
                              gate_result=None)
    [record] = audit_sol.collect_results(directory, root=ROOT)
    # The summary still publishes the gate object, so one copy corroborates the score.
    assert statuses(record)['gate_accuracy_evidence'] == audit_sol.OK
    assert details(record)['gate_accuracy_evidence'] == (
        f'scored accuracy {summary["gate"]["accuracy"]} matches '
        'the benchmark-summary.json gate')
    assert details(record)['gate_document_copies'] == (
        'the benchmark-summary.json gate is the only published copy recorded')
    assert failures(record) == []

    # A receipt that records no gate document at all has nothing to reconcile.
    bare = harbor_result(tmp_path / 'bare', scoring, rewards,
                         {'performance': summary['performance']}, runtime)
    [record] = audit_sol.collect_results(bare, root=ROOT)
    assert statuses(record)['gate_accuracy_evidence'] == audit_sol.SKIPPED
    for name in ('gate_accuracy_evidence', 'gate_document_copies'):
        assert details(record)[name] == 'no published gate document recorded with this result'
    assert failures(record) == []
    # Manual pricing has no recorded evidence to reconcile either.
    assert statuses(audit_sol.audit(LITE_TASK, 1.0))['gate_accuracy_evidence'] == audit_sol.SKIPPED
    assert statuses(audit_sol.audit(LITE_TASK, 1.0))['gate_document_copies'] == audit_sol.SKIPPED

    # A deployment failure publishes no accuracy; a gate document the driver left behind
    # before the run failed is diagnostic evidence, not a scored quantity.
    failed = add_sol_score({'reward': 0.0, 'deploy_success': 0}, reference)
    directory = harbor_result(tmp_path / 'failed', scoring, failed, {}, runtime,
                              gate_result=summary['gate'])
    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert statuses(record)['gate_accuracy_evidence'] == audit_sol.SKIPPED
    assert details(record)['gate_accuracy_evidence'] == 'result records a failed deployment'
    assert failures(record) == ['formal_score_eligible']


def test_smoke_and_compliance_gated_runs_are_not_formal_scores(tmp_path):
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path, speedup=1.5)
    smoke = {'smoke_complete': 1, 'reward': 1.0, 'deploy_success': 1,
             'output_throughput': summary['performance']['output_throughput'],
             'gate_accuracy': summary['gate']['accuracy'], 'request_success_rate': 1.0}
    directory = harbor_result(tmp_path / 'smoke', scoring, smoke, summary, runtime)
    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert record['mode'] == 'smoke'
    assert 'formal_score_eligible' in failures(record)

    gated = {**rewards, 'reward_before_grm_gate': rewards['reward'], 'reward': 0.0,
             'grm_gate_failed': 'grm_transferable_infra_optimization'}
    directory = harbor_result(tmp_path / 'gated', scoring, gated, summary, runtime)
    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert failures(record) == ['formal_score_eligible']
    # The pre-gate reward is reproducible even though the published reward is zero.
    assert statuses(record)['reward_recomputed'] == audit_sol.OK


def test_rollout_gate_zeroes_the_recomputed_reward(tmp_path):
    scoring, reference, summary, _, runtime = complete_score_run(tmp_path, speedup=1.5)
    rewards = rollout_rewards(scoring, reference, summary, solved=1)
    assert rewards['reward'] == 0.0

    directory = harbor_result(tmp_path / 'rollout', scoring, rewards, summary, runtime)
    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert statuses(record)['rollout_gate'] == audit_sol.OK
    assert record['reward'] == 0.0 and record['sol_score'] == 0.0
    assert failures(record) == []

    claimed = {**rewards, 'rollout_gate_passed': 1}
    directory = harbor_result(tmp_path / 'claimed', scoring, claimed, summary, runtime)
    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert 'rollout_gate' in failures(record)


def test_prices_a_rollout_receipt_that_recorded_only_its_gate_verdict(tmp_path):
    """The episode counts make the verdict reproducible; without them the recorded one prices.

    Scoring records the solved count, the minimum, and the verdict together, so a receipt
    carrying the verdict alone cannot be recomputed. It still decides the reward, the way a
    recorded curve verdict does when no gate result was kept, and no rollout row is reported
    because there is nothing the audit could hold that verdict to.
    """
    scoring, reference, summary, _, runtime = complete_score_run(tmp_path, speedup=1.5)
    counts = {'rollout_solved', 'rollout_n_tasks', 'rollout_min_solved'}
    for solved, expected in ((0, 0.0), (4, 1.5)):
        rewards = rollout_rewards(scoring, reference, summary, solved=solved)
        kept = {key: value for key, value in rewards.items() if key not in counts}
        assert kept['rollout_gate_passed'] == int(bool(solved))
        directory = harbor_result(tmp_path / f'solved-{solved}', scoring, kept, summary, runtime)

        [record] = audit_sol.collect_results(directory, root=ROOT)
        assert 'rollout_gate' not in statuses(record)
        assert record['speedup'] == pytest.approx(1.5)
        assert record['reward'] == pytest.approx(expected)
        assert statuses(record)['reward_recomputed'] == audit_sol.OK
        assert failures(record) == []


def test_an_incomplete_request_set_is_not_a_formal_score(tmp_path):
    """A measurement is comparable across submissions only when every request succeeded."""
    scoring, reference, summary, _, runtime = complete_score_run(tmp_path, speedup=1.5)
    degraded = benchmark_summary(summary['performance']['output_throughput'],
                                 float(scoring['gate']['center']), success_rate=0.98)
    rewards = score_rewards(scoring, reference, degraded)
    directory = harbor_result(tmp_path, scoring, rewards, degraded, runtime)

    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert failures(record) == ['formal_score_eligible']
    assert details(record)['formal_score_eligible'] == 'request_success_rate=0.98'
    # The speedup is still reported; only the score it would have earned is withheld.
    assert record['speedup'] == pytest.approx(1.5)
    assert record['performance_score'] == 0.0 and record['reward'] == 0.0
    assert statuses(record)['performance_score_recomputed'] == audit_sol.OK
    assert statuses(record)['reward_recomputed'] == audit_sol.OK


def test_deployment_failure_scores_zero_without_a_measurement(tmp_path):
    scoring, reference, summary, _, runtime = complete_score_run(tmp_path)
    rewards = add_sol_score({'reward': 0.0, 'deploy_success': 0}, reference)
    # A run that failed to deploy published neither a benchmark summary nor a gate document.
    directory = harbor_result(tmp_path, scoring, rewards, None, runtime)

    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert record['measured_throughput'] == 0.0
    assert record['reward'] == 0.0 and record['sol_score'] == 0.0
    assert 'formal_score_eligible' in failures(record)
    assert statuses(record)['sol_score_recomputed'] == audit_sol.OK


def test_resolves_the_task_from_a_harbor_trial_result_file(tmp_path):
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path)
    directory = write_harbor_trial(tmp_path / 'job' / 'trial-1' / 'verifier',
                                   scoring, rewards, summary, runtime)
    (directory.parent / 'result.json').write_text(
        json.dumps({'task_name': f'rsibench/{LITE_TASK}'}))

    [record] = audit_sol.collect_results(tmp_path / 'job', root=ROOT)
    assert record['task'] == LITE_TASK and failures(record) == []

    (directory.parent / 'result.json').write_text(json.dumps({'task_name': 'other/task'}))
    with pytest.raises(ValueError, match='cannot identify the task'):
        audit_sol.collect_results(tmp_path / 'job', root=ROOT)


def test_audits_the_result_directory_a_recorded_file_names(tmp_path):
    """A reviewer may point at one recorded document; the audit reads the directory holding it."""
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path, speedup=1.5)
    directory = harbor_result(tmp_path, scoring, rewards, summary, runtime)

    [record] = audit_sol.collect_results(directory / 'reward.json', root=ROOT)
    assert record['source'] == str(directory)
    assert record['speedup'] == pytest.approx(1.5) and failures(record) == []
    # Any document inside the directory names the same result, not only the reward record.
    assert audit_sol.collect_results(directory / 'verifier-config.json', root=ROOT) == [record]
    assert audit_sol.main(['--result-dir', str(directory / 'reward.json')]) == 0


def test_rejects_unusable_inputs(tmp_path):
    with pytest.raises(ValueError, match='Unknown task'):
        audit_sol.audit('infer-does-not-exist', 1.0)
    with pytest.raises(ValueError, match='nonnegative'):
        audit_sol.audit(LITE_TASK, -1.0)
    with pytest.raises(ValueError, match='finite number'):
        audit_sol.audit(LITE_TASK, float('inf'))
    with pytest.raises(FileNotFoundError, match='No such result path'):
        audit_sol.collect_results(tmp_path / 'absent')
    (tmp_path / 'empty').mkdir()
    with pytest.raises(ValueError, match='No reward.json'):
        audit_sol.collect_results(tmp_path / 'empty')

    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path)
    directory = harbor_result(tmp_path, scoring, rewards, summary, runtime)
    (directory / 'verifier-config.json').unlink()
    # The file name alone reads as a piece of both sentences naming it; the contract that is
    # absent is told from the one declaring no denominator unit by what each one asks for.
    with pytest.raises(ValueError, match=re.escape('missing or malformed verifier-config.json')):
        audit_sol.collect_results(directory, root=ROOT)


def test_rejects_a_recorded_contract_that_declares_no_denominator_unit(tmp_path):
    """The audit prices against the frozen denominator, so its unit cannot be absent."""
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path)
    directory = harbor_result(tmp_path, scoring, rewards, summary, runtime)
    contract = directory / 'verifier-config.json'
    recorded = json.loads(contract.read_text())

    del recorded['performance_baseline']['unit']
    contract.write_text(json.dumps(recorded))
    with pytest.raises(ValueError, match='declares no performance_baseline unit'):
        audit_sol.collect_results(directory, root=ROOT)

    del recorded['performance_baseline']
    contract.write_text(json.dumps(recorded))
    with pytest.raises(ValueError, match='declares no performance_baseline unit'):
        audit_sol.collect_results(directory, root=ROOT)


def test_rejects_a_recorded_denominator_that_is_not_positive(tmp_path):
    """Speedup divides by the frozen denominator, so one at or below zero cannot be audited."""
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path)
    directory = harbor_result(tmp_path, scoring, rewards, summary, runtime)
    contract = directory / 'verifier-config.json'
    recorded = json.loads(contract.read_text())

    for denominator in (0.0, -1.0):
        recorded['performance_baseline']['output_throughput'] = denominator
        contract.write_text(json.dumps(recorded))
        with pytest.raises(ValueError, match='scored baseline must be positive'):
            audit_sol.collect_results(directory, root=ROOT)


def test_rejects_a_recorded_denominator_that_names_no_quantity(tmp_path):
    """A denominator is declared under the quantity it was measured in, one of two names.

    The unit survives this edit, so the contract passes the check above it and the denominator is
    read where a reviewer would expect a number: a lookup failure deeper in the audit is what the
    sentence replaces.
    """
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path)
    directory = harbor_result(tmp_path, scoring, rewards, summary, runtime)
    contract = directory / 'verifier-config.json'
    recorded = json.loads(contract.read_text())

    del recorded['performance_baseline']['output_throughput']
    assert recorded['performance_baseline']['unit']
    contract.write_text(json.dumps(recorded))
    with pytest.raises(KeyError, match='declares neither output_throughput nor steps_per_hour'):
        audit_sol.collect_results(directory, root=ROOT)


def test_rejects_a_recorded_contract_that_declares_no_correctness_gate(tmp_path):
    """Every contract gates on one of the two kinds, and the audit recomputes the verdict.

    A recorded contract carrying neither is not a stricter submission: nothing the result claims
    about its correctness could be reproduced, so the audit prices none of it.
    """
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path)
    directory = harbor_result(tmp_path, scoring, rewards, summary, runtime)
    contract = directory / 'verifier-config.json'
    recorded = json.loads(contract.read_text())

    del recorded['gate']
    assert 'gate_policy' not in recorded
    contract.write_text(json.dumps(recorded))
    with pytest.raises(KeyError, match='declares neither a scalar gate nor a curve gate_policy'):
        audit_sol.collect_results(directory, root=ROOT)


def test_rejects_a_reward_record_that_is_not_an_object(tmp_path):
    """Every audited quantity is read out of the reward record by name, so a list prices nothing."""
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path)
    directory = harbor_result(tmp_path, scoring, rewards, summary, runtime)

    (directory / 'reward.json').write_text(json.dumps([rewards]))
    with pytest.raises(ValueError, match=re.escape('reward.json must contain a JSON object')):
        audit_sol.collect_results(directory, root=ROOT)


def test_rejects_a_receipt_that_claims_a_deployment_and_records_no_measurement(tmp_path):
    """A run that never deployed is priced at zero; one that deployed owes a measurement.

    Absent is zero only for the failure the receipt declares. A receipt that reports no deployment
    failure and still published no throughput, in its rewards or in its summary, leaves the audit
    with no numerator for the speedup every later check recomputes, so it is refused rather than
    read as a zero nobody recorded.
    """
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path)
    recorded = {key: value for key, value in rewards.items() if key != 'output_throughput'}
    assert recorded['deploy_success'] == 1
    # The summary is the other place a measurement is published, so a receipt missing both is
    # what reaches the refusal; a run that published one is audited against it instead.
    directory = harbor_result(tmp_path, scoring, recorded, None, runtime)

    with pytest.raises(ValueError, match='no measured throughput recorded'):
        audit_sol.collect_results(directory, root=ROOT)


def test_a_quantity_the_audit_did_not_derive_is_not_read_as_a_match():
    """Absent is not zero: the comparison every recomputation is reported through says so.

    The reachable site is `sol_score_recomputed`, which compares a score the audit declined
    to derive against one the receipt published; an absent quantity on either side is a
    disagreement, and two absent ones are the same quantity.
    """
    assert audit_sol._close(None, None) is True
    assert audit_sol._close(None, 0.0) is False
    assert audit_sol._close(0.0, None) is False
    assert audit_sol._close(1.0, 1.0 + 1e-12) is True
    assert audit_sol._close(1.0, 1.0001) is False


def test_a_rejection_renders_as_the_one_line_a_reviewer_acts_on():
    """`error:` lines are read by a reviewer, so a bare lookup failure must not print quoted."""
    scoring, _ = scored_contract()
    del scoring['gate']
    with pytest.raises(KeyError) as rejected:
        audit_sol.gate_spec(scoring)
    assert str(rejected.value).startswith("'"), 'the default rendering quotes the description'
    assert audit_sol.rejection(rejected.value) == (
        'scoring contract declares neither a scalar gate nor a curve gate_policy')

    assert audit_sol.rejection(KeyError('first', 'second')) == 'first; second'
    assert audit_sol.rejection(ValueError('No reward.json found under jobs/run')) == (
        'No reward.json found under jobs/run')
    assert audit_sol.rejection(FileNotFoundError(2, 'No such file or directory')) == (
        '[Errno 2] No such file or directory')
    # A rejection raised without a description still names something a reviewer can search.
    assert audit_sol.rejection(KeyError()) == 'KeyError'
    assert audit_sol.rejection(ValueError()) == 'ValueError'


def test_every_lookup_failure_the_audit_raises_carries_a_sentence_to_render():
    """The reader of an `error:` line is a reviewer, so this must hold for future sites too.

    `rejection()` unquotes a `KeyError` because the ones this module raises deliberately
    carry a description rather than a key name. A site added later that raises a bare key
    would print unquoted and read as prose, so each one is required to be a sentence.
    """
    module = ast.parse((ROOT / 'scripts' / 'analysis' / 'audit_sol.py').read_text())
    raised = [node.exc.args[0].value
              for node in ast.walk(module)
              if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)
              and isinstance(node.exc.func, ast.Name) and node.exc.func.id == 'KeyError'
              and len(node.exc.args) == 1 and isinstance(node.exc.args[0], ast.Constant)
              and isinstance(node.exc.args[0].value, str)]

    assert len(raised) >= 2, 'the read found no lookup failure to check'
    for description in raised:
        assert ' ' in description, f'{description!r} reads as a key name, not as a sentence'
        assert audit_sol.rejection(KeyError(description)) == description


def test_every_failure_the_audit_files_is_driven_by_a_named_case():
    """A failure nothing reaches promises a reviewer a finding the audit can no longer produce.

    The audit raises only on an input it cannot price at all; everything it has to say about a
    result it prices, it files into the report, so what this suite is held to is the failing
    rows rather than the `raise` statements read above. A check added to the module, or a
    branch of one reworded, shows up here as a failure nobody drives rather than as a case
    that quietly stopped reaching the branch it was written for.
    """
    found = filed(verdicts(AUDIT), filings(SUITE))

    assert found.read, f'{AUDIT} must file the failures this suite drives'
    assert [verdict.name for verdict in found.undriven()] == []
    assert [verdict.name for verdict in found.positional()] == []
    # A name several branches file needs each branch held to its own sentence: the name alone
    # says a row will appear, not which of the branches wrote it.
    assert [stem(verdict) for verdict in found.undistinguished()] == []


def test_every_refusal_of_the_audited_inputs_is_driven_by_a_named_case():
    """What the audit raises is read where the reading by filed failure finds nothing.

    An input it cannot price produces no record to file a verdict into, so the audit raises and
    `main` prints that one sentence and exits 2. A refusal added beside those ships driven by
    nothing otherwise: every case above audits an input the tool can read, so none of them ever
    reaches one. The sentence is the whole of what a reviewer is handed here, so a case naming a
    refusal only by a fragment several of them share is reported rather than credited.
    """
    found = driven(rejections(AUDIT), named_cases(SUITE))

    assert found.read, f'{AUDIT} must build the refusals this suite drives'
    assert [stem(built) for built in found.undriven()] == []
    assert [stem(built) for built in found.positional()] == []
    assert found.unspecific() == {}


def test_the_audit_guide_tabulates_every_check_the_report_files():
    """The Checks table is how a reviewer looks a finding up, so it is held both ways.

    A check no row names leaves a reviewer with a row of the report and nowhere to read what
    it means, and a row naming a check the tool no longer files sends them to a finding that
    cannot appear. A check that only ever reports says so in its own row as well: a failure
    condition stated for one is a finding a reviewer would act on and never see.
    """
    [table] = GUIDE.tables('Checks')
    assert table[0] == ['Check', 'Fails when', 'Skipped when']
    tabulated = {name: row for row in table[1:] for name in GUIDE.quotes(row[0])}

    found = verdicts(AUDIT)
    assert all(verdict.name for verdict in found), f'{AUDIT} files a check under no readable name'
    assert sorted(tabulated) == sorted({verdict.name for verdict in found})

    fails = {verdict.name for verdict in found if verdict.fails()}
    for name, row in tabulated.items():
        assert row[1].startswith('Never') is (name not in fails), (
            f'{name}: the row and the module disagree on whether this check can fail')


def test_rejects_a_recorded_contract_whose_denominator_names_no_throughput(tmp_path):
    """The second rejection that carries a description, reached through the same entry point."""
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path)
    directory = harbor_result(tmp_path, scoring, rewards, summary, runtime)
    contract = directory / 'verifier-config.json'
    recorded = json.loads(contract.read_text())

    # The unit survives, so the guard above passes and the audit prices on to the value.
    baseline = recorded['performance_baseline']
    for key in ('output_throughput', 'steps_per_hour'):
        baseline.pop(key, None)
    contract.write_text(json.dumps(recorded))

    with pytest.raises(KeyError) as rejected:
        audit_sol.collect_results(directory, root=ROOT)
    assert audit_sol.rejection(rejected.value) == (
        'performance_baseline declares neither output_throughput nor steps_per_hour')


def test_cli_requires_one_complete_input_mode(tmp_path):
    for argv in ([], ['--task', LITE_TASK], ['--throughput', '1.0'],
                 ['--result-dir', str(tmp_path), '--throughput', '1.0']):
        with pytest.raises(SystemExit) as exit_info:
            audit_sol.main(argv)
        assert exit_info.value.code == 2
    assert audit_sol.main(['--task', LITE_TASK, '--hardware', 'H200',
                           '--throughput', '400', '--gate-accuracy', '0.75']) == 0


def test_an_input_that_cannot_be_audited_keeps_its_own_exit_code(tmp_path, capsys):
    """Exit code 1 means a result was audited and did fail, so an unreadable input is apart."""
    absent = tmp_path / 'absent'
    assert audit_sol.main(['--result-dir', str(absent)]) == 2
    streams = capsys.readouterr()
    assert streams.out == ''
    assert streams.err == f'error: No such result path: {absent}\n'
