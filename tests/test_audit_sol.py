"""Offline audit of recorded results: recomputed speedup, gates, and SOL identity."""
import ast
import json
from pathlib import Path

import pytest

from schemas.build import load_yaml
from schemas.sol_presets import sol_reference
from scripts.analysis import audit_sol
from tests.verifier_artifacts import (DERIVED, write_documents, write_harbor_trial,
                                      write_standalone_output)
from verify.inference.infer_verifier import _build_rewards, _build_rollout_rewards
from verify.inference.sol_score import add_sol_score, reference_digest
from verify.training.rl_gate import evaluate_semantic_families, infra_error_result
from verify.training.train_verifier import _build_rewards as _build_training_rewards

ROOT = Path(__file__).resolve().parents[1]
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
    assert statuses(record)['sol_reference_sha256'] == audit_sol.OK
    assert 'sol_score_recomputed' in failures(record)

    stale = harbor_result(tmp_path / 'stale', scoring, rewards, summary, runtime)
    [record] = audit_sol.collect_results(stale, root=ROOT)
    assert 'sol_reference_sha256' in failures(record)


def test_rejects_a_recorded_gate_verdict_that_contradicts_the_threshold(tmp_path):
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path, speedup=1.5)
    limit = float(scoring['gate']['center']) - float(scoring['gate']['tolerance'])
    rewards = {**rewards, 'gate_accuracy': limit - 0.1, 'accuracy_within_tolerance': 1}
    directory = harbor_result(tmp_path, scoring, rewards, summary, runtime)

    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert 'correctness_gate' in failures(record)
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
    assert 'FAIL names 0 failure(s)' in details(record)['gate_failure_count']

    directory = training_result(tmp_path / 'verdict', gate_result=curve_gate_result())
    (directory / 'gate-result.json').write_text(json.dumps(curve_gate_result(drifted=True)))
    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert record['gate']['passed'] is False and record['reward'] == 0.0
    assert sorted(failures(record)) == ['correctness_gate', 'gate_failure_count',
                                        'reward_recomputed']
    assert 'gate_passed=1' in details(record)['correctness_gate']
    assert "gate_status='PASS'" in details(record)['correctness_gate']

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
    assert 'not a JSON object' in details(record)['correctness_gate']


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
    baseline = float(scoring['performance_baseline']['output_throughput'])
    throughput = summary['performance']['output_throughput']
    verdict = {'solved': 1, 'n_tasks': 4, 'perf': {
        'output_throughput': throughput, 'requests_200': 4, 'ttft_ms_p50': 80.0,
        'ttft_ms_p99': 130.0, 'span_sec': 600.0}}
    rewards = _build_rollout_rewards(
        summary['gate'], verdict, baseline, float(scoring['gate']['center']),
        float(scoring['gate']['tolerance']), 3,
        gate_comparison=scoring['gate'].get('comparison', 'two_sided'))
    rewards = add_sol_score(rewards, reference)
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


def test_rejects_unusable_inputs(tmp_path):
    with pytest.raises(ValueError, match='Unknown task'):
        audit_sol.audit('infer-does-not-exist', 1.0)
    with pytest.raises(ValueError, match='nonnegative'):
        audit_sol.audit(LITE_TASK, -1.0)
    with pytest.raises(ValueError, match='finite number'):
        audit_sol.audit(LITE_TASK, float('inf'))
    with pytest.raises(FileNotFoundError):
        audit_sol.collect_results(tmp_path / 'absent')
    (tmp_path / 'empty').mkdir()
    with pytest.raises(ValueError, match='No reward.json'):
        audit_sol.collect_results(tmp_path / 'empty')

    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path)
    directory = harbor_result(tmp_path, scoring, rewards, summary, runtime)
    (directory / 'verifier-config.json').unlink()
    with pytest.raises(ValueError, match='verifier-config.json'):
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
