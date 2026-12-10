"""Offline audit of recorded results: recomputed speedup, gates, and SOL identity."""
import json
from pathlib import Path

import pytest

from schemas.build import load_yaml
from schemas.sol_presets import sol_reference
from scripts.analysis import audit_sol
from verify.inference.infer_verifier import _build_rewards, _build_rollout_rewards
from verify.inference.sol_score import add_sol_score, reference_digest

ROOT = Path(__file__).resolve().parents[1]
LITE_TASK = 'infer-qwen3p8-27b'
H20_TASK = 'infer-glm5p3-744b'
PRESET_TASKS = {
    'infer-qwen3p8-27b', 'infer-museglimmer-30b', 'infer-qwen3vl-32b',
    'infer-llada2p1mini-16b', 'infer-wan2p2ti2v-5b',
}


def statuses(record: dict) -> dict[str, str]:
    return {item['name']: item['status'] for item in record['checks']}


def failures(record: dict) -> list[str]:
    return [item['name'] for item in record['checks'] if item['status'] == audit_sol.FAILED]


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


def harbor_result(tmp_path: Path, scoring: dict, rewards: dict, summary: dict,
                  runtime: dict, task_id: str = LITE_TASK) -> Path:
    """Write a Harbor trial verifier directory; the task name comes from the trial path."""
    directory = tmp_path / 'jobs' / 'job' / task_id / 'trial-1' / 'verifier'
    directory.mkdir(parents=True)
    (directory / 'verifier-config.json').write_text(json.dumps(scoring, indent=2))
    (directory / 'reward.json').write_text(json.dumps(rewards, indent=2))
    (directory / 'benchmark-summary.json').write_text(json.dumps(summary, indent=2))
    (directory / 'runtime.json').write_text(json.dumps(runtime, indent=2))
    return directory


def standalone_result(tmp_path: Path, scoring: dict, rewards: dict, summary: dict,
                      task_id: str = LITE_TASK, mode: str = 'score') -> Path:
    """Write a standalone verifier output directory, whose reward.json is numeric only."""
    directory = tmp_path / 'out' / task_id
    directory.mkdir(parents=True)
    numeric = {key: value for key, value in rewards.items()
               if isinstance(value, (int, float)) and not isinstance(value, bool)}
    (directory / 'reward.json').write_text(json.dumps(numeric, indent=2))
    (directory / 'eval-summary.json').write_text(json.dumps(
        {'rewards': rewards, 'mode': mode, 'summary': summary}, indent=2))
    (directory / 'verifier-config.json').write_text(json.dumps(scoring, indent=2))
    return directory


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
    directory = tmp_path / 'jobs' / 'job' / LITE_TASK / 'trial-1' / 'verifier'
    directory.mkdir(parents=True)
    (directory / 'verifier-config.json').write_text(json.dumps(scoring))
    (directory / 'reward.json').write_text(json.dumps(rewards))
    (directory / 'runtime.json').write_text(json.dumps(runtime))

    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert record['measured_throughput'] == 0.0
    assert record['reward'] == 0.0 and record['sol_score'] == 0.0
    assert 'formal_score_eligible' in failures(record)
    assert statuses(record)['sol_score_recomputed'] == audit_sol.OK


def test_resolves_the_task_from_a_harbor_trial_result_file(tmp_path):
    scoring, reference, summary, rewards, runtime = complete_score_run(tmp_path)
    directory = tmp_path / 'job' / 'trial-1' / 'verifier'
    directory.mkdir(parents=True)
    (directory / 'verifier-config.json').write_text(json.dumps(scoring))
    (directory / 'reward.json').write_text(json.dumps(rewards))
    (directory / 'runtime.json').write_text(json.dumps(runtime))
    (directory / 'benchmark-summary.json').write_text(json.dumps(summary))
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


def test_cli_requires_one_complete_input_mode(tmp_path):
    for argv in ([], ['--task', LITE_TASK], ['--throughput', '1.0'],
                 ['--result-dir', str(tmp_path), '--throughput', '1.0']):
        with pytest.raises(SystemExit) as exit_info:
            audit_sol.main(argv)
        assert exit_info.value.code == 2
    assert audit_sol.main(['--task', LITE_TASK, '--hardware', 'H200',
                           '--throughput', '400', '--gate-accuracy', '0.75']) == 0
