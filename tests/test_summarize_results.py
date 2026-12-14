"""Offline aggregation of several recorded runs into one leaderboard submission summary.

A trial the summary cannot audit is reported as a row of the table, so the aggregate states what
it could not read instead of refusing. What it does refuse is a run path that holds nothing to
aggregate at all, and a report destination nothing could be written to; those refusals are driven
by cases named for the path they plant, here and in the command-line suite, and read back against
the module so a reworded or newly added one cannot ship undriven.
"""
import json
from pathlib import Path
import re
import statistics

import pytest

from schemas.build import load_yaml
from scripts.analysis import summarize_results
from tests.guide_tables import driven, named_cases, rejections, stem
from tests.test_audit_sol import (H20_TASK, LITE_TASK, benchmark_summary, complete_score_run,
                                  score_rewards, scored_contract, standalone_result)
from tests.verifier_artifacts import harbor_documents, write_documents
from verify.inference.infer_verifier import _build_rewards
from verify.inference.sol_score import add_sol_score, reference_digest

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = 'scripts/analysis/summarize_results.py'
SUITE = 'tests/test_summarize_results.py'
# The entry point refuses a report destination before it reads anything, so the cases naming
# those two refusals are written where the entry points themselves are run.
CLI_SUITE = 'tests/test_analysis_cli.py'
VL_TASK = 'infer-qwen3vl-32b'


def score_payload(*, speedup: float = 1.5, hardware: str = 'H200', task_id: str = LITE_TASK,
                  accuracy: float | None = None) -> dict:
    """Build the verifier documents a complete score run records, keyed by file name."""
    scoring, reference = scored_contract(task_id, hardware)
    baseline = float(scoring['performance_baseline']['output_throughput'])
    gate = float(scoring['gate']['center']) if accuracy is None else accuracy
    summary = benchmark_summary(baseline * speedup, gate)
    rewards = score_rewards(scoring, reference, summary)
    runtime = {'backend': 'modal', 'gpu': hardware, 'gpus': 1,
               'sol_reference_sha256': reference_digest(reference)}
    return harbor_documents(scoring, rewards, summary, runtime)


def extended_payload(*, speedup: float = 1.4, task_id: str = H20_TASK) -> dict:
    """Build a score payload for an extended H20 task, which publishes no SOL reference."""
    scoring = load_yaml(ROOT / 'tasks' / task_id / 'task.yaml')['verifier']['scoring']
    gate = scoring['gate']
    baseline = float(scoring['performance_baseline']['output_throughput'])
    summary = benchmark_summary(baseline * speedup, float(gate['center']))
    rewards = _build_rewards(summary, baseline, float(gate['center']), float(gate['tolerance']),
                             gate.get('comparison', 'two_sided'), gate_kind=gate['kind'])
    return harbor_documents(scoring, rewards, summary,
                            {'backend': 'modal', 'gpu': 'H20', 'gpus': 8})


def job_directory(root: Path, name: str) -> Path:
    """Create a Harbor job directory, whose own result.json names no task."""
    job = root / name
    job.mkdir(parents=True)
    (job / 'config.json').write_text(json.dumps({'jobs_dir': 'jobs', 'n_attempts': 3}))
    (job / 'result.json').write_text(json.dumps({'id': name, 'stats': {'n_completed_trials': 1}}))
    return job


def write_trial(job: Path, task_id: str, trial: str, payload: dict | None, *,
                exception: dict | None = None, agent: str = 'opencode',
                model: str = 'provider/example-model-1.0') -> Path:
    """Write one Harbor trial directory in the layout a job produces."""
    directory = job / f'{task_id}__{trial}'
    (directory / 'steps' / 'optimize').mkdir(parents=True)
    (directory / 'result.json').write_text(json.dumps(
        {'task_name': f'rsibench/{task_id}', 'trial_name': directory.name,
         'exception_info': exception}))
    (directory / 'config.json').write_text(json.dumps(
        {'task': {'path': f'snapshot/tasks/{task_id}'}, 'trial_name': directory.name,
         'agent': {'name': agent, 'model_name': model}}))
    if payload is not None:
        write_documents(directory / 'steps' / 'optimize' / 'verifier', payload)
    return directory


def summary_of(*paths: Path, allow_incomplete: bool = False, hardware: str | None = None) -> dict:
    runs = [summarize_results.Run(path) for path in paths]
    trials = summarize_results.gather(runs, root=ROOT, hardware=hardware)
    return summarize_results.summarize(trials, runs=[run.label for run in runs],
                                       allow_incomplete=allow_incomplete)


def task_entry(document: dict, task_id: str) -> dict:
    return next(entry for entry in document['tasks'] if entry['task'] == task_id)


def test_three_trials_of_one_job_become_one_task_row(tmp_path):
    job = job_directory(tmp_path, 'jobs/three-seeds')
    speedups = (1.4, 1.5, 1.6)
    for index, speedup in enumerate(speedups):
        write_trial(job, LITE_TASK, f'seed{index}', score_payload(speedup=speedup))

    document = summary_of(job)
    entry = task_entry(document, LITE_TASK)
    assert (entry['attempts'], entry['scored'], entry['passed']) == (3, 3, 3)
    assert entry['pass_rate'] == pytest.approx(1.0)
    assert entry['speedup']['mean'] == pytest.approx(statistics.fmean(speedups))
    assert entry['speedup']['stdev'] == pytest.approx(statistics.stdev(speedups))
    assert entry['speedup']['min'] == pytest.approx(min(speedups))
    assert entry['speedup']['max'] == pytest.approx(max(speedups))
    assert entry['reward']['mean'] == pytest.approx(statistics.fmean(speedups))
    assert entry['hardware'] == ['H200'] and entry['unit'] == 'tokens/s'
    assert entry['sol_score']['n'] == 3 and entry['sol_score']['mean'] > 0.5
    assert document['problems'] == []
    assert document['overall']['pass_rate'] == pytest.approx(1.0)
    assert document['overall']['reward_mean'] == pytest.approx(statistics.fmean(speedups))


def test_separate_run_directories_aggregate_into_the_same_task(tmp_path):
    jobs = []
    for index, speedup in enumerate((1.2, 1.3)):
        job = job_directory(tmp_path, f'jobs/seed-{index}')
        write_trial(job, LITE_TASK, 'only', score_payload(speedup=speedup))
        jobs.append(job)

    document = summary_of(*jobs)
    entry = task_entry(document, LITE_TASK)
    assert entry['attempts'] == 2 and entry['scored'] == 2
    assert entry['speedup']['mean'] == pytest.approx(1.25)
    assert document['overall']['runs'] == 2 and len(document['runs']) == 2
    assert {row['run'] for row in document['trials']} == set(document['runs'])


def test_single_trial_reports_no_standard_deviation(tmp_path):
    job = job_directory(tmp_path, 'single')
    write_trial(job, LITE_TASK, 'only', score_payload(speedup=1.5))

    document = summary_of(job)
    entry = task_entry(document, LITE_TASK)
    assert entry['speedup']['stdev'] is None and entry['speedup']['n'] == 1
    report = summarize_results.format_summary(document)
    assert '1.5000' in report and '±' not in report


def test_macro_average_weights_tasks_equally(tmp_path):
    job = job_directory(tmp_path, 'uneven')
    for index, speedup in enumerate((1.0, 2.0, 3.0)):
        write_trial(job, LITE_TASK, f'seed{index}', score_payload(speedup=speedup))
    write_trial(job, VL_TASK, 'seed0', score_payload(speedup=5.0, task_id=VL_TASK))

    document = summary_of(job)
    assert task_entry(document, LITE_TASK)['reward']['mean'] == pytest.approx(2.0)
    assert task_entry(document, VL_TASK)['reward']['mean'] == pytest.approx(5.0)
    # A macro average over the two tasks, not a pooled average over the four trials.
    assert document['overall']['reward_mean'] == pytest.approx(3.5)
    assert document['overall']['attempts'] == 4 and document['overall']['tasks'] == 2


def test_gate_failure_is_a_recorded_zero_that_lowers_the_pass_rate(tmp_path):
    gate = load_yaml(ROOT / 'tasks' / LITE_TASK / 'task.yaml')['verifier']['scoring']['gate']
    below = float(gate['center']) - float(gate['tolerance']) - 0.05
    job = job_directory(tmp_path, 'gate')
    write_trial(job, LITE_TASK, 'pass', score_payload(speedup=2.0))
    write_trial(job, LITE_TASK, 'fail', score_payload(speedup=2.0, accuracy=below))

    document = summary_of(job)
    entry = task_entry(document, LITE_TASK)
    assert (entry['attempts'], entry['scored'], entry['passed']) == (2, 2, 1)
    assert entry['pass_rate'] == pytest.approx(0.5)
    # The failed gate scores zero and is averaged in; the measured speedup is not lost.
    assert entry['reward']['mean'] == pytest.approx(1.0)
    assert entry['speedup']['mean'] == pytest.approx(2.0)
    assert entry['sol_score']['mean'] == pytest.approx(
        statistics.fmean([row['sol_score'] for row in document['trials']]))
    assert document['problems'] == []


def test_deployment_failure_is_excluded_and_counts_against_the_pass_rate(tmp_path):
    payload = score_payload(speedup=1.5)
    failed = {'verifier-config.json': payload['verifier-config.json'],
              'runtime.json': payload['runtime.json'],
              'reward.json': add_sol_score({'reward': 0.0, 'deploy_success': 0},
                                           payload['verifier-config.json']['sol_reference'])}
    job = job_directory(tmp_path, 'deploy')
    write_trial(job, LITE_TASK, 'good', payload)
    write_trial(job, LITE_TASK, 'bad', failed)

    document = summary_of(job)
    entry = task_entry(document, LITE_TASK)
    assert (entry['attempts'], entry['scored'], entry['passed']) == (2, 1, 1)
    assert entry['pass_rate'] == pytest.approx(0.5)
    assert entry['speedup']['n'] == 1 and entry['speedup']['mean'] == pytest.approx(1.5)
    excluded = [row for row in document['trials'] if row['status'] == summarize_results.EXCLUDED]
    assert len(excluded) == 1 and 'deploy_success=0' in excluded[0]['reasons'][0]
    # An attempt that never deployed is an eligibility verdict, not a contract mismatch.
    assert document['problems'] == []
    assert 'Trials excluded from the statistics' in summarize_results.format_summary(document)


def test_smoke_receipt_is_excluded_from_the_statistics(tmp_path):
    payload = score_payload(speedup=1.5)
    summary = payload['benchmark-summary.json']
    smoke = {**payload, 'reward.json': {
        'smoke_complete': 1, 'reward': 1.0, 'deploy_success': 1,
        'output_throughput': summary['performance']['output_throughput'],
        'gate_accuracy': summary['gate']['accuracy'], 'request_success_rate': 1.0}}
    job = job_directory(tmp_path, 'smoke')
    write_trial(job, LITE_TASK, 'score', payload)
    write_trial(job, LITE_TASK, 'smoke', smoke)

    document = summary_of(job)
    assert task_entry(document, LITE_TASK)['scored'] == 1
    assert document['overall']['modes'] == ['score', 'smoke']
    # A receipt claims no formal score, so its findings are exclusion reasons rather than
    # contract problems of the aggregate; audit_sol.py remains the per-result verdict.
    [excluded] = [row for row in document['trials'] if row['status'] != summarize_results.SCORED]
    assert [reason.split(':')[0] for reason in excluded['reasons']] == [
        'reward_recomputed', 'formal_score_eligible']
    assert document['problems'] == []


def test_contract_mismatch_fails_the_whole_summary(tmp_path, capsys):
    payload = score_payload(speedup=1.5)
    tampered = {**payload, 'reward.json': {**payload['reward.json'], 'sol_score': 0.99}}
    job = job_directory(tmp_path, 'tampered')
    write_trial(job, LITE_TASK, 'honest', payload)
    write_trial(job, LITE_TASK, 'claimed', tampered)

    document = summary_of(job)
    assert any('sol_score_recomputed' in problem for problem in document['problems'])
    assert task_entry(document, LITE_TASK)['scored'] == 1
    assert summarize_results.main([str(job), '--root', str(ROOT)]) == 1
    output = capsys.readouterr().out
    assert output.splitlines()[-1].startswith('FAIL: 1 task(s), 2 trial(s), 1 scored')
    assert '## Problems' in output


def test_trial_without_a_verifier_result_is_reported_as_missing(tmp_path):
    job = job_directory(tmp_path, 'partial')
    write_trial(job, LITE_TASK, 'done', score_payload(speedup=1.5))
    write_trial(job, LITE_TASK, 'pending', None)

    document = summary_of(job)
    entry = task_entry(document, LITE_TASK)
    assert (entry['attempts'], entry['scored']) == (2, 1)
    assert entry['pass_rate'] == pytest.approx(0.5)
    missing = [row for row in document['trials'] if row['status'] == summarize_results.MISSING]
    assert len(missing) == 1 and missing[0]['reasons'] == ['no verifier reward.json recorded']
    assert len(document['problems']) == 1
    # A run still in progress can be summarized without failing the exit code.
    assert summary_of(job, allow_incomplete=True)['problems'] == []
    assert summarize_results.main([str(job), '--root', str(ROOT), '--allow-incomplete']) == 0


def test_recorded_exception_excludes_an_otherwise_complete_trial(tmp_path):
    job = job_directory(tmp_path, 'exception')
    write_trial(job, LITE_TASK, 'clean', score_payload(speedup=1.5))
    write_trial(job, LITE_TASK, 'broken', score_payload(speedup=9.0),
                exception={'exception_type': 'NonZeroAgentExitCodeError',
                           'exception_message': 'agent exited with code 1'})

    document = summary_of(job)
    entry = task_entry(document, LITE_TASK)
    assert (entry['attempts'], entry['scored'], entry['passed']) == (2, 1, 1)
    assert entry['speedup']['mean'] == pytest.approx(1.5)
    excluded = [row for row in document['trials'] if row['status'] == summarize_results.EXCLUDED]
    assert excluded[0]['reasons'] == [
        'trial recorded NonZeroAgentExitCodeError: agent exited with code 1']
    # A voided trial is an eligibility matter, so the aggregate still reports a score.
    assert document['problems'] == []


def test_unreadable_result_directory_is_reported_relative_to_its_run(tmp_path, monkeypatch):
    job = job_directory(tmp_path, 'jobs/broken')
    write_trial(job, LITE_TASK, 'good', score_payload(speedup=1.5))
    trial = write_trial(job, LITE_TASK, 'bad', score_payload(speedup=1.5))
    (trial / 'steps/optimize/verifier/verifier-config.json').unlink()

    monkeypatch.chdir(tmp_path)
    document = summary_of(Path('jobs/broken'))
    unreadable = [row for row in document['trials']
                  if row['status'] == summarize_results.UNREADABLE]
    assert len(unreadable) == 1
    assert unreadable[0]['task'] == LITE_TASK
    assert 'verifier-config.json' in unreadable[0]['reasons'][0]
    assert task_entry(document, LITE_TASK)['attempts'] == 2
    assert len(document['problems']) == 1
    report = summarize_results.format_summary(document)
    assert str(tmp_path) not in report, 'the report must not expose absolute paths'
    assert f'{LITE_TASK}__bad/steps/optimize/verifier' in report


def test_a_contract_without_a_gate_leaves_the_other_seeds_summarized(tmp_path):
    """A contract key the documents never declared is one unreadable trial, not a lost run."""
    job = job_directory(tmp_path, 'jobs/no-gate')
    for index, speedup in enumerate((1.4, 1.5)):
        write_trial(job, LITE_TASK, f'seed{index}', score_payload(speedup=speedup))
    contract = (job / f'{LITE_TASK}__seed1' / 'steps' / 'optimize' / 'verifier'
                / 'verifier-config.json')
    recorded = json.loads(contract.read_text())
    del recorded['gate']
    contract.write_text(json.dumps(recorded))

    document = summary_of(job)
    [unreadable] = [row for row in document['trials']
                    if row['status'] == summarize_results.UNREADABLE]
    # The reason reads as a sentence, not as the repr of a bare lookup failure.
    assert unreadable['reasons'] == [
        'scoring contract declares neither a scalar gate nor a curve gate_policy']
    entry = task_entry(document, LITE_TASK)
    assert (entry['attempts'], entry['scored']) == (2, 1)
    assert entry['speedup']['mean'] == pytest.approx(1.4)
    assert len(document['problems']) == 1


def test_task_whose_only_attempt_failed_always_fails_the_summary(tmp_path):
    payload = score_payload(speedup=1.5)
    failed = {'verifier-config.json': payload['verifier-config.json'],
              'runtime.json': payload['runtime.json'],
              'reward.json': add_sol_score({'reward': 0.0, 'deploy_success': 0},
                                           payload['verifier-config.json']['sol_reference'])}
    job = job_directory(tmp_path, 'all-failed')
    write_trial(job, LITE_TASK, 'bad', failed)

    document = summary_of(job, allow_incomplete=True)
    assert document['problems'] == [f'{LITE_TASK}: no scored trial among 1 recorded attempt(s)']
    assert task_entry(document, LITE_TASK)['pass_rate'] == 0.0
    assert summarize_results.main([str(job), '--root', str(ROOT), '--allow-incomplete']) == 1


def test_task_with_only_pending_attempts_is_accepted_as_incomplete(tmp_path):
    job = job_directory(tmp_path, 'in-progress')
    write_trial(job, LITE_TASK, 'done', score_payload(speedup=1.5))
    write_trial(job, H20_TASK, 'pending', None)

    # A task that recorded nothing yet has not been evaluated, which is what the flag accepts.
    assert summary_of(job, allow_incomplete=True)['problems'] == []
    assert summarize_results.main([str(job), '--root', str(ROOT), '--allow-incomplete']) == 0
    problems = summary_of(job)['problems']
    assert f'{H20_TASK}: no scored trial among 1 recorded attempt(s)' in problems
    assert any(problem.endswith(f'({H20_TASK}): no verifier reward.json recorded')
               for problem in problems)
    assert len(problems) == 2


def test_extended_task_reports_no_sol_score(tmp_path):
    job = job_directory(tmp_path, 'extended')
    write_trial(job, H20_TASK, 'seed0', extended_payload(speedup=1.4))
    write_trial(job, H20_TASK, 'seed1', extended_payload(speedup=1.6))

    document = summary_of(job)
    entry = task_entry(document, H20_TASK)
    assert entry['scored'] == 2 and entry['hardware'] == ['H20']
    assert entry['speedup']['mean'] == pytest.approx(1.5)
    assert entry['sol_score'] == {'n': 0, 'mean': None, 'stdev': None, 'min': None, 'max': None}
    assert document['overall']['sol_score_mean'] is None
    assert document['overall']['sol_score_tasks'] == 0
    assert document['problems'] == []
    report = summarize_results.format_summary(document)
    assert f'| `{H20_TASK}` | tokens/s | 2 | 2 | 1.000 |' in report
    assert report.rstrip().endswith('PASS: 1 task(s), 2 trial(s), 2 scored, 2 passed')
    assert f'| {summarize_results.EMPTY} |' in report


def test_hardware_override_reprices_against_the_requested_preset(tmp_path):
    job = job_directory(tmp_path, 'lite')
    write_trial(job, LITE_TASK, 'seed0', score_payload(speedup=1.5, hardware='H200'))

    assert summary_of(job)['overall']['hardware'] == ['H200']
    # The run recorded the calibrated H200 denominator; pricing it as H20 must not pass.
    repriced = summary_of(job, hardware='H20')
    assert repriced['overall']['hardware'] == ['H20']
    assert any('baseline_denominator' in problem for problem in repriced['problems'])
    assert summarize_results.main([str(job), '--root', str(ROOT), '--hardware', 'H20']) == 1


def test_mixed_agents_and_models_are_reported_as_a_warning(tmp_path):
    job = job_directory(tmp_path, 'mixed')
    write_trial(job, LITE_TASK, 'a', score_payload(speedup=1.5), model='provider/model-a')
    write_trial(job, LITE_TASK, 'b', score_payload(speedup=1.5), agent='codex',
                model='provider/model-b')

    document = summary_of(job)
    assert document['overall']['agents'] == ['codex', 'opencode']
    assert document['overall']['models'] == ['provider/model-a', 'provider/model-b']
    report = summarize_results.format_summary(document)
    assert 'Warning: the summarized runs do not share one agent and model.' in report
    assert '| Agent | `codex`, `opencode` |' in report
    # A mixed aggregate is reported, not rejected: the reviewer decides.
    assert document['problems'] == []


def test_standalone_outputs_are_summarized_without_a_harbor_trial(tmp_path):
    scoring, _, summary, rewards, _ = complete_score_run(tmp_path, speedup=1.25)
    standalone_result(tmp_path, scoring, rewards, summary)

    document = summary_of(tmp_path / 'out')
    entry = task_entry(document, LITE_TASK)
    assert entry['scored'] == 1 and entry['speedup']['mean'] == pytest.approx(1.25)
    row = document['trials'][0]
    assert row['trial'] == LITE_TASK and row['source'] == LITE_TASK
    assert row['agent'] is None and row['model'] is None
    assert document['overall']['agents'] == []
    assert document['problems'] == []


def test_grm_reward_file_is_not_mistaken_for_a_result(tmp_path):
    job = job_directory(tmp_path, 'grm')
    trial = write_trial(job, LITE_TASK, 'seed0', score_payload(speedup=1.5))
    verifier = trial / 'steps/optimize/verifier'
    (verifier / 'grm-reward.json').write_text(json.dumps({'grm_score': 1.0}))
    (verifier / 'reward-details.json').write_text(json.dumps({'detail': 1}))

    document = summary_of(job)
    assert document['overall']['attempts'] == 1
    assert task_entry(document, LITE_TASK)['scored'] == 1


def test_markdown_and_json_outputs_render_the_same_aggregate(tmp_path, capsys):
    job = job_directory(tmp_path, 'outputs')
    for index, speedup in enumerate((1.4, 1.6)):
        write_trial(job, LITE_TASK, f'seed{index}', score_payload(speedup=speedup))

    assert summarize_results.main([str(job), '--root', str(ROOT), '--json']) == 0
    document = json.loads(capsys.readouterr().out)
    assert set(document) == {'runs', 'overall', 'tasks', 'trials', 'problems'}
    assert len(document['trials']) == 2
    assert task_entry(document, LITE_TASK)['speedup']['mean'] == pytest.approx(1.5)

    report_path, json_path = tmp_path / 'summary.md', tmp_path / 'summary.json'
    assert summarize_results.main([str(job), '--root', str(ROOT), '--markdown', str(report_path),
                                   '--json', str(json_path)]) == 0
    assert capsys.readouterr().out == ''
    assert json.loads(json_path.read_text())['overall'] == document['overall']
    report = report_path.read_text()
    assert report.startswith('# RSIBench-Infra results summary')
    assert report.endswith('PASS: 1 task(s), 2 trial(s), 2 scored, 2 passed\n')
    assert ('| Task | Unit | Trials | Scored | Pass rate | Measured throughput | Speedup '
            '| reward | sol_score |') in report
    assert f'| `{LITE_TASK}` | tokens/s | 2 | 2 | 1.000 | ' in report
    assert '1.5000 ± ' in report

    assert summarize_results.main([str(job), '--root', str(ROOT)]) == 0
    assert capsys.readouterr().out == report


def test_report_is_deterministic_and_orders_trials_by_task(tmp_path):
    job = job_directory(tmp_path, 'order')
    write_trial(job, VL_TASK, 'z', score_payload(speedup=1.1, task_id=VL_TASK))
    write_trial(job, LITE_TASK, 'b', score_payload(speedup=1.2))
    write_trial(job, LITE_TASK, 'a', score_payload(speedup=1.3))

    document = summary_of(job)
    assert [row['trial'] for row in document['trials']] == [
        f'{LITE_TASK}__a', f'{LITE_TASK}__b', f'{VL_TASK}__z']
    assert [entry['task'] for entry in document['tasks']] == [LITE_TASK, VL_TASK]
    assert summarize_results.format_summary(document) == summarize_results.format_summary(
        summary_of(job))


def test_rejects_run_paths_that_hold_no_recorded_result(tmp_path):
    with pytest.raises(FileNotFoundError, match='No such result path'):
        summary_of(tmp_path / 'absent')
    empty = tmp_path / 'empty'
    empty.mkdir()
    # The sentence names the two documents a reviewer can point the summary at, which is what
    # they have to act on: the path itself resolved, and held nothing either of them names. It
    # is escaped rather than matched as a pattern, where each `.` would stand for any character
    # and leave the file names it separates unasserted.
    with pytest.raises(ValueError, match=re.escape(
            'expected a trial result.json or a verifier reward.json')):
        summary_of(empty)


def test_every_refusal_of_the_summary_is_driven_by_a_named_case():
    """A refusal no case names cannot be cited, so a reworded or newly added one cannot ship undriven.

    Everything this tool has to say about a trial it audited is a row of the aggregate, and a trial
    it could not audit is a row too, so the cases above hold the table rather than any refusal. The
    two that are left turn down the aggregate before it starts - a run path and a report
    destination - and the entry point renders either as a usage error rather than a traceback.
    """
    found = driven(rejections(SUMMARY), [*named_cases(SUITE), *named_cases(CLI_SUITE)])

    assert found.read, f'{SUMMARY} must build the refusals these suites drive'
    assert [stem(built) for built in found.undriven()] == []
    assert [stem(built) for built in found.positional()] == []
    assert found.unspecific() == {}


def test_statistics_helper_reports_a_sample_deviation():
    assert summarize_results._stats([]) == {'n': 0, 'mean': None, 'stdev': None, 'min': None,
                                            'max': None}
    single = summarize_results._stats([2.5])
    assert single['mean'] == 2.5 and single['stdev'] is None
    spread = summarize_results._stats([1.0, 2.0, 3.0, 4.0])
    assert spread['mean'] == pytest.approx(2.5)
    assert spread['stdev'] == pytest.approx(statistics.stdev([1.0, 2.0, 3.0, 4.0]))
    assert (spread['min'], spread['max']) == (1.0, 4.0)


def test_table_cells_escape_a_diagnostic_that_contains_a_pipe():
    assert summarize_results._cell('a | b') == 'a \\| b'
    assert summarize_results._cell('one\ntwo') == 'one two'
    assert summarize_results._cell('') == summarize_results.EMPTY
