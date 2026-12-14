"""Hold every refusal of the baseline recorder to a case named for the evidence it plants.

The recorder is what turns a finished native Oracle calibration into the denominator every later
speedup divides by, so a run it admits by mistake does not fail anything: it silently reprices every
submission measured against that denominator. It is run by hand after the job finishes, which makes
the sentence each refusal leads with the only thing its operator has to act on, and the readings
below therefore name a case after the unsound evidence that reaches each one.

A smoke run, a short run disguised as a calibration, and a failed step are the three an operator is
most likely to offer; they are rows of the evidence table rather than cases of their own.
"""
import hashlib
import json
from pathlib import Path
import shutil

import pytest

from scripts.calibration import record_harbor_baseline
from scripts.calibration.record_harbor_baseline import (
    aggregate_video_baselines,
    main,
    validated_baselines,
)
from tests.guide_tables import driven, named_cases, rejections, stem
from verify.inference.baseline import baseline_conditions

ROOT = Path(__file__).resolve().parents[1]
RECORDER = 'scripts/calibration/record_harbor_baseline.py'
SUITE = 'tests/test_harbor_baseline.py'
BASELINE = 'runtimes/modal-baseline.json'
RUNTIME_ID = 'runtime-id'
IMAGE_ID = 'im-frozen'
CASES = ['a', 'b', 'c', 'd']


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n')
    return path


def video_records(job, seconds=(600, 400, 500)):
    """Return one admitted record per full-workset video calibration, as the recorder built them."""
    conditions = {'video_benchmark': {'case_ids': list(CASES)}}
    return [(job / 'baseline.json', {
        'runtime_spec_sha256': RUNTIME_ID, 'service_image_id': IMAGE_ID,
        'evidence_sha256': {'receipt': str(duration)},
        'performance_baseline': {'baseline_conditions': conditions,
                                 'output_throughput': 3600 * len(CASES) / duration},
        'video_calibration_measurement': {'completed': len(CASES), 'wall_time_sec': duration},
    }) for duration in seconds]


@pytest.fixture
def calibration_job(tmp_path, monkeypatch):
    """Write one complete native Oracle calibration job beside the task it would be recorded against.

    Every case below starts from this job and plants exactly one defect in it, so the refusal a case
    reads is the one its own defect reaches rather than whichever guard a half-built fixture trips
    first. The task source is a stand-in rather than a published task: the recorder resolves the
    destination through `platforms.modal.baseline`, and a case that wrote into the checkout would
    publish a denominator over a real one.
    """
    repository = tmp_path / 'repo'
    source = repository / 'tasks/model'
    (source / 'environment').mkdir(parents=True)
    (source / 'runtimes').mkdir()
    (source / 'task.yaml').write_text(
        'verifier:\n  scoring:\n    gate: {center: 0.73, tolerance: 0.05}\n'
        f'platforms:\n  modal:\n    baseline: {BASELINE}\n')
    (source / 'environment/launch.sh').write_text('# frozen launch\n')
    scoring = {
        'gate': {'kind': 'longbench-v2-openai-chat', 'data': '/data/gate.jsonl',
                 'center': .73, 'tolerance': .05},
        'bench_serving': {'window_full_duration': True, 'window_duration_sec': 3600},
        'performance_baseline': {'unit': 'tokens/s'},
    }
    runtime = {'backend': 'modal', 'gpu': 'H200', 'gpus': 1, 'serve_cpus': 8,
               'serve_memory_mb': 131072, 'benchmark_cpus': 4, 'benchmark_memory_mb': 16384,
               'image': 'frozen-image', 'inputs': []}
    conditions = baseline_conditions(runtime, scoring)
    runtime.update(sha256=RUNTIME_ID, baseline_conditions=conditions)
    verifier = tmp_path / 'job/trial/verifier'
    write(tmp_path / 'job/trial/result.json',
          {'finished_at': '2026-10-10T00:00:00Z', 'exception_info': None,
           'task_name': 'rsibench-open-lite-modal/model', 'step_results': [],
           'config': {'environment': {'type': 'modal'}, 'agent': {'name': 'oracle'}}})
    write(verifier / 'calibrate.json',
          {'mode': 'calibrate', 'calibrate_complete': 1, 'output_throughput': 42.0,
           'gate_accuracy': .73, 'runtime_spec_sha256': RUNTIME_ID,
           'baseline_conditions': conditions,
           'source_task_sha256': hashlib.sha256((source / 'task.yaml').read_bytes()).hexdigest()})
    write(verifier / 'benchmark-summary.json',
          {'gate': {'num_questions': 100, 'accuracy': .73},
           'performance': {'wall_time_sec': 3600, 'output_throughput': 42.0,
                           'request_success_rate': 1.0}})
    write(verifier / 'verifier-config.json', scoring)
    write(verifier / 'inputs.json', {'files': [{'path': '/data/gate.jsonl', 'records': 100}]})
    write(verifier / 'runtime-lifecycle.json',
          {'measurement_complete': True, 'serve_terminal_status': 137,
           'service_image_id': IMAGE_ID})
    write(verifier / 'runtime.json', runtime)
    monkeypatch.setattr(record_harbor_baseline, 'ROOT', repository)
    return tmp_path / 'job', source


def plant(defect, job):
    """Plant one defect of a calibration job, under the name of the case driving its refusal."""
    trial = job / 'trial'
    verifier = trial / 'verifier'
    result, receipt = read(trial / 'result.json'), read(verifier / 'calibrate.json')
    summary, scoring = read(verifier / 'benchmark-summary.json'), read(verifier / 'verifier-config.json')
    if defect == 'no_trial_result':
        (trial / 'result.json').unlink()
    elif defect in {'unfinished_trial', 'trial_exception', 'failed_step',
                    'optimizing_agent', 'imported_agent', 'other_provider'}:
        if defect == 'unfinished_trial':
            result['finished_at'] = None
        elif defect == 'trial_exception':
            result['exception_info'] = {'exception_type': 'TimeoutError'}
        elif defect == 'failed_step':
            result['step_results'] = [{'exception_info': {'exception_type': 'TimeoutError'}}]
        elif defect == 'optimizing_agent':
            result['config']['agent'] = {'name': 'codex'}
        elif defect == 'imported_agent':
            result['config']['agent'] = {'name': 'oracle', 'import_path': 'custom:Agent'}
        else:
            result['config']['environment'] = {'type': 'modal', 'import_path': 'custom:Environment'}
        write(trial / 'result.json', result)
    elif defect == 'smoke_receipt':
        (verifier / 'calibrate.json').unlink()
        write(verifier / 'smoke.json', {'mode': 'smoke', 'smoke_complete': 1})
    elif defect == 'two_receipts':
        write(verifier / 'retry/calibrate.json', receipt)
    elif defect == 'incomplete_calibration':
        write(verifier / 'calibrate.json', {**receipt, 'calibrate_complete': 0})
    elif defect == 'no_workload_configuration':
        (verifier / 'verifier-config.json').unlink()
    elif defect == 'short_correctness_workload':
        summary['gate']['num_questions'] = 3
        write(verifier / 'benchmark-summary.json', summary)
    elif defect == 'short_window':
        summary['performance']['wall_time_sec'] = 120
        write(verifier / 'benchmark-summary.json', summary)
    elif defect == 'short_request_workload':
        scoring['bench_serving'] = {'dataset_name': 'random', 'num_prompts': 200, 'extra_args': []}
        summary['performance']['completed'] = 5
        write(verifier / 'verifier-config.json', scoring)
        write(verifier / 'benchmark-summary.json', summary)
    elif defect in {'missing_video_case', 'drifted_video_timing'}:
        scoring['gate'] = {'kind': 'video-reference', 'center': .73, 'tolerance': .05}
        scoring['video_benchmark'] = {'case_ids': list(CASES)}
        recorded = CASES[:-1] if defect == 'missing_video_case' else CASES
        summary['gate'] = {'passed': True, 'accuracy': .73,
                           'cases': [{'id': name, 'passed': True} for name in recorded]}
        summary['performance'].update(completed=len(recorded), num_prompts=len(recorded),
                                      wall_time_sec=600, output_throughput=12.0)
        write(verifier / 'verifier-config.json', scoring)
        write(verifier / 'benchmark-summary.json', summary)
    elif defect in {'incomplete_measurement', 'no_cleanup_evidence'}:
        lifecycle = read(verifier / 'runtime-lifecycle.json')
        lifecycle['measurement_complete' if defect == 'incomplete_measurement'
                  else 'serve_terminal_status'] = False if defect == 'incomplete_measurement' else None
        write(verifier / 'runtime-lifecycle.json', lifecycle)
    elif defect in {'zero_throughput', 'throughput_as_text'}:
        receipt['output_throughput'] = 0.0 if defect == 'zero_throughput' else '42.0'
        write(verifier / 'calibrate.json', receipt)
    elif defect == 'drifted_throughput':
        summary['performance']['output_throughput'] = 99.0
        write(verifier / 'benchmark-summary.json', summary)
    elif defect == 'dropped_requests':
        summary['performance']['request_success_rate'] = .98
        write(verifier / 'benchmark-summary.json', summary)
    elif defect == 'other_runtime_identity':
        runtime = read(verifier / 'runtime.json')
        runtime['sha256'] = 'another-runtime-id'
        write(verifier / 'runtime.json', runtime)
    elif defect == 'replaced_conditions':
        runtime = read(verifier / 'runtime.json')
        runtime['baseline_conditions'] = {'fixture': 'changed workload'}
        write(verifier / 'runtime.json', runtime)
    elif defect == 'changed_workload_setting':
        scoring['bench_serving']['window_duration_sec'] = 120
        summary['performance']['wall_time_sec'] = 120
        write(verifier / 'verifier-config.json', scoring)
        write(verifier / 'benchmark-summary.json', summary)
    else:
        receipt['gate_accuracy'] = summary['gate']['accuracy'] = .50
        write(verifier / 'calibrate.json', receipt)
        write(verifier / 'benchmark-summary.json', summary)


@pytest.mark.parametrize('defect,refusal', [
    ('no_trial_result', 'No completed Harbor trial results'),
    ('unfinished_trial', 'Trial has not completed successfully'),
    ('trial_exception', 'Trial has not completed successfully'),
    ('failed_step', 'A native Harbor step failed'),
    ('optimizing_agent', 'Baseline requires the native Oracle agent'),
    ('imported_agent', 'Baseline requires the native Oracle agent'),
    ('other_provider', 'Baseline requires the configured Modal provider'),
    ('smoke_receipt', 'Exactly one full calibration receipt is required; smoke cannot be registered'),
    ('two_receipts', 'Exactly one full calibration receipt is required; smoke cannot be registered'),
    ('incomplete_calibration', 'Calibration did not pass'),
    ('no_workload_configuration', 'Missing full workload configuration'),
    ('short_correctness_workload', 'The original full correctness workload was not completed'),
    ('short_window', 'The original full workload window was not completed'),
    ('short_request_workload', 'The original full request workload was not completed'),
    ('missing_video_case', 'The original full video workload was not completed'),
    ('drifted_video_timing', 'Video throughput does not match full-workset timing'),
    ('incomplete_measurement', 'Missing model measurement or service cleanup evidence'),
    ('no_cleanup_evidence', 'Missing model measurement or service cleanup evidence'),
    ('zero_throughput', 'Invalid measured throughput'),
    ('throughput_as_text', 'Invalid measured throughput'),
    ('drifted_throughput', 'Calibration receipt and measured summary disagree'),
    ('dropped_requests', 'Calibration receipt and measured summary disagree'),
    ('other_runtime_identity', 'Calibration receipt and saved runtime identity disagree'),
    ('replaced_conditions', 'Baseline measurement conditions differ'),
    ('changed_workload_setting', 'Baseline measurement conditions differ'),
    ('failing_correctness_gate', 'Full original correctness gate failed'),
], ids=[
    'a_job_that_holds_no_trial_result',
    'a_trial_that_never_finished',
    'a_trial_that_recorded_an_exception',
    'a_step_that_failed_under_a_finished_trial',
    'an_optimizing_agent_offered_as_the_oracle',
    'an_oracle_replaced_by_an_imported_agent',
    'an_environment_outside_the_configured_provider',
    'a_smoke_run_offered_as_a_calibration',
    'a_trial_carrying_two_calibration_receipts',
    'a_calibration_that_did_not_complete',
    'a_receipt_without_the_workload_configuration',
    'a_correctness_workload_cut_short',
    'a_measurement_window_cut_short',
    'a_request_workload_cut_short',
    'a_video_workset_missing_a_case',
    'a_video_throughput_off_its_workset_timing',
    'a_measurement_that_never_completed',
    'a_service_that_left_no_cleanup_evidence',
    'a_throughput_recorded_as_zero',
    'a_throughput_recorded_as_text',
    'a_receipt_that_drifts_from_the_measured_summary',
    'a_run_that_dropped_requests',
    'a_receipt_bound_to_another_runtime_identity',
    'a_recorded_condition_set_that_was_replaced',
    'a_workload_setting_changed_after_the_measurement',
    'a_correctness_gate_that_failed',
])
def test_unsound_calibration_evidence_is_refused_before_a_denominator_is_published(
        calibration_job, defect, refusal):
    """Each of these refusals keeps one unsound measurement out of a published denominator.

    The destination is asserted empty for all of them, because a denominator is not read back by
    whoever registered it: a later score run divides by whatever file is there, so a refused
    calibration has to leave nothing behind that a run could pick up as a calibrated baseline.
    """
    job, source = calibration_job
    plant(defect, job)
    with pytest.raises(ValueError, match=refusal):
        validated_baselines(job)
    assert not (source / BASELINE).exists()


@pytest.mark.parametrize('defect,refusal', [
    ('two_runs', 'Video median requires exactly three runs of one task'),
    ('two_tasks', 'Video median requires exactly three runs of one task'),
    ('no_video_benchmark', 'Video median requires a video benchmark'),
    ('three_case_workset', 'Video median requires the complete four-case workload'),
    ('other_conditions', 'Video calibration measurement conditions differ'),
    ('other_service_image', 'Video calibration service images differ'),
    ('unfinished_workset', 'Invalid full-workset video calibration timing'),
    ('drifted_throughput', 'Invalid full-workset video calibration timing'),
], ids=[
    'two_runs_offered_as_three',
    'three_runs_spread_over_two_tasks',
    'a_calibration_recorded_without_a_video_benchmark',
    'a_workset_short_of_the_four_declared_cases',
    'a_run_measured_under_other_conditions',
    'a_run_served_by_another_image',
    'a_run_that_did_not_finish_the_workset',
    'a_throughput_off_the_seconds_it_was_measured_over',
])
def test_a_video_median_is_refused_unless_three_whole_worksets_agree(tmp_path, defect, refusal):
    """The median is published instead of a single run, so every run behind it has to be the same run.

    What makes these refusals worth naming is that none of them is visible in the published number:
    a median taken over two runs, over two tasks, or over a workset that stopped early is still a
    plausible throughput, and the only record that it was none of those is the refusal here.
    """
    records = video_records(tmp_path)
    if defect == 'two_runs':
        records = records[:2]
    elif defect == 'two_tasks':
        records[2] = (tmp_path / 'other-baseline.json', records[2][1])
    elif defect == 'no_video_benchmark':
        for _, record in records:
            record['performance_baseline']['baseline_conditions'] = {'bench_serving': {}}
    elif defect == 'three_case_workset':
        for _, record in records:
            record['performance_baseline']['baseline_conditions']['video_benchmark']['case_ids'] = CASES[:-1]
    elif defect == 'other_conditions':
        records[2][1]['performance_baseline']['baseline_conditions'] = {
            'video_benchmark': {'case_ids': list(CASES), 'guidance_scale': 5.0}}
    elif defect == 'other_service_image':
        records[2][1]['service_image_id'] = 'im-rebuilt'
    elif defect == 'unfinished_workset':
        records[2][1]['video_calibration_measurement']['completed'] = len(CASES) - 1
    else:
        records[2][1]['performance_baseline']['output_throughput'] = 99.0
    with pytest.raises(ValueError, match=refusal):
        aggregate_video_baselines(records)


@pytest.mark.parametrize('defect,refusal', [
    ('two_runs_of_one_task',
     'Multiple baselines target the same file; use an explicit aggregation policy'),
    ('published_denominator', 'Baseline already exists; do not silently overwrite'),
], ids=[
    'two_validated_runs_targeting_one_file',
    'a_denominator_this_task_already_publishes',
])
def test_publication_is_refused_rather_than_replacing_a_published_denominator(
        calibration_job, defect, refusal):
    """Both refusals are settled before the first file is written, which is the point of them.

    A job holding two runs of one task has two valid measurements and no stated policy for choosing
    between them, and a task that already publishes a denominator has every past submission scored
    against that one; writing either would be the kind of change nobody reviews, because the file
    that recorded it is the file that was replaced.
    """
    job, source = calibration_job
    expected = ValueError if defect == 'two_runs_of_one_task' else FileExistsError
    if defect == 'two_runs_of_one_task':
        shutil.copytree(job / 'trial', job / 'second-trial')
    else:
        write(source / BASELINE, {'performance_baseline': {'output_throughput': 1.0}})
    with pytest.raises(expected, match=refusal):
        main([str(job)])
    if defect == 'two_runs_of_one_task':
        assert not (source / BASELINE).exists()
    else:
        assert read(source / BASELINE) == {'performance_baseline': {'output_throughput': 1.0}}


def test_every_refusal_of_the_baseline_recorder_is_driven_by_a_named_case():
    """A refusal no case names cannot be cited, so a reworded or newly added one cannot ship undriven.

    The recorder publishes the denominator a speedup divides by, and it is run by hand rather than
    by the suite, so the sentence a refusal leads with is the whole of what its operator is given.
    Reading the module back is what holds the tables above to it: a branch added to the recorder, or
    a message reworded inside one, shows up here as a refusal nobody drives rather than as a case
    that quietly stopped reaching the branch it was written for.
    """
    found = driven(rejections(RECORDER), named_cases(SUITE))
    assert found.read, f'{RECORDER} must build the refusals this suite drives'
    assert [stem(built) for built in found.undriven()] == []
    assert [stem(built) for built in found.positional()] == []
    assert found.unspecific() == {}


def test_a_complete_calibration_is_registered_with_the_identity_it_was_measured_under(
        calibration_job):
    """What the record carries is what a later run checks itself against before reusing it."""
    job, source = calibration_job
    [(destination, baseline)] = validated_baselines(job)
    assert destination == source / BASELINE
    assert baseline['runtime_spec_sha256'] == RUNTIME_ID
    assert baseline['performance_baseline']['service_image_id'] == IMAGE_ID
    assert baseline['performance_baseline']['status'] == 'CALIBRATED'
    assert baseline['performance_baseline']['output_throughput'] == 42.0
    assert (baseline['performance_baseline']['baseline_conditions']
            == read(job / 'trial/verifier/runtime.json')['baseline_conditions'])
    assert not destination.exists()


def test_a_finished_calibration_is_not_voided_by_a_later_source_change(calibration_job):
    """A task description or launch script edited afterwards does not unmeasure the throughput.

    The record keeps the runtime identity of the measurement rather than the bytes of the source,
    so this is the one change that must not be read as drift; the conditions a reused denominator
    is checked against are covered by the two rows of the evidence table that plant one.
    """
    job, source = calibration_job
    with (source / 'task.yaml').open('a') as stream:
        stream.write('# revised documentation\n')
    (source / 'environment/launch.sh').write_text('# revised launch\n')
    [(_, baseline)] = validated_baselines(job)
    assert baseline['runtime_spec_sha256'] == RUNTIME_ID


def test_the_video_median_uses_every_one_of_three_matching_runs(tmp_path):
    """The median is taken over full-workset seconds, so no run of the three is selected away."""
    [(_, result)] = aggregate_video_baselines(video_records(tmp_path))
    published = result['performance_baseline']
    assert published['output_throughput'] == 28.8
    assert published['aggregation']['workset_seconds'] == [600, 400, 500]
    assert published['aggregation']['median_workset_seconds'] == 500
    assert len(result['calibration_runs']) == 3
    assert 'video_calibration_measurement' not in result


def test_the_documented_command_publishes_one_denominator_and_prints_where_it_went(
        calibration_job, capsys):
    """The recorder is invoked as a command, so the documented argument is held to it."""
    job, source = calibration_job
    main([str(job)])
    assert capsys.readouterr().out.strip() == str(source / BASELINE)
    assert read(source / BASELINE)['performance_baseline']['output_throughput'] == 42.0
