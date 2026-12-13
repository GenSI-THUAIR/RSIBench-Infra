"""Command-line behaviour of the offline analysis entry points, run as real subprocesses.

The audit and summary tools are what a reviewer invokes by hand, so the entry points are
exercised the same way here: a child interpreter, a pruned environment, and run paths typed
relative to the working directory. The checks hold the argument combinations, the exit codes,
and the written reports in place; the recomputation itself is covered by test_audit_sol.py
and test_summarize_results.py.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from schemas.build import load_yaml
from schemas.sol_presets import sol_reference
from scripts.analysis import audit_sol, summarize_results
from tests.test_audit_sol import (H20_TASK, LITE_TASK, complete_score_run, standalone_result)
from tests.test_summarize_results import (job_directory, score_payload, summary_of, write_trial)

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'scripts' / 'analysis' / 'audit_sol.py'
SUMMARIZE = ROOT / 'scripts' / 'analysis' / 'summarize_results.py'
JOB = 'jobs/three-seeds'


def run_cli(script: Path, *arguments: str, cwd: Path) -> subprocess.CompletedProcess:
    """Run one analysis entry point as a reviewer does, from a pruned environment.

    No PYTHONPATH is passed: each script puts the repository root on `sys.path` itself, so
    `python scripts/analysis/<tool>.py` must resolve its imports from any working directory.
    """
    environment = {'PATH': os.environ.get('PATH', ''),
                   'HOME': os.environ.get('HOME', ''),
                   'PYTHONDONTWRITEBYTECODE': '1'}
    return subprocess.run([sys.executable, str(script), *arguments], capture_output=True,
                          text=True, cwd=str(cwd), env=environment, timeout=300)


def three_seed_job(root: Path, *, name: str = JOB,
                   speedups: tuple[float, ...] = (1.4, 1.5, 1.6)) -> Path:
    """Write a Harbor job directory holding one complete scoring trial per seed."""
    job = job_directory(root, name)
    for index, speedup in enumerate(speedups):
        write_trial(job, LITE_TASK, f'seed{index}', score_payload(speedup=speedup))
    return job


def report_field(report: str, field: str) -> str:
    """Return the value one result block of the audit report prints for a field."""
    [line] = [row for row in report.splitlines() if row.strip().startswith(field)]
    return line.split(field, 1)[1].strip()


# --------------------------------------------------------------------------------------------
# audit_sol.py: manual pricing mode
# --------------------------------------------------------------------------------------------


def test_manual_pricing_prints_the_report_the_auditor_computed(tmp_path):
    throughput = float(sol_reference(LITE_TASK, 'H200', root=ROOT)['baseline_throughput']) * 2
    expected = audit_sol.audit(LITE_TASK, throughput, hardware='H200', root=ROOT, accuracy=0.75)

    proc = run_cli(AUDIT, '--task', LITE_TASK, '--hardware', 'H200',
                   '--throughput', repr(throughput), '--gate-accuracy', '0.75', cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == f'{audit_sol.format_report([expected])}\n'
    assert report_field(proc.stdout, 'speedup') == '2.000000'
    assert 'PASS: 1 result(s)' in proc.stdout


def test_manual_pricing_emits_the_audit_record_as_json(tmp_path):
    throughput = float(sol_reference(LITE_TASK, 'H200', root=ROOT)['baseline_throughput']) * 2
    expected = audit_sol.audit(LITE_TASK, throughput, hardware='H200', root=ROOT)

    proc = run_cli(AUDIT, '--task', LITE_TASK, '--hardware', 'H200',
                   '--throughput', repr(throughput), '--json', cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == [expected]


def test_the_root_option_prices_against_the_contract_of_that_checkout(tmp_path):
    """A reviewer may audit against a snapshot, so `--root` must select the denominator."""
    snapshot = tmp_path / 'snapshot'
    (snapshot / 'assets').mkdir(parents=True)
    (snapshot / 'assets' / 'sol-presets.json').write_bytes(
        (ROOT / 'assets' / 'sol-presets.json').read_bytes())
    task_dir = snapshot / 'tasks' / H20_TASK
    task_dir.mkdir(parents=True)
    config = load_yaml(ROOT / 'tasks' / H20_TASK / 'task.yaml')
    baseline = config['verifier']['scoring']['performance_baseline']
    baseline['output_throughput'] = float(baseline['output_throughput']) * 2
    (task_dir / 'task.yaml').write_text(json.dumps(config))

    repository = run_cli(AUDIT, '--task', H20_TASK, '--throughput', '1000', cwd=tmp_path)
    snapshotted = run_cli(AUDIT, '--task', H20_TASK, '--throughput', '1000',
                          '--root', str(snapshot), cwd=tmp_path)
    assert (repository.returncode, snapshotted.returncode) == (0, 0), snapshotted.stderr
    assert float(report_field(snapshotted.stdout, 'speedup')) == pytest.approx(
        float(report_field(repository.stdout, 'speedup')) / 2, rel=1e-6)
    # This task publishes no SOL preset, so both reports price against the task contract
    # and report no SOL score rather than normalizing against an absent reference.
    assert report_field(snapshotted.stdout, 'baseline').endswith(
        f'[tasks/{H20_TASK}/task.yaml]')
    assert 'sol_score          unavailable' in snapshotted.stdout


def test_the_command_line_requires_one_complete_input_mode(tmp_path):
    for arguments in ([], ['--task', LITE_TASK], ['--throughput', '1.0']):
        proc = run_cli(AUDIT, *arguments, cwd=tmp_path)
        assert proc.returncode == 2, proc.stdout
        assert 'usage: audit_sol.py' in proc.stderr
    assert 'pass --result-dir, or both --task and --throughput' in run_cli(AUDIT,
                                                                          cwd=tmp_path).stderr


def test_an_unknown_task_names_the_tasks_that_exist(tmp_path):
    proc = run_cli(AUDIT, '--task', 'infer-does-not-exist', '--throughput', '1.0', cwd=tmp_path)
    assert proc.returncode == 2 and proc.stdout == ''
    assert "Unknown task 'infer-does-not-exist'" in proc.stderr and LITE_TASK in proc.stderr
    assert proc.stderr.startswith('error: ') and 'Traceback' not in proc.stderr


# --------------------------------------------------------------------------------------------
# audit_sol.py: recorded result mode
# --------------------------------------------------------------------------------------------


def test_a_recorded_job_audits_every_result_directory_below_it(tmp_path):
    three_seed_job(tmp_path)

    proc = run_cli(AUDIT, '--result-dir', JOB, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert 'PASS: 3 result(s)' in proc.stdout and '0 failed' in proc.stdout
    for index in range(3):
        assert f'{LITE_TASK}__seed{index}' in proc.stdout
    # Run paths were typed relative to the working directory and are reported as typed.
    assert str(tmp_path) not in proc.stdout


def test_a_reward_file_path_audits_only_its_own_directory(tmp_path):
    job = three_seed_job(tmp_path)
    reward = job / f'{LITE_TASK}__seed1' / 'steps' / 'optimize' / 'verifier' / 'reward.json'

    proc = run_cli(AUDIT, '--result-dir', str(reward.relative_to(tmp_path)), cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert 'PASS: 1 result(s)' in proc.stdout
    assert report_field(proc.stdout, 'speedup') == '1.500000'


def test_a_tampered_recorded_score_fails_the_audit(tmp_path):
    job = three_seed_job(tmp_path)
    reward = job / f'{LITE_TASK}__seed0' / 'steps' / 'optimize' / 'verifier' / 'reward.json'
    recorded = json.loads(reward.read_text())
    recorded['sol_score'] = float(recorded['sol_score']) * 1.1
    reward.write_text(json.dumps(recorded))

    proc = run_cli(AUDIT, '--result-dir', JOB, cwd=tmp_path)
    assert proc.returncode == 1
    assert '[failed ] sol_score_recomputed' in proc.stdout
    assert 'FAIL: 3 result(s)' in proc.stdout and '1 failed' in proc.stdout
    # The result was audited and did fail, so the report alone carries the finding.
    assert proc.stderr == ''


def test_an_incomplete_request_set_is_reported_as_not_submittable(tmp_path):
    job = job_directory(tmp_path, JOB)
    write_trial(job, LITE_TASK, 'seed0', score_payload(speedup=1.5))
    reward = job / f'{LITE_TASK}__seed0' / 'steps' / 'optimize' / 'verifier' / 'reward.json'
    recorded = json.loads(reward.read_text())
    recorded['request_success_rate'] = 0.98
    reward.write_text(json.dumps(recorded))

    proc = run_cli(AUDIT, '--result-dir', JOB, cwd=tmp_path)
    assert proc.returncode == 1
    assert '[failed ] formal_score_eligible' in proc.stdout
    assert 'request_success_rate=0.98' in proc.stdout


def test_the_command_line_refuses_a_gate_accuracy_override_for_a_recorded_run(tmp_path):
    """The recorded accuracy is evidence; one typed number must not replace it silently."""
    three_seed_job(tmp_path)

    proc = run_cli(AUDIT, '--result-dir', JOB, '--gate-accuracy', '0.01', cwd=tmp_path)
    assert proc.returncode == 2 and proc.stdout == ''
    assert '--gate-accuracy prices a single measurement' in proc.stderr
    # Without the override the same run audits cleanly, so the rejection is the only
    # difference: an accepted override would have failed the correctness gate instead.
    assert run_cli(AUDIT, '--result-dir', JOB, cwd=tmp_path).returncode == 0


def test_a_throughput_and_a_result_directory_are_refused_together(tmp_path):
    three_seed_job(tmp_path)

    proc = run_cli(AUDIT, '--result-dir', JOB, '--throughput', '1.0', cwd=tmp_path)
    assert proc.returncode == 2
    assert '--throughput prices a single measurement' in proc.stderr


def test_a_malformed_recorded_result_names_the_file_at_fault(tmp_path):
    job = three_seed_job(tmp_path, speedups=(1.5,))
    reward = job / f'{LITE_TASK}__seed0' / 'steps' / 'optimize' / 'verifier' / 'reward.json'

    reward.write_text(json.dumps([{'output_throughput': 1.0}]))
    listed = run_cli(AUDIT, '--result-dir', JOB, cwd=tmp_path)
    assert listed.returncode == 2 and listed.stdout == ''
    assert 'reward.json must contain a JSON object' in listed.stderr

    reward.write_text(json.dumps({'deploy_success': 1}))
    (reward.parent / 'benchmark-summary.json').unlink()
    unmeasured = run_cli(AUDIT, '--result-dir', JOB, cwd=tmp_path)
    assert unmeasured.returncode == 2
    assert 'no measured throughput recorded' in unmeasured.stderr

    reward.unlink()
    absent = run_cli(AUDIT, '--result-dir', JOB, cwd=tmp_path)
    assert absent.returncode == 2
    assert 'No reward.json found under' in absent.stderr


def test_a_standalone_output_needs_the_task_its_path_does_not_name(tmp_path):
    scoring, _, summary, rewards, _ = complete_score_run(tmp_path)
    directory = standalone_result(tmp_path, scoring, rewards, summary)
    unnamed = directory.parent / 'verifier-output'
    directory.rename(unnamed)
    relative = str(unnamed.relative_to(tmp_path))

    anonymous = run_cli(AUDIT, '--result-dir', relative, cwd=tmp_path)
    assert anonymous.returncode == 2
    assert 'cannot identify the task; pass --task' in anonymous.stderr

    named = run_cli(AUDIT, '--result-dir', relative, '--task', LITE_TASK,
                    '--hardware', 'H200', cwd=tmp_path)
    assert named.returncode == 0, named.stderr
    assert f'== {LITE_TASK} (H200, mode=score) ==' in named.stdout


# --------------------------------------------------------------------------------------------
# summarize_results.py: reports and destinations
# --------------------------------------------------------------------------------------------


def test_the_summary_prints_the_markdown_a_submission_pastes(tmp_path):
    three_seed_job(tmp_path)

    proc = run_cli(SUMMARIZE, JOB, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith('# RSIBench-Infra results summary')
    assert f'| Runs | `{JOB}` |' in proc.stdout
    assert f'| `{LITE_TASK}` |' in proc.stdout
    assert 'PASS: 1 task(s), 3 trial(s), 3 scored, 3 passed' in proc.stdout
    assert str(tmp_path) not in proc.stdout


def test_several_run_paths_are_labelled_exactly_as_they_were_typed(tmp_path):
    for index in range(2):
        job = job_directory(tmp_path, f'jobs/seed-{index}')
        write_trial(job, LITE_TASK, 'only', score_payload(speedup=1.2 + index / 10))

    proc = run_cli(SUMMARIZE, 'jobs/seed-0/', 'jobs/seed-1', cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert '| Runs | `jobs/seed-0`, `jobs/seed-1` |' in proc.stdout
    assert 'PASS: 1 task(s), 2 trial(s), 2 scored, 2 passed' in proc.stdout


def test_the_json_document_goes_to_stdout_without_a_path(tmp_path):
    three_seed_job(tmp_path)

    proc = run_cli(SUMMARIZE, JOB, '--json', cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    document = json.loads(proc.stdout)
    assert document['runs'] == [JOB] and document['problems'] == []
    assert document['overall']['scored'] == 3 and len(document['trials']) == 3
    assert 'RSIBench-Infra results summary' not in proc.stdout


def test_a_json_path_is_written_and_the_report_still_reaches_stdout(tmp_path):
    three_seed_job(tmp_path)

    proc = run_cli(SUMMARIZE, JOB, '--json', 'summary.json', cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    document = json.loads((tmp_path / 'summary.json').read_text())
    assert document['overall']['scored'] == 3
    assert proc.stdout.startswith('# RSIBench-Infra results summary')


def test_a_markdown_path_replaces_the_report_on_stdout(tmp_path):
    three_seed_job(tmp_path)

    proc = run_cli(SUMMARIZE, JOB, '--markdown', 'report.md', cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == ''
    report = (tmp_path / 'report.md').read_text()
    assert report.startswith('# RSIBench-Infra results summary') and report.endswith('\n')


def test_both_destinations_write_their_own_file(tmp_path):
    three_seed_job(tmp_path)

    proc = run_cli(SUMMARIZE, JOB, '--markdown', 'report.md', '--json', 'summary.json',
                   cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == ''
    assert (tmp_path / 'report.md').read_text().startswith('# RSIBench-Infra results summary')
    assert json.loads((tmp_path / 'summary.json').read_text())['overall']['scored'] == 3


def test_one_destination_may_not_overwrite_the_other(tmp_path):
    three_seed_job(tmp_path)

    proc = run_cli(SUMMARIZE, JOB, '--markdown', 'both.out', '--json', './both.out',
                   cwd=tmp_path)
    assert proc.returncode == 2
    assert '--json and --markdown name the same file' in proc.stderr
    assert not (tmp_path / 'both.out').exists()


def test_an_unwritable_destination_is_refused_before_the_audit_runs(tmp_path):
    three_seed_job(tmp_path)

    missing_parent = run_cli(SUMMARIZE, 'absent-run', '--markdown', 'nope/report.md',
                             cwd=tmp_path)
    assert missing_parent.returncode == 2
    assert 'nope is not an existing directory' in missing_parent.stderr
    # The destination is rejected before any run path is read, so the audit of a long
    # submission cannot be lost to a mistyped output directory.
    assert 'No such result path' not in missing_parent.stderr

    a_directory = run_cli(SUMMARIZE, JOB, '--json', JOB, cwd=tmp_path)
    assert a_directory.returncode == 2
    assert f'{JOB} is a directory; name the report file to write' in a_directory.stderr


def test_destination_accepts_only_a_writable_file_path(tmp_path):
    assert summarize_results.destination(str(tmp_path / 'report.md')) == tmp_path / 'report.md'
    with pytest.raises(ValueError, match='is a directory'):
        summarize_results.destination(str(tmp_path))
    with pytest.raises(ValueError, match='not an existing directory'):
        summarize_results.destination(str(tmp_path / 'absent' / 'report.md'))


# --------------------------------------------------------------------------------------------
# summarize_results.py: incomplete and unreadable runs
# --------------------------------------------------------------------------------------------


def test_a_trial_without_a_recorded_result_fails_unless_it_is_allowed(tmp_path):
    job = job_directory(tmp_path, JOB)
    write_trial(job, LITE_TASK, 'seed0', score_payload(speedup=1.5))
    write_trial(job, LITE_TASK, 'seed1', None)

    strict = run_cli(SUMMARIZE, JOB, cwd=tmp_path)
    assert strict.returncode == 1
    assert '## Problems' in strict.stdout
    assert 'no verifier reward.json recorded' in strict.stdout
    assert f'| `{LITE_TASK}` | {JOB} | `{LITE_TASK}__seed1` | missing |' in strict.stdout

    permissive = run_cli(SUMMARIZE, JOB, '--allow-incomplete', cwd=tmp_path)
    assert permissive.returncode == 0, permissive.stderr
    assert '## Problems' not in permissive.stdout
    assert 'no verifier reward.json recorded' in permissive.stdout


def test_auditing_against_the_wrong_hardware_fails_the_whole_summary(tmp_path):
    three_seed_job(tmp_path, speedups=(1.5,))

    proc = run_cli(SUMMARIZE, JOB, '--hardware', 'H20', cwd=tmp_path)
    assert proc.returncode == 1
    assert '## Problems' in proc.stdout and 'sol_reference_identity' in proc.stdout


def test_a_missing_run_path_is_reported_by_the_label_that_was_typed(tmp_path):
    proc = run_cli(SUMMARIZE, 'absent-run', cwd=tmp_path)
    assert proc.returncode == 2 and proc.stdout == ''
    assert proc.stderr == 'error: No such result path: absent-run\n'


def test_a_result_outside_its_run_is_reported_by_name(tmp_path):
    run = summarize_results.Run(str(tmp_path / 'run'))
    assert run.relative(run.path / 'trial' / 'verifier') == 'trial/verifier'
    assert run.relative(run.path) == '.'
    assert run.relative(tmp_path / 'elsewhere' / 'verifier') == 'verifier'
    assert run.sanitize(f'{run.path}/trial: unreadable') == f'{run.label}/trial: unreadable'


def test_an_exception_recorded_as_text_excludes_the_trial(tmp_path):
    job = job_directory(tmp_path, 'string-exception')
    write_trial(job, LITE_TASK, 'seed0', score_payload(speedup=1.5),
                exception='the controller exited')

    document = summary_of(job)
    [row] = document['trials']
    assert row['status'] == summarize_results.EXCLUDED
    assert row['reasons'] == ['trial recorded the controller exited']
    # A voided trial fails no check of its own, so it is excluded with its reason and
    # leaves the task with nothing to submit rather than reporting a contract problem.
    assert row['failures'] == []
    assert document['problems'] == [f'{LITE_TASK}: no scored trial among 1 recorded attempt(s)']
    assert 'trial recorded the controller exited' in summarize_results.format_summary(document)


def test_an_unreadable_result_still_reports_the_task_its_path_names(tmp_path):
    directory = tmp_path / 'out' / LITE_TASK
    directory.mkdir(parents=True)
    (directory / 'reward.json').write_text(json.dumps({'output_throughput': 100.0}))

    document = summary_of(tmp_path / 'out', allow_incomplete=True)
    [row] = document['trials']
    assert row['status'] == summarize_results.UNREADABLE and row['task'] == LITE_TASK
    assert 'verifier-config.json' in row['reasons'][0]
    # Every attempt of this task is still unrecorded, which --allow-incomplete accepts.
    assert document['problems'] == []
    assert document['tasks'][0]['scored'] == 0 and document['tasks'][0]['attempts'] == 1


# --------------------------------------------------------------------------------------------
# Both entry points: an input that cannot be audited at all
# --------------------------------------------------------------------------------------------


def test_a_mistyped_run_path_is_refused_under_its_own_exit_code(tmp_path):
    """Exit 2 is a mistyped invocation; exit 1 stays with a result that was audited."""
    three_seed_job(tmp_path, speedups=(1.5,))

    for script, arguments in ((AUDIT, ('--result-dir', 'absent-run')),
                              (SUMMARIZE, ('absent-run',))):
        mistyped = run_cli(script, *arguments, cwd=tmp_path)
        assert mistyped.returncode == 2 and mistyped.stdout == ''
        # One line a reviewer can act on, in place of an interpreter traceback.
        assert mistyped.stderr == 'error: No such result path: absent-run\n'

    # The same invocation against the run that does exist reports through stdout alone.
    for script, arguments in ((AUDIT, ('--result-dir', JOB)), (SUMMARIZE, (JOB,))):
        audited = run_cli(script, *arguments, cwd=tmp_path)
        assert (audited.returncode, audited.stderr) == (0, ''), audited.stderr


def test_a_recorded_contract_without_a_gate_is_named_rather_than_quoted(tmp_path):
    """A contract key the documents never declared is an unauditable input, not a failure."""
    job = three_seed_job(tmp_path, speedups=(1.5, 1.6))
    contract = (job / f'{LITE_TASK}__seed0' / 'steps' / 'optimize' / 'verifier'
                / 'verifier-config.json')
    recorded = json.loads(contract.read_text())
    del recorded['gate']
    contract.write_text(json.dumps(recorded))

    audited = run_cli(AUDIT, '--result-dir', JOB, cwd=tmp_path)
    assert audited.returncode == 2 and audited.stdout == ''
    assert audited.stderr == ('error: scoring contract declares neither a scalar gate nor a '
                              'curve gate_policy\n')

    # The summary keeps auditing the other seeds, so one broken document costs one row.
    summarized = run_cli(SUMMARIZE, JOB, cwd=tmp_path)
    assert summarized.returncode == 1 and summarized.stderr == ''
    assert 'declares neither a scalar gate nor a curve gate_policy' in summarized.stdout
    assert f'| `{LITE_TASK}` | {JOB} | `{LITE_TASK}__seed0` | unreadable |' in summarized.stdout
    assert 'FAIL: 1 task(s), 2 trial(s), 1 scored, 1 passed' in summarized.stdout


def test_a_recorded_contract_without_a_denominator_unit_names_the_file(tmp_path):
    """The audited denominator carries the unit it was measured in; both must be recorded."""
    job = three_seed_job(tmp_path, speedups=(1.5,))
    contract = (job / f'{LITE_TASK}__seed0' / 'steps' / 'optimize' / 'verifier'
                / 'verifier-config.json')
    recorded = json.loads(contract.read_text())
    del recorded['performance_baseline']['unit']
    contract.write_text(json.dumps(recorded))

    proc = run_cli(AUDIT, '--result-dir', JOB, cwd=tmp_path)
    assert proc.returncode == 2 and proc.stdout == ''
    assert 'declares no performance_baseline unit' in proc.stderr
    assert f'{LITE_TASK}__seed0/steps/optimize/verifier' in proc.stderr
    assert 'Traceback' not in proc.stderr
