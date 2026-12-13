"""Aggregate the recorded results of several runs into one submission summary.

Every result directory below each run path is audited with the offline auditor of
scripts/analysis/audit_sol.py, then grouped per task into the mean, sample
standard deviation, pass rate, and mean `sol_score` a leaderboard submission
reports. The summary is rendered as a Markdown table and as a JSON document.

Examples:
  python scripts/analysis/summarize_results.py jobs/seed-1 jobs/seed-2 jobs/seed-3
  python scripts/analysis/summarize_results.py jobs/lite-3seeds --hardware H200 --json summary.json

Reads only local files, launches no cloud resources, and never modifies task
definitions or recorded results. Exit code 1 means the aggregate cannot be
submitted as a formal score: a recorded number disagrees with the repository
contract, a task has no scored trial, or a trial recorded no verifier result.
A run path that holds no recorded result at all is reported as
`error: <description>` on stderr with exit code 2 instead, the same code the
argument parser already refuses an unwritable report destination under, so a
mistyped invocation is not read as a failed aggregate.
See docs/sol-audit.md for the review procedure.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analysis.audit_sol import FAILED, collect_results, rejection, task_ids

# `formal_score_eligible` classifies one attempt: a smoke or calibration receipt, a
# deployment failure, an incomplete request set, or a compliance-gated run. Such a trial
# is excluded from the statistics with every finding listed as its exclusion reason, and
# it counts against the pass rate. A trial that does claim a formal score and still fails
# a check disagrees with the repository contract, which averaging over seeds must never
# hide, so it is reported as a problem of the whole summary.
ELIGIBILITY_CHECK = 'formal_score_eligible'
SCORED, EXCLUDED, UNREADABLE, MISSING = 'scored', 'excluded', 'unreadable', 'missing'
UNKNOWN_TASK = '(unknown)'
EMPTY = 'n/a'
# `--json` without a path writes the document to stdout instead of to a file.
STDOUT = '-'


class Run:
    """One run path of the command line, reported under the label the caller typed."""

    def __init__(self, argument) -> None:
        self.label = str(argument).rstrip('/') or str(argument)
        self.path = Path(argument).resolve()

    def relative(self, path: Path) -> str:
        """Return a path below this run as a run-relative label, never as an absolute path."""
        try:
            return path.relative_to(self.path).as_posix() or '.'
        except ValueError:
            return path.name

    def sanitize(self, text: str) -> str:
        """Report a diagnostic under the run label instead of its absolute location."""
        return text.replace(str(self.path), self.label)


def _read_json(path: Path) -> dict:
    """Return a JSON object, or an empty mapping when the file is absent or unreadable.

    Only trial identity is read this way; an unreadable scoring input is reported by
    the auditor instead of being silently dropped.
    """
    try:
        document = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return document if isinstance(document, dict) else {}


def _ancestors(directory: Path, run: Path) -> list[Path]:
    """Return the directory and its parents up to the run path, closest first."""
    chain = [directory]
    for parent in directory.parents:
        chain.append(parent)
        if parent == run:
            break
    return chain


def _text(value) -> str | None:
    return value if isinstance(value, str) and value else None


def _task_name(result: dict) -> str | None:
    """Return the task ID a Harbor trial result records, without its namespace."""
    return _text(str(result.get('task_name', '')).split('/')[-1])


def _exception(info) -> str | None:
    """Return the exception a trial recorded; Harbor voids such a trial's score."""
    if not info:
        return None
    if isinstance(info, dict):
        kind = _text(info.get('exception_type')) or 'an exception'
        message = _text(info.get('exception_message'))
        return f'{kind}: {message}' if message else kind
    return str(info)


def trial_directories(path: Path) -> list[Path]:
    """Return every Harbor trial directory below a run path, identified by its own result.json."""
    return sorted({found.parent for found in path.rglob('result.json')
                   if 'task_name' in _read_json(found)})


def result_directories(path: Path) -> list[Path]:
    """Return every directory below a run path that holds a verifier reward.json."""
    return sorted({found.parent for found in path.rglob('reward.json')})


def trial_identity(directory: Path, run: Path) -> dict:
    """Describe the trial owning a directory: label, task, agent, model, recorded exception."""
    for parent in _ancestors(directory, run):
        result = _read_json(parent / 'result.json')
        if 'task_name' in result:
            agent = _read_json(parent / 'config.json').get('agent')
            agent = agent if isinstance(agent, dict) else {}
            return {'trial': parent.name, 'task': _task_name(result),
                    'agent': _text(agent.get('name')), 'model': _text(agent.get('model_name')),
                    'exception': _exception(result.get('exception_info'))}
    # A standalone verifier output carries no Harbor trial record; the auditor still
    # resolves the task from the directory layout.
    return {'trial': directory.name, 'task': None, 'agent': None, 'model': None,
            'exception': None}


def _task_from_path(directory: Path, root: Path) -> str | None:
    """Return the task a result path names, for a trial too broken to audit."""
    known = set(task_ids(root))
    return next((parent.name for parent in [directory, *directory.parents]
                 if parent.name in known), None)


def _row(run: Run, identity: dict, directory: Path, *, task_id: str | None, status: str,
         reasons: list[str]) -> dict:
    """Return one summary row with the fields every trial carries."""
    return {'run': run.label, 'trial': identity['trial'], 'task': task_id or identity['task'],
            'source': run.relative(directory), 'agent': identity['agent'],
            'model': identity['model'], 'status': status, 'mode': None, 'hardware': None,
            'unit': None, 'throughput': None, 'speedup': None, 'reward': None, 'sol_score': None,
            'reasons': reasons, 'failures': []}


def audited_trial(directory: Path, run: Run, *, root: Path = ROOT, task_id: str | None = None,
                  hardware: str | None = None) -> dict:
    """Audit one result directory and describe it as one trial of the summary."""
    identity = trial_identity(directory, run.path)
    try:
        records = collect_results(directory, root=root, task_id=task_id, hardware=hardware)
    except (ValueError, KeyError, OSError) as error:
        # One trial whose recorded documents cannot be audited is reported as its own
        # unreadable row, so the other seeds of a submission are still summarized; a
        # contract key the documents do not declare is named the same way.
        row = _row(run, identity, directory, task_id=task_id, status=UNREADABLE,
                   reasons=[run.sanitize(rejection(error))])
        row['task'] = row['task'] or _task_from_path(directory, root)
        return row
    # The auditor names each record by its own directory; a nested result, if one ever
    # appears, is discovered and reported as its own trial instead of being folded in.
    record = next((item for item in records if item['source'] == str(directory)), records[0])
    failures = [{'name': item['name'], 'detail': item['detail']}
                for item in record['checks'] if item['status'] == FAILED]
    reasons = [f"{item['name']}: {item['detail']}" for item in failures]
    if identity['exception']:
        reasons.append(f"trial recorded {identity['exception']}")
    row = _row(run, identity, directory, task_id=task_id,
               status=SCORED if not reasons else EXCLUDED, reasons=reasons)
    row.update(task=record['task'], mode=record['mode'], hardware=record['hardware'],
               unit=record['unit'], throughput=record['measured_throughput'],
               speedup=record['speedup'], reward=record['reward'],
               sol_score=record['sol_score'], failures=failures)
    return row


def missing_trial(trial: Path, run: Run, *, task_id: str | None = None) -> dict:
    """Describe a trial directory that recorded no verifier reward at all."""
    identity = trial_identity(trial, run.path)
    reason = (f"trial recorded {identity['exception']}" if identity['exception']
              else 'no verifier reward.json recorded')
    return _row(run, identity, trial, task_id=task_id, status=MISSING, reasons=[reason])


def gather(runs: list[Run], *, root: Path = ROOT, task_id: str | None = None,
           hardware: str | None = None) -> list[dict]:
    """Audit every recorded result of every run and return one row per trial."""
    trials: list[dict] = []
    for run in runs:
        if not run.path.exists():
            raise FileNotFoundError(f'No such result path: {run.label}')
        results = result_directories(run.path)
        rows = [audited_trial(directory, run, root=root, task_id=task_id, hardware=hardware)
                for directory in results]
        covered = {ancestor for directory in results
                   for ancestor in _ancestors(directory, run.path)}
        rows += [missing_trial(trial, run, task_id=task_id)
                 for trial in trial_directories(run.path) if trial not in covered]
        if not rows:
            raise ValueError(f'No recorded result found under {run.label}; expected a trial '
                             'result.json or a verifier reward.json')
        rows.sort(key=lambda row: (row['task'] or UNKNOWN_TASK, row['trial'], row['source']))
        trials.extend(rows)
    return trials


def _stats(values: list[float]) -> dict:
    """Return the distribution of one metric over the scored trials of a task.

    The standard deviation is the sample deviation and is undefined for a single
    trial, which is reported as a null instead of a zero spread.
    """
    ordered = sorted(float(value) for value in values)
    return {'n': len(ordered),
            'mean': statistics.fmean(ordered) if ordered else None,
            'stdev': statistics.stdev(ordered) if len(ordered) > 1 else None,
            'min': ordered[0] if ordered else None,
            'max': ordered[-1] if ordered else None}


def summarize(trials: list[dict], *, runs: list[str] | None = None,
              allow_incomplete: bool = False) -> dict:
    """Group audited trials per task and derive the aggregate a submission reports."""
    grouped = {}
    for row in trials:
        grouped.setdefault(row['task'] or UNKNOWN_TASK, []).append(row)
    tasks = []
    for name in sorted(grouped):
        rows = grouped[name]
        scored = [row for row in rows if row['status'] == SCORED]
        passed = [row for row in scored if row['reward'] > 0]
        tasks.append({
            'task': name, 'attempts': len(rows), 'scored': len(scored), 'passed': len(passed),
            'pass_rate': len(passed) / len(rows),
            'unit': next((row['unit'] for row in rows if row['unit']), None),
            'hardware': sorted({row['hardware'] for row in rows if row['hardware']}),
            'throughput': _stats([row['throughput'] for row in scored]),
            'speedup': _stats([row['speedup'] for row in scored]),
            'reward': _stats([row['reward'] for row in scored]),
            'sol_score': _stats([row['sol_score'] for row in scored
                                 if row['sol_score'] is not None]),
        })

    problems = []
    for row in trials:
        location = f"{row['run']}/{row['source']} ({row['task'] or UNKNOWN_TASK})"
        if not any(item['name'] == ELIGIBILITY_CHECK for item in row['failures']):
            problems += [f"{location}: {item['name']}: {item['detail']}"
                         for item in row['failures']]
        if row['status'] in (MISSING, UNREADABLE) and not allow_incomplete:
            problems.append(f"{location}: {'; '.join(row['reasons'])}")
    for task in tasks:
        if task['scored']:
            continue
        # A task every one of whose attempts is still unrecorded has not been evaluated
        # yet, which `--allow-incomplete` already accepts. A task that did record an
        # attempt and scored none of them cannot be submitted either way.
        pending = all(row['status'] in (MISSING, UNREADABLE) for row in grouped[task['task']])
        if allow_incomplete and pending:
            continue
        problems.append(f"{task['task']}: no scored trial among "
                        f"{task['attempts']} recorded attempt(s)")

    rewards = [task['reward']['mean'] for task in tasks if task['reward']['mean'] is not None]
    sols = [task['sol_score']['mean'] for task in tasks if task['sol_score']['mean'] is not None]
    overall = {
        'runs': len(runs or []), 'tasks': len(tasks), 'attempts': len(trials),
        'scored': sum(task['scored'] for task in tasks),
        'passed': sum(task['passed'] for task in tasks),
        'pass_rate': (sum(task['passed'] for task in tasks) / len(trials)) if trials else None,
        # Both aggregates are macro averages over tasks, so a task with more seeds does
        # not weigh more than a task with fewer.
        'reward_mean': statistics.fmean(rewards) if rewards else None,
        'sol_score_mean': statistics.fmean(sols) if sols else None,
        'sol_score_tasks': len(sols),
        'agents': sorted({row['agent'] for row in trials if row['agent']}),
        'models': sorted({row['model'] for row in trials if row['model']}),
        'hardware': sorted({row['hardware'] for row in trials if row['hardware']}),
        'modes': sorted({row['mode'] for row in trials if row['mode']}),
    }
    return {'runs': list(runs or []), 'overall': overall, 'tasks': tasks, 'trials': trials,
            'problems': problems}


def destination(value: str) -> Path:
    """Return a writable report destination, or reject it before the audit runs.

    Auditing a submission of several seeds reads every recorded trial, so a report
    destination that cannot be written must be refused up front: a mistyped directory
    discovered after the audit would lose the whole report and leave an exit code that
    cannot be told apart from an aggregate that failed its checks.
    """
    path = Path(value)
    if path.is_dir():
        raise ValueError(f'{value} is a directory; name the report file to write')
    if not path.parent.is_dir():
        raise ValueError(f'{path.parent} is not an existing directory')
    return path


def _value(value, digits: int = 4) -> str:
    return EMPTY if value is None else f'{float(value):.{digits}f}'


def _spread(stats: dict, digits: int = 4) -> str:
    """Render a distribution as `mean +/- sample deviation`, or as the mean of a single trial."""
    if stats['mean'] is None:
        return EMPTY
    if stats['stdev'] is None:
        return _value(stats['mean'], digits)
    return f"{_value(stats['mean'], digits)} \u00b1 {_value(stats['stdev'], digits)}"


def _names(values: list[str]) -> str:
    return ', '.join(f'`{value}`' for value in values) if values else EMPTY


def _cell(text: str) -> str:
    """Escape one table cell, so a diagnostic cannot break the Markdown row."""
    return text.replace('|', '\\|').replace('\n', ' ') or EMPTY


def format_summary(document: dict) -> str:
    """Render the summary as the Markdown a leaderboard submission can carry verbatim."""
    overall = document['overall']
    lines = ['# RSIBench-Infra results summary', '', '| Field | Value |', '| --- | --- |',
             f"| Runs | {_names(document['runs'])} |",
             f"| Agent | {_names(overall['agents'])} |",
             f"| Model | {_names(overall['models'])} |",
             f"| Model-service hardware | {_names(overall['hardware'])} |",
             f"| Verifier mode | {_names(overall['modes'])} |",
             f"| Tasks | {overall['tasks']} |",
             f"| Trials | {overall['attempts']} recorded, {overall['scored']} scored, "
             f"{overall['passed']} passed |",
             f"| Pass rate | {_value(overall['pass_rate'], 3)} |",
             f"| Mean reward | {_value(overall['reward_mean'])} (macro average over tasks) |",
             f"| Mean sol_score | {_value(overall['sol_score_mean'])} "
             f"({overall['sol_score_tasks']} of {overall['tasks']} task(s) carry a published "
             'reference) |', '', '## Per-task results', '',
             '| Task | Unit | Trials | Scored | Pass rate | Measured throughput | Speedup '
             '| reward | sol_score |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for task in document['tasks']:
        lines.append(f"| `{task['task']}` | {_cell(task['unit'] or EMPTY)} | {task['attempts']} "
                     f"| {task['scored']} | {_value(task['pass_rate'], 3)} "
                     f"| {_spread(task['throughput'])} | {_spread(task['speedup'])} "
                     f"| {_spread(task['reward'])} | {_spread(task['sol_score'])} |")

    excluded = [row for row in document['trials'] if row['status'] != SCORED]
    if excluded:
        lines += ['', '## Trials excluded from the statistics', '',
                  '| Task | Run | Trial | Status | Reason |', '| --- | --- | --- | --- | --- |']
        for row in excluded:
            lines.append(f"| `{row['task'] or UNKNOWN_TASK}` | {_cell(row['run'])} "
                         f"| `{_cell(row['trial'])}` | {row['status']} "
                         f"| {_cell('; '.join(row['reasons']))} |")

    if len(overall['agents']) > 1 or len(overall['models']) > 1:
        lines += ['', 'Warning: the summarized runs do not share one agent and model. A '
                  'leaderboard submission reports a single configuration.']
    if document['problems']:
        lines += ['', '## Problems', '']
        lines += [f'- {problem}' for problem in document['problems']]
    lines += ['', f"{'FAIL' if document['problems'] else 'PASS'}: {overall['tasks']} task(s), "
              f"{overall['attempts']} trial(s), {overall['scored']} scored, "
              f"{overall['passed']} passed"]
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('result_dirs', nargs='+', metavar='RUN',
                        help='Harbor job directory or standalone output directory of one run')
    parser.add_argument('--task', help='Task ID; required when a result path does not identify one')
    parser.add_argument('--hardware', help='SOL preset hardware, for example H20 or H200')
    parser.add_argument('--root', type=Path, default=ROOT, help='Repository root to audit against')
    parser.add_argument('--allow-incomplete', action='store_true',
                        help='Report, but do not fail on, a trial that recorded no verifier '
                             'result, for example while a run is still in progress')
    parser.add_argument('--json', nargs='?', const=STDOUT, metavar='PATH',
                        help='Write the JSON document to PATH, or to stdout when PATH is omitted')
    parser.add_argument('--markdown', metavar='PATH',
                        help='Write the Markdown report to PATH instead of stdout')
    args = parser.parse_args(argv)

    markdown_path = json_path = None
    try:
        if args.markdown:
            markdown_path = destination(args.markdown)
        if args.json and args.json != STDOUT:
            json_path = destination(args.json)
    except ValueError as error:
        parser.error(str(error))
    if (markdown_path is not None and json_path is not None
            and markdown_path.resolve() == json_path.resolve()):
        parser.error('--json and --markdown name the same file; one report would overwrite '
                     'the other')

    runs = [Run(argument) for argument in args.result_dirs]
    try:
        trials = gather(runs, root=args.root, task_id=args.task, hardware=args.hardware)
    except (ValueError, KeyError, OSError) as error:
        # A run path is typed by a reviewer, so one that holds nothing to audit is an
        # operator error rather than a rejected aggregate: name it without a traceback and
        # under the same exit code the refused report destinations above already use.
        print(f'error: {rejection(error)}', file=sys.stderr, flush=True)
        return 2
    document = summarize(trials, runs=[run.label for run in runs],
                         allow_incomplete=args.allow_incomplete)
    report = format_summary(document)
    if markdown_path is not None:
        markdown_path.write_text(f'{report}\n')
    if json_path is not None:
        json_path.write_text(json.dumps(document, indent=2) + '\n')
    if args.json == STDOUT:
        print(json.dumps(document, indent=2))
    elif markdown_path is None:
        print(report)
    return 1 if document['problems'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
