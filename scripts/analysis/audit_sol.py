"""Recompute speedup and SOL scores offline and audit recorded evaluation results.

Two input modes:
  --task/--hardware/--throughput   price a measured throughput against the frozen contract
  --result-dir                     re-derive scores from a Harbor job or standalone verifier directory

Examples:
  python scripts/analysis/audit_sol.py --task infer-qwen3p8-27b --hardware H200 --throughput 420.5
  python scripts/analysis/audit_sol.py --result-dir jobs/score-job --json

Reads only local files, launches no cloud resources, and never modifies task
definitions or recorded results. See docs/sol-audit.md for the audit procedure.
Exit code 1 means at least one check failed; 0 means every executed check passed.
An input that cannot be audited at all -- an absent result path, an unknown task, a
recorded document that is unreadable or declares no scoring contract -- is reported as
`error: <description>` on stderr with exit code 2 instead, which keeps a mistyped
invocation apart from a result that was audited and did fail.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from schemas.build import load_yaml
from schemas.sol_presets import sol_reference
from verify.inference.infer_verifier import _accuracy_passes
from verify.inference.sol_score import normalized_sol_score, reference_digest
from verify.training.rl_gate import NON_SCOREABLE_STATUSES, GateStatus, gate_failure_total
# Only the name of the curve gate block, taken from the constant the curve protocols bind it to, so
# that a report naming the block and a refusal raised under it cannot drift apart.
from verify.training.rl.rl_curve_protocol import POLICY_BLOCK

CATALOG = 'assets/sol-presets.json'
TOLERANCE = 1e-9
OK, FAILED, SKIPPED = 'ok', 'failed', 'skipped'
# Printed in place of a curve gate quantity no published gate result could supply.
UNVERIFIED = 'unverified'
# Published identity of a SOL reference. `baseline_source` is excluded on purpose:
# compilation rewrites its path to the absolute location of the priced task snapshot,
# so the baseline file's own SHA-256 is the path-independent identity.
IDENTITY_FIELDS = ('hardware', 'gpu_count', 'task', 'unit', 'sol_throughput_estimate',
                   'baseline_throughput', 'sol_baseline_ratio_estimate', 'evidence_status',
                   'protocol', 'limitations', 'baseline_source_sha256', 'sol_evidence')


def task_ids(root: Path = ROOT) -> list[str]:
    """Return every task directory that carries an authoritative task.yaml."""
    return sorted(path.parent.name for path in (root / 'tasks').glob('*/task.yaml'))


def load_task_config(task_id: str, root: Path = ROOT) -> dict:
    path = root / 'tasks' / task_id / 'task.yaml'
    if not path.is_file():
        raise ValueError(f'Unknown task {task_id!r}; choose {task_ids(root)}')
    return load_yaml(path)


def normalize_hardware(name: str) -> str:
    """Map a Harbor/Modal GPU type such as NVIDIA_H20 to a SOL preset key."""
    return str(name).removeprefix('NVIDIA_').strip()


def default_hardware(cfg: dict) -> str:
    """Return the hardware hosting the measured model service.

    Compilation derives the Serve allocation from `environment`, not from the
    trusted benchmark driver, which may be CPU-only for multi-node tasks.
    """
    types = (cfg['environment'].get('gpu_types')
             or (cfg['verifier'].get('environment') or {}).get('gpu_types') or [])
    if not types:
        raise ValueError('Task contract declares no GPU type; pass --hardware')
    return normalize_hardware(types[0])


def gate_spec(scoring: dict) -> dict:
    gate = scoring.get('gate')
    if isinstance(gate, dict) and {'kind', 'center', 'tolerance'} <= set(gate):
        return {'kind': gate['kind'], 'center': float(gate['center']),
                'tolerance': float(gate['tolerance']),
                'comparison': str(gate.get('comparison', 'two_sided'))}
    policy = scoring.get(POLICY_BLOCK)
    if isinstance(policy, dict) and policy.get('version'):
        return {'kind': str(policy['version']), 'center': None,
                'tolerance': None, 'comparison': 'curve'}
    raise KeyError('scoring contract declares neither a scalar gate nor a curve gate_policy')


def _baseline_value(baseline: dict) -> float:
    if 'output_throughput' in baseline:
        return _number(baseline['output_throughput'], 'baseline throughput')
    if 'steps_per_hour' in baseline:
        return _number(baseline['steps_per_hour'], 'baseline throughput')
    raise KeyError('performance_baseline declares neither output_throughput nor steps_per_hour')


def preset_tasks(hardware: str, root: Path = ROOT) -> set[str]:
    catalog = json.loads((root / CATALOG).read_text())
    preset = catalog['presets'].get(hardware)
    return set(preset['tasks']) if preset else set()


def repository_reference(task_id: str, hardware: str, root: Path = ROOT) -> tuple[dict | None, str]:
    """Resolve the published SOL reference, separating "no preset" from an integrity failure."""
    if task_id not in preset_tasks(hardware, root):
        return None, f'no published {hardware} SOL reference for {task_id}'
    try:
        return sol_reference(task_id, hardware, root=root), 'resolved'
    except (ValueError, KeyError, OSError) as error:
        return None, f'SOL reference rejected: {error}'


def _check(name: str, status: str, detail: str) -> dict:
    return {'name': name, 'status': status, 'detail': detail}


def _close(left, right) -> bool:
    if left is None or right is None:
        return left is right
    return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=TOLERANCE)


def _number(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number, got {value!r}')
    return float(value)


def _curve_verdict(passed: bool | None, status: str | None = None,
                   failure_count: int | None = None) -> dict:
    """Describe a curve gate the way the report renders it, instead of as a scalar gate.

    `status` and `failure_count` are the quantities recomputed from the published gate
    result; both are `None` when no usable gate result was recorded, which leaves
    `passed` carrying whatever verdict the receipt itself recorded.
    """
    return {'passed': passed, 'status': status, 'failure_count': failure_count}


def _curve_gate_checks(gate: dict, recorded: dict,
                       gate_result: object) -> tuple[dict, list[dict]]:
    """Recompute a training curve gate's verdict and failure count from its gate result.

    A curve cannot be replayed offline, but the train verifier writes the gate result it
    scored to `gate-result.json` beside `reward.json` and derives `gate_passed`,
    `gate_status`, and `gate_failure_count` from that one object, so both published
    quantities are reproducible from the published evidence. Without the file only the
    recorded verdict is available, and a result that records none is priced as a pass the
    same way a missing gate accuracy is.

    Returns the recomputed verdict and the checks that support it.
    """
    kind = gate['kind']
    reported_passed = bool(recorded['gate_passed']) if 'gate_passed' in recorded else None
    if gate_result is None:
        return _curve_verdict(reported_passed), [
            _check('correctness_gate', SKIPPED,
                   f'curve gate {kind} verified by train verifier; assuming pass'
                   if reported_passed is None else
                   f"recorded curve gate {kind} -> {'pass' if reported_passed else 'fail'}; "
                   'no gate result recorded to recompute it from'),
            _check('gate_failure_count', SKIPPED, 'no gate result recorded with this result'),
        ]
    if not isinstance(gate_result, dict):
        detail = f'gate result is not a JSON object; curve gate {kind} is unverifiable'
        return _curve_verdict(reported_passed), [_check('correctness_gate', FAILED, detail),
                                                 _check('gate_failure_count', FAILED, detail)]

    # Derive the verdict exactly as train_verifier._build_rewards does.
    status = str(gate_result.get('status',
                                 GateStatus.PASS if gate_result.get('passed') else GateStatus.FAIL))
    passed = status == GateStatus.PASS
    checks = []
    if status in NON_SCOREABLE_STATUSES:
        # Scoring raises on these statuses, so a score record carrying one was not
        # produced by the published scoring path.
        checks.append(_check('correctness_gate', FAILED,
                             f'gate status {status} cannot be scored and must be retried'))
    else:
        disagreeing = []
        if reported_passed is not None and reported_passed != passed:
            disagreeing.append(f"gate_passed={recorded['gate_passed']}")
        if 'gate_status' in recorded and str(recorded['gate_status']) != status:
            disagreeing.append(f"gate_status={recorded['gate_status']!r}")
        checks.append(_check('correctness_gate', OK if not disagreeing else FAILED,
                             f'recomputed curve gate {kind} -> {status}'
                             + (f" vs recorded {', '.join(disagreeing)}" if disagreeing else '')))

    total = gate_failure_total(gate_result)
    reported_total = recorded.get('gate_failure_count')
    if reported_total is None:
        checks.append(_check('gate_failure_count', SKIPPED,
                             f'gate result names {total} failure(s); none recorded'))
    elif (isinstance(reported_total, bool) or not isinstance(reported_total, (int, float))
            or float(reported_total) != total):
        checks.append(_check('gate_failure_count', FAILED,
                             f'recomputed {total} vs recorded {reported_total!r}'))
    elif (status == GateStatus.FAIL) != (total > 0):
        # Every FAIL names the families, invariants, or contract breaches that caused it,
        # and a PASS names none; a count that contradicts the verdict is not reviewable.
        checks.append(_check('gate_failure_count', FAILED,
                             f'gate status {status} names {total} failure(s)'))
    else:
        checks.append(_check('gate_failure_count', OK,
                             f'recomputed {total} failure(s), matching the record'))
    return _curve_verdict(passed, status, total), checks


def _listed(labels: list[str]) -> str:
    """Join copy labels for a report line: `a`, `a and b`, `a, b and c`."""
    return ' and '.join(part for part in (', '.join(labels[:-1]), labels[-1]) if part)


def _published_accuracy(label: str, document: object) -> tuple[float | None, str | None]:
    """Read one published gate copy's accuracy, or name why it corroborates none."""
    if not isinstance(document, dict):
        return None, f'{label} is not a JSON object'
    published = document.get('accuracy')
    if published is None:
        return None, f'{label} publishes no accuracy to reconcile'
    if (isinstance(published, bool) or not isinstance(published, (int, float))
            or not math.isfinite(published)):
        return None, f'{label} accuracy {published!r} is not a finite number'
    return float(published), None


def _gate_accuracy_evidence(accuracy: float | None, recorded: dict,
                            copies: tuple[tuple[str, object], ...]) -> dict:
    """Reconcile every published copy of an inference gate document with the scored accuracy.

    A benchmark driver publishes the gate object it measured as `gate-result.json` and as
    the `gate` block of `benchmark-summary.json`; a standalone run records a third copy
    inside `eval-summary.json`, and `gate_accuracy` in the reward record is derived from
    that same object. The scored accuracy is read from the reward record whenever it
    records one, so each copy is independent evidence of it, and reconciling only one copy
    would leave the others editable without consequence. A copy that was not recorded is
    not reconciled: the detail names the copies that were, so a reviewer can see how much
    corroboration a result carries.
    """
    name = 'gate_accuracy_evidence'
    published = [(label, document) for label, document in copies if document is not None]
    if not published:
        return _check(name, SKIPPED, 'no published gate document recorded with this result')
    if recorded.get('deploy_success') == 0:
        # A deployment failure publishes no accuracy, and the benchmark driver may have
        # left a gate document behind before the run failed; that is diagnostic evidence
        # of a non-scoring run, not a quantity the receipt claims.
        return _check(name, SKIPPED, 'result records a failed deployment')
    problems, values = [], []
    for label, document in published:
        value, problem = _published_accuracy(label, document)
        if problem is None:
            values.append((label, value))
        else:
            problems.append(problem)
    if accuracy is None:
        problems.extend(f'{label} records accuracy {value} but the result published none'
                        for label, value in values)
    else:
        problems.extend(f'{label} accuracy {value} vs scored accuracy {accuracy}'
                        for label, value in values if not _close(value, accuracy))
    if problems:
        return _check(name, FAILED, '; '.join(problems))
    return _check(name, OK, f'scored accuracy {accuracy} matches '
                            f'{_listed([label for label, _ in values])}')


def _canonical(document: object) -> str:
    """Render a gate document for comparison the way the verifier does at scoring time.

    Canonical JSON instead of Python equality: a reference gate can publish a non-finite
    metric, and `==` holds on NaN only because a single parse hands both copies one shared
    object, which is not a property worth resting a review verdict on.
    """
    return json.dumps(document, sort_keys=True)


def _diverging_fields(reference: object, copy: object) -> str:
    """Name the gate fields two copies disagree on, so a reviewer sees what was edited."""
    if not isinstance(reference, dict) or not isinstance(copy, dict):
        return ''
    fields = sorted(key for key in {*reference, *copy}
                    if key not in reference or key not in copy
                    or _canonical(reference[key]) != _canonical(copy[key]))
    return f" on {_listed(fields)}" if fields else ''


def _gate_document_copies(recorded: dict, copies: tuple[tuple[str, object], ...]) -> dict:
    """Reconcile the published copies of an inference gate document against each other.

    `gate_accuracy_evidence` reconciles each copy with the accuracy that was scored, which
    leaves every other field a gate publishes unreconciled: the reference gates (video,
    action, realtime video) publish per-case verdicts, the C1 speech gate publishes a WER
    and a case count, and the text gates publish per-sample counts. Each copy is written
    from one sandbox-side object, so the copies are identical documents, and comparing
    them whole catches an edit the accuracy comparison cannot see.

    Comparison is by canonical JSON, like the scoring-time reconciliation. The first
    recorded copy is the reference for the wording only; any divergence fails. A result
    that recorded fewer than two copies has nothing to compare, and a failed deployment
    publishes no score for the documents to corroborate.
    """
    name = 'gate_document_copies'
    published = [(label, document) for label, document in copies if document is not None]
    if not published:
        return _check(name, SKIPPED, 'no published gate document recorded with this result')
    if recorded.get('deploy_success') == 0:
        return _check(name, SKIPPED, 'result records a failed deployment')
    (reference_label, reference), *rest = published
    if not rest:
        return _check(name, SKIPPED,
                      f'{reference_label} is the only published copy recorded')
    problems = [f'{label} differs from {reference_label}{_diverging_fields(reference, document)}'
                for label, document in rest
                if _canonical(document) != _canonical(reference)]
    if problems:
        return _check(name, FAILED, '; '.join(problems))
    return _check(name, OK, f'{_listed([label for label, _ in published])} '
                            'publish the same gate document')


def audit(task_id: str, throughput: float, *, hardware: str | None = None, root: Path = ROOT,
          accuracy: float | None = None, scoring: dict | None = None,
          rewards: dict | None = None, runtime: dict | None = None,
          gate_result: object = None, summary_gates: tuple[tuple[str, object], ...] = (),
          mode: str = 'manual', source: str = 'measured throughput') -> dict:
    """Price one measurement and audit it against the repository contract.

    `scoring`, `rewards`, `runtime`, and `gate_result` carry a recorded run's frozen
    verifier configuration, emitted rewards, runtime snapshot, and gate result; they are
    omitted when a reviewer prices a throughput by hand. `summary_gates` carries the
    labelled gate block of every benchmark summary the result recorded, which an inference
    gate publishes as further copies of `gate_result`. Recorded values are reproduced,
    never trusted.
    """
    cfg = load_task_config(task_id, root)
    contract = cfg['verifier']['scoring']
    frozen = scoring if scoring is not None else contract
    hardware = normalize_hardware(hardware) if hardware else default_hardware(cfg)
    reference, reference_status = repository_reference(task_id, hardware, root)
    checks = []

    measured = _number(throughput, 'measured throughput')
    if measured < 0:
        raise ValueError('measured throughput must be nonnegative')
    unit = frozen['performance_baseline']['unit']
    if reference is not None:
        repository_baseline = _number(reference['baseline_throughput'], 'baseline throughput')
        baseline_origin = f"{reference['baseline_source']['path']} (sha256 {reference['baseline_source_sha256'][:12]})"
        checks.append(_check('sol_evidence_sha256', OK,
                             f"{reference['sol_evidence']['path']} matches its recorded SHA-256"))
    else:
        baseline = contract['performance_baseline']
        repository_baseline = _baseline_value(baseline)
        baseline_origin = f'tasks/{task_id}/task.yaml'
        checks.append(_check('sol_evidence_sha256', SKIPPED, reference_status))
        if baseline.get('higher_is_better') is not True:
            checks.append(_check('baseline_direction', FAILED,
                                 'task contract baseline is not higher_is_better'))
    if reference is None and task_id in preset_tasks(hardware, root):
        checks.append(_check('sol_reference_resolved', FAILED, reference_status))

    if scoring is None:
        # Hardware selects the denominator: the H200 presets bind the calibrated Modal
        # baseline, while H20 prices against the task contract's own baseline.
        scored_baseline = repository_baseline
        checks.append(_check('baseline_denominator', SKIPPED,
                             'no recorded run; the repository baseline is the denominator'))
    else:
        scored_baseline = _baseline_value(frozen['performance_baseline'])
        checks.append(_check(
            'baseline_denominator', OK if _close(scored_baseline, repository_baseline) else FAILED,
            f'run denominator {scored_baseline:.6f} vs repository {repository_baseline:.6f} {unit}'))
        checks.append(_check(
            'baseline_unit', OK if unit == contract['performance_baseline']['unit'] else FAILED,
            f"run unit {unit!r} vs contract {contract['performance_baseline']['unit']!r}"))
    if scored_baseline <= 0:
        raise ValueError('scored baseline must be positive')

    gate = gate_spec(frozen)
    recorded = rewards or {}
    curve_verdict = {}
    if gate['comparison'] == 'curve':
        # Only a curve gate publishes an `rl-gate-result` document. The inference gates
        # write a same-named file holding their measured accuracy, which the scalar
        # branch below reconciles against the accuracy that was scored.
        curve_verdict, curve_checks = _curve_gate_checks(gate, recorded, gate_result)
        gate_passed = curve_verdict.pop('passed')
        checks.extend(curve_checks)
    else:
        if accuracy is None:
            accuracy = recorded.get('gate_accuracy')
        gate_passed = None
        if accuracy is not None:
            gate_passed = _accuracy_passes(_number(accuracy, 'gate accuracy'), gate['center'],
                                           gate['tolerance'], gate['comparison'])
        threshold = (f"{gate['kind']} center {gate['center']} tolerance {gate['tolerance']} "
                     f"({gate['comparison']})")
        if accuracy is None:
            checks.append(_check('correctness_gate', SKIPPED,
                                 f'no gate accuracy supplied; assuming a passing {threshold}'))
        elif 'accuracy_within_tolerance' not in recorded:
            checks.append(_check('correctness_gate', OK,
                                 f"accuracy {accuracy} vs {threshold} -> "
                                 f"{'pass' if gate_passed else 'fail'}"))
        else:
            agrees = int(bool(gate_passed)) == int(recorded['accuracy_within_tolerance'])
            checks.append(_check('correctness_gate', OK if agrees else FAILED,
                                 f"recomputed {'pass' if gate_passed else 'fail'} vs recorded "
                                 f"accuracy_within_tolerance={recorded['accuracy_within_tolerance']} "
                                 f'for {threshold}'))
        published_gates = (('gate-result.json', gate_result), *summary_gates)
        checks.append(_gate_accuracy_evidence(accuracy, recorded, published_gates))
        checks.append(_gate_document_copies(recorded, published_gates))

    # Tasks that configure an agentic rollout also zero the reward when too few
    # episodes are solved; recompute that verdict from the recorded episode counts.
    rollout_passed = None
    if {'rollout_solved', 'rollout_min_solved'} <= set(recorded):
        rollout_passed = int(recorded['rollout_solved']) >= int(recorded['rollout_min_solved'])
        expected_rollout = recorded.get('rollout_gate_passed')
        agrees = expected_rollout is None or int(rollout_passed) == int(expected_rollout)
        checks.append(_check('rollout_gate', OK if agrees else FAILED,
                             f"{recorded['rollout_solved']} of "
                             f"{recorded.get('rollout_n_tasks', 'unknown')} episodes solved vs "
                             f"minimum {recorded['rollout_min_solved']} -> "
                             f"{'pass' if rollout_passed else 'fail'}"))
    elif 'rollout_gate_passed' in recorded:
        rollout_passed = bool(recorded['rollout_gate_passed'])

    speedup = measured / scored_baseline
    performance_ok = measured > 0 and _close(recorded.get('request_success_rate', 1.0), 1.0)
    performance_score = speedup if performance_ok else 0.0
    reward = (performance_score if gate_passed is not False and rollout_passed is not False
              else 0.0)

    run_reference = recorded.get('sol_reference') or (frozen.get('sol_reference') if scoring else None)
    applied = run_reference or reference
    ratio = sol_score = None
    if applied is not None:
        sol_estimate = _number(applied['sol_throughput_estimate'], 'SOL throughput estimate')
        ratio = sol_estimate / scored_baseline
        if ratio > 1:
            sol_score = normalized_sol_score(reward, ratio)
        else:
            # Normalization is only defined above the baseline; never fold this into a score.
            checks.append(_check('sol_ratio_above_baseline', FAILED,
                                 f'SOL estimate {sol_estimate:.6f} does not exceed the '
                                 f'denominator {scored_baseline:.6f} {unit}'))
    if run_reference is None:
        checks.append(_check('sol_reference_identity', SKIPPED,
                             'no frozen SOL reference recorded with this result'))
    elif reference is None:
        checks.append(_check('sol_reference_identity', FAILED,
                             f'result carries a frozen SOL reference but {reference_status}'))
    else:
        differing = sorted(field for field in IDENTITY_FIELDS
                           if run_reference.get(field) != reference.get(field))
        checks.append(_check('sol_reference_identity', OK if not differing else FAILED,
                             'frozen SOL reference matches the repository preset' if not differing
                             else 'frozen SOL reference differs from the current repository '
                                  f"preset in {', '.join(differing)}"))
    recorded_digest = (runtime or {}).get('sol_reference_sha256')
    if run_reference is None or recorded_digest is None:
        checks.append(_check('sol_reference_sha256', SKIPPED,
                             'no runtime snapshot digest recorded with this result'))
    else:
        matches = reference_digest(run_reference) == recorded_digest
        checks.append(_check('sol_reference_sha256', OK if matches else FAILED,
                             f'frozen SOL reference digest vs runtime.json {recorded_digest[:12]}'))

    for name, recomputed in (('performance_score', performance_score), ('reward', reward)):
        expected = recorded.get('reward_before_grm_gate') if name == 'reward' else None
        expected = recorded.get(name) if expected is None else expected
        if expected is None:
            checks.append(_check(f'{name}_recomputed', SKIPPED, 'not recorded'))
        else:
            checks.append(_check(f'{name}_recomputed',
                                 OK if _close(recomputed, expected) else FAILED,
                                 f'recomputed {recomputed:.6f} vs recorded {float(expected):.6f}'))
    if 'sol_score' not in recorded:
        checks.append(_check('sol_score_recomputed', SKIPPED, 'not recorded'))
    else:
        checks.append(_check('sol_score_recomputed',
                             OK if _close(sol_score, recorded['sol_score']) else FAILED,
                             f'recomputed {sol_score} vs recorded {recorded["sol_score"]}'))

    if not rewards:
        checks.append(_check('formal_score_eligible', SKIPPED, 'no recorded run to classify'))
    else:
        reasons = []
        if mode != 'score':
            reasons.append(f'mode={mode}')
        for key in ('smoke_complete', 'calibrate_complete'):
            if key in recorded:
                reasons.append(f'{key} receipt present')
        if recorded.get('deploy_success') != 1:
            reasons.append(f"deploy_success={recorded.get('deploy_success')}")
        # Rollout scoring reports served episodes instead of a success rate; treat an
        # absent rate the same way the reward recomputation above does.
        success_rate = recorded.get('request_success_rate', 1.0)
        if not _close(success_rate, 1.0):
            reasons.append(f'request_success_rate={success_rate}')
        if 'grm_gate_failed' in recorded:
            reasons.append(f"compliance gate {recorded['grm_gate_failed']} failed")
        checks.append(_check('formal_score_eligible', OK if not reasons else FAILED,
                             'complete scoring run' if not reasons else '; '.join(reasons)))

    return {
        'task': task_id, 'hardware': hardware, 'mode': mode, 'source': source, 'unit': unit,
        'repository_baseline': repository_baseline, 'scored_baseline': scored_baseline,
        'baseline_origin': baseline_origin, 'measured_throughput': measured,
        # A curve gate also carries the status and failure count recomputed from the gate
        # result; a scalar gate carries the accuracy it was priced against.
        'gate': {**gate, 'accuracy': accuracy, 'passed': gate_passed, **curve_verdict},
        'speedup': speedup, 'performance_score': performance_score, 'reward': reward,
        'sol_reference_status': reference_status,
        'sol_throughput_estimate': applied['sol_throughput_estimate'] if applied else None,
        'sol_baseline_ratio': ratio, 'sol_score': sol_score,
        'sol_evidence_status': applied.get('evidence_status') if applied else None,
        'sol_protocol': applied.get('protocol') if applied else None,
        'recorded': {key: value for key, value in recorded.items()
                     if isinstance(value, (int, float, str)) and not isinstance(value, bool)},
        'checks': checks,
    }


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def _resolve_task(directory: Path, known: set[str]) -> str | None:
    """Identify the task from a Harbor trial result or an enclosing task directory name."""
    for parent in [directory, *directory.parents]:
        if parent.name in known:
            return parent.name
        result = _read_json(parent / 'result.json')
        if isinstance(result, dict):
            name = str(result.get('task_name', '')).split('/')[-1]
            if name in known:
                return name
    return None


def _summary_gates(embedded: object, published: object) -> tuple[tuple[str, object], ...]:
    """Label the gate block of every benchmark summary one result directory recorded.

    A standalone run records the summary twice, as `benchmark-summary.json` and inside the
    `summary` block of `eval-summary.json`; a Harbor trial carries only the first. A
    summary that is not an object, or that records no gate block, contributes no copy.
    """
    return tuple((f'the {label} gate', summary.get('gate'))
                 for label, summary in (('benchmark-summary.json', published),
                                        ('eval-summary.json summary', embedded))
                 if isinstance(summary, dict))


def collect_results(path: Path, *, root: Path = ROOT, task_id: str | None = None,
                    hardware: str | None = None) -> list[dict]:
    """Audit every verifier result directory found under a Harbor job or standalone output path."""
    path = Path(path)
    if path.is_file():
        directories = [path.parent]
    elif path.is_dir():
        directories = sorted({found.parent for found in path.rglob('reward.json')})
    else:
        raise FileNotFoundError(f'No such result path: {path}')
    if not directories:
        raise ValueError(f'No reward.json found under {path}')
    known = set(task_ids(root))
    records = []
    for directory in directories:
        document = _read_json(directory / 'eval-summary.json') or {}
        rewards = document.get('rewards') or _read_json(directory / 'reward.json')
        if not isinstance(rewards, dict):
            raise ValueError(f'{directory}: reward.json must contain a JSON object')
        scoring = _read_json(directory / 'verifier-config.json')
        if not isinstance(scoring, dict):
            raise ValueError(f'{directory}: missing or malformed verifier-config.json; the '
                             'frozen scoring contract is required to audit a result')
        # Every compiled contract declares the denominator and the unit it was scored in.
        # A recorded document that declares neither is named here, where the file at fault
        # is still known, rather than as a bare lookup failure deeper in the audit.
        if not isinstance(scoring.get('performance_baseline'), dict) or not str(
                scoring['performance_baseline'].get('unit', '')):
            raise ValueError(f'{directory}: verifier-config.json declares no '
                             'performance_baseline unit; the frozen denominator and the '
                             'unit it was measured in are required to audit a result')
        runtime = _read_json(directory / 'runtime.json') or {}
        published = _read_json(directory / 'benchmark-summary.json')
        summary = document.get('summary') or published or {}
        resolved = task_id or _resolve_task(directory, known)
        if resolved is None:
            raise ValueError(f'{directory}: cannot identify the task; pass --task')
        performance = summary.get('performance', {})
        measured = rewards.get('output_throughput', rewards.get('steps_per_hour'))
        if measured is None:
            measured = performance.get('output_throughput', performance.get('steps_per_hour'))
        if measured is None:
            if rewards.get('deploy_success') == 0:
                measured = 0.0
            else:
                raise ValueError(f'{directory}: no measured throughput recorded')
        mode = document.get('mode') or (
            'smoke' if 'smoke_complete' in rewards else
            'calibrate' if 'calibrate_complete' in rewards else 'score')
        # Standalone runs record no runtime.json; their frozen SOL reference still
        # names the hardware the result was scored against.
        frozen_reference = rewards.get('sol_reference') or scoring.get('sol_reference')
        frozen_hardware = (frozen_reference.get('hardware')
                           if isinstance(frozen_reference, dict) else None)
        records.append(audit(
            resolved, measured,
            hardware=hardware or runtime.get('gpu') or frozen_hardware,
            root=root,
            accuracy=rewards.get('gate_accuracy', summary.get('gate', {}).get('accuracy')),
            scoring=scoring, rewards=rewards, runtime=runtime,
            gate_result=_read_json(directory / 'gate-result.json'),
            summary_gates=_summary_gates(document.get('summary'), published), mode=mode,
            source=str(directory)))
    return records


def tally(records: list[dict]) -> dict[str, int]:
    counts = {OK: 0, FAILED: 0, SKIPPED: 0}
    for record in records:
        for item in record['checks']:
            counts[item['status']] += 1
    return counts


def _gate_row(gate: dict, verdict: str) -> str:
    """Render the correctness-gate row with the quantities the audited gate kind defines.

    A curve gate measures no accuracy against a center and a tolerance, so printing those
    three fields reports nothing but `None` for a training result. What a reviewer can act
    on is the status recomputed from the published gate result and the number of failures
    it names; both read `unverified` when no usable gate result was recorded, and the
    check rows below the summary say why.
    """
    if gate['comparison'] == 'curve':
        status, failures = gate['status'], gate['failure_count']
        measured = (f"status={UNVERIFIED if status is None else status} "
                    f"failures={UNVERIFIED if failures is None else failures}")
    else:
        measured = (f"accuracy={gate['accuracy']} center={gate['center']} "
                    f"tolerance={gate['tolerance']}")
    return f"  correctness gate   {gate['kind']} {measured} -> {verdict}"


def format_report(records: list[dict]) -> str:
    """Render a reviewable per-result report; values are shown exactly as audited."""
    lines = []
    for record in records:
        gate = record['gate']
        verdict = ('assumed pass' if gate['passed'] is None else
                   'pass' if gate['passed'] else 'fail')
        lines.append(f"== {record['task']} ({record['hardware']}, mode={record['mode']}) ==")
        lines.append(f"  source             {record['source']}")
        lines.append(f"  baseline           {record['scored_baseline']:.6f} {record['unit']}"
                     f"  [{record['baseline_origin']}]")
        lines.append(f"  measured           {record['measured_throughput']:.6f} {record['unit']}")
        lines.append(f"  speedup            {record['speedup']:.6f}")
        lines.append(_gate_row(gate, verdict))
        lines.append(f"  reward             {record['reward']:.6f}")
        if record['sol_throughput_estimate'] is None:
            lines.append(f"  sol_score          unavailable ({record['sol_reference_status']})")
        else:
            lines.append(f"  SOL estimate       {record['sol_throughput_estimate']:.6f} "
                         f"{record['unit']} (ratio {record['sol_baseline_ratio']:.6f}, "
                         f"{record['sol_protocol']}, {record['sol_evidence_status']})")
            lines.append(f"  sol_score          {record['sol_score']}")
        for item in record['checks']:
            lines.append(f"  [{item['status']:<7}] {item['name']}: {item['detail']}")
    counts = tally(records)
    lines.append(f"{'FAIL' if counts[FAILED] else 'PASS'}: {len(records)} result(s), "
                 f"{counts[OK]} checks passed, {counts[FAILED]} failed, {counts[SKIPPED]} skipped")
    return '\n'.join(lines)


def rejection(error: Exception) -> str:
    """Render why an input cannot be audited, as the one line a reviewer acts on.

    A `KeyError` carries its description as a bare argument, so `str()` would print it
    quoted and a contract diagnostic would read as a repr; every other rejection the
    audit raises already renders its own message.
    """
    if isinstance(error, KeyError) and error.args:
        return '; '.join(str(argument) for argument in error.args)
    return str(error) or error.__class__.__name__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--result-dir', type=Path,
                        help='Harbor job directory, verifier directory, or standalone output directory')
    parser.add_argument('--task', help='Task ID; required when a result path does not identify one')
    parser.add_argument('--hardware', help='SOL preset hardware, for example H20 or H200')
    parser.add_argument('--throughput', type=float,
                        help='Measured throughput in the task unit (manual pricing mode)')
    parser.add_argument('--gate-accuracy', type=float,
                        help='Measured correctness-gate accuracy to re-check against the threshold')
    parser.add_argument('--root', type=Path, default=ROOT, help='Repository root to audit against')
    parser.add_argument('--json', action='store_true', help='Emit the full audit records as JSON')
    args = parser.parse_args(argv)

    if args.result_dir is None:
        if args.task is None or args.throughput is None:
            parser.error('pass --result-dir, or both --task and --throughput')
    elif args.throughput is not None:
        parser.error('--throughput prices a single measurement; omit it with --result-dir')
    elif args.gate_accuracy is not None:
        # A recorded result carries its own gate accuracy, which the audit recomputes
        # against the contract. Accepting an override here would silently replace the
        # measured evidence of every audited directory with one typed number.
        parser.error('--gate-accuracy prices a single measurement; omit it with '
                     '--result-dir, which re-checks the accuracy each result recorded')

    try:
        if args.result_dir is not None:
            records = collect_results(args.result_dir, root=args.root, task_id=args.task,
                                      hardware=args.hardware)
        else:
            records = [audit(args.task, args.throughput, hardware=args.hardware, root=args.root,
                             accuracy=args.gate_accuracy)]
    except (ValueError, KeyError, OSError) as error:
        # The audited inputs are typed by a reviewer, so one that cannot be read is an
        # operator error rather than a failed check: name it without a traceback and leave
        # exit 1 to a result that was audited and did fail.
        print(f'error: {rejection(error)}', file=sys.stderr, flush=True)
        return 2
    print(json.dumps(records, indent=2) if args.json else format_report(records))
    return 1 if tally(records)[FAILED] else 0


if __name__ == '__main__':
    raise SystemExit(main())
