"""The shared result fixture is held against the routes that publish a verifier result.

`tests/verifier_artifacts.py` writes the documents a recorded run leaves behind, and every check
that audits a result reads them back. A fixture publishing fewer documents than its route does
would quietly turn a reconciliation of `scripts/analysis/audit_sol.py` into a skip, so what the
routes write is read from the routes themselves here: the artifacts
`InferVerifier._collect_clean_benchmark` downloads for every run are scanned out of its own
source, the two gate copies of a Harbor set are compared with the scoring-time reconciliation,
and a standalone set is written by the evaluator's own `_write_outputs`, so the numeric filter of
`reward.json` and the keys recorded beside the rewards are production's. Both sets are then
audited, and their gate reconciliations must report corroboration rather than a skip.
"""
from __future__ import annotations

import ast
import inspect
import json
import math
import textwrap
from pathlib import Path, PurePosixPath

from scripts.analysis import audit_sol
from tests.test_audit_sol import LITE_TASK, complete_score_run, details, failures, statuses
from tests.verifier_artifacts import (ASSET_RECEIPT, harbor_documents, write_harbor_trial,
                                      write_standalone_output)
from verify.inference.infer_verifier import InferVerifier, _published_gate_matches

ROOT = Path(__file__).resolve().parents[1]
# The two reconciliations that need more than one published copy of a gate document to run.
GATE_CHECKS = ('gate_accuracy_evidence', 'gate_document_copies')


def score_run(tmp_path: Path) -> tuple[dict, dict, dict, dict]:
    """Return one complete score run's contract, rewards, summary, and runtime, in writer order."""
    scoring, _, summary, rewards, runtime = complete_score_run(tmp_path)
    return scoring, rewards, summary, runtime


def unconditional_artifacts() -> set[str]:
    """Name the verifier artifacts the collection step downloads for every scored run.

    Read from the source of `_collect_clean_benchmark` rather than listed here: a download inside
    a `try` block is an optional artifact whose absence is only logged, and anything outside one
    is an artifact the route always records, so a result fixture has to carry it. An artifact that
    becomes required therefore fails the check below until the Harbor set publishes it too.

    Only a direct `download_file` call carrying a literal remote path is visible to this scan, so
    the route keeps to the convention `tests/README.md` records: an artifact every scored run
    records is fetched that way, in that function. A required fetch delegated to a helper - the way
    the failure branch archives the whole driver log - would leave this set, and the fixtures held
    against it, silently smaller than the route. That is not left to the convention alone:
    `tests/test_verifier_pod.py` drives one passing collection and refuses any download this scan
    and the optional-artifact scan beside it do not account for.
    """
    tree = ast.parse(textwrap.dedent(inspect.getsource(InferVerifier._collect_clean_benchmark)))
    optional = {node for guard in ast.walk(tree) if isinstance(guard, ast.Try)
                for node in ast.walk(guard)}
    names = set()
    for node in ast.walk(tree):
        if node in optional or not isinstance(node, ast.Call):
            continue
        if not (isinstance(node.func, ast.Attribute) and node.func.attr == 'download_file'):
            continue
        for argument in node.args[:1]:
            if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                names.add(PurePosixPath(argument.value).name)
    return names


def test_a_harbor_trial_records_every_artifact_the_route_downloads_for_every_run(tmp_path):
    required = unconditional_artifacts()
    assert required, 'the collection step downloads no fixed artifact name; the scan is stale'
    recorded = set(harbor_documents(*score_run(tmp_path)))
    assert required <= recorded, f'the Harbor fixture records none of {sorted(required - recorded)}'


def test_the_gate_copies_of_a_harbor_trial_reconcile_the_way_scoring_reconciles_them(tmp_path):
    documents = harbor_documents(*score_run(tmp_path))
    # The verifier refuses a run whose two copies disagree, so a fixture they would reject is a
    # shape no scored trial can reach.
    assert _published_gate_matches(documents['benchmark-summary.json']['gate'],
                                   documents['gate-result.json'])


def test_an_audited_harbor_trial_corroborates_its_gate_instead_of_skipping(tmp_path):
    scoring, rewards, summary, runtime = score_run(tmp_path)
    directory = write_harbor_trial(tmp_path / 'jobs' / 'job' / LITE_TASK / 'trial-1' / 'verifier',
                                   scoring, rewards, summary, runtime)
    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert failures(record) == []
    assert [statuses(record)[name] for name in GATE_CHECKS] == [audit_sol.OK] * len(GATE_CHECKS)
    assert details(record)['gate_document_copies'] == (
        'gate-result.json and the benchmark-summary.json gate publish the same gate document')


def test_a_standalone_output_carries_the_documents_its_own_writer_records(tmp_path):
    scoring, rewards, summary, _ = score_run(tmp_path)
    recorded = {**rewards, 'unmeasured_metric': float('nan')}
    directory = write_standalone_output(tmp_path / 'out' / LITE_TASK, scoring, recorded, summary)
    assert {path.name for path in directory.iterdir()} == {
        'verifier-config.json', 'benchmark-summary.json', 'gate-result.json', 'inputs.json',
        'reward.json', 'eval-summary.json'}
    numeric = json.loads((directory / 'reward.json').read_text())
    # `_write_outputs` keeps the finite numbers and nothing else, so the frozen reference, the
    # scoring status strings, and an unmeasured metric stay out of reward.json.
    assert all(isinstance(value, (int, float)) and math.isfinite(value)
               for value in numeric.values())
    assert set(numeric) | {'sol_reference', 'sol_score_status', 'sol_score_formula',
                           'sol_score_input', 'unmeasured_metric'} == set(recorded)
    assert numeric['sol_score'] == recorded['sol_score']
    document = json.loads((directory / 'eval-summary.json').read_text())
    assert set(document) == {'rewards', 'mode', 'grm_status', 'assets', 'summary'}
    assert document['mode'] == 'score'
    assert document['grm_status'] == 'disabled'
    assert document['assets'] == ASSET_RECEIPT
    assert json.loads((directory / 'inputs.json').read_text()) == ASSET_RECEIPT
    assert document['summary'] == summary
    # The embedded reward record is unfiltered; it is where the audit reads a non-numeric reward.
    assert set(document['rewards']) == set(recorded)
    assert math.isnan(document['rewards']['unmeasured_metric'])


def test_a_standalone_output_audits_three_corroborating_gate_copies(tmp_path):
    scoring, rewards, summary, _ = score_run(tmp_path)
    directory = write_standalone_output(tmp_path / 'out' / LITE_TASK, scoring, rewards, summary)
    [record] = audit_sol.collect_results(directory, root=ROOT)
    assert failures(record) == []
    assert [statuses(record)[name] for name in GATE_CHECKS] == [audit_sol.OK] * len(GATE_CHECKS)
    assert details(record)['gate_document_copies'] == (
        'gate-result.json, the benchmark-summary.json gate and the eval-summary.json summary '
        'gate publish the same gate document')
    assert details(record)['gate_accuracy_evidence'].endswith(
        'matches gate-result.json, the benchmark-summary.json gate and '
        'the eval-summary.json summary gate')


def test_a_check_may_omit_or_edit_the_copy_it_names(tmp_path):
    scoring, rewards, summary, runtime = score_run(tmp_path)
    kept = write_harbor_trial(tmp_path / 'kept', scoring, rewards, summary, runtime)
    assert json.loads((kept / 'gate-result.json').read_text()) == summary['gate']
    omitted = write_harbor_trial(tmp_path / 'omitted', scoring, rewards, summary, runtime,
                                 gate_result=None)
    assert not (omitted / 'gate-result.json').exists()
    edited = write_harbor_trial(tmp_path / 'edited', scoring, rewards, summary, runtime,
                                gate_result={**summary['gate'], 'accuracy': 0.0})
    assert json.loads((edited / 'gate-result.json').read_text()) != summary['gate']
    assert json.loads((edited / 'benchmark-summary.json').read_text()) == summary
    # A run that measured nothing published no summary, and no gate document beside it.
    unmeasured = write_harbor_trial(tmp_path / 'unmeasured', scoring, rewards, None, None)
    assert {path.name for path in unmeasured.iterdir()} == {'verifier-config.json', 'reward.json'}
    # A published summary that drifted from the copy embedded beside it takes the gate with it,
    # the way a result edited after the fact would carry it.
    drifted = write_standalone_output(tmp_path / 'drifted', scoring, rewards, summary,
                                      published={**summary, 'gate': {'accuracy': 0.0}})
    assert json.loads((drifted / 'gate-result.json').read_text()) == {'accuracy': 0.0}
    assert json.loads((drifted / 'eval-summary.json').read_text())['summary'] == summary


def test_a_standalone_failure_receipt_records_neither_a_summary_nor_a_gate(tmp_path):
    scoring, _, _, _ = score_run(tmp_path)
    failed = {'reward': 0.0, 'deploy_success': 0, 'deploy_error': 'service never became ready'}
    directory = write_standalone_output(tmp_path / 'out' / LITE_TASK, scoring, failed, None,
                                        grm_status=None)
    assert {path.name for path in directory.iterdir()} == {
        'verifier-config.json', 'inputs.json', 'reward.json', 'eval-summary.json'}
    assert json.loads((directory / 'reward.json').read_text()) == {'reward': 0.0,
                                                                  'deploy_success': 0}
    document = json.loads((directory / 'eval-summary.json').read_text())
    assert set(document) == {'rewards', 'mode', 'assets'}
    assert document['rewards']['deploy_error'] == failed['deploy_error']
