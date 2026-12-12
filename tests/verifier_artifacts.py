"""The verifier artifacts one recorded run publishes, written as a self-consistent set.

Three offline reviewing tools read a result directory back: `scripts/analysis/audit_sol.py`,
`scripts/analysis/summarize_results.py`, and the command line of both. What they read is written
by one of two scoring routes, and each route publishes the same measurement more than once:

* a Harbor trial records the frozen scoring contract, the reward record, the benchmark summary,
  the gate document the trusted driver published beside it, and the runtime snapshot.
  `InferVerifier._collect_clean_benchmark` downloads `gate-result.json` and
  `benchmark-summary.json` for every run and refuses one whose two gate copies disagree, so a
  trial that recorded only one of them is not a shape that route can produce;
* a standalone run writes the same documents into its output directory, and writes `reward.json`
  and `eval-summary.json` through `run_eval._write_outputs`, which keeps only the finite numeric
  rewards in the first and embeds a third copy of the summary in the second.

Both sets are built here, through the production writer wherever the route has one, so that no
fixture asserts a shape neither route produces. A check that needs an incomplete or edited set
names the copy it changes: `gate_result=None` records a result whose gate document was not kept,
and `published=` records a benchmark summary differing from the copy embedded beside it.

A gate kind that publishes evidence of its own is derived the same way. A video-only driver writes
`video-evidence.json` from the case records it also puts in the gate, so `video_evidence` reads
that manifest off the summary, and `video_cases` builds the records from the bytes `media_payload`
stands in for - the digest a case declares is the one the collection step recomputes.
`tests/test_verifier_artifacts.py` holds this module against those write points.

This module declares no checks of its own; it is imported by the suites that audit a result.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from verify.standalone import run_eval

# Sentinel for a copy the route derives from another document it was given, rather than being
# handed one; `None` is a meaningful value, namely a copy the result does not carry.
DERIVED: Any = object()
# The asset receipt a standalone run records in `inputs.json` and beside its rewards, in the shape
# `prepare_assets` returns: a verified artifact names its status, its mount, and its manifest digest.
ASSET_RECEIPT: dict[str, Any] = {
    'model': {'status': 'existing', 'repository': 'example-org/example-model',
              'revision': '0' * 40, 'path': '/models/example-model',
              'manifest_sha256': '1' * 64},
    'data': {'status': 'ready', 'mount': '/data/example', 'manifest_sha256': '2' * 64},
}


def gate_document(summary: object, gate_result: object = DERIVED) -> object:
    """Return the gate document published beside one benchmark summary.

    `clean_benchmark.py` writes `gate-result.json` from the same object it puts in the `gate` key
    of the summary, so the derived copy is that object, and a summary publishing no gate - the
    receipt of a run that never reached it - publishes no document either.
    """
    if gate_result is not DERIVED:
        return gate_result
    return summary.get('gate') if isinstance(summary, dict) else None


def media_payload(case_id: str) -> bytes:
    """Return the bytes a video driver generated for one case."""
    return f'generated video for {case_id}\n'.encode()


def video_cases(case_ids: Sequence[str]) -> list[dict[str, Any]]:
    """Return the per-case records a video-only driver publishes for *case_ids*.

    A record carries the digest of the file it stands for, which the collection step recomputes
    over the bytes it downloaded, so the digest is taken over `media_payload` rather than written
    here: a case whose digest named other bytes is a run the verifier rejects.
    """
    return [{'id': case_id, 'file': f'video-outputs/{case_id}.mp4',
             'sha256': hashlib.sha256(media_payload(case_id)).hexdigest()}
            for case_id in case_ids]


def video_evidence(summary: object, evidence: object = DERIVED) -> object:
    """Return the per-case manifest published beside one video-only benchmark summary.

    `verify/video/video_eval.py` writes `video-evidence.json` from the same case records it puts
    in the gate, and the collection step refuses a run whose gate and manifest list different
    cases, so the derived copy is the gate's own case list. A gate carrying none - any other gate
    kind, or a video run that never reached its cases - publishes no manifest either.
    """
    if evidence is not DERIVED:
        return evidence
    gate = gate_document(summary)
    cases = gate.get('cases') if isinstance(gate, dict) else None
    return None if cases is None else {'cases': cases}


def harbor_documents(scoring: dict, rewards: dict, summary: object, runtime: dict | None, *,
                     gate_result: object = DERIVED) -> dict[str, Any]:
    """Return the documents one Harbor trial verifier directory records, keyed by file name.

    A document passed as `None` is one the trial did not record, which is how a run that failed
    before it measured anything leaves the directory behind.
    """
    documents: dict[str, Any] = {'verifier-config.json': scoring, 'reward.json': rewards}
    if summary is not None:
        documents['benchmark-summary.json'] = summary
    gate = gate_document(summary, gate_result)
    if gate is not None:
        documents['gate-result.json'] = gate
    if runtime is not None:
        documents['runtime.json'] = runtime
    return documents


def write_documents(directory: Path, documents: dict[str, Any]) -> Path:
    """Write one JSON document per file name, serialized the way every route serializes them."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, document in documents.items():
        (directory / name).write_text(json.dumps(document, indent=2) + '\n')
    return directory


def write_harbor_trial(directory: Path, scoring: dict, rewards: dict, summary: object,
                       runtime: dict | None, *, gate_result: object = DERIVED) -> Path:
    """Write the verifier directory of one Harbor trial and return it."""
    return write_documents(directory, harbor_documents(scoring, rewards, summary, runtime,
                                                       gate_result=gate_result))


def write_standalone_output(directory: Path, scoring: dict, rewards: dict, summary: object, *,
                            mode: str = 'score', grm_status: str | None = 'disabled',
                            assets: object = None, published: object = DERIVED,
                            gate_result: object = DERIVED) -> Path:
    """Write the output directory one standalone run leaves behind and return it.

    `reward.json` and `eval-summary.json` come from the evaluator's own writer, so the numeric
    filter and the extra keys recorded beside the rewards are whatever production records.
    `grm_status=None` with `summary=None` records the failure receipt a run that never scored
    writes, which carries neither a compliance status nor a summary.
    """
    receipt = ASSET_RECEIPT if assets is None else assets
    documents: dict[str, Any] = {'verifier-config.json': scoring}
    copy = summary if published is DERIVED else published
    if copy is not None:
        documents['benchmark-summary.json'] = copy
    gate = gate_document(copy, gate_result)
    if gate is not None:
        documents['gate-result.json'] = gate
    documents['inputs.json'] = receipt
    write_documents(directory, documents)
    extra = {'mode': mode, 'grm_status': grm_status, 'assets': receipt, 'summary': summary}
    run_eval._write_outputs(
        directory, rewards, {key: value for key, value in extra.items() if value is not None})
    return directory
