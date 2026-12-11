"""Verify that scoring rejects a run whose two published copies of the gate object disagree.

The trusted benchmark driver writes `gate-result.json` and the `gate` key of
`benchmark-summary.json` from one sandbox-side object for every gate kind, so the verifier
reconciles them while collecting artifacts instead of leaving it to the post-hoc audit.

The pod serving those artifacts is `tests/verifier_pod.py`, so each copy is answered by its own
remote path and a copy a check withheld is absent the way the real transport reports it.

Arguments: none. Example: PYTHONPATH=. .venv/bin/python -m unittest tests.test_gate_copy_reconciliation
No remote resource is created and no model is started.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from tests.verifier_pod import VerifierPod
from verify.inference.infer_verifier import InferVerifier, _published_gate_matches


GATE = {"accuracy": 1.0, "passed": True, "count": 8}
SUMMARY = {"gate": GATE, "performance": {"output_throughput": 420.0, "request_success_rate": 1}}
# Gate kinds that reach the collection step without video evidence.
PLAIN_KINDS = (
    "gsm8k-openai-chat",
    "gsm8k-sglang-generate",
    "gpqa-diamond-openai-chat",
    "longbench-v2-openai-chat",
    "mmmu-openai-chat",
    "action-reference",
    "realtime-video-reference",
    "tts-c1-wer",
)


def _texts(gate: object, summary: object) -> dict[str, str]:
    """Serialize the two mandatory artifacts the way the trusted driver writes them."""
    return {
        "gate-result.json": json.dumps(gate),
        "benchmark-summary.json": json.dumps(summary),
    }


async def _collect(root: Path, texts: dict[str, str], gate_kind: str):
    """Drive the artifact collection step against a pod serving `texts` by remote path.

    The copies are published as bytes rather than through `publish_benchmark`, because every check
    here needs to name the copy it edits - including one that is not valid JSON at all.
    """
    pod = VerifierPod()
    for name, text in texts.items():
        pod.publish(name, text.encode())
    verifier = SimpleNamespace(
        environment=pod,
        trial_paths=SimpleNamespace(verifier_dir=root),
        logger=SimpleNamespace(info=lambda *args: None),
    )
    return await InferVerifier._collect_clean_benchmark(
        verifier, 0, {}, SimpleNamespace(gate_kind=gate_kind, collect_video_outputs=False)
    )


class GateCopyReconciliationTest(unittest.IsolatedAsyncioTestCase):
    async def test_agreeing_copies_are_accepted_for_every_plain_gate_kind(self):
        for kind in PLAIN_KINDS:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                result = await _collect(Path(tmp), _texts(GATE, SUMMARY), kind)
                self.assertEqual(result, SUMMARY)

    async def test_tampered_summary_gate_is_rejected_for_every_plain_gate_kind(self):
        failed = {**GATE, "accuracy": 0.5, "passed": False}
        for kind in PLAIN_KINDS:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                texts = _texts(failed, {**SUMMARY, "gate": GATE})
                with self.assertRaises(ValueError) as caught:
                    await _collect(Path(tmp), texts, kind)
                self.assertIn("gate-result.json", str(caught.exception))
                self.assertIn("mismatch", str(caught.exception))

    async def test_non_finite_gate_metric_is_not_read_as_a_mismatch(self):
        """A failed reference gate may publish NaN, which must still score as a failed gate."""
        gate = {"accuracy": float("nan"), "passed": False}
        with tempfile.TemporaryDirectory() as tmp:
            result = await _collect(Path(tmp), _texts(gate, {"gate": gate}), "action-reference")
        self.assertTrue(math.isnan(result["gate"]["accuracy"]))

    def test_matching_copies_compare_equal_without_relying_on_float_identity(self):
        left = {"accuracy": float("nan"), "passed": False}
        right = {"passed": False, "accuracy": float("nan")}
        # Python equality here holds only when both NaN values are one shared object; the
        # canonical comparison depends neither on that nor on key order.
        self.assertNotEqual(left, right)
        self.assertTrue(_published_gate_matches(left, right))
        self.assertFalse(_published_gate_matches(left, {**left, "passed": True}))

    async def test_gate_result_must_hold_an_object(self):
        for payload in ([GATE], "accuracy", None):
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(TypeError, "gate-result.json must contain an object"):
                    await _collect(Path(tmp), _texts(payload, SUMMARY), "gsm8k-openai-chat")

    async def test_unparseable_gate_result_names_the_file(self):
        texts = {**_texts(GATE, SUMMARY), "gate-result.json": '{"accuracy": 1.0'}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "gate-result.json is not valid JSON"):
                await _collect(Path(tmp), texts, "gsm8k-openai-chat")

    async def test_missing_gate_key_is_rejected_before_rewards_are_computed(self):
        texts = _texts(GATE, {"performance": SUMMARY["performance"]})
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "mismatch"):
                await _collect(Path(tmp), texts, "gsm8k-openai-chat")


if __name__ == "__main__":
    unittest.main()
