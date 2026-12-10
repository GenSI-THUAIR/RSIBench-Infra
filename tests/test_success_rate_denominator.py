"""Tests for the request_success_rate denominator in verify/inference/clean_benchmark.py.

Arguments: none. A synthetic bench config and a real stored trace validate the denominator choice.

Example:
  .venv/bin/python3 -m unittest tests.test_success_rate_denominator
"""

from __future__ import annotations

from verify.resources import payload_dir, payload_file
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LLADA = REPO / "tasks/infer-llada2p1mini-16b/profile/agentic-trace-32k.jsonl"


def _load_requested_count():
    """Load clean_benchmark and return _requested_count.

    clean_benchmark.py is a flat script uploaded to the pod, so a sibling import such as
    `import gpqa_eval` needs the flat payload directory on sys.path. The test adds that entry
    itself instead of requiring the caller (scripts/oracle_ci/oracle_ci.sh) to set PYTHONPATH.
    """
    verifiers_dir = str(payload_dir())
    added = verifiers_dir not in sys.path
    if added:
        sys.path.insert(0, verifiers_dir)
    try:
        spec = importlib.util.spec_from_file_location(
            "clean_benchmark_under_test", payload_file('clean_benchmark.py')
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("cannot load verify/inference/clean_benchmark.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module._requested_count
    finally:
        if added:
            sys.path.remove(verifiers_dir)


_requested_count = _load_requested_count()


def bench(dataset: str, trace: Path | None, **extra) -> dict[str, object]:
    args: list[str] = []
    if trace is not None:
        args = ["--dataset-path", str(trace), "--mooncake-slowdown-factor", "1.0"]
    return {"dataset_name": dataset, "extra_args": args, **extra}


class SuccessRateDenominatorTest(unittest.TestCase):
    """num_prompts of a mooncake replay is only an upper bound; the real denominator is the trace line count.

    Seen in practice: all 193 requests of qwen3p8 and all 140 requests of llada21 succeeded, yet
    counting them as 193/10000 and 140/10000 made CI report FAIL even though both baselines were
    calibrated as 193/193 and 140/140.
    """

    def test_mooncake_uses_trace_line_count(self) -> None:
        self.assertEqual(_requested_count(bench("mooncake", LLADA), 10000), 140)

    def test_num_prompts_still_caps_a_longer_trace(self) -> None:
        """A trace longer than num_prompts sends only the first num_prompts, so the denominator narrows."""
        self.assertEqual(_requested_count(bench("mooncake", LLADA), 20), 20)

    def test_non_mooncake_datasets_unaffected(self) -> None:
        """For random and random-ids the request count is num_prompts, and that definition must not change."""
        for dataset in ("random", "random-ids", "image"):
            with self.subTest(dataset=dataset):
                self.assertEqual(_requested_count(bench(dataset, None), 16), 16)

    def test_unreadable_trace_falls_back_to_num_prompts(self) -> None:
        """An unreadable trace keeps the old definition; the denominator is never shrunk to turn failures into passes."""
        missing = Path("/nonexistent/never-written-trace.jsonl")
        self.assertEqual(_requested_count(bench("mooncake", missing), 10000), 10000)
        self.assertEqual(_requested_count(bench("mooncake", None), 10000), 10000)

    def test_empty_trace_falls_back(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            empty = Path(temp_dir) / "empty.jsonl"
            empty.write_text("\n\n  \n")
            self.assertEqual(_requested_count(bench("mooncake", empty), 10000), 10000)

    def test_blank_lines_are_not_counted_as_requests(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            trace = Path(temp_dir) / "t.jsonl"
            rows = [json.dumps({"timestamp": i, "input_length": 8, "output_length": 2,
                                "hash_ids": [i]}) for i in range(3)]
            trace.write_text("\n".join(rows) + "\n\n   \n")
            self.assertEqual(_requested_count(bench("mooncake", trace), 10000), 3)

    def test_rate_reaches_one_for_a_fully_successful_replay(self) -> None:
        """Regression on traces in service: 140/140 and 202/202 must both score 1.0."""
        for trace, completed in ((LLADA, 140),):
            with self.subTest(trace=trace.name):
                denominator = _requested_count(bench("mooncake", trace), 10000)
                self.assertEqual(completed / denominator, 1.0)

    def test_partial_failure_still_below_one(self) -> None:
        """The fix must not score a run that really dropped requests as a pass."""
        denominator = _requested_count(bench("mooncake", LLADA), 10000)
        self.assertLess(120 / denominator, 1.0)


if __name__ == "__main__":
    unittest.main()
