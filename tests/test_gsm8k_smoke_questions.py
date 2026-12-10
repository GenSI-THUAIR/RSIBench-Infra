"""Tests for the GSM8K_SMOKE_QUESTIONS reduction switch of verify/text/gsm8k_eval.py.

Arguments: none. Only the question-count parsing is verified; no real request is sent.

Example:
  PYTHONPATH=. .venv/bin/python3 -m unittest tests.test_gsm8k_smoke_questions
"""

from __future__ import annotations

from verify.resources import payload_file
import importlib.util
import os
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

SCRIPT = payload_file('gsm8k_eval.py')


def load_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gsm8k_eval", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SmokeQuestionsTest(unittest.TestCase):
    def test_default_is_full_gate(self) -> None:
        module = load_module()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GSM8K_SMOKE_QUESTIONS", None)
            self.assertEqual(module.resolve_num_questions(), 200)
            self.assertEqual(module.NUM_QUESTIONS, 200)

    def test_smoke_shrinks_count(self) -> None:
        module = load_module()
        with patch.dict(os.environ, {"GSM8K_SMOKE_QUESTIONS": "4"}):
            self.assertEqual(module.resolve_num_questions(), 4)

    def test_smoke_capped_at_full_size(self) -> None:
        """The reduction switch must not enlarge the question count (the data only guarantees 200)."""
        module = load_module()
        with patch.dict(os.environ, {"GSM8K_SMOKE_QUESTIONS": "5000"}):
            self.assertEqual(module.resolve_num_questions(), 200)

    def test_invalid_value_fails_loud(self) -> None:
        module = load_module()
        with patch.dict(os.environ, {"GSM8K_SMOKE_QUESTIONS": "0"}):
            with self.assertRaises(ValueError):
                module.resolve_num_questions()
        with patch.dict(os.environ, {"GSM8K_SMOKE_QUESTIONS": "abc"}):
            with self.assertRaises(ValueError):
                module.resolve_num_questions()


if __name__ == "__main__":
    unittest.main()
