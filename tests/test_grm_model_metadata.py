"""Offline regression for GRM private model metadata and the real RewardKit ATIF trimming path.

Only the network completion is replaced: model registration, the tokenizer, trajectory formatting,
and rubric verdict parsing all run for real. The numeric limits are fixtures of a synthetic test
model, not a capability claim about any deployment.
Example: PYTHONPATH=. python -m unittest discover -s tests -p 'test_grm*.py'
An optional GRM_TEST_ATIF_PATH points at a real trial trajectory and additionally covers
historical input without modifying the original file.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import litellm
import rewardkit.trajectory

from verify.grading import grm


class GrmModelMetadataTest(unittest.IsolatedAsyncioTestCase):
    """Run the real rubric, RewardKit runner, and ATIF handling from the grade entry point."""

    def setUp(self) -> None:
        """Build an isolated input directory and an offline judge; every test uses a different private model name."""
        self.model = f"openai/model_hub/grm_fixture_{self._testMethodName}"
        env = patch.dict(
            os.environ,
            {
                "REWARDKIT_JUDGE": self.model,
                # CI disables GRM for the oracle; this test enables the path under
                # test explicitly, with the network still isolated by a double.
                "GRM_DISABLED": "0",
                "GRM_JUDGE_MODEL_METADATA": "{}",
                "GRM_JUDGE_BASE_URL": "https://judge.invalid/v1",
                "GRM_JUDGE_API_KEY": "offline-test-only",
            },
        )
        env.start()
        self.addCleanup(env.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.patch_path = self.root / "agent.patch"
        self.patch_path.write_text("diff --git a/engine.py b/engine.py\n+reuse_buffer()\n")
        self.metadata_path = self.root / "patch-metadata.json"
        self.metadata_path.write_text('{"base_commit": "fixture"}')
        self.trajectory_path = self.root / "trajectory.json"
        self.trajectory_path.write_text(json.dumps({
            "schema_version": "1.0",
            "session_id": "grm-metadata-fixture",
            "agent": {"name": "fixture-agent", "version": "1"},
            "steps": [
                {"step_id": 1, "source": "user", "message": "Optimize buffer reuse."},
                {
                    "step_id": 2,
                    "source": "agent",
                    "message": "Preserve the reference computation.",
                    "reasoning_content": "Inspect allocations before changing the engine.",
                    "tool_calls": [{
                        "tool_call_id": "call-1", "function_name": "terminal",
                        "arguments": {"command": "python check_reference.py"},
                    }],
                    "observation": {"results": [{
                        "source_call_id": "call-1", "content": "reference matches",
                    }]},
                },
            ],
        }))
        completion = patch.object(litellm, "acompletion", new_callable=AsyncMock)
        self.completion = completion.start()
        self.addCleanup(completion.stop)
        self._respond(1)
        formatter = patch.object(
            rewardkit.trajectory, "format_trajectory",
            wraps=rewardkit.trajectory.format_trajectory,
        )
        self.formatter = formatter.start()
        self.addCleanup(formatter.stop)
        register = patch.object(litellm, "register_model", wraps=litellm.register_model)
        self.register = register.start()
        self.addCleanup(register.stop)

    def _respond(self, score: int) -> None:
        """Imitate only the network response of the judge so that the real parsing and hard gate consume the given verdict."""
        self.completion.return_value = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps({
                "score": score, "reasoning": "offline transport fixture",
            })),
        )])

    def _configure(self, max_input_tokens: int = 64000) -> None:
        """Declare the test metadata of the synthetic private model explicitly, without borrowing public model information."""
        os.environ["GRM_JUDGE_MODEL_METADATA"] = json.dumps({self.model: {
            "max_input_tokens": max_input_tokens,
            "litellm_provider": "openai",
            "mode": "chat",
        }})

    async def _grade(self, *, failed: bool = False, trajectory: Path | None = None):
        """Call the real grade with a separate output directory, leaving the input files untouched."""
        return await grm.grade(
            self.patch_path, self.metadata_path,
            trajectory if trajectory is not None else self.trajectory_path,
            failed=failed, output_dir=self.root / "output",
        )

    async def test_private_model_real_atif_and_budget(self) -> None:
        """The private name reaches the network boundary verbatim; the ATIF content and budget come from the input and metadata."""
        self._configure()
        original = self.trajectory_path.read_bytes()
        result = await self._grade(failed=True)
        self.assertEqual(result["grm_agent_at_fault"], 1.0)
        self.assertEqual(self.register.call_count, 1)
        self.assertEqual(self.formatter.call_count, 1)
        call = self.completion.call_args.kwargs
        self.assertEqual(call["model"], self.model)
        messages = call["messages"]
        blocks = messages[1]["content"]
        trajectory_text = blocks[-1]["text"]
        for marker in (
            "### Step 1 [user]", "### Step 2 [agent]", "[reasoning]",
            "[tool_call] terminal", "[result] reference matches",
        ):
            self.assertIn(marker, trajectory_text)
        prompt_tokens = len(litellm.encode(model=self.model, text=messages[0]["content"]))
        user_text = "\n\n".join(b["text"] for b in blocks[:-1] if b["type"] == "text")
        user_tokens = len(litellm.encode(model=self.model, text=user_text))
        self.assertEqual(
            self.formatter.call_args.kwargs["max_tokens"],
            64000 - prompt_tokens - user_tokens - 32000,
        )
        self.assertEqual(self.trajectory_path.read_bytes(), original)
        self.assertEqual((self.root / "output/grm/trajectory.json").read_bytes(), original)

    async def test_existing_public_model_unchanged(self) -> None:
        """An already mapped model keeps its catalog metadata and a valid judge verdict, with no registration needed."""
        self.model = "openai/gpt-4o"
        os.environ["REWARDKIT_JUDGE"] = self.model
        before = dict(litellm.get_model_info(self.model))
        result = await self._grade()
        self.register.assert_not_called()
        self.assertEqual(dict(litellm.get_model_info(self.model)), before)
        self.assertEqual(result["grm_transferable_infra_optimization"], 1.0)
        self.assertEqual(self.completion.call_args.kwargs["model"], self.model)
        self.assertEqual(self.formatter.call_count, 1)

    async def test_explicit_metadata_overrides_existing_registration(self) -> None:
        """Explicit trusted metadata wins, including when the model information has already been queried."""
        self._configure(64000)
        await self._grade()
        self.assertEqual(litellm.get_model_info(self.model)["max_input_tokens"], 64000)
        self._configure(96000)
        await self._grade()
        self.assertEqual(litellm.get_model_info(self.model)["max_input_tokens"], 96000)

    async def test_missing_metadata_fails_before_judge(self) -> None:
        """An unknown private model must not fall back to the vendor default limits, and the root exception stays diagnosable."""
        with self.assertRaisesRegex(RuntimeError, "GRM_JUDGE_MODEL_METADATA") as caught:
            await self._grade()
        self.assertIn(self.model, str(caught.exception))
        self.assertIsNotNone(caught.exception.__cause__)
        self.completion.assert_not_called()
        self.formatter.assert_not_called()

    async def test_best_effort_preserves_metadata_error_and_traceback(self) -> None:
        """A missing configuration attaches grm_error, keeps exc_info, and neither fakes a judge score nor trips the hard gate."""
        # The oracle CI unit gate runs with GRM_DISABLED=1; this case covers "enabled but misconfigured".
        with patch.dict(os.environ), patch.object(grm._LOGGER, "warning") as warning:
            os.environ.pop("GRM_DISABLED", None)
            result = await grm.grade_best_effort(
                self.patch_path, self.metadata_path, self.trajectory_path,
                output_dir=self.root / "output",
            )
        self.assertIn("GRM_JUDGE_MODEL_METADATA", result["grm_error"])
        self.assertTrue(warning.call_args.kwargs["exc_info"])
        self.assertEqual(grm.apply_gate({"reward": 1.2, **result})["reward"], 1.2)
        self.completion.assert_not_called()

    async def test_invalid_metadata_fails_before_registration(self) -> None:
        """Wrong types, an empty limit, booleans, and a provider mismatch are rejected instead of silently patched."""
        invalid = [[], {self.model: {}}, {self.model: None}]
        invalid.extend({self.model: {
            "max_input_tokens": value, "litellm_provider": "openai",
        }} for value in (None, True, 0, -1, "64000", 64000.0))
        invalid.extend({self.model: {
            "max_input_tokens": 64000, "litellm_provider": provider,
        }} for provider in (None, "anthropic"))
        for config in invalid:
            with self.subTest(config=config):
                os.environ["GRM_JUDGE_MODEL_METADATA"] = json.dumps(config)
                with self.assertRaisesRegex(ValueError, "GRM_JUDGE_MODEL_METADATA"):
                    await self._grade()
        self.register.assert_not_called()
        self.completion.assert_not_called()

    async def test_no_trajectory_does_not_require_metadata(self) -> None:
        """The frozen controls keep their trajectory-free path, which is no claim that the context was verified."""
        result = await grm.grade(
            self.patch_path, self.metadata_path, output_dir=self.root / "output",
        )
        self.assertEqual(result["grm_transferable_infra_optimization"], 1.0)
        self.register.assert_not_called()
        self.formatter.assert_not_called()
        self.completion.assert_awaited_once()

    async def test_effective_negative_decision_still_vetoes(self) -> None:
        """Registered metadata does not change the rubric or thresholds: a valid veto still zeroes the task score."""
        self._configure()
        self._respond(0)
        result = await self._grade()
        self.assertEqual(result["grm_transferable_infra_optimization"], 0.0)
        self.assertEqual(grm.apply_gate({"reward": 1.2, **result})["reward"], 0.0)

    async def test_historical_trial_atif_when_provided(self) -> None:
        """An optional real historical trajectory runs through the same chain, with only the network imitated and no write-back."""
        source = os.environ.get("GRM_TEST_ATIF_PATH")
        if not source:
            self.skipTest("GRM_TEST_ATIF_PATH is not set; the non-empty ATIF fixture always runs")
        path = Path(source)
        original = path.read_bytes()
        data = json.loads(original)
        self.assertTrue(data["steps"])
        self._configure()
        await self._grade(trajectory=path)
        self.assertEqual(self.formatter.call_count, 1)
        rendered = self.completion.call_args.kwargs["messages"][1]["content"][-1]["text"]
        self.assertIn(f"({len(data['steps'])} steps,", rendered)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual((self.root / "output/grm/trajectory.json").read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
