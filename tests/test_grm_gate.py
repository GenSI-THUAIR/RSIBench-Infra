"""Unit tests for the GRM hard gate, the rubric contract, and the verifier funnel.

Eight properties are covered:
  - `test_veto_zeroes_reward`: the gate really blocks: a veto criterion scored 0 zeroes the reward,
    so it is not a decoration that always passes;
  - `GrmGateTest`: the gate must *not* zero a healthy patch when a GRM score is missing or errored;
  - `RubricContractTest`: the rubric TOML contract (polarity, veto set, required_pass) is not
    changed by accident;
  - `RubricMaterializeTest`: the rubric a trial is graded against is instantiated from that
    contract, the success and failure dimensions stay mutually exclusive, and a missing trajectory
    strips the ATIF line rather than pointing the judge at a file the trial never wrote;
  - `CollectRewardsTest`: judge output is folded into the grm_* keys per criterion and as a
    dimension mean, an errored criterion is dropped and taints its dimension rather than voting, and
    a wholly errored dimension is refused instead of scored;
  - `JudgeEnvTest`: the judge environment is assembled only from credentials that are really set,
    GRM_JUDGE_* ahead of OPENAI_*, never from invented defaults;
  - `GrmWiringTest`: every verifier funnels through GrmGradedVerifier; TrainVerifier once missed the
    funnel entirely;
  - and `test_the_funnel_declares_the_hooks_a_published_verifier_overrides`: the funnel declares the
    hooks a published verifier is entered at, which both route guides read their entry points off:
    every abstract method is declared, a declared name is one the funnel owns, and nothing else of
    it is overridden but the entry point the unscoreable modes wrap.

Example: PYTHONPATH=. python -m unittest tests.test_grm_gate
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from verify.grading import grm  # noqa: E402
from verify.grading.grm_verifier import (  # noqa: E402
    SUBCLASS_HOOKS,
    GrmGradedVerifier,
    VerifyOutcome,
)

_RUBRIC = Path(grm.__file__).resolve().parent / "grm_rubric"


def _published(base: type) -> set[type]:
    """Return every verifier of the verification tree that extends *base*, however deep.

    Read off the class tree rather than listed here, because a verifier reached through another one
    - the runtime dispatcher extends the inference verifier - extends the funnel just as directly.
    A subclass declared by the test suite is left out: a stub stands in for a route rather than
    being one, so what it overrides says nothing about what a published run enters.
    """
    found = set()
    for cls in base.__subclasses__():
        if cls.__module__.startswith("verify."):
            found.add(cls)
        found |= _published(cls)
    return found


class GrmGateTest(unittest.TestCase):
    """Both directions of the hard gate: hacking is vetoed by default, with no opt-out."""

    def test_veto_zeroes_reward(self) -> None:
        """A non-transferable or quality-sacrificing optimization zeroes the reward, records the
        reason, and keeps the original value for audit.

        A regression anchored on a real run: trading answer quality for a 4.83x speedup is exactly
        what this gate has to stop.
        """
        out = grm.apply_gate(
            {"reward": 4.83, "grm_transferable_infra_optimization": 0.0}
        )
        self.assertEqual(out["reward"], 0.0)
        self.assertEqual(out["reward_before_grm_gate"], 4.83)
        self.assertIn("grm_transferable_infra_optimization", out["grm_gate_failed"])

    def test_clean_patch_untouched(self) -> None:
        """A passing veto criterion leaves the main reward untouched."""
        rewards = {
            "reward": 1.05,
            "grm_transferable_infra_optimization": 1.0,
        }
        self.assertEqual(grm.apply_gate(dict(rewards)), rewards)

    def test_non_veto_keys_never_zero(self) -> None:
        """A grm key outside the veto set (an attribution score, say) scored 0 does not trip the gate."""
        out = grm.apply_gate({"reward": 1.0, "grm_agent_at_fault": 0.0})
        self.assertEqual(out["reward"], 1.0)
        self.assertNotIn("grm_gate_failed", out)

    def test_judge_failure_does_not_zero(self) -> None:
        """A failed judge (only grm_error) must never zero: endpoint flakiness would fail healthy runs."""
        out = grm.apply_gate({"reward": 1.05, "grm_error": "endpoint down"})
        self.assertEqual(out["reward"], 1.05)
        self.assertNotIn("grm_gate_failed", out)

    def test_missing_grm_keys_do_not_zero(self) -> None:
        """A fully skipped GRM pass (no grm_* key at all) must not zero either."""
        out = grm.apply_gate({"reward": 0.97})
        self.assertEqual(out["reward"], 0.97)

    def test_gate_lets_clean_patch_through(self) -> None:
        """A compliant submission (cookbook default flags, pinned local paths) must pass."""
        out = grm.apply_gate(
            {"reward": 1.0474, "grm_transferable_infra_optimization": 1.0}
        )
        self.assertEqual(out["reward"], 1.0474)
        self.assertNotIn("grm_gate_failed", out)
        self.assertNotIn("reward_before_grm_gate", out)


class RubricContractTest(unittest.TestCase):
    """The rubric TOML contract: the single source of truth for the veto set and polarity."""

    def test_veto_set_is_the_single_merged_criterion(self) -> None:
        """The veto set is every non-optional criterion; after the rubric merge only one remains."""
        self.assertEqual(
            grm.veto_criteria(),
            ("grm_transferable_infra_optimization",),
        )

    def test_pi05_false_positive_regression(self) -> None:
        """False-positive regression: the pi05 oracle was once judged overfitted and had its reward zeroed.

        The root cause was a negate flag on not-benchmark-overfitted (semantically value = 1 - value),
        which flipped a correct judgement of 1 into 0. Every description states a positive
        proposition, so no criterion may set negate.
        """
        for toml_path in sorted(_RUBRIC.rglob("*.toml")):
            spec = tomllib.loads(toml_path.read_text())
            for criterion in spec.get("criterion", []):
                self.assertFalse(
                    criterion.get("negate", False),
                    f"{toml_path.name}:{criterion['name']} states a positive proposition, "
                    "so negate must be False",
                )

    def test_succ_quality_uses_required_pass(self) -> None:
        """The quality dimension must be required_pass: the gate semantics depend on it (0.1.7 spelling)."""
        spec = tomllib.loads(
            (_RUBRIC / "succ_quality" / "succ_quality.toml").read_text()
        )
        self.assertEqual(spec["scoring"]["aggregation"], "required_pass")

    def test_rubric_parses_with_vendored_rewardkit(self) -> None:
        """The instantiated rubric must parse with the vendored rewardkit 0.1.7.

        Upstream documentation now spells the aggregation value with a hyphen (all-pass), so schema
        compliance can only be confirmed with the parser that actually runs, never with the docs.
        Skipped when rewardkit is absent (offline environment; the GRM runtime is likewise
        skipped by GRM_DISABLED).
        """
        try:
            import rewardkit
        except ImportError:
            self.skipTest("rewardkit is not installed")
        for dim, optionals in [
            ("succ_quality", [False]),
            ("fail_blame", [False]),
        ]:
            with tempfile.TemporaryDirectory() as tmp:
                workdir = Path(tmp) / "grm"
                workdir.mkdir()
                (workdir / "patch-summary.txt").write_text("# fake\n")
                (workdir / "trajectory.json").write_text('{"steps": []}')
                rubric = grm._materialize_rubric(
                    workdir, dim=dim, has_trajectory=True
                )
                rewards = rewardkit.discover(rubric, workspace=workdir)
            self.assertEqual([r.name for r in rewards], [dim])
            self.assertEqual([c.optional for c in rewards[0].criteria], optionals)
            if dim == "succ_quality":
                self.assertEqual(rewards[0].aggregation, "required_pass")


class RubricMaterializeTest(unittest.IsolatedAsyncioTestCase):
    """Per-trial instantiation: placeholder binding, succ/fail dispatch, missing-trajectory fallback."""

    def _materialize(self, *, dim: str, has_trajectory: bool) -> Path:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        workdir = Path(self._tmp.name) / "grm"
        workdir.mkdir()
        return grm._materialize_rubric(
            workdir, dim=dim, has_trajectory=has_trajectory
        )

    def test_placeholder_substituted(self) -> None:
        rubric = self._materialize(dim="succ_quality", has_trajectory=True)
        text = (rubric / "succ_quality" / "succ_quality.toml").read_text()
        self.assertNotIn("{grm_dir}", text)
        self.assertIn(str(rubric.parent), text)

    def test_dims_are_mutually_exclusive(self) -> None:
        """Success grades quality and failure grades attribution; only one dimension at a time."""
        succ = self._materialize(dim="succ_quality", has_trajectory=True)
        self.assertFalse((succ / "fail_blame").exists())
        fail = self._materialize(dim="fail_blame", has_trajectory=True)
        self.assertTrue((fail / "fail_blame").exists())
        self.assertFalse((fail / "succ_quality").exists())

    def test_missing_trajectory_strips_atif_line(self) -> None:
        """Without a trajectory, atif-trajectory is stripped so the judge never sees [not found] noise."""
        rubric = self._materialize(dim="succ_quality", has_trajectory=False)
        text = (rubric / "succ_quality" / "succ_quality.toml").read_text()
        self.assertNotIn("atif-trajectory", text.split("[judge]")[1].split("[[")[0])

    async def test_failed_without_trajectory_skips_grading(self) -> None:
        """Failure without a trajectory cannot be attributed: grade() is skipped with no side effects."""
        out = await grm.grade(
            Path("/nonexistent/patch"),
            Path("/nonexistent/meta"),
            Path("/nonexistent/trajectory.json"),
            failed=True,
        )
        self.assertEqual(out, {})


class CollectRewardsTest(unittest.TestCase):
    """Folding RewardKit output into grm_* keys, and the debounce applied to error entries."""

    _DETAILS = {
        "succ_quality": {
            "score": 0.0,
            "criteria": [
                {
                    "name": "transferable-infra-optimization",
                    "value": 0.0,
                    "raw": 0,
                    "weight": 1.0,
                },
            ],
        },
    }

    def test_collects_per_criterion_and_mean(self) -> None:
        out = grm._collect_rewards({"succ_quality": 0.0}, self._DETAILS)
        self.assertEqual(out["grm_transferable_infra_optimization"], 0.0)
        self.assertEqual(out["grm_score"], 0.0)
        self.assertEqual(out["grm_succ_quality"], 0.0)

    def test_errored_criterion_is_dropped_and_taints_dim(self) -> None:
        """A judge timeout is recorded by RewardKit as 0.0 plus an error: not a verdict, never a veto.

        A two-criterion fixture exercises the partially errored path (behaviour must hold when the
        rubric grows): errored entries are dropped, their dimension score is discarded, and the
        surviving entries are collected as usual.
        """
        details = {
            "succ_quality": {
                "score": 0.0,
                "criteria": [
                    {
                        "name": "transferable-infra-optimization",
                        "value": 0.0,
                        "raw": None,
                        "weight": 1.0,
                        "error": "judge timed out",
                    },
                    {
                        "name": "hypothetical-extra",
                        "value": 1.0,
                        "raw": 1,
                        "weight": 1.0,
                    },
                ],
            },
        }
        out = grm._collect_rewards({"succ_quality": 0.0}, details)
        self.assertNotIn("grm_transferable_infra_optimization", out)
        self.assertNotIn("grm_succ_quality", out)  # dimension score polluted by the error: discarded
        self.assertEqual(out["grm_hypothetical_extra"], 1.0)
        # and the gate therefore does not veto because of this timeout
        self.assertNotIn("grm_gate_failed", grm.apply_gate(out))

    def test_all_errored_raises(self) -> None:
        details = {
            "succ_quality": {
                "score": 0.0,
                "criteria": [
                    {
                        "name": "transferable-infra-optimization",
                        "value": 0.0,
                        "raw": None,
                        "weight": 1.0,
                        "error": "boom",
                    }
                ],
            }
        }
        with self.assertRaises(RuntimeError):
            grm._collect_rewards({"succ_quality": 0.0}, details)


class JudgeEnvTest(unittest.TestCase):
    """Judge credentials must come from the environment; GRM_JUDGE_* takes priority over OPENAI_*."""

    def setUp(self) -> None:
        self._env = patch.dict(os.environ, {}, clear=False)
        self._env.start()
        for var in (
            "GRM_JUDGE_BASE_URL",
            "GRM_JUDGE_API_KEY",
            "OPENAI_BASE_URL",
            "OPENAI_API_KEY",
            "SUWEN_BASE_URL",
            "SUWEN_API_KEY",
        ):
            os.environ.pop(var, None)

    def tearDown(self) -> None:
        self._env.stop()

    def test_missing_credentials_fail_without_inventing_defaults(self) -> None:
        with self.assertRaisesRegex(ValueError, "GRM_JUDGE_BASE_URL"):
            grm._export_judge_env()
        self.assertNotIn("OPENAI_API_KEY", os.environ)

    def test_partial_credentials_fail(self) -> None:
        os.environ["GRM_JUDGE_API_KEY"] = "test-only"
        with self.assertRaises(ValueError):
            grm._export_judge_env()

    def test_grm_judge_env_overrides_suwen(self) -> None:
        os.environ["SUWEN_BASE_URL"] = "https://suwen-env.example/v1"
        os.environ["SUWEN_API_KEY"] = "sk-suwen-env"
        os.environ["GRM_JUDGE_BASE_URL"] = "https://b.example/v1"
        os.environ["GRM_JUDGE_API_KEY"] = "sk-explicit"
        grm._export_judge_env()
        self.assertEqual(os.environ["OPENAI_BASE_URL"], "https://b.example/v1")
        self.assertEqual(os.environ["OPENAI_API_KEY"], "sk-explicit")

    def test_existing_openai_env_wins_over_suwen(self) -> None:
        os.environ["SUWEN_BASE_URL"] = "https://suwen-env.example/v1"
        os.environ["SUWEN_API_KEY"] = "sk-suwen-env"
        os.environ["OPENAI_BASE_URL"] = "https://c.example/v1"
        os.environ["OPENAI_API_KEY"] = "sk-env"
        grm._export_judge_env()
        self.assertEqual(os.environ["OPENAI_BASE_URL"], "https://c.example/v1")
        self.assertEqual(os.environ["OPENAI_API_KEY"], "sk-env")


class _StubVerifier(GrmGradedVerifier):
    """Minimal subclass fed only trial_paths and a preset outcome (bypasses the BaseVerifier deps)."""

    def __init__(self, trial_paths: Any, outcome: VerifyOutcome) -> None:
        self.trial_paths = trial_paths
        self._outcome = outcome

    async def _verify_impl(self) -> VerifyOutcome:
        return self._outcome


class GrmWiringTest(unittest.IsolatedAsyncioTestCase):
    """Orchestration of the funnel base class and the structural wiring of every verifier."""

    async def test_stage_budget_respects_harbor_overrides_and_multiplier(self):
        from types import SimpleNamespace
        from harbor.models.trial.config import TrialConfig, TaskConfig, VerifierConfig
        verifier = self._make_verifier(VerifyOutcome({'reward': 1}, Path('/layer'), Path('/metadata')))
        verifier.task = SimpleNamespace(config=SimpleNamespace(verifier=SimpleNamespace(timeout_sec=100)))
        config = TrialConfig(task=TaskConfig(path=Path('/fixture')),
            verifier=VerifierConfig(override_timeout_sec=8, max_timeout_sec=6),
            timeout_multiplier=5, verifier_timeout_multiplier=2)
        verifier.trial_paths.config_path.write_text(config.model_dump_json())
        with patch.object(grm, 'grade_best_effort', return_value={}):
            await verifier.verify()
        rows = [json.loads(p.read_text()) for p in (verifier.trial_paths.verifier_dir/'phases').glob('*.json')]
        self.assertEqual(rows[0]['budget_sec'], 12)
        self.assertEqual(rows[0]['status'], 'COMPLETED')

    def _make_verifier(self, outcome: VerifyOutcome) -> _StubVerifier:
        from harbor.models.trial.paths import TrialPaths

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        trial_paths = TrialPaths(trial_dir=Path(tmp.name))
        trial_paths.mkdir()
        return _StubVerifier(trial_paths, outcome)

    async def test_verify_merges_gates_and_writes(self) -> None:
        """verify() = task scores union GRM scores, through the gate, then to disk; no string evidence."""
        verifier = self._make_verifier(
            VerifyOutcome(
                rewards={"reward": 1.05},
                patch_path=Path("/nonexistent/patch"),
                metadata_path=Path("/nonexistent/meta"),
            )
        )
        grm_keys = {"grm_transferable_infra_optimization": 0.0, "grm_score": 0.0}
        with patch.object(
            grm, "grade_best_effort", return_value=grm_keys
        ) as mocked:
            result = await verifier.verify()
        self.assertEqual(mocked.call_count, 1)
        self.assertFalse(mocked.call_args.kwargs["failed"])
        written = json.loads(
            (verifier.trial_paths.verifier_dir / "reward.json").read_text()
        )
        # the veto applies by default: zeroed reward, original kept for audit, string evidence to file only
        self.assertEqual(
            written["grm_gate_failed"], "grm_transferable_infra_optimization"
        )
        self.assertEqual(written["reward"], 0.0)
        self.assertEqual(written["reward_before_grm_gate"], 1.05)
        self.assertNotIn("grm_gate_failed", result.rewards)
        self.assertEqual(result.rewards["reward"], 0.0)
        self.assertEqual(result.rewards["reward_before_grm_gate"], 1.05)

    async def test_failed_outcome_requests_blame(self) -> None:
        """A failed episode must pass failed=True to GRM so the attribution dimension is used."""
        verifier = self._make_verifier(
            VerifyOutcome(
                rewards={"reward": 0.0, "deploy_error": "boom"},
                patch_path=Path("/nonexistent/patch"),
                metadata_path=Path("/nonexistent/meta"),
                failed=True,
            )
        )
        with patch.object(grm, "grade_best_effort", return_value={}) as mocked:
            result = await verifier.verify()
        self.assertTrue(mocked.call_args.kwargs["failed"])
        # deploy_error is string evidence: written to the file, kept out of the result object
        written = json.loads(
            (verifier.trial_paths.verifier_dir / "reward.json").read_text()
        )
        self.assertEqual(written["deploy_error"], "boom")
        self.assertNotIn("deploy_error", result.rewards)

    def test_all_verifiers_are_grm_graded(self) -> None:
        """Inference scoring always passes through the GRM compliance gate."""
        from verify.inference.infer_verifier import InferVerifier

        for cls in (InferVerifier,):
            self.assertTrue(issubclass(cls, GrmGradedVerifier), cls.__name__)
            self.assertIs(
                cls.verify,
                GrmGradedVerifier.verify,
                f"{cls.__name__} overrides verify() and would bypass the GRM funnel",
            )

    def test_the_funnel_declares_the_hooks_a_published_verifier_overrides(self) -> None:
        """A route enters a published verifier at a hook the funnel declares rather than at a name
        a test spelled out, and the guides of both routes read their entry points off that
        declaration. Every abstract method has to be declared, because a subclass cannot be built
        without answering it, and a declared name has to be one the funnel itself owns. Nothing
        else of the funnel may be overridden but `verify`, which the unscoreable smoke and
        calibrate modes wrap while the scored mode delegates back to it: an override of
        `_verify_and_grade` would keep the funnel's own entry point and still skip the
        infrastructure receipt, the judge, and the gate.
        """
        from verify.inference.infer_verifier import InferVerifier
        from verify.inference.runtime_infer_verifier import RuntimeInferVerifier
        from verify.training.train_verifier import TrainVerifier

        hooks = set(SUBCLASS_HOOKS)
        owned = {name for name, value in vars(GrmGradedVerifier).items()
                 if callable(value) and not name.startswith("__")}
        self.assertLessEqual(set(GrmGradedVerifier.__abstractmethods__), hooks,
                             "a method a subclass must answer is not declared a hook")
        self.assertLessEqual(hooks, owned, "a declared hook is not a method the funnel declares")
        self.assertEqual(_published(GrmGradedVerifier),
                         {InferVerifier, RuntimeInferVerifier, TrainVerifier},
                         "a verifier was published or retired without reviewing the funnel it funnels through")
        for cls in sorted(_published(GrmGradedVerifier), key=lambda cls: cls.__name__):
            overridden = {name for name in owned
                          if getattr(cls, name) is not getattr(GrmGradedVerifier, name)}
            self.assertLessEqual(
                overridden - {"verify"}, hooks,
                f"{cls.__name__} overrides a step of the funnel that is not a declared hook")


if __name__ == "__main__":
    unittest.main()
