"""Template base verifier unifying domain scoring, optional GRM compliance grading, veto gating, and reward output."""

from __future__ import annotations

import json
from abc import abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, override

from harbor.models.verifier.result import VerifierResult
from harbor.models.trial.config import TrialConfig
from harbor.verifier.base import BaseVerifier

from verify.grading import grm
from verify.grading.phase_budget import phase
from verify.delivery.patch_eval import ServiceEndpointError
from verify.grading.service_liveness import ServiceExitedError, ServiceProbeError


# The methods a domain verifier overrides, and the only names a scored trial enters one through:
# the harness holds an instance of the class a task contract names and awaits `verify`, which
# dispatches to these. Declared here rather than left to be read back off the calls this module
# makes on `self`, because those calls do not say which name is an extension point:
# `_verify_and_grade` is this class's own step, and a subclass that happened to declare a method
# under that name would be read as entering the funnel at a hook the funnel never dispatches to.
SUBCLASS_HOOKS = ("_verify_impl", "_finalize_rewards")


@dataclass(frozen=True)
class VerifyOutcome:
    """Result returned by `_verify_impl`: domain rewards plus artifact context for GRM."""

    rewards: dict[str, Any]
    patch_path: Path
    metadata_path: Path
    # Mark failed candidate episodes (e.g., deployment errors) for failure attribution.
    # Infrastructure failures should raise instead of being masked by this flag.
    failed: bool = False


class GrmGradedVerifier(BaseVerifier):
    """Base verifier applying GRM grading and veto gates uniformly over domain verifiers."""

    @abstractmethod
    async def _verify_impl(self) -> VerifyOutcome:
        """Execute domain evaluation and return raw rewards without writing reward.json or running GRM."""

    def _finalize_rewards(self, rewards: dict[str, Any]) -> dict[str, Any]:
        """Optional derived metrics after all gates, before the single result write."""
        return rewards

    @override
    async def verify(self) -> VerifierResult:
        # Compute effective verifier deadline from Harbor overrides, max caps, and timeout multipliers.
        timeout = None
        config_path = self.trial_paths.config_path
        if config_path.is_file():
            trial = TrialConfig.model_validate_json(config_path.read_text())
            base = self.task.config.verifier.timeout_sec
            step_name = getattr(self, 'step_name', None)
            if step_name is not None:
                step = next((entry for entry in self.task.config.steps if entry.name == step_name), None)
                if step is None:
                    raise ValueError(f'Verifier step not declared in the task contract: {step_name}')
                if step.verifier.timeout_sec is not None:
                    base = step.verifier.timeout_sec
            base = trial.verifier.override_timeout_sec or base
            if base is not None:
                multiplier = trial.verifier_timeout_multiplier
                if multiplier is None:
                    multiplier = trial.timeout_multiplier
                timeout = min(base, trial.verifier.max_timeout_sec or float('inf')) * multiplier
        async with phase(self.trial_paths.verifier_dir / "phases", "verifier", timeout):
            return await self._verify_and_grade()

    async def _verify_and_grade(self) -> VerifierResult:
        try:
            outcome = await self._verify_impl()
        except (ServiceEndpointError, ServiceExitedError, ServiceProbeError) as exc:
            # Do not convert endpoint/probe infrastructure errors into zero quality scores.
            root = self.trial_paths.verifier_dir
            root.mkdir(parents=True, exist_ok=True)
            (root / "infrastructure-error.json").write_text(json.dumps({
                "schema": "verifier-infrastructure-error/1", "status": "INFRA_ERROR",
                "error_type": type(exc).__name__, "error": str(exc),
                "responsibility": "undetermined", "automatic_retry": False,
            }, indent=2) + "\n")
            raise
        rewards = dict(outcome.rewards)
        # Run GRM only after domain teardown completes so external LLM calls do not hold GPU sandboxes.
        rewards |= await grm.grade_best_effort(
            outcome.patch_path,
            outcome.metadata_path,
            self.trial_paths.agent_dir / "trajectory.json",
            failed=outcome.failed,
            output_dir=self.trial_paths.verifier_dir,
        )
        rewards = grm.apply_gate(rewards)
        rewards = self._finalize_rewards(rewards)
        (self.trial_paths.verifier_dir / "reward.json").write_text(
            json.dumps(rewards, indent=2) + "\n"
        )
        # Keep string diagnostics in reward.json while returning strictly numeric values to Harbor.
        numeric = {k: v for k, v in rewards.items() if isinstance(v, (int, float))}
        return VerifierResult(rewards=numeric)
