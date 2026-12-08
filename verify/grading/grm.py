"""Generative Reward Model (GRM) compliance judging via Harbor RewardKit.

Evaluates passing episodes on transferable infrastructure engineering quality (succ_quality)
and failed episodes on fault attribution (fail_blame). Provides bounded patch/OCI-layer
summaries, per-trial rubric instantiation, and veto gating via apply_gate().
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import shutil
import tomllib
from pathlib import Path
from typing import Any

_LOGGER = logging.getLogger(__name__)

_RUBRIC_ROOT = Path(__file__).resolve().parent / "grm_rubric"

# Bound summary size so large layers or diffs fit cleanly into judge prompts.
_MAX_DIFF_BYTES = 60_000
_MAX_LISTED_FILES = 80

def _export_judge_env() -> None:
    """Use only caller-provided judge credentials; fail before an unconfigured request."""
    base = os.environ.get("GRM_JUDGE_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    key = os.environ.get("GRM_JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not base or not key:
        raise ValueError("Set GRM_JUDGE_BASE_URL and GRM_JUDGE_API_KEY (or OPENAI_BASE_URL and OPENAI_API_KEY)")
    os.environ["OPENAI_BASE_URL"] = base
    os.environ["OPENAI_API_KEY"] = key


def _summarize_layer(layer_path: Path, metadata_path: Path) -> str:
    """Summarize an OCI layer submission (entry list, metadata, and bounded text source head) for GRM judging."""
    import tarfile

    metadata = json.loads(metadata_path.read_text())
    listed: list[str] = []
    body = b""
    with tarfile.open(layer_path, "r:gz") as tar:
        members = tar.getmembers()
        for member in members[:_MAX_LISTED_FILES]:
            kind = "dir" if member.isdir() else "symlink" if member.issym() else "file"
            listed.append(f"  {member.name} ({kind}, {member.size} bytes)")
        for member in members:
            if member.isfile() and member.name.endswith((".py", ".sh")) and len(body) < _MAX_DIFF_BYTES:
                source = tar.extractfile(member)
                if source is not None:
                    body += f"\n### {member.name}\n".encode() + source.read(_MAX_DIFF_BYTES - len(body))
    omitted = (
        f"\n  ... and {len(members) - _MAX_LISTED_FILES} more entries\n"
        if len(members) > _MAX_LISTED_FILES
        else "\n"
    )
    return (
        f"# OCI image layer produced by the agent\n"
        f"# size: {layer_path.stat().st_size:,} bytes (diff_id {metadata.get('diff_id', '?')})\n"
        f"# base_commit: {metadata.get('base_commit', '?')}\n"
        f"# entries ({len(members)}); '.wh.' prefixed names delete base files:\n"
        + "\n".join(listed) + omitted
        + f"\n# text sources in layer (first {_MAX_DIFF_BYTES} bytes):\n"
        f"{body[:_MAX_DIFF_BYTES].decode('utf-8', 'replace')}\n"
    )


def _summarize_patch(patch_path: Path, metadata_path: Path) -> str:
    """Summarize a Git patch or OCI layer artifact into plain text for the GRM judge."""
    raw = patch_path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        return _summarize_layer(patch_path, metadata_path)
    names = [
        line.split(b" b/")[-1].decode("utf-8", "replace")
        for line in raw.splitlines()
        if line.startswith(b"diff --git")
    ]
    listed = "\n".join(f"  {n}" for n in names[:_MAX_LISTED_FILES])
    omitted = (
        f"\n  ... and {len(names) - _MAX_LISTED_FILES} more files\n"
        if len(names) > _MAX_LISTED_FILES
        else "\n"
    )
    metadata = json.loads(metadata_path.read_text())
    return (
        f"# Git patch produced by the agent\n"
        f"# size: {len(raw):,} bytes\n"
        f"# base_commit: {metadata.get('base_commit', '?')}\n"
        f"# changed files ({len(names)}):\n"
        f"{listed}{omitted}"
        f"\n# diff (first {_MAX_DIFF_BYTES} bytes):\n"
        f"{raw[:_MAX_DIFF_BYTES].decode('utf-8', 'replace')}\n"
    )


def _materialize_rubric(workdir: Path, *, dim: str, has_trajectory: bool) -> Path:
    """Instantiate the static rubric TOML template for this trial directory."""
    rubric_dir = workdir / "rubric"
    if rubric_dir.exists():
        shutil.rmtree(rubric_dir)  # Remove stale dimension files on retries.
    (rubric_dir / dim).mkdir(parents=True)
    for template in sorted((_RUBRIC_ROOT / dim).glob("*.toml")):
        text = template.read_text().replace("{grm_dir}", str(workdir))
        if not has_trajectory:
            text = (
                "\n".join(
                    line
                    for line in text.splitlines()
                    if not line.startswith("atif-trajectory")
                )
                + "\n"
            )
        (rubric_dir / dim / template.name).write_text(text)
    return rubric_dir


def _collect_rewards(
    dim_scores: dict[str, float], details: dict[str, Any]
) -> dict[str, Any]:
    """Aggregate RewardKit dimension scores and criterion details into grm_* reward keys, skipping errored items."""
    values: dict[str, float] = {}
    tainted_dims: set[str] = set()
    for dim, detail in details.items():
        entries = detail if isinstance(detail, list) else [detail]
        for entry in entries:
            for score in entry.get("criteria", []):
                if score.get("error"):
                    tainted_dims.add(dim)
                    _LOGGER.warning(
                        "GRM criterion %s errored; discarding score: %s",
                        score.get("name"),
                        score["error"],
                    )
                    continue
                values[str(score["name"]).replace("-", "_")] = float(score["value"])
    if not values:
        raise RuntimeError("GRM judge produced no valid criterion scores")
    rewards: dict[str, Any] = {f"grm_{name}": value for name, value in values.items()}
    rewards["grm_score"] = sum(values.values()) / len(values)
    if "succ_quality" in dim_scores and "succ_quality" not in tainted_dims:
        # required_pass aggregate verdict (1.0 when all veto criteria pass).
        rewards["grm_succ_quality"] = float(dim_scores["succ_quality"])
    return rewards


def _configure_judge_model_metadata(rubric_dir: Path) -> None:
    """Validate and register LiteLLM max_input_tokens metadata for trajectory truncation."""
    import litellm

    configured = json.loads(os.environ.get("GRM_JUDGE_MODEL_METADATA", "{}"))
    if not isinstance(configured, dict):
        raise ValueError("GRM_JUDGE_MODEL_METADATA must be a JSON object keyed by full LiteLLM model name")
    models = set()
    for path in sorted(rubric_dir.rglob("*.toml")):
        judge = tomllib.loads(path.read_text()).get("judge", {})
        if judge.get("atif-trajectory"):
            models.add(os.environ.get("REWARDKIT_JUDGE") or judge["judge"])
    for model in sorted(models):
        if model in configured:
            metadata = configured[model]
            if (
                not isinstance(metadata, dict)
                or type(metadata.get("max_input_tokens")) is not int
                or metadata["max_input_tokens"] <= 0
            ):
                raise ValueError(
                    f"GRM_JUDGE_MODEL_METADATA[{model!r}].max_input_tokens "
                    "must be a verified positive integer input token limit"
                )
            provider = litellm.get_llm_provider(model=model)[1]
            if metadata.get("litellm_provider") != provider:
                raise ValueError(
                    f"GRM_JUDGE_MODEL_METADATA[{model!r}].litellm_provider "
                    f"must match the model route provider: {provider!r}"
                )
            # Register exact model metadata via LiteLLM official API.
            litellm.register_model({model: metadata})
        try:
            info = litellm.get_model_info(model)
        except Exception as exc:  # LiteLLM raises plain Exception for unmapped models.
            raise RuntimeError(
                f"GRM judge {model!r} metadata unavailable; configure verified "
                "max_input_tokens and litellm_provider via GRM_JUDGE_MODEL_METADATA"
            ) from exc
        if type(info.get("max_input_tokens")) is not int or info["max_input_tokens"] <= 0:
            raise RuntimeError(
                f"GRM judge {model!r} lacks a valid max_input_tokens; configure it via GRM_JUDGE_MODEL_METADATA"
            )


async def grade(
    patch_path: Path,
    metadata_path: Path,
    trajectory_path: Path | None = None,
    *,
    failed: bool = False,
    output_dir: Path | None = None,
) -> dict[str, float]:
    """Grade one episode artifact and trajectory with RewardKit and return grm_* reward keys."""
    has_trajectory = trajectory_path is not None and trajectory_path.is_file()
    if failed and not has_trajectory:
        _LOGGER.warning("GRM: failed episode has no trajectory; skipping attribution")
        return {}

    import litellm
    from verify.grading.rewardkit_runtime import run as rewardkit_run

    # Silently drop unsupported parameters (such as reasoning_effort) for models that reject them.
    litellm.drop_params = True
    _export_judge_env()

    out_dir = output_dir if output_dir is not None else patch_path.parent
    workdir = out_dir / "grm"
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "patch-summary.txt").write_text(
        _summarize_patch(patch_path, metadata_path)
    )
    if has_trajectory:
        assert trajectory_path is not None
        shutil.copyfile(trajectory_path, workdir / "trajectory.json")
    rubric_dir = _materialize_rubric(
        workdir,
        dim="fail_blame" if failed else "succ_quality",
        has_trajectory=has_trajectory,
    )
    if has_trajectory:
        _configure_judge_model_metadata(rubric_dir)

    # rewardkit.run calls asyncio.run internally, so execute it on a worker thread.
    dim_scores = await asyncio.to_thread(
        rewardkit_run,
        rubric_dir,
        workspace=workdir,
        output=out_dir / "grm-reward.json",
    )
    details = json.loads((out_dir / "reward-details.json").read_text())
    return _collect_rewards(dim_scores, details)


async def grade_best_effort(
    patch_path: Path,
    metadata_path: Path,
    trajectory_path: Path | None = None,
    *,
    failed: bool = False,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Best-effort wrapper around grade(): judge errors record grm_error without aborting primary scoring."""
    if os.environ.get("GRM_DISABLED") == "1":
        return {}
    try:
        return await grade(
            patch_path,
            metadata_path,
            trajectory_path,
            failed=failed,
            output_dir=output_dir,
        )
    except Exception as exc:  # noqa: BLE001
        _LOGGER.warning("GRM grading failed (primary reward unaffected): %s", exc, exc_info=True)
        return {"grm_error": str(exc)[:500]}


@functools.cache
def veto_criteria() -> tuple[str, ...]:
    """Return reward keys of non-optional veto criteria defined in succ_quality.toml."""
    spec = tomllib.loads(
        (_RUBRIC_ROOT / "succ_quality" / "succ_quality.toml").read_text()
    )
    return tuple(
        "grm_" + str(criterion["name"]).replace("-", "_")
        for criterion in spec["criterion"]
        if not criterion.get("optional", False)
    )


def apply_gate(rewards: dict[str, Any]) -> dict[str, Any]:
    """Apply the GRM veto gate: zero reward when any non-optional criterion scores 0.0, preserving reward_before_grm_gate."""
    failed_keys = [k for k in veto_criteria() if rewards.get(k) == 0.0]
    if not failed_keys:
        return rewards
    return {
        **rewards,
        "reward": 0.0,
        "reward_before_grm_gate": rewards.get("reward", 0.0),
        "grm_gate_failed": ",".join(failed_keys),
    }
