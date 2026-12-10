"""Trusted-side reward plugin registry for RL training workloads (called by rl_train_driver).

Following the same pattern as `gate.kind` evaluators in inference verification,
the task `verifier-config.json` selects
`workload.reward.kind`, while this module maintains the kind -> scorer registry.
Add new workloads here without modifying the driver.

Reward functions must be pure, deterministic, and independent of external services
because they run during both performance evaluation and frozen-trajectory gate replay.

Registered kinds:

* `math-answer-minerva`: Official DAPO / AIME convention for prompts requesting
  "The last line of your response should be of the form Answer: $Answer",
  so grading extracts the last `Answer:` line rather than `\\boxed{}` (aligned with
  SkyRL `skyrl-gym/skyrl_gym/envs/aime/utils.py`, adapted from verl
  `math_dapo.py` and lm-evaluation-harness `hendrycks_math`): inspect the last
  300 characters, regex-match the final `Answer:`, normalize with `normalize_final_answer`,
  and score +1.0 on exact match or -1.0 otherwise.
* `math-boxed-exact`: `\\boxed{}` convention for prompts requesting boxed answers.

Example:
    score("math-answer-minerva", "...\\nAnswer: 34", {"answer": "34"})
"""

from __future__ import annotations

import re
from collections.abc import Mapping

KINDS = ("math-answer-minerva", "math-boxed-exact", "math-dapo-verl")

_BOXED = re.compile(r"\\boxed\s*\{")
_TRAILING_PUNCTUATION = re.compile(r"[.,;:!?]+$")
_WHITESPACE = re.compile(r"\s+")

# --------------------------------------------------------------------------- #
# math-answer-minerva: matches SkyRL / verl math_dapo normalization tables item-for-item.
# Order is significant (substitutions before removals); do not reorder.
# --------------------------------------------------------------------------- #

MINERVA_ANSWER_PATTERN = re.compile(r"(?i)Answer\s*:\s*([^\n<]+)")
MINERVA_TAIL_CHARS = 300

SUBSTITUTIONS = (
    ("an ", ""),
    ("a ", ""),
    (".$", "$"),
    ("\\$", ""),
    (r"\ ", ""),
    (" ", ""),
    ("mbox", "text"),
    (",\\text{and}", ","),
    ("\\text{and}", ","),
    ("\\text{m}", "\\text{}"),
)

REMOVED_EXPRESSIONS = (
    "square",
    "ways",
    "integers",
    "dollars",
    "mph",
    "inches",
    "hours",
    "km",
    "units",
    "\\ldots",
    "sue",
    "points",
    "feet",
    "minutes",
    "digits",
    "cents",
    "degrees",
    "cm",
    "gm",
    "pounds",
    "meters",
    "meals",
    "edges",
    "students",
    "childrentickets",
    "multiples",
    "\\text{s}",
    "\\text{.}",
    "\\text{\ns}",
    "\\text{}^2",
    "\\text{}^3",
    "\\text{\n}",
    "\\text{}",
    r"\mathrm{th}",
    r"^\circ",
    r"^{\circ}",
    r"\;",
    r",\!",
    "{,}",
    '"',
    "\\dots",
)

INVALID_ANSWER = "[INVALID]"


def normalize_final_answer(final_answer: str) -> str:
    """Normalize a quantitative answer into canonical form (minerva / hendrycks_math convention)."""
    final_answer = final_answer.split("=")[-1]

    for before, after in SUBSTITUTIONS:
        final_answer = final_answer.replace(before, after)
    for expression in REMOVED_EXPRESSIONS:
        final_answer = final_answer.replace(expression, "")

    final_answer = re.sub(r"(.*?)(\$)(.*?)(\$)(.*)", "$\\3$", final_answer)
    final_answer = re.sub(r"(\\text\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\textbf\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\overline\{)(.*?)(\})", "\\2", final_answer)
    final_answer = re.sub(r"(\\boxed\{)(.*)(\})", "\\2", final_answer)

    # Expand shorthand TeX: \fracab -> \frac{a}{b}, \sqrta -> \sqrt{a}
    final_answer = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", final_answer)
    final_answer = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", final_answer)
    final_answer = final_answer.replace("$", "")

    if final_answer.replace(",", "").isdigit():
        final_answer = final_answer.replace(",", "")

    return final_answer.strip()


def extract_minerva_answer(response: str) -> str:
    """Extract the content after the final `Answer:`, or return `[INVALID]`.

    Matches upstream by scanning only the trailing 300 characters so intermediate
    reasoning mentions of "Answer:" do not interfere.
    """
    matches = MINERVA_ANSWER_PATTERN.findall(response[-MINERVA_TAIL_CHARS:])
    return matches[-1] if matches else INVALID_ANSWER


def _math_answer_minerva(
    response: str, target: Mapping[str, object]
) -> dict[str, object]:
    """Official DAPO / AIME convention: exact match after normalizing the last `Answer:`, +-1.0."""
    extracted = extract_minerva_answer(response)
    predicted = normalize_final_answer(extracted)
    gold = normalize_final_answer(str(target["answer"]))
    has_format = extracted != INVALID_ANSWER
    correct = has_format and predicted == gold
    return {
        "reward": 1.0 if correct else -1.0,
        "correct": bool(correct),
        "has_answer_format": bool(has_format),
        "predicted": predicted,
    }


# --------------------------------------------------------------------------- #
# math-boxed-exact
# --------------------------------------------------------------------------- #


def extract_last_boxed(text: str) -> str | None:
    """Extract the contents of the final `\\boxed{...}` span using brace-depth matching."""
    last: str | None = None
    for match in _BOXED.finditer(text):
        depth = 1
        index = match.end()
        while index < len(text) and depth > 0:
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
            index += 1
        if depth == 0:
            last = text[match.end() : index - 1]
    return last


def normalize_boxed_answer(text: str) -> str:
    """Normalize a boxed answer into comparable form by stripping formatting and whitespace."""
    value = text.strip()
    value = value.removeprefix("$").removesuffix("$").strip()
    value = _TRAILING_PUNCTUATION.sub("", value)
    value = _WHITESPACE.sub("", value)
    value = value.replace("\\left", "").replace("\\right", "")
    value = value.replace("\\!", "").replace("\\,", "").replace("\\;", "")
    value = value.replace("dfrac", "frac").replace("tfrac", "frac")
    value = value.replace("^{\\circ}", "").replace("^\\circ", "")
    if value.startswith("\\text{") and value.endswith("}"):
        value = value[len("\\text{") : -1]
    if value.endswith("%"):
        value = value[:-1]
    value = value.replace(",", "")
    if re.fullmatch(r"-?\d+\.\d*0+", value):
        value = value.rstrip("0").rstrip(".")
    return value


def _math_boxed_exact(response: str, target: Mapping[str, object]) -> dict[str, object]:
    """Boxed convention: exact match between normalized final boxed answer and gold, 1.0 / 0.0."""
    gold = str(target["answer"])
    predicted = extract_last_boxed(response)
    has_boxed = predicted is not None
    correct = has_boxed and normalize_boxed_answer(predicted or "") == (
        normalize_boxed_answer(gold)
    )
    return {
        "reward": 1.0 if correct else 0.0,
        "correct": bool(correct),
        "has_answer_format": bool(has_boxed),
        "predicted": predicted,
    }


def _math_dapo_verl(response: str, target: Mapping[str, object]) -> dict[str, object]:
    """Pinned verl math_dapo scorer preserving Answer-first with boxed fallback semantics."""
    if __package__:
        from .rl_math_dapo import compute_score
    else:
        from rl_math_dapo import compute_score
    result = compute_score(response, str(target["answer"]))
    return {"reward": result["score"], "correct": result["acc"], "predicted": result["pred"],
            "has_answer_format": result["pred"] not in (None, "[INVALID]")}


_SCORERS = {
    "math-answer-minerva": _math_answer_minerva,
    "math-boxed-exact": _math_boxed_exact,
    "math-dapo-verl": _math_dapo_verl,
}


def score(kind: str, response: str, target: Mapping[str, object]) -> dict[str, object]:
    """Score one rollout by registered kind; fail loudly on unknown kinds."""
    scorer = _SCORERS.get(kind)
    if scorer is None:
        raise ValueError(f"Unknown reward kind: {kind} (registered: {sorted(_SCORERS)})")
    return scorer(response, target)


def load_scorer(config: Mapping[str, object]):
    """Load a SHA-pinned reward function strictly from trusted read-only config assets, never candidate code."""
    if config["kind"] != "source-file":
        from functools import partial
        return partial(score, str(config["kind"]))
    from trusted_source import load_function
    return load_function(config)
