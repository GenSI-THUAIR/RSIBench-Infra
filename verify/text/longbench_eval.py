"""Evaluate frozen LongBench v2 subsets over an OpenAI-compatible /v1/chat/completions endpoint.

Args: endpoint URL, frozen JSONL subset path, result JSON path, and verifier-config.json.
Uses the official 0-shot prompt template with deterministic temperature=0 sampling.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LONGBENCH_KINDS = ("longbench-v2-openai-chat",)
DEFAULT_PARALLEL = 4
# Default output budget accommodating reasoning models; tasks override via gate.max_tokens.
DEFAULT_MAX_TOKENS = 4096
REQUEST_ATTEMPTS = 3
REQUEST_TIMEOUT_SEC = 3600
# Retain only bounded tail snippets for invalid-response diagnostics.
INVALID_SAMPLE_CHARS = 200
INVALID_SAMPLES_KEPT = 5
CHOICES = ("A", "B", "C", "D")
# Official THUDM/LongBench-v2 0-shot prompt template.
PROMPT_TEMPLATE = """\
Please read the following text and answer the question below.

<text>
$DOC$
</text>

What is the correct answer to this question: $Q$
Choices:
(A) $C_A$
(B) $C_B$
(C) $C_C$
(D) $C_D$

Format your response as follows: "The correct answer is (insert answer here)"."""

# Official answer regexes plus boxed/standalone-letter fallbacks (last match wins).
ANSWER_PATTERNS = [
    re.compile(r"The correct answer is \(([A-D])\)"),
    re.compile(r"The correct answer is ([A-D])"),
    re.compile(r"\\boxed\{\(?([A-D])\)?\}"),
    re.compile(r"(?m)^\s*\(?([A-D])\)?\s*$"),
]


def load_eval_config(config_path: Path) -> dict[str, object]:
    """Load LongBench v2 evaluation settings from verifier-config.json; fail fast on missing fields."""
    config = json.loads(config_path.read_text())
    gate = config["gate"]
    kind = gate["kind"]
    if kind not in LONGBENCH_KINDS:
        raise ValueError(f"gate.kind must be one of {LONGBENCH_KINDS}: {config_path}")
    num_questions = gate.get("num_questions")
    if num_questions is not None and (
        not isinstance(num_questions, int)
        or isinstance(num_questions, bool)
        or num_questions < 1
    ):
        raise TypeError(f"gate.num_questions must be a positive integer: {config_path}")
    parallel = gate.get("max_concurrency", DEFAULT_PARALLEL)
    if not isinstance(parallel, int) or isinstance(parallel, bool) or parallel < 1:
        raise TypeError(f"gate.max_concurrency must be a positive integer: {config_path}")
    reasoning_effort = gate.get("reasoning_effort")
    if reasoning_effort is not None and (
        not isinstance(reasoning_effort, str) or not reasoning_effort
    ):
        raise TypeError(f"gate.reasoning_effort must be a nonempty string: {config_path}")
    return {
        "kind": kind,
        "served_model_name": str(config["served_model_name"]),
        "max_tokens": cast_int(gate.get("max_tokens", DEFAULT_MAX_TOKENS)),
        "num_questions": num_questions,
        "parallel": parallel,
        "reasoning_effort": reasoning_effort,
    }


def cast_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"max_tokens must be a positive integer: {value!r}")
    return value


def cast_choices(sample: dict[str, object]) -> dict[str, str]:
    choices = sample["choices"]
    if not isinstance(choices, dict) or sorted(choices) != list(CHOICES):
        raise ValueError(f"Sample choices must contain A-D: {sample.get('_id')}")
    return {key: str(value) for key, value in choices.items()}


def format_prompt(sample: dict[str, object]) -> str:
    """Render the official 0-shot prompt template for one sample."""
    choices = cast_choices(sample)
    return (
        PROMPT_TEMPLATE.replace("$DOC$", str(sample["context"]).strip())
        .replace("$Q$", str(sample["question"]).strip())
        .replace("$C_A$", choices["A"].strip())
        .replace("$C_B$", choices["B"].strip())
        .replace("$C_C$", choices["C"].strip())
        .replace("$C_D$", choices["D"].strip())
    )


def extract_answer(text: str) -> str | None:
    """Strip thinking blocks and markdown emphasis, then extract the answer letter."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    text = text.replace("*", "")
    for pattern in ANSWER_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            return matches[-1].upper()
    return None


def _post_json(endpoint_url: str, body: dict[str, object]) -> dict[str, object]:
    """POST JSON directly without proxy and parse the response."""
    request = urllib.request.Request(
        endpoint_url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=REQUEST_TIMEOUT_SEC) as response:
        return json.loads(response.read())


def generate_openai_chat(
    endpoint: str,
    prompt: str,
    served_model_name: str,
    max_tokens: int,
    reasoning_effort: str | None = None,
) -> tuple[str | None, int, bool, str | None]:
    """Query /v1/chat/completions and return (answer, completion_tokens, truncated, invalid_reason)."""
    body: dict[str, object] = {
        "model": served_model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    last_error = "unknown"
    for attempt in range(REQUEST_ATTEMPTS):
        try:
            result = _post_json(f"{endpoint.rstrip('/')}/v1/chat/completions", body)
            choice = result["choices"][0]
            message = choice["message"]
            text = message.get("content") or ""
            reasoning = (
                message.get("reasoning_content") or message.get("reasoning") or ""
            )
            answer = extract_answer(text) or extract_answer(reasoning)
            usage = result.get("usage") or {}
            finish = choice.get("finish_reason")
            reason = None
            if answer is None:
                head = (text or reasoning)[-INVALID_SAMPLE_CHARS:].replace("\n", " ")
                reason = f"no_answer(finish={finish}): {head}"
            return answer, int(usage.get("completion_tokens", 0)), finish == "length", reason
        except Exception as error:  # noqa: BLE001
            last_error = f"{type(error).__name__}: {str(error)[:INVALID_SAMPLE_CHARS]}"
            time.sleep(5 * (attempt + 1))
    return None, 0, False, f"request_error: {last_error}"


def evaluate(
    endpoint: str, data_path: Path, eval_config: dict[str, object]
) -> dict[str, object]:
    """Concurrently evaluate LongBench v2 samples and return accuracy, invalid/truncated rates, and throughput."""
    # Split strictly on LF so Unicode line separators (U+2028/U+2029) inside contexts do not split JSONL rows.
    samples = [json.loads(line) for line in data_path.read_text().split("\n") if line]
    if not samples:
        raise ValueError(f"LongBench v2 dataset is empty: {data_path}")
    num_questions = eval_config.get("num_questions")
    if num_questions is None:
        num_questions = len(samples)
    num_questions = int(num_questions)
    if not 1 <= num_questions <= len(samples):
        raise ValueError(f"num_questions must be in 1..{len(samples)}: {num_questions}")
    samples = samples[:num_questions]
    served_model_name = str(eval_config["served_model_name"])
    max_tokens = cast_int(eval_config.get("max_tokens", DEFAULT_MAX_TOKENS))
    parallel = int(eval_config.get("parallel", DEFAULT_PARALLEL))
    reasoning_effort = eval_config.get("reasoning_effort")
    inputs = [format_prompt(sample) for sample in samples]
    labels = [str(sample["answer"]) for sample in samples]
    for label in labels:
        if label not in CHOICES:
            raise ValueError(f"Sample answer must be A-D: {label!r}")

    def request(prompt: str) -> tuple[str | None, int, bool, str | None]:
        return generate_openai_chat(
            endpoint,
            prompt,
            served_model_name,
            max_tokens,
            None if reasoning_effort is None else str(reasoning_effort),
        )

    started_at = time.perf_counter()
    with ThreadPoolExecutor(max_workers=parallel) as executor:
        outputs = list(executor.map(request, inputs))
    latency = time.perf_counter() - started_at

    predictions = [prediction for prediction, _, _, _ in outputs]
    completion_tokens = sum(tokens for _, tokens, _, _ in outputs)
    correct = sum(prediction == label for prediction, label in zip(predictions, labels))
    invalid = sum(prediction is None for prediction in predictions)
    truncated = sum(flag for _, _, flag, _ in outputs)
    reasons = [reason for _, _, _, reason in outputs if reason is not None]
    invalid_reasons: dict[str, int] = {}
    for reason in reasons:
        key = reason.split(":", 1)[0].split("(", 1)[0]
        invalid_reasons[key] = invalid_reasons.get(key, 0) + 1
    by_length: dict[str, list[int]] = {}
    for sample, prediction, label in zip(samples, predictions, labels):
        bucket = by_length.setdefault(str(sample.get("length", "unknown")), [0, 0])
        bucket[0] += int(prediction == label)
        bucket[1] += 1
    return {
        "num_questions": num_questions,
        "parallel": parallel,
        "max_tokens": max_tokens,
        "latency_sec": round(latency, 3),
        "accuracy": round(correct / num_questions, 3),
        "invalid_rate": round(invalid / num_questions, 3),
        "truncated_rate": round(truncated / num_questions, 3),
        "output_throughput": round(completion_tokens / latency, 3),
        "accuracy_by_length": {
            key: round(hit / total, 3) for key, (hit, total) in sorted(by_length.items())
        },
        # Categorize invalid responses (request_error vs no_answer) and retain bounded diagnostic samples.
        "invalid_reasons": dict(sorted(invalid_reasons.items())),
        "invalid_samples": reasons[:INVALID_SAMPLES_KEPT],
    }


def main() -> None:
    """Parse CLI arguments, run evaluation, and write the result JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument("endpoint")
    parser.add_argument("data_path", type=Path)
    parser.add_argument("result_path", type=Path)
    parser.add_argument("config_path", type=Path)
    args = parser.parse_args()

    result = evaluate(args.endpoint, args.data_path, load_eval_config(args.config_path))
    args.result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
