"""Evaluate GPQA Diamond over the target service's HTTP endpoint for accuracy gating.

Arguments:
    endpoint     Base URL of the serving endpoint.
    data_path    Frozen GPQA Diamond JSONL (198 questions with deterministic shuffled options).
    result_path  Output JSON path for accuracy, latency, and throughput metrics.
    config_path  Task verifier-config.json providing gate.kind and served_model_name.

Protocol (gate.kind = "gpqa-diamond-openai-chat"): OpenAI-compatible
/v1/chat/completions with the simple-evals single-user-message template,
temperature=0, and "Answer: $LETTER" extraction (falling back to boxed or
trailing option letter after stripping thinking text).

Example:
    python3 gpqa_eval.py http://127.0.0.1:8000 \
        gpqa_diamond.jsonl /tmp/gate-result.json \
        tasks/<task>/tests/verifier-config.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NUM_QUESTIONS = 198
PARALLEL = 64
GPQA_KINDS = ("gpqa-diamond-openai-chat",)
# Default output budget matches model-card recommendations (16384 tokens) so
# long chain-of-thought completions are not truncated before 'Answer: X'.
# Tasks may override via gate.max_tokens.
DEFAULT_MAX_TOKENS = 16384
REQUEST_ATTEMPTS = 3
REQUEST_TIMEOUT_SEC = 1800
PROMPT_TEMPLATE = """\
Answer the following multiple choice question. The last line of your response \
should be of the following format: 'Answer: $LETTER' (without quotes) where \
LETTER is one of ABCD. Think step by step before answering.

{question}

A) {a}
B) {b}
C) {c}
D) {d}"""

# Match order: standard "Answer: X" -> boxed{X} -> trailing standalone letter (last match wins).
ANSWER_PATTERNS = [
    re.compile(r"(?i)answer[ \t]*:\s*\$?\(?([ABCD])\)?"),
    re.compile(r"\\boxed\{\(?([ABCD])\)?\}"),
    re.compile(r"(?m)^\s*\(?([ABCD])\)?\s*$"),
]


def load_eval_config(config_path: Path) -> dict[str, object]:
    """Load GPQA evaluation fields from verifier-config.json; fail loudly if missing."""
    config = json.loads(config_path.read_text())
    kind = config["gate"]["kind"]
    if kind not in GPQA_KINDS:
        raise ValueError(f"gate.kind must be one of {GPQA_KINDS}: {config_path}")
    num_questions = config["gate"].get("num_questions", NUM_QUESTIONS)
    if (
        not isinstance(num_questions, int)
        or isinstance(num_questions, bool)
        or not 1 <= num_questions <= NUM_QUESTIONS
    ):
        raise TypeError(
            f"gate.num_questions must be an integer in 1..{NUM_QUESTIONS}: {config_path}"
        )
    return {
        "kind": kind,
        "served_model_name": str(config["served_model_name"]),
        "max_tokens": int(config["gate"].get("max_tokens", DEFAULT_MAX_TOKENS)),
        "num_questions": num_questions,
    }


def format_prompt(sample: dict[str, object]) -> str:
    """Render question and options using the simple-evals single-user-message format."""
    options = cast_options(sample)
    return PROMPT_TEMPLATE.format(
        question=sample["question"],
        a=options["A"],
        b=options["B"],
        c=options["C"],
        d=options["D"],
    )


def cast_options(sample: dict[str, object]) -> dict[str, str]:
    options = sample["options"]
    if not isinstance(options, dict) or sorted(options) != ["A", "B", "C", "D"]:
        raise ValueError(f"Sample options must contain keys A-D: {sample.get('index')}")
    return {key: str(value) for key, value in options.items()}


def cast_int(value: object) -> int:
    if not isinstance(value, (int, float)) or int(value) <= 0:
        raise ValueError(f"max_tokens must be a positive integer: {value!r}")
    return int(value)


def extract_answer(text: str) -> str | None:
    """Extract the final answer letter per simple-evals rules after stripping thinking blocks."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    for pattern in ANSWER_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            return matches[-1].upper()
    return None


def _post_json(endpoint_url: str, body: dict[str, object]) -> dict[str, object]:
    """POST JSON directly (bypassing system proxies) and parse the response."""
    request = urllib.request.Request(
        endpoint_url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=REQUEST_TIMEOUT_SEC) as response:
        return json.loads(response.read())


def generate_openai_chat(
    endpoint: str, prompt: str, served_model_name: str, max_tokens: int
) -> tuple[str | None, int]:
    """Call /v1/chat/completions and return (predicted_letter, completion_tokens).

    Retries transient transport failures; exhausted retries count as invalid answers.
    """
    # Omit top_p/top_k per official sampling recommendations.
    body = {
        "model": served_model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    last_error: Exception | None = None
    for attempt in range(REQUEST_ATTEMPTS):
        try:
            result = _post_json(f"{endpoint.rstrip('/')}/v1/chat/completions", body)
            message = result["choices"][0]["message"]
            text = message.get("content") or ""
            reasoning = (
                message.get("reasoning_content") or message.get("reasoning") or ""
            )
            answer = extract_answer(text) or extract_answer(reasoning)
            usage = result.get("usage") or {}
            return answer, int(usage.get("completion_tokens", 0))
        except Exception as error:  # noqa: BLE001 - retry transient transport/request errors
            last_error = error
            time.sleep(5 * (attempt + 1))
    del last_error
    return None, 0


def evaluate(
    endpoint: str, data_path: Path, eval_config: dict[str, object]
) -> dict[str, float | int]:
    """Concurrently evaluate the first N questions (default 198) and return accuracy/latency/throughput."""
    samples = [json.loads(line) for line in data_path.read_text().splitlines()]
    if len(samples) != NUM_QUESTIONS:
        raise ValueError(f"GPQA Diamond dataset must contain exactly {NUM_QUESTIONS} rows: {data_path}")
    num_questions = int(eval_config.get("num_questions", NUM_QUESTIONS))
    if not 1 <= num_questions <= NUM_QUESTIONS:
        raise ValueError(f"num_questions must be in 1..{NUM_QUESTIONS}: {num_questions}")
    samples = samples[:num_questions]
    served_model_name = str(eval_config["served_model_name"])
    max_tokens = int(cast_int(eval_config.get("max_tokens", DEFAULT_MAX_TOKENS)))
    inputs = [format_prompt(sample) for sample in samples]
    labels = [str(sample["answer"]) for sample in samples]

    def request(prompt: str) -> tuple[str | None, int]:
        return generate_openai_chat(endpoint, prompt, served_model_name, max_tokens)

    started_at = time.perf_counter()
    with ThreadPoolExecutor(max_workers=PARALLEL) as executor:
        outputs = list(executor.map(request, inputs))
    latency = time.perf_counter() - started_at

    predictions = [prediction for prediction, _ in outputs]
    completion_tokens = sum(tokens for _, tokens in outputs)
    correct = sum(prediction == label for prediction, label in zip(predictions, labels))
    invalid = sum(prediction is None for prediction in predictions)
    return {
        "num_questions": num_questions,
        "parallel": PARALLEL,
        "latency_sec": round(latency, 3),
        "accuracy": round(correct / num_questions, 3),
        "invalid_rate": round(invalid / num_questions, 3),
        "output_throughput": round(completion_tokens / latency, 3),
    }


def main() -> None:
    """Parse positional CLI arguments, run evaluation, and write the JSON result."""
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
