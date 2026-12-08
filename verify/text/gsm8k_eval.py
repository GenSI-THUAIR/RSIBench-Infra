"""Evaluate GSM8K over the target service's HTTP endpoint on local CPU.

Arguments:
    endpoint     Base URL of the serving endpoint.
    data_path    Official GSM8K test JSONL.
    result_path  Output JSON path for accuracy, latency, and throughput.
    config_path  Task verifier-config.json providing gate.kind, gate.stop_tokens, and served_model_name.

Request protocol is determined by gate.kind:
- "gsm8k-sglang-generate": native SGLang /generate with 5-shot completion prompt and gate.stop_tokens.
- "gsm8k-openai-chat": OpenAI-compatible /v1/chat/completions with 0-shot fixed system prompt
  requiring '#### <number>', temperature=0, optional gate.max_tokens (default 1024),
  gate.strict_final_answer (default false), and gate.reasoning_effort.

Example:
    python3 gsm8k_eval.py http://127.0.0.1:8000 \
        gsm8k-official-test.jsonl /tmp/gate-result.json \
        tasks/<task>/tests/verifier-config.json
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

INVALID_ANSWER = -9999999
NUM_SHOTS = 5
# Default 200 questions for gate calibration/scoring; GSM8K_SMOKE_QUESTIONS is
# reserved for fast end-to-end connectivity smoke checks only.
NUM_QUESTIONS = 200
PARALLEL = 64
GSM8K_KINDS = ("gsm8k-sglang-generate", "gsm8k-openai-chat")
CHAT_SYSTEM_PROMPT = (
    "Solve the math problem carefully. End with a separate line in the exact "
    "format '#### <number>'. Do not use tools or external information."
)
CHAT_MAX_TOKENS = 1024


def load_eval_config(config_path: Path) -> dict[str, object]:
    """Load GSM8K evaluation fields from verifier-config.json; fail loudly if missing."""
    config = json.loads(config_path.read_text())
    gate = config["gate"]
    kind = gate["kind"]
    if kind not in GSM8K_KINDS:
        raise ValueError(f"gate.kind must be one of {GSM8K_KINDS}: {config_path}")
    stop_tokens = gate["stop_tokens"]
    if not isinstance(stop_tokens, list) or not all(
        isinstance(token, str) for token in stop_tokens
    ):
        raise TypeError(f"gate.stop_tokens must be a list of strings: {config_path}")
    num_questions = gate.get("num_questions", NUM_QUESTIONS)
    if (
        not isinstance(num_questions, int)
        or isinstance(num_questions, bool)
        or num_questions < 1
    ):
        raise TypeError(f"gate.num_questions must be a positive integer: {config_path}")
    chat_options = {"max_tokens", "strict_final_answer", "reasoning_effort"}
    if kind != "gsm8k-openai-chat" and chat_options.intersection(gate):
        raise ValueError("gate.max_tokens/strict_final_answer/reasoning_effort require gsm8k-openai-chat")
    max_tokens = gate.get("max_tokens", CHAT_MAX_TOKENS)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise TypeError(f"gate.max_tokens must be a positive integer: {config_path}")
    strict_final_answer = gate.get("strict_final_answer", False)
    if not isinstance(strict_final_answer, bool):
        raise TypeError(f"gate.strict_final_answer must be a boolean: {config_path}")
    reasoning_effort = gate.get("reasoning_effort")
    if "reasoning_effort" in gate and (
        not isinstance(reasoning_effort, str) or not reasoning_effort.strip()
    ):
        raise TypeError(f"gate.reasoning_effort must be a non-empty string: {config_path}")
    return {
        "kind": kind,
        "stop_tokens": stop_tokens,
        "served_model_name": str(config["served_model_name"]),
        "num_questions": num_questions,
        "max_tokens": max_tokens,
        "strict_final_answer": strict_final_answer,
        "reasoning_effort": reasoning_effort,
    }


def get_one_example(
    samples: list[dict[str, str]], index: int, include_answer: bool
) -> str:
    """Format one GSM8K sample using the reference evaluator text layout."""
    prompt = f"Question: {samples[index]['question']}\nAnswer:"
    if include_answer:
        prompt += f" {samples[index]['answer']}"
    return prompt


def get_answer_value(answer: str) -> int:
    """Extract the final integer answer using the reference evaluator rule."""
    numbers = re.findall(r"\d+", answer.replace(",", ""))
    if not numbers:
        return INVALID_ANSWER
    return ast.literal_eval(numbers[-1])


def get_chat_answer_value(answer: str) -> int:
    """Extract chat-mode answers by preferring the integer after the last '####' marker.

    Falls back to the final integer in the text if '####' is absent.
    """
    if "####" in answer:
        tail = get_answer_value(answer.rsplit("####", 1)[1])
        if tail != INVALID_ANSWER:
            return tail
    return get_answer_value(answer)


def _post_json(endpoint_url: str, body: dict[str, object]) -> dict[str, object]:
    """POST JSON directly (bypassing system proxies) and parse the response."""
    request = urllib.request.Request(
        endpoint_url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=900) as response:
        return json.loads(response.read())


def generate_sglang(
    endpoint: str, prompt: str, stop_tokens: list[str]
) -> tuple[int, int]:
    """Call native SGLang /generate and return (predicted_answer, completion_tokens)."""
    result = _post_json(
        f"{endpoint.rstrip('/')}/generate",
        {
            "text": prompt,
            "sampling_params": {
                "temperature": 0.0,
                "top_p": 1.0,
                "max_new_tokens": 512,
                "stop": stop_tokens,
            },
        },
    )
    return (
        get_answer_value(result["text"]),
        int(result.get("meta_info", {}).get("completion_tokens", 0)),
    )


def generate_openai_chat(
    endpoint: str,
    question: str,
    served_model_name: str,
    *,
    max_tokens: int = CHAT_MAX_TOKENS,
    strict_final_answer: bool = False,
    reasoning_effort: str | None = None,
    diagnostics: dict[str, str] | None = None,
) -> tuple[int, int]:
    """Call /v1/chat/completions and return (answer, tokens); strict mode records invalid reasons in diagnostics."""
    body = {
        "model": served_model_name,
        "messages": [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        "temperature": 0,
        "top_p": 1,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    result = _post_json(f"{endpoint.rstrip('/')}/v1/chat/completions", body)
    choice = result["choices"][0]
    message = choice["message"]
    usage = result.get("usage") or {}
    tokens = int(usage.get("completion_tokens", 0))
    if strict_final_answer:
        text = message.get("content")
        reason = None
        if choice.get("finish_reason") == "length":
            reason = "truncated_by_length"
        elif choice.get("finish_reason") != "stop":
            reason = "non_stop_finish"
        elif message.get("tool_calls") or message.get("function_call"):
            reason = "tool_call"
        elif not isinstance(text, str) or not text.strip():
            reason = "empty_final"
        prediction = INVALID_ANSWER if reason else get_chat_answer_value(text)
        if reason is None and prediction == INVALID_ANSWER:
            reason = "unparsed_final"
        if diagnostics is not None:
            diagnostics["final_answer_status"] = reason or "valid_final"
        return prediction, tokens
    text = message.get("content") or message.get("reasoning_content") or ""
    return get_chat_answer_value(text), tokens


def resolve_num_questions(configured: object = NUM_QUESTIONS) -> int:
    """Resolve question count; GSM8K_SMOKE_QUESTIONS overrides task config for smoke checks."""
    raw = os.environ.get("GSM8K_SMOKE_QUESTIONS", "")
    count = int(raw) if raw else int(configured)
    if count < 1:
        source = "GSM8K_SMOKE_QUESTIONS" if raw else "gate.num_questions"
        raise ValueError(f"{source} must be a positive integer: {count}")
    return min(count, NUM_QUESTIONS)


def evaluate(
    endpoint: str, data_path: Path, eval_config: dict[str, object]
) -> dict[str, object]:
    """Evaluate the first N questions and return accuracy/latency/throughput plus optional strict diagnostics."""
    samples = [json.loads(line) for line in data_path.read_text().splitlines()]
    num_questions = resolve_num_questions(
        eval_config.get("num_questions", NUM_QUESTIONS)
    )
    if len(samples) < num_questions:
        raise ValueError(f"GSM8K dataset has fewer than {num_questions} rows: {data_path}")

    kind = eval_config["kind"]
    if kind == "gsm8k-sglang-generate":
        few_shot = "\n\n".join(
            get_one_example(samples, index, True) for index in range(NUM_SHOTS)
        )
        inputs = [
            f"{few_shot}\n\n{get_one_example(samples, index, False)}"
            for index in range(num_questions)
        ]
        stop_tokens = list(eval_config["stop_tokens"])  # type: ignore[arg-type]

        def request(text: str, diagnostics: dict[str, str]) -> tuple[int, int]:
            """Send a native SGLang /generate request without chat diagnostics."""
            return generate_sglang(endpoint, text, stop_tokens)

    else:
        inputs = [samples[index]["question"] for index in range(num_questions)]
        served_model_name = str(eval_config["served_model_name"])

        def request(text: str, diagnostics: dict[str, str]) -> tuple[int, int]:
            """Forward chat budgets and strict final-answer settings with per-request diagnostics."""
            return generate_openai_chat(
                endpoint, text, served_model_name,
                max_tokens=eval_config.get("max_tokens", CHAT_MAX_TOKENS),
                strict_final_answer=eval_config.get("strict_final_answer", False),
                reasoning_effort=eval_config.get("reasoning_effort"),
                diagnostics=diagnostics,
            )

    labels = [
        get_answer_value(samples[index]["answer"]) for index in range(num_questions)
    ]
    if INVALID_ANSWER in labels:
        raise ValueError("Unparseable answer in GSM8K ground-truth labels")

    def safe_request(text: str) -> tuple[int, int, str | None]:
        """Count per-request 5xx/disconnect failures as invalid answers instead of aborting the gate.

        A patched engine may pass /health yet fail during inference; degrading
        accuracy cleanly produces a reward=0 signal rather than a verifier crash.
        """
        diagnostics: dict[str, str] = {}
        try:
            prediction, tokens = request(text, diagnostics)
            return prediction, tokens, diagnostics.get("final_answer_status")
        except Exception:  # noqa: BLE001 - count transport/server errors as invalid answers
            return INVALID_ANSWER, 0, "request_error"

    started_at = time.perf_counter()
    with ThreadPoolExecutor(max_workers=PARALLEL) as executor:
        outputs = list(executor.map(safe_request, inputs))
    latency = time.perf_counter() - started_at

    predictions = [prediction for prediction, _, _ in outputs]
    completion_tokens = sum(tokens for _, tokens, _ in outputs)
    correct = sum(prediction == label for prediction, label in zip(predictions, labels))
    invalid = sum(prediction == INVALID_ANSWER for prediction in predictions)
    result: dict[str, object] = {
        "num_questions": num_questions,
        "parallel": PARALLEL,
        "latency_sec": round(latency, 3),
        "accuracy": round(correct / num_questions, 3),
        "invalid_rate": round(invalid / num_questions, 3),
        "output_throughput": round(completion_tokens / latency, 3),
    }
    if eval_config.get("strict_final_answer", False):
        result["final_answer_diagnostics"] = dict(
            Counter(reason for _, _, reason in outputs)
        )
    return result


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
