"""Evaluate MMMU multiple-choice vision questions over an OpenAI-compatible /v1/chat/completions endpoint.

Args: endpoint URL, self-contained JSONL dataset (base64 images), result JSON path, verifier-config.json.
Uses deterministic temperature=0 sampling and extracts 'Answer: $LETTER' (falling back to boxed or bare letter).
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PARALLEL = 16
MAX_TOKENS = 8192
LETTERS = "ABCDEFGHIJ"
# Extraction order: 'Answer: X' -> \boxed{X} -> trailing standalone letter (last match wins).
ANSWER_PATTERNS = [
    re.compile(r"(?i)answer[ \t]*:?\s*\$?\(?([A-J])\)?(?![a-z])"),
    re.compile(r"\\boxed\{\(?([A-J])\)?\}"),
    re.compile(r"(?m)^\s*\(?([A-J])\)?\s*$"),
]
PROMPT_SUFFIX = (
    "\n\nAnswer the multiple choice question. The last line of your response "
    "must be of the following format: 'Answer: $LETTER' (without quotes) "
    "where $LETTER is the letter of the correct option."
)


def extract_answer(text: str) -> str | None:
    """Extract the multiple-choice answer letter using the shared MCQ rules."""
    for pattern in ANSWER_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            return matches[-1].upper()
    return None


def build_messages(sample: dict[str, object]) -> list[dict[str, object]]:
    """Build an OpenAI multimodal chat message list for one MMMU sample."""
    lines = [str(sample["question"]), ""]
    for index, option in enumerate(sample["options"]):  # type: ignore[arg-type]
        lines.append(f"{LETTERS[index]}) {option}")
    content: list[dict[str, object]] = [
        {
            "type": "image_url",
            "image_url": {"url": f"data:{image['mime']};base64,{image['b64']}"},
        }
        for image in sample["images"]  # type: ignore[union-attr]
    ]
    content.append({"type": "text", "text": "\n".join(lines) + PROMPT_SUFFIX})
    return [{"role": "user", "content": content}]


def ask(endpoint: str, served_model_name: str, sample: dict[str, object]) -> tuple[bool, bool, bool, int]:
    """Send one MMMU question and return (is_correct, is_invalid, is_truncated, completion_tokens)."""
    body = {
        "model": served_model_name,
        "messages": build_messages(sample),
        "temperature": 0,
        "top_p": 1,
        "max_tokens": MAX_TOKENS,
        "stream": False,
    }
    request = urllib.request.Request(
        f"{endpoint.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=900) as response:
        result = json.loads(response.read())
    choice = result["choices"][0]
    message = choice["message"]
    text = message.get("content") or message.get("reasoning_content") or ""
    predicted = extract_answer(text)
    usage = result.get("usage") or {}
    return (
        predicted == sample["answer"],
        predicted is None,
        choice.get("finish_reason") == "length",
        int(usage.get("completion_tokens", 0)),
    )


def evaluate(
    endpoint: str, data_path: Path, eval_config: dict[str, object]
) -> dict[str, float | int]:
    """Concurrently evaluate MMMU samples (all by default, or first num_questions for smoke runs)."""
    samples = [json.loads(line) for line in data_path.read_text().splitlines()]
    num_questions = eval_config.get("num_questions")
    if num_questions is not None:
        samples = samples[: int(num_questions)]
    if not samples:
        raise ValueError(f"MMMU dataset is empty: {data_path}")
    served_model_name = str(eval_config["served_model_name"])

    started_at = time.perf_counter()
    with ThreadPoolExecutor(max_workers=PARALLEL) as executor:
        outputs = list(
            executor.map(
                lambda sample: ask(endpoint, served_model_name, sample), samples
            )
        )
    latency = time.perf_counter() - started_at

    correct = sum(is_correct for is_correct, _, _, _ in outputs)
    invalid = sum(unparsed for _, unparsed, _, _ in outputs)
    truncated = sum(is_truncated for _, _, is_truncated, _ in outputs)
    completion_tokens = sum(tokens for _, _, _, tokens in outputs)
    return {
        "num_questions": len(samples),
        "parallel": PARALLEL,
        "latency_sec": round(latency, 3),
        "accuracy": round(correct / len(samples), 4),
        "invalid_rate": round(invalid / len(samples), 4),
        "truncated_rate": round(truncated / len(samples), 4),
        "output_throughput": round(completion_tokens / latency, 3),
    }


def main() -> None:
    """Parse CLI arguments, run evaluation, and write the summary JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument("endpoint")
    parser.add_argument("data_path", type=Path)
    parser.add_argument("result_path", type=Path)
    parser.add_argument("config_path", type=Path)
    args = parser.parse_args()

    config = json.loads(args.config_path.read_text())
    result = evaluate(
        args.endpoint,
        args.data_path,
        {
            "served_model_name": str(config["served_model_name"]),
            "num_questions": config["gate"].get("num_questions"),
        },
    )
    args.result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
