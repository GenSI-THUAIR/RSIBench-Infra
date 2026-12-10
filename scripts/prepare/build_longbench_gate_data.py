#!/usr/bin/env python3
"""Freeze context-tiered accuracy-gate subsets from official LongBench v2 data.json.

Arguments:
    data_json   Official THUDM/LongBench-v2 data.json (503 questions)
    out_dir     Output directory for one JSONL per tier and one index JSON

Tiering rules (renders prompts using the exact 0-shot template in
verify/text/longbench_eval.py and takes the max token count across three
reference tokenizers -- Qwen3.8-27B, GLM-5.2, and LLaDA2.1):

    Tier   Prompt cap (tokens)          Target serving context
    24k    24576 x 0.75 = 18432         LLaDA2.1-mini (max_input 24576)
    64k    65536 x 0.75 = 49152         64k-context tasks
    128k   131072 x 0.75 = 98304        128k-133k context tasks
    256k   262144 x 0.75 = 196608       256k+ context tasks

Each tier takes the longest 100 questions that fit (or all 36 for the 24k
tier), leaving 25% headroom for tokenizer differences and output budgets.
Selected items are shuffled with seed 42 so prefix slices for smoke checks
have representative lengths.

Example:
    .venv/bin/python scripts/prepare/build_longbench_gate_data.py \
        /tmp/longbench-v2/data.json /tmp/longbench-v2/out
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from verify.resources import payload_dir
sys.path.insert(0, str(payload_dir()))
import longbench_eval

VERSION = "v1"
SEED = 42
PER_TIER = 100
PROMPT_RATIO = 0.75
TIERS = {"24k": 24576, "64k": 65536, "128k": 131072, "256k": 262144}
MODEL_ROOT = "/mnt/models"
TOKENIZERS = {
    "qwen3p8": f"{MODEL_ROOT}/qwen3p8_27b_fp8/tokenizer.json",
    "glm52": f"{MODEL_ROOT}/glm52_ascend/tokenizer.json",
    "llada21": f"{MODEL_ROOT}/llada21_16b_bf16/tokenizer.json",
}
_tokenizers: dict[str, object] = {}


def to_sample(item: dict[str, object]) -> dict[str, object]:
    """Convert one official data.json entry into a gate JSONL sample."""
    return {
        "_id": item["_id"],
        "domain": item["domain"],
        "sub_domain": item["sub_domain"],
        "difficulty": item["difficulty"],
        "length": item["length"],
        "question": item["question"],
        "choices": {key: item[f"choice_{key}"] for key in "ABCD"},
        "answer": item["answer"],
        "context": item["context"],
    }


def count_tokens(args: tuple[str, str]) -> int:
    """Count prompt tokens with a named tokenizer cached per worker process."""
    name, prompt = args
    from tokenizers import Tokenizer

    if name not in _tokenizers:
        _tokenizers[name] = Tokenizer.from_file(TOKENIZERS[name])
    return len(_tokenizers[name].encode(prompt, add_special_tokens=False).ids)  # type: ignore[attr-defined]


def prompt_tokens_max(samples: list[dict[str, object]]) -> list[int]:
    """Render every question and return the maximum token count across tokenizers."""
    prompts = [longbench_eval.format_prompt(sample) for sample in samples]
    result = [0] * len(prompts)
    with ProcessPoolExecutor(max_workers=12) as pool:
        for name in TOKENIZERS:
            counts = pool.map(count_tokens, [(name, p) for p in prompts], chunksize=4)
            result = [max(a, b) for a, b in zip(result, counts)]
            print(f"tokenized with {name}", flush=True)
    return result


def select_tier(samples: list[dict[str, object]], cap: int) -> list[dict[str, object]]:
    """Select up to PER_TIER longest samples fitting within cap, shuffled by SEED."""
    fit = [s for s in samples if int(s["prompt_tokens_max"]) <= cap]
    fit.sort(key=lambda s: (-int(s["prompt_tokens_max"]), str(s["_id"])))
    chosen = fit[:PER_TIER]
    random.Random(SEED).shuffle(chosen)
    return [dict(sample, index=i) for i, sample in enumerate(chosen)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("data_json", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    data = json.loads(args.data_json.read_text())
    if len(data) != 503:
        raise ValueError(f"Official LongBench v2 must contain 503 questions, got {len(data)}")
    samples = [to_sample(item) for item in data]
    for sample, tokens in zip(samples, prompt_tokens_max(samples)):
        sample["prompt_tokens_max"] = tokens
    args.out_dir.mkdir(parents=True, exist_ok=True)
    index: dict[str, object] = {
        "version": VERSION,
        "source_sha256": hashlib.sha256(args.data_json.read_bytes()).hexdigest(),
        "seed": SEED,
        "per_tier": PER_TIER,
        "prompt_ratio": PROMPT_RATIO,
        "tokenizers": TOKENIZERS,
        "tiers": {},
    }
    for tier, context in TIERS.items():
        cap = int(context * PROMPT_RATIO)
        chosen = select_tier(samples, cap)
        if not chosen:
            raise ValueError(f"No question fits the {tier} prompt cap of {cap} tokens")
        path = args.out_dir / f"longbench_v2-gate-{tier}-{VERSION}.jsonl"
        body = "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in chosen)
        path.write_text(body)
        tokens = [int(s["prompt_tokens_max"]) for s in chosen]
        index["tiers"][tier] = {  # type: ignore[index]
            "file": path.name,
            "context": context,
            "prompt_cap": cap,
            "num_questions": len(chosen),
            "prompt_tokens_min": min(tokens),
            "prompt_tokens_max": max(tokens),
            "prompt_tokens_sum": sum(tokens),
            "sha256": hashlib.sha256(body.encode()).hexdigest(),
            "bytes": len(body.encode()),
            "ids": [s["_id"] for s in chosen],
        }
        print(f"{tier}: cap={cap} n={len(chosen)} tokens[{min(tokens)}..{max(tokens)}] sum={sum(tokens)}")
    (args.out_dir / f"longbench_v2-gate-index-{VERSION}.json").write_text(
        json.dumps(index, indent=1, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
