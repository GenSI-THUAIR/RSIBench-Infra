"""Run upstream bench_serving with a minimal in-memory fix for native SGLang multimodal prompt templates.

All CLI arguments are forwarded verbatim; script location is passed via HARBOR_BENCH_SERVING.
"""

from __future__ import annotations

import argparse
import ast
import os
import runpy
import sys
from pathlib import Path
from types import CodeType, ModuleType


def native_image_benchmark_code(path: Path) -> CodeType:
    """Patch native SGLang image row prompt selection in memory; fail loud if upstream structure drifts."""
    tree = ast.parse(path.read_text(), filename=str(path))
    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "create_mm_data_row"
    ]
    prompts = [
        keyword
        for function in functions
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name) and node.func.id == "DatasetRow"
        for keyword in node.keywords if keyword.arg == "prompt"
    ]
    expected = ast.parse(
        "text_prompt if use_raw_prompt else prompt_str", mode="eval"
    ).body
    if len(functions) != 1 or len(prompts) != 1 or ast.dump(prompts[0].value) != ast.dump(expected):
        raise RuntimeError(
            "Unsupported native image benchmark: expected create_mm_data_row "
            "to select raw/template prompt; review the installed script before scoring"
        )
    # Send the unexpanded chat template string so the server expands vision tokens once.
    prompts[0].value.test = ast.parse(
        "use_raw_prompt and backend != 'sglang'", mode="eval"
    ).body
    return compile(ast.fix_missing_locations(tree), str(path), "exec")


def run_native_image_benchmark(path: Path) -> None:
    """Execute the patched benchmark module in an isolated __main__ namespace."""
    code = native_image_benchmark_code(path)
    module = ModuleType("__main__")
    module.__file__ = str(path)
    module.__package__ = ""
    previous_main, previous_argv0 = sys.modules["__main__"], sys.argv[0]
    try:
        sys.modules["__main__"] = module
        sys.argv[0] = str(path)
        exec(code, module.__dict__)
    finally:
        sys.modules["__main__"] = previous_main
        sys.argv[0] = previous_argv0


def main() -> None:
    """Stub unused PD constants to avoid eager Triton initialization and dispatch bench_serving."""
    bench_serving_raw = os.environ.get("HARBOR_BENCH_SERVING")
    if not bench_serving_raw:
        raise RuntimeError(
            "HARBOR_BENCH_SERVING is unset (expected bench_serving.script_path from verifier-config.json)"
        )
    bench_serving = Path(bench_serving_raw)
    if not bench_serving.is_file():
        raise FileNotFoundError(f"bench_serving script not found: {bench_serving}")
    disaggregation_utils = ModuleType("sglang.srt.disaggregation.utils")
    disaggregation_utils.FAKE_BOOTSTRAP_HOST = "2.2.2.2"
    sys.modules[disaggregation_utils.__name__] = disaggregation_utils
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--backend", default="sglang")
    parser.add_argument("--dataset-name")
    options, _ = parser.parse_known_args()
    if options.backend == "sglang" and options.dataset_name == "image":
        run_native_image_benchmark(bench_serving)
    else:
        runpy.run_path(str(bench_serving), run_name="__main__")


if __name__ == "__main__":
    main()
