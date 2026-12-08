#!/usr/bin/env python3
"""Optional standalone GRM compliance grader executed inside the isolated /opt/rsibench-grm venv.

Arguments: --tests-dir, --layer-path, --metadata-path, --output-dir, --failed (optional flag).
Outputs: writes /logs/verifier/grm-result.json with numeric grm_* metrics and gate status.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests-dir", type=Path, required=True)
    parser.add_argument("--layer-path", type=Path, required=True)
    parser.add_argument("--metadata-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path)
    parser.add_argument("--failed", action="store_true")
    args = parser.parse_args()

    # Import bundled verify.grading.grm cleanly from /tests
    sys.path.insert(0, str(args.tests_dir.resolve()))
    from verify.grading import grm

    result = asyncio.run(
        grm.grade_best_effort(
            args.layer_path,
            args.metadata_path,
            args.trajectory if args.trajectory and args.trajectory.is_file() else None,
            failed=args.failed,
            output_dir=args.output_dir,
        )
    )
    (args.output_dir / "grm-result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
