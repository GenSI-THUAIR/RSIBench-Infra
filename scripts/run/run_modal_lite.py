#!/usr/bin/env python3
"""Launch the five RSIBench-Infra (Lite) tasks on Modal using standard Modal credentials (defaults to Oracle smoke).

Args: --mode smoke|score|calibrate|cpu; --local-mode restricts to one H200 total; arguments after -- forward to Harbor.
Examples:
  python3 scripts/run/run_modal_lite.py -- --print-config
  python3 scripts/run/run_modal_lite.py
  python3 scripts/run/run_modal_lite.py --mode score -- --path tasks/infer-qwen3vl-32b
Smoke mode does not emit formal scores; formal scoring enforces all quality gates and baseline checks.
"""
import argparse
from datetime import datetime
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('smoke', 'score', 'calibrate', 'cpu'), default='smoke')
    parser.add_argument('--local-mode', action='store_true',
                        help='CPU Agent/Benchmark, one H200 Serve, serial trials')
    parser.add_argument('harbor_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env.setdefault('RUN_TASK_JOB_NAME', f'modal-lite-{args.mode}-{datetime.now():%Y%m%d-%H%M%S-%f}')
    suffix = '' if args.mode == 'score' else f'-{args.mode}'
    forwarded = args.harbor_args[1:] if args.harbor_args[:1] == ['--'] else args.harbor_args
    command = ['bash', 'scripts/run/run_task.sh', '--config', f'configs/harbor-modal{suffix}.yaml',
               '--verifier', 'verify.inference.runtime_infer_verifier:RuntimeInferVerifier',
               *(['--local-mode'] if args.local_mode else []), *forwarded]
    os.chdir(root)
    os.execvpe(command[0], command, env)


if __name__ == '__main__':
    main()
