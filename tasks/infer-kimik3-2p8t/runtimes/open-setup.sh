#!/usr/bin/env bash
# Install flash-linear-attention required by Kimi-K3 KDA layers on top of the pinned SGLang K3 image.
# Usage: bash open-setup.sh (runs inside an isolated container image build).
set -euo pipefail
python3 -m pip install --no-cache-dir flash-linear-attention==0.5.2
python3 -c 'import fla, sglang; assert sglang.__file__.startswith("/sgl-workspace/sglang/"), sglang.__file__'
