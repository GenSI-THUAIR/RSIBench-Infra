#!/usr/bin/env bash
# Ignore bytecode inside the site-packages tensorrt_llm git baseline tree and verify runtime imports.
# Usage: bash open-setup.sh (runs inside an isolated container image build).
set -euo pipefail
REPO=/usr/local/lib/python3.12/dist-packages/tensorrt_llm
printf '__pycache__/\n*.pyc\n' > "$REPO/.gitignore"
cd /tmp
unset PYTHONPATH
python3 -P -c 'import tensorrt_llm, grpc._channel, google.protobuf.runtime_version'
