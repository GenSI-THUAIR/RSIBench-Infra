#!/usr/bin/env bash
# In-image installation steps, run by the shared image builder; takes no arguments.
set -euo pipefail
cd /sgl-workspace/sglang && if [ ! -d .git ]; then git init -q -b main && git config user.email image-baseline@example.invalid && git config user.name image-baseline && git add -A && git commit -qm "image baseline"; fi && git config --system --add safe.directory "*"
