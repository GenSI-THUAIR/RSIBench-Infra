#!/usr/bin/env bash
# Install pinned vLLM-Omni (PR #5737 commit 33dc7306) and video/audio quality dependencies.
# Usage: bash open-setup.sh (runs inside an isolated container image build).
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends ffmpeg git ca-certificates
rm -rf /var/lib/apt/lists/*
mkdir -p /vllm-workspace
git clone https://github.com/vllm-project/vllm-omni.git /vllm-workspace/vllm-omni
cd /vllm-workspace/vllm-omni
git fetch origin refs/pull/5737/head
git checkout --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = 33dc7306455d676c78c0f78dfd8c6f57152cd8f0
python3 -m pip install --no-cache-dir -e . lpips==0.1.4 pytest==9.1.1
python3 -c 'from vllm import __version_tuple__ as v; from vllm_omni.version import __version_tuple__ as o; assert v[:2] == o[:2] == (0, 26), (v, o)'
python3 -c 'import lpips; lpips.LPIPS(net="alex", verbose=False)'
git diff --exit-code
git diff --cached --exit-code
