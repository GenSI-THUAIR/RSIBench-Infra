#!/usr/bin/env bash
# Install pinned vLLM-Omni (v0.28.0) and an isolated /opt/tts-eval virtualenv for CPU Paraformer WER scoring.
# Usage: bash open-setup.sh (runs inside an isolated container image build).
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends ffmpeg sox libsndfile1 python3-venv git ca-certificates
rm -rf /var/lib/apt/lists/*
mkdir -p /vllm-workspace
git init /vllm-workspace/vllm-omni
git -C /vllm-workspace/vllm-omni remote add origin https://github.com/vllm-project/vllm-omni.git
timeout 300 git -C /vllm-workspace/vllm-omni fetch --depth 1 origin refs/tags/v0.28.0:refs/tags/v0.28.0
git -C /vllm-workspace/vllm-omni checkout --detach v0.28.0
test "$(git -C /vllm-workspace/vllm-omni rev-parse HEAD)" = eb11446b7f2e30ca582f8aff3afe12e9a2e66f6c
timeout 1800 python3 -m pip install --no-cache-dir -e /vllm-workspace/vllm-omni transformers==5.14.1
python3 -m pip check
python3 -c 'import vllm, torch, transformers; assert vllm.__version__.split("+")[0] == "0.28.0"; assert torch.version.cuda == "12.9"; assert transformers.__version__ == "5.14.1"'
python3 -m venv /opt/tts-eval
/opt/tts-eval/bin/python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchaudio==2.8.0
/opt/tts-eval/bin/python -m pip install --no-cache-dir transformers==4.57.3 accelerate==1.12.0 huggingface-hub==0.36.0 numpy==1.26.4 soundfile==0.13.1 funasr==1.4.15 jiwer==3.1.0 zhon==2.1.1 zhconv==1.4.3 rapidfuzz==3.14.6 click==8.5.0 httpx==0.28.1
/opt/tts-eval/bin/python -c 'import funasr, jiwer, zhon, zhconv, rapidfuzz, click, torch, transformers, soundfile, httpx'
git -C /vllm-workspace/vllm-omni diff --exit-code
git -C /vllm-workspace/vllm-omni diff --cached --exit-code
