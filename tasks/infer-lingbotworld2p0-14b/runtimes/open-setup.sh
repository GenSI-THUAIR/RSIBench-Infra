#!/usr/bin/env bash
# Verify SGLang v0.5.19 realtime diffusion dependencies and apply the IPv6 wildcard loopback fix.
# Usage: bash open-setup.sh (runs inside an isolated container image build).
set -euo pipefail
cd /sgl-workspace/sglang
python3 -c 'import sglang; v = sglang.__version__; assert v.startswith("0.5.19"), v; assert sglang.__file__.startswith("/sgl-workspace/sglang/"), sglang.__file__'
python3 -c 'import msgspec.msgpack, websockets.sync.client, numpy, PIL.Image; import sglang.multimodal_gen.runtime.entrypoints.openai.realtime.realtime_video_api; from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.adapters.lingbot_world_realtime_adapter import LingBotWorldRealtimeAdapter; from sglang.multimodal_gen.configs.pipeline_configs.lingbot_world import LingBotWorldV2CausalDMDConfig'
python3 - <<'PY'
from pathlib import Path
path = Path("/sgl-workspace/sglang/python/sglang/multimodal_gen/runtime/server_args/server_args.py")
old = 'scheduler_host = self.host\n        if scheduler_host is None or scheduler_host == "localhost":\n            scheduler_host = "127.0.0.1"'
new = 'scheduler_host = self.host\n        if scheduler_host in (None, "localhost", "::", "0.0.0.0"):\n            scheduler_host = "127.0.0.1"'
text = path.read_text()
if new not in text:
    assert text.count(old) == 1, f"Expected unique anchor in {path}"
    path.write_text(text.replace(old, new))
PY
