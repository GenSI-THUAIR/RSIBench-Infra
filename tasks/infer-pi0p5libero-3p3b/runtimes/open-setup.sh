#!/usr/bin/env bash
# Verify SGLang v0.5.16 diffusion editable installation and apply the IPv6 wildcard loopback fix.
# Usage: bash open-setup.sh (runs inside an isolated container image build).
set -euo pipefail
cd /sgl-workspace/sglang
python3 -c 'import sglang; v = sglang.__version__; assert v.startswith("0.5.16"), v; assert sglang.__file__.startswith("/sgl-workspace/sglang/"), sglang.__file__'
python3 -c 'import sglang.multimodal_gen'
python3 - <<'PY'
from pathlib import Path
root = Path("/sgl-workspace/sglang")
edits = [
    (root / "python/sglang/multimodal_gen/runtime/launch_server.py", 'host = server_args.host or "127.0.0.1"', 'host = server_args.host\n    if not host or host in ("::", "0.0.0.0"):\n        host = "127.0.0.1"'),
    (root / "python/sglang/multimodal_gen/runtime/server_args/server_args.py", 'scheduler_host = self.host\n        if scheduler_host is None or scheduler_host == "localhost":\n            scheduler_host = "127.0.0.1"', 'scheduler_host = self.host\n        if scheduler_host in (None, "localhost", "::", "0.0.0.0"):\n            scheduler_host = "127.0.0.1"'),
]
for path, old, new in edits:
    text = path.read_text()
    if new in text: continue
    assert text.count(old) == 1, f"Expected unique anchor in {path}"
    path.write_text(text.replace(old, new))
PY
