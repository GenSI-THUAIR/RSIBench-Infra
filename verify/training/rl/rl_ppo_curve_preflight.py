"""Verify full curve/5 assets on the clean CPU driver and return a compact manifest to the host.

Args: config.json, output_path. Example: python rl_ppo_curve_preflight.py config.json preflight.json
Creates no model and emits no reward; large frozen files remain on mounted storage.
"""
import json
from pathlib import Path
import sys
from rl_ppo_curve_protocol import read_json
import rl_ppo_curve_protocol
import rl_ppo_kl_curve_protocol

if __name__ == '__main__':
    config_path, output_path = map(Path, sys.argv[1:])
    config = read_json(config_path)
    protocols = {p.PROTOCOL: p for p in (rl_ppo_curve_protocol, rl_ppo_kl_curve_protocol)}
    output_path.write_text(json.dumps(protocols[config['gate_policy']['version']].build_preflight(config), indent=2, allow_nan=False)+'\n')
