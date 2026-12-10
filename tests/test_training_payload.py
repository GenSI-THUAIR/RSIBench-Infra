"""Run training CLI payloads outside the host repository to prevent clean-driver import regressions."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from verify.resources import payload_dir


@pytest.mark.parametrize("script", ["train_record_curve.py", "train_curve_driver.py", "sft_perf_driver.py"])
def test_flat_training_cli(tmp_path, script):
    root = Path(__file__).resolve().parents[1]
    names = ("train_curve_protocol.py", "rl_curve_protocol.py", "train_curve_driver.py",
             "rl_curve_transport.py", "sft_train_driver.py", "sft_multimodal.py", "sft_perf_driver.py")
    for name in names:
        shutil.copyfile(payload_dir() / name, tmp_path / name)
    shutil.copyfile(root / "scripts/calibration/train_record_curve.py", tmp_path / "train_record_curve.py")
    result = subprocess.run([sys.executable, str(tmp_path / script), "--help"],
                            cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(tmp_path)},
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "--patch-sha256" in result.stdout
