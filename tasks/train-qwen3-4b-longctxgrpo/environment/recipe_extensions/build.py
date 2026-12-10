"""补齐recipe要求的APEX wgrad CUDA扩展，使用当前SkyRL venv的Torch/CUDA ABI。

参数：无。示例：sudo -n .venv/bin/python recipe_extensions/build.py
仅安装单个原生扩展，不改Harbor/Reward Kit或Megatron源码；编译失败直接终止启动。
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sysconfig

os.environ.setdefault('MAX_JOBS', '4')
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0')
import torch
from torch.utils.cpp_extension import load

NAME = 'fused_weight_gradient_mlp_cuda'
SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent


def main():
    build = ROOT / '.agents/workdir/recipe-wgrad'
    build.mkdir(parents=True, exist_ok=True)
    sources = [SOURCE/name for name in (
        'fused_weight_gradient_dense.cpp', 'fused_weight_gradient_dense_cuda.cu',
        'fused_weight_gradient_dense_16bit_prec_cuda.cu',
    )]
    expected = {'extension': NAME, 'torch': torch.__version__, 'cuda': torch.version.cuda,
                'arch': os.environ['TORCH_CUDA_ARCH_LIST'],
                'sources': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                            for path in [*sources, SOURCE/'type_shim.h', Path(__file__)]}}
    destination = Path(sysconfig.get_path('platlib')) / (NAME+'.so')
    receipt_path = build/'receipt.json'
    if destination.is_file() and receipt_path.is_file():
        cached = json.loads(receipt_path.read_text())
        if (all(cached.get(key) == value for key, value in expected.items())
                and cached['binary_sha256'] == hashlib.sha256(destination.read_bytes()).hexdigest()):
            module = importlib.import_module(NAME)
            assert callable(module.wgrad_gemm_accum_fp32)
            print(f'{NAME} verified cache: {module.__file__}', flush=True)
            return
    module = load(NAME, sources=[str(path) for path in sources],
                  extra_include_paths=[str(SOURCE)], build_directory=str(build),
                  extra_cflags=['-O3'], extra_cuda_cflags=[
                      '-O3', '-U__CUDA_NO_HALF_OPERATORS__', '-U__CUDA_NO_HALF_CONVERSIONS__',
                      '--expt-relaxed-constexpr', '--expt-extended-lambda', '--use_fast_math',
                  ], extra_ldflags=['-lcublas'], verbose=True)
    shutil.copy2(module.__file__, destination)
    receipt = {**expected, 'binary_sha256': hashlib.sha256(destination.read_bytes()).hexdigest()}
    receipt_path.write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
