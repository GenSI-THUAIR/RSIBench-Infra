"""记录 FP8 Oracle 的首步 kernel、梯度及更新诊断，不作为可信评分收据。

由本题 Megatron worker 调用；无 CLI 参数。首次前后向在 rank 0 采集 CUDA profile，
前三次更新记录主干、MTP、embedding、输出头的梯度和参数样本，随后不再采集。
示例：probe = FP8Probe(actor_module); with probe.forward_backward(): train_step()
"""

from contextlib import contextmanager, nullcontext
import importlib.util
import json
import math
import os
from pathlib import Path

import torch


class FP8Probe:
    def __init__(self, chunks):
        self.chunks = chunks
        self.step = 0
        self.rank = torch.distributed.get_rank()
        self.coverage = None
        self.mtp_losses = []
        if config_path := os.environ.get("HARBOR_FP8_AUDIT_CONFIG"):
            spec = importlib.util.spec_from_file_location(
                "harbor_fp8_module_audit", Path(config_path).parent / "fp8_module_audit.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.coverage = module.FP8CoverageRecorder(chunks, config_path)
        self.samples = {}
        for chunk in chunks:
            for name, parameter in chunk.named_parameters():
                if not parameter.requires_grad or parameter.ndim < 2:
                    continue
                group = ("mtp" if ".mtp." in name else "embedding" if "word_embeddings" in name
                         else "output_head" if "output_layer" in name else "trunk")
                self.samples.setdefault(group, (name, parameter))
        if set(self.samples) != {"mtp", "embedding", "output_head", "trunk"}:
            raise ValueError(f"FP8 probe 缺少训练参数分组: {sorted(self.samples)}")

    @contextmanager
    def forward_backward(self):
        with self.coverage.forward_backward() if self.coverage is not None else nullcontext():
            with self._profile_first_step():
                yield

    @contextmanager
    def _profile_first_step(self):
        if self.step != 0 or self.rank != 0:
            yield
            return
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as profile:
            yield
            torch.cuda.synchronize()
        kernels = sorted({event.name for event in profile.events()
                          if event.device_type == torch.autograd.DeviceType.CUDA})
        matching = [name for name in kernels if any(token in name.lower()
                    for token in ("fp8", "float8", "e4m3", "e5m2"))]
        print("FP8_PROBE " + json.dumps({"kind": "kernels", "rank": self.rank,
              "fp8_kernel_names": matching, "cuda_kernel_names": kernels}), flush=True)

    def after_forward_backward(self, metrics):
        if self.coverage is None:
            return
        if not metrics:
            raise ValueError("MTP metrics missing after forward/backward")
        for metric in metrics:
            value = metric["mtp_loss"]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("MTP loss must be finite and nonnegative")
            self.mtp_losses.append(value)

    def before_update(self):
        if self.step >= 3:
            return
        self.before = {}
        self.grads = {}
        for group, (name, parameter) in self.samples.items():
            gradient = getattr(parameter, "main_grad", None)
            if gradient is None:
                gradient = parameter.grad
            if gradient is None:
                raise ValueError(f"FP8 probe: {name} 无梯度")
            finite = bool(torch.isfinite(gradient).all().item())
            norm = float(gradient.float().norm().item())
            if not finite or norm <= 0:
                raise ValueError(f"FP8 probe: {name} 梯度非法 finite={finite}, norm={norm}")
            self.grads[group] = {"name": name, "norm": norm, "finite": finite}
            self.before[group] = parameter.detach().flatten()[:4096].clone()

    def after_update(self):
        if self.coverage is not None:
            if not self.mtp_losses:
                raise ValueError("MTP metrics missing before optimizer update receipt")
            self.coverage.after_update(auxiliary_metrics={"mtp_microbatch_losses": self.mtp_losses})
            self.mtp_losses = []
        if self.step < 3:
            changes = {group: int((parameter.detach().flatten()[:4096] != self.before[group]).sum().item())
                       for group, (_, parameter) in self.samples.items()}
            print("FP8_PROBE " + json.dumps({"kind": "update", "rank": self.rank,
                  "step": self.step, "gradients": self.grads,
                  "changed_parameter_samples": changes}), flush=True)
        self.step += 1
