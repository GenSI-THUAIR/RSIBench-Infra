"""Observe actual per-layer Transformer Engine GEMM precision and gradient paths.

No CLI entrypoint; instantiate TEModuleAudit(chunks) after model creation and wrap each step in step().
Read-only observer that never swaps ops or tensors; unsupported TE paths fail loudly.
"""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import importlib
import hashlib
import json
from pathlib import Path


def describe_recipe(recipe):
    common = importlib.import_module("transformer_engine.common.recipe")
    settings = {"fp8_dpa": recipe.fp8_dpa, "fp8_mha": recipe.fp8_mha,
                "backward_override": recipe.backward_override}
    if isinstance(recipe, common.DelayedScaling):
        family = "delayed"
        settings.update(margin=recipe.margin, amax_history_len=recipe.amax_history_len,
                        amax_compute_algo=recipe.amax_compute_algo,
                        reduce_amax=recipe.reduce_amax,
                        scaling_factor_compute_algo=recipe.scaling_factor_compute_algo)
    elif isinstance(recipe, common.Float8CurrentScaling):
        family = "tensorwise"
        # TE allows these to be replaced independently of use_power_2_scales.
        # The tensorwise contract uses the fixed recipe's default quantizers.
        expected_quantizer = common.QParams(power_2_scale=recipe.use_power_2_scales,
                                            amax_epsilon=0.0)
        for name in ("fp8_quant_fwd_inp", "fp8_quant_fwd_weight", "fp8_quant_bwd_grad"):
            actual = getattr(recipe, name)
            if type(actual) is not common.QParams or actual != expected_quantizer:
                raise ValueError(f"Unsupported tensorwise quantizer parameters: {name}")
        settings.update(use_power_2_scales=recipe.use_power_2_scales,
                        fprop_split_accumulator=recipe.fp8_gemm_fprop.use_split_accumulator,
                        dgrad_split_accumulator=recipe.fp8_gemm_dgrad.use_split_accumulator,
                        wgrad_split_accumulator=recipe.fp8_gemm_wgrad.use_split_accumulator)
    else:
        raise ValueError(f"Unsupported FP8 recipe: {type(recipe).__name__}")
    return {"family": family, "format": recipe.fp8_format.name, "settings": settings}


class TEModuleAudit:
    def __init__(self, chunks):
        self._scope = ContextVar("te_module_audit_scope", default=None)
        self._active = False
        self._counts = Counter()
        self._recipes = set()
        self._restores = []
        self.modules = {}
        linear = importlib.import_module("transformer_engine.pytorch.module.linear")
        norm = importlib.import_module("transformer_engine.pytorch.module.layernorm_linear")
        self._tex = importlib.import_module("transformer_engine_torch")
        self._state = importlib.import_module(
            "transformer_engine.pytorch.quantization").FP8GlobalStateManager
        for chunk_index, chunk in enumerate(chunks):
            for name, module in chunk.named_modules():
                if isinstance(module, (linear.Linear, norm.LayerNormLinear)):
                    key = f"{chunk_index}.{name}"
                    self.modules[key] = module
        if not self.modules:
            raise ValueError("No supported TE linear modules")
        self._wrap_function(linear._Linear)
        self._wrap_function(norm._LayerNormLinear)
        for name, module in self.modules.items():
            self._wrap_module(name, module)
        self._wrap_gemm()

    def _replace(self, obj, name, replacement):
        if name not in vars(obj):
            self._restores.append((obj, name, None, False))
        else:
            self._restores.append((obj, name, vars(obj)[name], True))
        setattr(obj, name, replacement)

    def _wrap_module(self, name, module):
        original = module.forward

        @wraps(original)
        def forward(*args, **kwargs):
            if not self._active:
                return original(*args, **kwargs)
            token = self._scope.set((name, "forward"))
            try:
                return original(*args, **kwargs)
            finally:
                self._scope.reset(token)

        self._replace(module, "forward", forward)

    def _wrap_function(self, cls):
        original_forward, original_backward = cls.forward, cls.backward

        @wraps(original_forward)
        def forward(ctx, *args, **kwargs):
            if not self._active:
                return original_forward(ctx, *args, **kwargs)
            scope = self._scope.get()
            if scope is None or scope[1] != "forward":
                raise ValueError("TE autograd forward has no module scope")
            if ctx is not None:
                ctx._harbor_te_audit_module = scope[0]
            recipe = self._state.get_fp8_recipe()
            self._recipes.add(json.dumps(describe_recipe(recipe), sort_keys=True))
            return original_forward(ctx, *args, **kwargs)

        @wraps(original_backward)
        def backward(ctx, *args, **kwargs):
            if not self._active:
                return original_backward(ctx, *args, **kwargs)
            name = getattr(ctx, "_harbor_te_audit_module", None)
            if name not in self.modules:
                raise ValueError("TE autograd backward has no matched forward module")
            token = self._scope.set((name, "backward"))
            try:
                return original_backward(ctx, *args, **kwargs)
            finally:
                self._scope.reset(token)

        self._replace(cls, "forward", staticmethod(forward))
        self._replace(cls, "backward", staticmethod(backward))

    def _wrap_gemm(self):
        original = self._tex.generic_gemm

        @wraps(original)
        def gemm(*args, **kwargs):
            result = original(*args, **kwargs)
            if not self._active:
                return result
            scope = self._scope.get()
            if scope is None:
                raise ValueError("Unattributed TE GEMM")
            a, trans_a, b, trans_b = args[:4]
            if scope[1] == "forward":
                if not trans_a or trans_b:
                    raise ValueError("Unexpected TE forward GEMM layout")
                role = "forward"
            else:
                if trans_a:
                    raise ValueError("Unexpected TE backward GEMM layout")
                role = "weight_gradient" if trans_b else "input_gradient"
            dtype_a = str(a._fp8_dtype) if hasattr(a, "_fp8_dtype") else str(a.dtype)
            dtype_b = str(b._fp8_dtype) if hasattr(b, "_fp8_dtype") else str(b.dtype)
            self._counts[(scope[0], role, dtype_a, dtype_b)] += 1
            return result

        self._replace(self._tex, "generic_gemm", gemm)

    @contextmanager
    def step(self, *, reset=True):
        if self._active:
            raise ValueError("Nested audit step")
        if reset:
            self._counts.clear()
            self._recipes.clear()
        self._active = True
        try:
            yield
        finally:
            self._active = False

    def records(self):
        if self._active:
            raise ValueError("Audit step is still active")
        return {"modules": sorted(self.modules),
                "recipes": [json.loads(item) for item in sorted(self._recipes)],
                "gemms": [{"module": key[0], "role": key[1], "a_dtype": key[2],
                           "b_dtype": key[3], "count": count}
                          for key, count in sorted(self._counts.items())]}

    def close(self):
        if self._active:
            raise ValueError("Cannot remove active audit")
        for obj, name, value, owned in reversed(self._restores):
            if owned:
                setattr(obj, name, value)
            else:
                delattr(obj, name)
        self._restores.clear()


class FP8CoverageRecorder:
    """Flush receipt after each real optimizer step; multiple forward/backward passes accumulate per step."""

    def __init__(self, chunks, config_path):
        import torch

        self.config = json.loads(Path(config_path).read_text())
        if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != self.config["audit_sha256"]:
            raise ValueError("FP8 observer source hash mismatch")
        self.rank = torch.distributed.get_rank()
        if torch.distributed.get_world_size() != self.config["ranks"]:
            raise ValueError("FP8 observer world size mismatch")
        self.chunks = chunks
        self.audit = TEModuleAudit(chunks)
        self.index = 0
        self.accumulated = False
        self.output = Path(config_path).parent / "fp8-coverage" / f"rank-{self.rank}.jsonl"
        self.output.parent.mkdir(parents=True, exist_ok=True)
        with self.output.open("x") as stream:
            stream.write(json.dumps({"kind": "header", "schema": "train-fp8-coverage/1",
                                     **{key: self.config[key] for key in (
                                         "nonce", "patch_sha256", "candidate_config_sha256",
                                         "audit_sha256", "recipe")},
                                     "rank": self.rank, "modules": sorted(self.audit.modules)}) + "\n")

    @contextmanager
    def forward_backward(self):
        if self.index >= self.config["steps"]:
            raise ValueError("FP8 observer exceeded expected optimizer steps")
        with self.audit.step(reset=not self.accumulated):
            yield
        self.accumulated = True

    def after_update(self, *, auxiliary_metrics=None):
        if not self.accumulated:
            raise ValueError("Optimizer update without observed forward/backward")
        record = self.audit.records()
        record.pop("modules")
        if auxiliary_metrics is not None:
            record["auxiliary_metrics"] = auxiliary_metrics
        record["frozen_parameters"] = [f"{index}.{name}" for index, chunk in enumerate(self.chunks)
                                       for name, parameter in chunk.named_parameters()
                                       if not parameter.requires_grad]
        with self.output.open("a") as stream:
            stream.write(json.dumps({"kind": "step", "step": self.index, **record}) + "\n")
        self.index += 1
        self.accumulated = False
