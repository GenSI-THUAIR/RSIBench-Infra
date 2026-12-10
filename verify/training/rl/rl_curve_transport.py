"""Raw HTTP response boundary for curve gates: validate JSON bytes before SDK coercion.

Example: with curve_service(endpoint) as service: RLDriver(..., service_client=service).
Used only for correctness/recording without altering the performance client or global HTTPX.
"""
from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Mapping
from contextlib import contextmanager
from typing import Any

import httpx


def field(value: Any, name: str) -> Any:
    """Read a required field from a native SDK object or raw JSON mapping without defaults."""
    return value[name] if isinstance(value, Mapping) else getattr(value, name)


def vector(value: Any, length: int, label: str) -> list[float]:
    """Strict per-token float reader inspecting raw metadata/data without lossy coercion."""
    if not isinstance(value, (list, tuple)):
        shape = field(value, "shape")
        if (
            not isinstance(shape, (list, tuple)) or len(shape) != 1
            or type(shape[0]) is not int or shape[0] != length
            or field(value, "dtype") != "float32"
        ):
            raise ValueError(f"{label}: TensorData shape/dtype mismatch")
        value = field(value, "data")
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{label}: per-token length mismatch, expected {length}")
    if any(type(item) not in (int, float) or not math.isfinite(item) for item in value):
        raise ValueError(f"{label}: None, non-finite, or non-numeric token")
    return [float(item) for item in value]


def native_grad_norm(response: Any, key: str = "skyrl.ai/grad_norm") -> float:
    """Read the unique post-sync, pre-clip global grad norm and reject non-finite metrics.

    key names the backend optim_step grad_norm field from rl_curve_protocol.grad_norm_contract.
    SkyRL chain: run_pending_grad_sync -> optimizer_step -> get_grad_norm ->
    clip_grad_by_total_norm_fp32 -> returns pre-clip total norm.
    verl-tinker: worker optimizer_step returns pre-clip total norm from engine.optimizer_step().
    """
    metrics = field(response, "metrics")
    if not isinstance(metrics, Mapping):
        raise TypeError("optim_step.metrics missing or not a mapping")
    names = [key_name for key_name in metrics if "grad_norm" in str(key_name)]
    if names != [key]:
        raise ValueError(f"native pre-clip grad_norm must have sole key {key!r}: {names}")
    for name, value in metrics.items():
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"raw optim_step metric {name} is not a finite scalar")
    norm = float(metrics[names[0]])
    if norm < 0:
        raise ValueError("global grad_norm cannot be negative")
    return norm


def _unique_object(pairs):
    """Reject duplicate keys on initial JSON decode so later keys cannot shadow errors."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"raw HTTP JSON duplicate key: {key}")
        result[key] = value
    return result


def _constant(value):
    """Reject non-standard JSON NaN/Infinity constants."""
    raise ValueError(f"raw HTTP JSON nonfinite: {value}")


def validate_raw_json(content: bytes) -> Any:
    """Validate raw scalars, TensorData, and sampling vectors before Pydantic/ndarray coercion."""
    value = json.loads(content, object_pairs_hook=_unique_object, parse_constant=_constant)

    def visit(item):
        if type(item) is float and not math.isfinite(item):
            raise ValueError("raw HTTP JSON nonfinite numeric overflow")
        if isinstance(item, list):
            for child in item:
                visit(child)
        elif isinstance(item, dict):
            if "metrics" in item:
                metrics = item["metrics"]
                if not isinstance(metrics, dict):
                    raise ValueError("raw metrics is not an object")
                for key, number in metrics.items():
                    if type(number) not in (int, float) or not math.isfinite(number):
                        raise ValueError(f"raw metrics.{key} is not a finite numeric primitive")
            if "loss_fn_outputs" in item:
                outputs = item["loss_fn_outputs"]
                if not isinstance(outputs, list):
                    raise ValueError("raw loss_fn_outputs is not a list")
                for output in outputs:
                    tensor = output["logprobs"]
                    if not isinstance(tensor, dict):
                        raise TypeError("raw current logprobs missing TensorData metadata")
                    vector(tensor, len(tensor["data"]), "raw current")
            if item.get("prompt_logprobs") is not None:
                probe = item["prompt_logprobs"]
                if not isinstance(probe, list) or not probe or probe[0] is not None:
                    raise ValueError("raw prompt_logprobs leading-None convention mismatch")
                vector(probe[1:], len(probe) - 1, "raw probe")
            if "sequences" in item:
                for sequence in item["sequences"]:
                    tokens = sequence["tokens"]
                    if not isinstance(tokens, list) or any(type(token) is not int or token < 0 for token in tokens):
                        raise ValueError("raw sampling token is not an integer primitive")
                    if sequence.get("logprobs") is not None:
                        vector(sequence["logprobs"], len(tokens), "raw sampling")
            for child in item.values():
                visit(child)

    visit(value)
    return value


class CurveResponse(httpx.Response):
    """Post-send response boundary preserving status/headers/bytes without masking validation errors.

    Tinker 0.19 reads both response.content and aread(), so both hooks validate raw JSON.
    Rejects protobuf or non-JSON responses on correctness futures.
    """

    def __init__(self, response: httpx.Response):
        super().__init__(response.status_code, headers=response.headers,
                         stream=response.stream, request=response.request,
                         extensions=response.extensions)
        # Reuse decoded body bytes without re-decoding gzip payloads.
        self._content = response.content
        self.is_closed = response.is_closed
        self.is_stream_consumed = True
        self._validated = False

    def _check(self, content: bytes) -> bytes:
        if not self._validated:
            content_type = self.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if content_type != "application/json":
                raise ValueError(f"curve correctness future must return JSON, got {content_type!r}")
            validate_raw_json(content)
            self._validated = True
        return content

    @property
    def content(self) -> bytes:
        return self._check(super().content)

    async def aread(self) -> bytes:
        return self._check(await super().aread())


class CurveHTTPClient(httpx.AsyncClient):
    """Instance-scoped HTTP client enforcing strict JSON validation on correctness futures."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.owner_loop = None

    async def send(self, request, **kwargs):
        self.owner_loop = asyncio.get_running_loop()
        correctness = "X-Tinker-Request-Type" in request.headers
        if correctness:
            request.headers["Accept"] = "application/json"
        response = await super().send(request, **kwargs)
        if correctness and response.is_success:
            await response.aread()
            return CurveResponse(response)
        return response

    def close_on_owner_loop(self):
        """Close HTTP connections on the SDK event loop from synchronous CLI callers."""
        if self.owner_loop is None:
            asyncio.run(self.aclose())
        else:
            asyncio.run_coroutine_threadsafe(self.aclose(), self.owner_loop).result(timeout=30)


@contextmanager
def curve_service(endpoint: str):
    """Inject supported http_client and close background SDK tasks and connections on exit."""
    import tinker
    from tinker._constants import DEFAULT_CONNECTION_LIMITS, DEFAULT_TIMEOUT

    # Preserve SDK connection pool limits and timeouts so long-polling futures
    # cannot starve session heartbeats or trigger model eviction.
    # Reuse SDK defaults directly; Performance does not use this client.
    http_client = CurveHTTPClient(limits=DEFAULT_CONNECTION_LIMITS, timeout=DEFAULT_TIMEOUT)
    service = None
    try:
        service = tinker.ServiceClient(base_url=endpoint, http_client=http_client)
        yield service
    finally:
        try:
            if service is not None:
                service.holder.close()
        finally:
            http_client.close_on_owner_loop()
