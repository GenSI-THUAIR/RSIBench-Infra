"""Raw HTTP boundary regressions without Tinker SDK; includes local HTTP connection-pool checks.

Example: python -m unittest tests.test_rl_curve_transport -v
"""
from __future__ import annotations

import asyncio
import gzip
import json
import sys
import unittest
from pathlib import Path
from verify.resources import payload_dir

import httpx

sys.path.insert(0, str(payload_dir()))
from rl_curve_transport import CurveHTTPClient, CurveResponse, validate_raw_json


class PrimitiveTest(unittest.TestCase):
    def test_duplicate_and_nonfinite_json_rejected(self):
        for body in (b'{"x":2,"x":1}', b'{"x":NaN}', b'{"x":Infinity}', b'{"x":1e400}', b'{"nested":[1e400]}'):
            with self.subTest(body=body), self.assertRaises(ValueError):
                validate_raw_json(body)

    def test_masked_current_tokens_still_require_finite_primitives(self):
        for value in (None, True, "1.0", float("inf")):
            payload = {"loss_fn_outputs": [{"logprobs": {"data": [value, -1.0], "shape": [2], "dtype": "float32"}}]}
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_raw_json(json.dumps(payload).encode())

    def test_missing_tensor_metadata_and_wrong_shape_rejected(self):
        tensor = {"data": [-1.0], "dtype": "float32", "shape": [1]}
        for missing in tensor:
            payload = {"loss_fn_outputs": [{"logprobs": {key: value for key, value in tensor.items() if key != missing}}]}
            with self.subTest(missing=missing), self.assertRaises(KeyError):
                validate_raw_json(json.dumps(payload).encode())
        for shape in (None, [True], [1.0], [2]):
            payload = {"loss_fn_outputs": [{"logprobs": {**tensor, "shape": shape}}]}
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                validate_raw_json(json.dumps(payload).encode())


class HTTPTest(unittest.IsolatedAsyncioTestCase):
    async def test_full_default_httpx_pool_starves_heartbeat_but_sdk_capacity_does_not(self):
        for limit in (100, 1000):
            with self.subTest(max_connections=limit):
                release, occupied = asyncio.Event(), asyncio.Event()
                active = 0
                async def serve(reader, writer):
                    nonlocal active
                    request = await reader.readuntil(b'\r\n\r\n')
                    if request.startswith(b'GET /hold '):
                        active += 1
                        if active == 100:
                            occupied.set()
                        await release.wait()
                    writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}')
                    await writer.drain()
                    writer.close()
                    await writer.wait_closed()
                server = await asyncio.start_server(serve, '127.0.0.1', 0)
                endpoint = f'http://127.0.0.1:{server.sockets[0].getsockname()[1]}'
                async with server, CurveHTTPClient(trust_env=False,
                    limits=httpx.Limits(max_connections=limit)) as client:
                    pending = [asyncio.create_task(client.get(endpoint + '/hold', timeout=10)) for _ in range(100)]
                    try:
                        await asyncio.wait_for(occupied.wait(), 5)
                        if limit == 100:
                            with self.assertRaises(httpx.PoolTimeout):
                                await client.get(endpoint + '/heartbeat', timeout=httpx.Timeout(5, pool=.1))
                        else:
                            response = await client.get(endpoint + '/heartbeat', timeout=httpx.Timeout(5, pool=.1))
                            self.assertEqual(response.status_code, 200)
                    finally:
                        release.set()
                        await asyncio.gather(*pending)

    async def test_validation_is_deferred_until_after_send(self):
        body = b'{"metrics":{"skyrl.ai/grad_norm":2.0,"skyrl.ai/grad_norm":1.0}}'
        async with CurveHTTPClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, content=body, headers={"content-type": "application/json"}))) as client:
            response = await client.post("http://fixture/api/v1/retrieve_future", headers={"X-Tinker-Request-Type": "OptimStep"})
            self.assertIsInstance(response, CurveResponse)
            self.assertEqual(response.status_code, 200)
            with self.assertRaisesRegex(ValueError, "duplicate key"):
                await response.aread()
            with self.assertRaisesRegex(ValueError, "duplicate key"):
                _ = response.content

    async def test_gzip_preserves_decoded_bytes_headers_and_status(self):
        body = b'{"metrics":{"skyrl.ai/grad_norm":1.0}}'
        headers = {"content-type": "application/json", "content-encoding": "gzip", "x-evidence": "original"}
        async with CurveHTTPClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, content=gzip.compress(body), headers=headers))) as client:
            response = await client.post("http://fixture/api/v1/retrieve_future", headers={"X-Tinker-Request-Type": "OptimStep"})
            self.assertEqual(await response.aread(), body)
            self.assertEqual(response.content, body)
            self.assertEqual(response.status_code, 200)
            for key, value in headers.items():
                self.assertEqual(response.headers[key], value)

    async def test_408_and_unrelated_calls_not_reclassified(self):
        for status, request_headers in ((408, {"X-Tinker-Request-Type": "OptimStep"}), (200, {})):
            async with CurveHTTPClient(transport=httpx.MockTransport(lambda request: httpx.Response(status, content=b""))) as client:
                response = await client.post("http://fixture", headers=request_headers)
                self.assertNotIsInstance(response, CurveResponse)
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.content, b"")

    async def test_unexpected_protobuf_rejected_without_rewriting_status(self):
        async with CurveHTTPClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"proto", headers={"content-type": "application/x-protobuf"}))) as client:
            response = await client.post("http://fixture/api/v1/retrieve_future", headers={"X-Tinker-Request-Type": "Sample", "Accept": "application/x-protobuf, application/json"})
            self.assertEqual(response.request.headers["Accept"], "application/json")
            self.assertEqual(response.status_code, 200)
            with self.assertRaisesRegex(ValueError, "must return JSON"):
                _ = response.content


if __name__ == "__main__":
    unittest.main()
