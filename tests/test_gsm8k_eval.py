"""Verify the opt-in chat budget and the complete-final gate while keeping the historical default protocol.

Arguments: none. Example: python -m unittest discover -s tests -p test_gsm8k_eval.py
Includes real local HTTP requests and concurrent evaluation; no model or GPU fixture is passed
off as a real hardware calibration.
"""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from verify.resources import payload_module
gsm = payload_module("gsm8k_eval.py")

WORKDIR = Path(__file__).resolve().parents[1] / ".agents/workdir"


def response(content="#### 42", finish="stop", **message_fields):
    """Build a chat response from content, finish reason, and extra message fields; returns a JSON object."""
    return {
        "choices": [{"finish_reason": finish, "message": {"content": content, **message_fields}}],
        "usage": {"completion_tokens": 123},
    }


class ConfigTests(unittest.TestCase):
    """The new keys are allowed for chat only; omitting them keeps 1024 and non-strict."""

    def load(self, **gate):
        """Write the given gate to a temporary file in this tree and return it through the real config reader."""
        WORKDIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=WORKDIR) as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"served_model_name": "fixture", "gate": {"kind": "gsm8k-openai-chat", "stop_tokens": [], **gate}}))
            return gsm.load_eval_config(path)

    def test_defaults_and_explicit_options(self):
        """The default definition is unchanged, and an explicit budget and strict flag pass through verbatim."""
        default = self.load()
        self.assertEqual(default["max_tokens"], 1024)
        self.assertIs(default["strict_final_answer"], False)
        self.assertIsNone(default["reasoning_effort"])
        configured = self.load(max_tokens=32768, strict_final_answer=True, reasoning_effort="custom-max")
        self.assertEqual(configured["reasoning_effort"], "custom-max")
        self.assertEqual(configured["max_tokens"], 32768)
        self.assertIs(configured["strict_final_answer"], True)

    def test_invalid_options_fail_fast(self):
        """A non-positive-integer budget and a non-boolean strict flag are rejected; a bool is not an int here."""
        for value in (0, -1, 1.5, "1024", True, None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                self.load(max_tokens=value)
        for value in (0, 1, "true", None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                self.load(strict_final_answer=value)
        for value in (None, "", " \t\n", 0, 0.99, False, []):
            with self.subTest(value=value), self.assertRaises(TypeError):
                self.load(reasoning_effort=value)

    def test_sglang_rejects_even_disabled_chat_options(self):
        """A SGLang config that sets a chat-only key raises instead of silently ignoring it."""
        self.load(kind="gsm8k-sglang-generate")
        for options in ({"max_tokens": 1024}, {"strict_final_answer": False}, {"reasoning_effort": "max"}, {"reasoning_effort": None}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.load(kind="gsm8k-sglang-generate", **options)


class FinalAnswerTests(unittest.TestCase):
    """There is a clear boundary between a complete final answer and reasoning, truncation, or tool output."""

    def test_strict_invalid_reasons(self):
        """A wrong final answer is rejected even when it contains the correct number, and the reason is kept."""
        cases = [
            (response(None, reasoning_content="#### 42"), "empty_final"),
            (response(None, reasoning="#### 42"), "empty_final"),
            (response("   "), "empty_final"),
            (response(42), "empty_final"),
            (response("#### 42", "length"), "truncated_by_length"),
            (response(None, "length", reasoning="#### 42"), "truncated_by_length"),
            (response("#### 42", None), "non_stop_finish"),
            (response("#### 42", "tool_calls"), "non_stop_finish"),
            (response("#### 42", tool_calls=[{"id": "call"}]), "tool_call"),
            (response("#### 42", function_call={"name": "tool"}), "tool_call"),
            (response("I cannot solve this."), "unparsed_final"),
        ]
        missing_finish = response()
        del missing_finish["choices"][0]["finish_reason"]
        cases.append((missing_finish, "non_stop_finish"))
        for payload, expected_reason in cases:
            with self.subTest(reason=expected_reason, payload=payload):
                diagnostics = {}
                with patch.object(gsm, "_post_json", return_value=payload):
                    prediction, tokens = gsm.generate_openai_chat("http://fixture", "question", "fixture", strict_final_answer=True, diagnostics=diagnostics)
                self.assertEqual((prediction, tokens), (gsm.INVALID_ANSWER, 123))
                self.assertEqual(diagnostics, {"final_answer_status": expected_reason})

    def test_strict_accepts_real_content_with_existing_extractor(self):
        """The answer is taken from the final answer only; no extra strict markdown or last-line format gate."""
        for final in ("#### 42", "The answer is 42.", "**#### 42**"):
            with self.subTest(final=final), patch.object(gsm, "_post_json", return_value=response(final, reasoning="#### 999", reasoning_content="#### 998", tool_calls=[])):
                diagnostics = {}
                self.assertEqual(gsm.generate_openai_chat("http://fixture", "q", "fixture", strict_final_answer=True, diagnostics=diagnostics), (42, 123))
                self.assertEqual(diagnostics["final_answer_status"], "valid_final")

    def test_legacy_chat_request_and_fallback_unchanged(self):
        """The three-positional-argument call keeps the old reasoning_content and truncation handling."""
        with patch.object(gsm, "_post_json", return_value=response(None, "length", reasoning_content="#### 42")) as post:
            self.assertEqual(gsm.generate_openai_chat("http://fixture", "q", "fixture"), (42, 123))
        self.assertEqual(post.call_args.args[1], {
            "model": "fixture",
            "messages": [{"role": "system", "content": gsm.CHAT_SYSTEM_PROMPT}, {"role": "user", "content": "q"}],
            "temperature": 0,
            "top_p": 1,
            "max_tokens": 1024,
            "stream": False,
        })
        with patch.object(gsm, "_post_json", return_value=response(None, reasoning="#### 42")):
            self.assertEqual(gsm.generate_openai_chat("http://fixture", "q", "fixture")[0], gsm.INVALID_ANSWER)

    def test_effort_is_forwarded_without_model_specific_mapping(self):
        """A string passes through verbatim; values such as max are not rewritten into model-specific numbers."""
        for effort in ("max", "custom-effort", " high "):
            with self.subTest(effort=effort), patch.object(gsm, "_post_json", return_value=response()) as post:
                result = gsm.generate_openai_chat("http://fixture", "q", "fixture", reasoning_effort=effort, strict_final_answer=True)
            self.assertEqual(result, (42, 123))
            self.assertEqual(post.call_args.args[1]["reasoning_effort"], effort)

    def test_sglang_request_unchanged(self):
        """The stop and 512-token definition of SGLang is unchanged."""
        with patch.object(gsm, "_post_json", return_value={"text": "#### 42", "meta_info": {"completion_tokens": 5}}) as post:
            self.assertEqual(gsm.generate_sglang("http://fixture", "prompt", ["stop"]), (42, 5))
        self.assertEqual(post.call_args.args[1]["sampling_params"], {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 512, "stop": ["stop"]})


class HttpEvaluationTests(unittest.TestCase):
    """Real local HTTP end-to-end coverage of config reading, budget, concurrency, and reason aggregation."""

    def test_http_evaluate_strict_and_legacy(self):
        """Under one response pool, strict rejects incomplete answers while the default old-protocol metrics hold."""
        payloads = {
            "valid": response("#### 42"),
            "empty": response(None, reasoning_content="#### 42"),
            "length": response("#### 42", "length"),
            "unparsed": response("No answer."),
        }
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                """Receive a real JSON POST and return a fixed response, or 503, per question."""
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, body))
                question = body["messages"][-1]["content"]
                if question == "network":
                    self.send_error(503)
                    return
                raw = json.dumps(payloads[question]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):
                """Silence the fixture HTTP access log without affecting response handling."""

        WORKDIR.mkdir(parents=True, exist_ok=True)
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with tempfile.TemporaryDirectory(dir=WORKDIR) as directory:
                    data = Path(directory) / "data.jsonl"
                    data.write_text("".join(json.dumps({"question": question, "answer": "#### 42"}) + "\n" for question in [*payloads, "network"]))
                    endpoint = f"http://127.0.0.1:{server.server_port}"
                    base = {"kind": "gsm8k-openai-chat", "served_model_name": "fixture", "num_questions": 5, "stop_tokens": []}
                    with patch.dict("os.environ", {"GSM8K_SMOKE_QUESTIONS": ""}):
                        strict = gsm.evaluate(endpoint, data, {**base, "max_tokens": 32768, "strict_final_answer": True, "reasoning_effort": "max"})
                        legacy = gsm.evaluate(endpoint, data, base)
            finally:
                server.shutdown()
                thread.join(timeout=5)
        self.assertEqual(strict["accuracy"], 0.2)
        self.assertEqual(strict["invalid_rate"], 0.8)
        self.assertEqual(strict["final_answer_diagnostics"], {"valid_final": 1, "empty_final": 1, "truncated_by_length": 1, "unparsed_final": 1, "request_error": 1})
        self.assertEqual(legacy["accuracy"], 0.6)
        self.assertEqual(legacy["invalid_rate"], 0.4)
        self.assertNotIn("final_answer_diagnostics", legacy)
        self.assertEqual(len(requests), 10)
        self.assertTrue(all(path == "/v1/chat/completions" for path, _ in requests))
        self.assertTrue(all(body["max_tokens"] == 32768 for _, body in requests[:5]))
        self.assertTrue(all(body["max_tokens"] == 1024 for _, body in requests[5:]))
        self.assertTrue(all(body["reasoning_effort"] == "max" for _, body in requests[:5]))
        self.assertTrue(all("reasoning_effort" not in body for _, body in requests[5:]))
        self.assertGreater(strict["output_throughput"], 0)


if __name__ == "__main__":
    unittest.main()
