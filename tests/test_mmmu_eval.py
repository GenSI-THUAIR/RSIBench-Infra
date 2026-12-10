"""Hold the MMMU multiple-choice gate to the protocol the task instruction publishes.

Arguments: none. Example: python -m pytest tests/test_mmmu_eval.py -q
Every request is served by a loopback /v1/chat/completions double; no model, accelerator, cloud
credential, or traffic beyond the loopback interface is involved.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from unittest.mock import patch

from verify.inference.infer_verifier import _accuracy_passes, _build_rewards
from verify.resources import payload_file, payload_module

mmmu = payload_module("mmmu_eval.py")

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKDIR = REPO_ROOT / ".agents/workdir"
TASK_DIR = REPO_ROOT / "tasks/infer-qwen3vl-32b"
MMMU_MINI = Path(__file__).parent / "fixtures/mmmu-mini.jsonl"
# Three labelled samples: answers A, B, and D with one inline JPEG each.
SAMPLES = [json.loads(line) for line in MMMU_MINI.read_text().splitlines()]


def chat_reply(content="Answer: A", finish="stop", tokens=7, **message):
    """Build one chat completion response from content, finish reason, usage, and extra fields."""
    payload: dict[str, object] = {
        "choices": [{"finish_reason": finish, "message": {"content": content, **message}}]
    }
    if tokens is not None:
        payload["usage"] = {"completion_tokens": tokens}
    return payload


def question_of(body: dict) -> str:
    """Return the question line of a recorded multimodal request."""
    return body["messages"][0]["content"][-1]["text"].split("\n", 1)[0]


@contextlib.contextmanager
def chat_service(reply: Callable[[dict], object]):
    """Serve /v1/chat/completions from reply(body) and record every request received.

    A dict reply is sent as JSON, an int reply as that HTTP error status, and bytes verbatim.
    """
    received: list[dict[str, object]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            """Record one request and answer with whatever the test's reply callable returns."""
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append(
                {
                    "path": self.path,
                    "content_type": self.headers["Content-Type"],
                    "body": body,
                }
            )
            answer = reply(body)
            if isinstance(answer, int):
                self.send_error(answer)
                return
            raw = answer if isinstance(answer, bytes) else json.dumps(answer).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format, *args):
            """Silence the fixture access log without affecting responses."""

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", received
        finally:
            server.shutdown()
            thread.join(timeout=5)


@contextlib.contextmanager
def scratch_dir():
    """Yield a scratch directory inside the workdir the suite already owns."""
    WORKDIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=WORKDIR) as directory:
        yield Path(directory)


def write_dataset(directory: Path, samples: list[dict]) -> Path:
    """Write samples as the self-contained JSONL the gate reads and return its path."""
    path = directory / "mmmu_val_mcq.jsonl"
    path.write_text("".join(json.dumps(sample) + "\n" for sample in samples))
    return path


class AnswerExtractionTests(unittest.TestCase):
    """The graded letter comes from the published 'Answer: $LETTER' rule and its two fallbacks."""

    def test_answer_label_forms(self):
        """The label is case-insensitive and tolerates an optional colon, dollar, and parentheses."""
        cases = {
            "Answer: C": "C",
            "answer c": "C",
            "ANSWER:E": "E",
            "Answer: $B": "B",
            "Answer: (D)": "D",
            "Answer:\n  F": "F",
            "Final answer: G.": "G",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(mmmu.extract_answer(text), expected)

    def test_the_last_labelled_answer_wins(self):
        """A model that revises itself is graded on its final labelled letter."""
        self.assertEqual(mmmu.extract_answer("Answer: A\nOn reflection, Answer: B"), "B")

    def test_a_label_followed_by_prose_is_not_a_letter(self):
        """The negative lookahead keeps an option word from being read as its initial letter."""
        for text in ("Answer: Apple pie", "answer: it depends", "Answer: Green"):
            with self.subTest(text=text):
                self.assertIsNone(mmmu.extract_answer(text))

    def test_a_boxed_letter_is_the_second_choice(self):
        """A boxed letter is accepted, but a label anywhere in the text outranks it."""
        self.assertEqual(mmmu.extract_answer("\\boxed{C}"), "C")
        self.assertEqual(mmmu.extract_answer("\\boxed{(C)}"), "C")
        self.assertEqual(mmmu.extract_answer("Answer: A\n\\boxed{B}"), "A")

    def test_only_the_labelled_form_is_case_insensitive(self):
        """A lower-case box or bare line is not an answer, so it counts as invalid, not as 'C'."""
        for text in ("\\boxed{c}", "c\n", "(c)"):
            with self.subTest(text=text):
                self.assertIsNone(mmmu.extract_answer(text))

    def test_a_standalone_letter_line_is_the_last_resort(self):
        """A bare letter on its own line is read, and the last such line wins."""
        self.assertEqual(mmmu.extract_answer("I think it is\n\n(D)\n"), "D")
        self.assertEqual(mmmu.extract_answer("B"), "B")
        self.assertEqual(mmmu.extract_answer("A\nB\n"), "B")

    def test_ten_option_letters_are_accepted_and_no_more(self):
        """MMMU questions carry up to ten options, so A to J are letters and K is not."""
        self.assertEqual(mmmu.LETTERS, "ABCDEFGHIJ")
        for letter in mmmu.LETTERS:
            with self.subTest(letter=letter):
                self.assertEqual(mmmu.extract_answer(f"Answer: {letter}"), letter)
        self.assertIsNone(mmmu.extract_answer("Answer: K"))

    def test_thinking_text_is_part_of_the_answer_search(self):
        """Unlike the GPQA gate, this evaluator does not strip a `</think>` prefix.

        The published accuracy band was calibrated with this extractor, so the behaviour is
        pinned here rather than aligned with the text gate.
        """
        self.assertEqual(mmmu.extract_answer("<think>Answer: A</think>\nI am not sure."), "A")

    def test_text_without_a_letter_is_invalid(self):
        """A refusal, a prose answer, or a digit yields no letter instead of a wrong letter."""
        for text in ("", "I don't know.", "Option number two", "Answer: 2"):
            with self.subTest(text=text):
                self.assertIsNone(mmmu.extract_answer(text))


class MessageTests(unittest.TestCase):
    """One sample becomes one multimodal user message carrying the images and the options."""

    def test_message_layout(self):
        """The request is a single user message whose image blocks precede one text block."""
        messages = mmmu.build_messages(SAMPLES[1])
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "user")
        content = messages[0]["content"]
        self.assertEqual([block["type"] for block in content], ["image_url", "text"])
        self.assertEqual(
            content[-1]["text"],
            "How many shapes are in <image 1>?\n\nA) One\nB) Two\nC) Three\nD) Four"
            + mmmu.PROMPT_SUFFIX,
        )

    def test_image_block_carries_the_declared_mime_and_decodable_bytes(self):
        """The data URL announces the sample's own MIME type and decodes to the fixture image."""
        block = mmmu.build_messages(SAMPLES[0])[0]["content"][0]
        prefix, _, payload = block["image_url"]["url"].partition(",")
        self.assertEqual(prefix, "data:image/jpeg;base64")
        self.assertTrue(base64.b64decode(payload, validate=True).startswith(b"\xff\xd8\xff"))

    def test_images_keep_their_declared_order(self):
        """A multi-image question sends its images in dataset order, ahead of the question text."""
        sample = dict(
            SAMPLES[0],
            images=[
                {"mime": "image/png", "b64": "AAA="},
                {"mime": "image/jpeg", "b64": "BBB="},
            ],
        )
        content = mmmu.build_messages(sample)[0]["content"]
        self.assertEqual(
            [block["image_url"]["url"] for block in content[:2]],
            ["data:image/png;base64,AAA=", "data:image/jpeg;base64,BBB="],
        )
        self.assertEqual(content[-1]["type"], "text")

    def test_option_letters_extend_to_ten_and_no_further(self):
        """Ten options are labelled A to J; an eleventh option is a loud dataset error."""
        ten = dict(SAMPLES[0], options=[f"option {index}" for index in range(10)])
        text = mmmu.build_messages(ten)[0]["content"][-1]["text"]
        self.assertIn("A) option 0", text)
        self.assertIn("J) option 9", text)
        with self.assertRaises(IndexError):
            mmmu.build_messages(dict(ten, options=[*ten["options"], "overflow"]))

    def test_a_sample_without_images_is_a_text_only_message(self):
        """An image-free sample still produces a valid request with just the question block."""
        content = mmmu.build_messages(dict(SAMPLES[0], images=[]))[0]["content"]
        self.assertEqual([block["type"] for block in content], ["text"])

    def test_the_prompt_suffix_names_the_published_answer_format_once(self):
        """The instruction promises 'Answer: $LETTER', and the suffix asks for exactly that."""
        self.assertIn("'Answer: $LETTER'", mmmu.PROMPT_SUFFIX)
        text = mmmu.build_messages(SAMPLES[0])[0]["content"][-1]["text"]
        self.assertEqual(text.count(mmmu.PROMPT_SUFFIX), 1)


class RequestTests(unittest.TestCase):
    """One question is one deterministic chat request whose outcome is classified, not retried."""

    def ask(self, reply, sample=None, suffix=""):
        """Send one sample through ask() against a loopback double; return (outcome, requests)."""
        with chat_service(reply) as (endpoint, received):
            outcome = mmmu.ask(endpoint + suffix, "qwen3-vl-32b", sample or SAMPLES[0])
        return outcome, received

    def test_request_shape_is_the_published_deterministic_protocol(self):
        """Path, content type, and sampling parameters match what the task instruction states."""
        outcome, received = self.ask(lambda body: chat_reply())
        self.assertEqual(outcome, (True, False, False, 7))
        self.assertEqual(len(received), 1)
        self.assertEqual(received[0]["path"], "/v1/chat/completions")
        self.assertEqual(received[0]["content_type"], "application/json")
        body = received[0]["body"]
        self.assertEqual(body["model"], "qwen3-vl-32b")
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["top_p"], 1)
        self.assertEqual(body["max_tokens"], mmmu.MAX_TOKENS)
        self.assertIs(body["stream"], False)
        self.assertEqual(body["messages"], mmmu.build_messages(SAMPLES[0]))

    def test_trailing_slashes_on_the_endpoint_are_collapsed(self):
        """A base URL with trailing slashes still posts to a single /v1/chat/completions path."""
        _, received = self.ask(lambda body: chat_reply(), suffix="///")
        self.assertEqual(received[0]["path"], "/v1/chat/completions")

    def test_system_proxy_settings_are_ignored(self):
        """The gate reaches the service directly, so an inherited proxy cannot divert grading."""
        proxies = {
            "http_proxy": "http://127.0.0.1:1",
            "HTTP_PROXY": "http://127.0.0.1:1",
            "all_proxy": "socks5://127.0.0.1:1",
        }
        with patch.dict(os.environ, proxies):
            # urllib exempts whatever no_proxy lists, and loopback is a common entry, so the
            # exemption is dropped here: only the evaluator's own bypass can save the request.
            for name in ("no_proxy", "NO_PROXY"):
                os.environ.pop(name, None)
            outcome, received = self.ask(lambda body: chat_reply())
        self.assertIs(outcome[0], True)
        self.assertEqual(len(received), 1)

    def test_reasoning_content_is_used_when_the_message_has_no_content(self):
        """An empty final message falls back to reasoning content; with neither, it is invalid."""
        for content in (None, ""):
            with self.subTest(content=content):
                outcome, _ = self.ask(
                    lambda body: chat_reply(content, reasoning_content="Answer: A")
                )
                self.assertEqual(outcome[:2], (True, False))
        outcome, _ = self.ask(lambda body: chat_reply(None))
        self.assertEqual(outcome[:2], (False, True))

    def test_truncation_is_read_from_the_finish_reason(self):
        """Only finish_reason 'length' marks a truncated answer; a missing reason does not."""
        for finish, truncated in (("length", True), ("stop", False), (None, False)):
            with self.subTest(finish=finish):
                outcome, _ = self.ask(lambda body: chat_reply(finish=finish))
                self.assertIs(outcome[2], truncated)

    def test_missing_usage_counts_zero_completion_tokens(self):
        """Absent, null, or empty usage reports zero tokens instead of failing the gate."""
        payloads = (
            chat_reply(tokens=None),
            {"choices": [{"message": {"content": "Answer: A"}}], "usage": None},
            {"choices": [{"message": {"content": "Answer: A"}}], "usage": {}},
        )
        for payload in payloads:
            with self.subTest(usage=payload.get("usage")):
                outcome, _ = self.ask(lambda body: payload)
                self.assertEqual(outcome[3], 0)

    def test_the_graded_answer_is_the_extracted_letter(self):
        """A correct letter, a wrong letter, and an unparsable answer are three distinct outcomes."""
        for content, expected in (
            ("Answer: D", (True, False)),
            ("Answer: A", (False, False)),
            ("Unclear", (False, True)),
        ):
            with self.subTest(content=content):
                # SAMPLES[2] is labelled D.
                outcome, _ = self.ask(lambda body: chat_reply(content), sample=SAMPLES[2])
                self.assertEqual(outcome[:2], expected)

    def test_a_service_error_aborts_the_gate_instead_of_counting_as_invalid(self):
        """This gate has no retry, so a flaky service fails loudly rather than scoring low."""
        with self.assertRaises(urllib.error.HTTPError):
            self.ask(lambda body: 503)

    def test_an_unusable_response_aborts_the_gate(self):
        """A non-JSON body or a response without choices raises instead of being graded."""
        with self.assertRaises(json.JSONDecodeError):
            self.ask(lambda body: b"<html>502 Bad Gateway</html>")
        with self.assertRaises(KeyError):
            self.ask(lambda body: {"error": "no choices"})


class EvaluateTests(unittest.TestCase):
    """The summary the verifier scores counts correct, invalid, and truncated answers."""

    def evaluate(self, reply, samples=None, **config):
        """Run evaluate() over the fixture samples against a loopback double."""
        with scratch_dir() as directory:
            data = write_dataset(directory, SAMPLES if samples is None else samples)
            with chat_service(reply) as (endpoint, received):
                summary = mmmu.evaluate(
                    endpoint, data, {"served_model_name": "fixture", **config}
                )
        return summary, received

    def test_summary_counts_every_outcome_class(self):
        """Correct, wrong, invalid, and truncated answers land in their own reported rates."""
        replies = {
            SAMPLES[0]["question"]: chat_reply("Answer: A"),
            SAMPLES[1]["question"]: chat_reply("Answer: D", tokens=5),
            SAMPLES[2]["question"]: chat_reply("No idea", "length", tokens=11),
        }
        summary, received = self.evaluate(lambda body: replies[question_of(body)])
        self.assertEqual(summary["num_questions"], 3)
        self.assertEqual(summary["parallel"], mmmu.PARALLEL)
        self.assertEqual(summary["accuracy"], 0.3333)
        self.assertEqual(summary["invalid_rate"], 0.3333)
        self.assertEqual(summary["truncated_rate"], 0.3333)
        self.assertGreater(summary["output_throughput"], 0)
        self.assertEqual(len(received), 3)

    def test_num_questions_limits_the_slice(self):
        """A smoke question count asks only the leading samples and reports that denominator."""
        summary, received = self.evaluate(lambda body: chat_reply("Answer: A"), num_questions=2)
        self.assertEqual(summary["num_questions"], 2)
        self.assertEqual(len(received), 2)
        self.assertEqual(
            {question_of(request["body"]) for request in received},
            {SAMPLES[0]["question"], SAMPLES[1]["question"]},
        )
        self.assertEqual(summary["accuracy"], 0.5)

    def test_a_missing_question_count_evaluates_every_sample(self):
        """The scored configuration passes None, which means the whole dataset."""
        summary, received = self.evaluate(lambda body: chat_reply("Answer: A"), num_questions=None)
        self.assertEqual((summary["num_questions"], len(received)), (3, 3))

    def test_an_empty_slice_is_rejected(self):
        """An empty dataset and a zero question count both fail instead of dividing by zero."""
        with scratch_dir() as directory:
            empty = write_dataset(directory, [])
            with self.assertRaises(ValueError) as rejected:
                mmmu.evaluate("http://127.0.0.1:1", empty, {"served_model_name": "fixture"})
            self.assertIn(str(empty), str(rejected.exception))
            data = write_dataset(directory, SAMPLES)
            with self.assertRaises(ValueError):
                mmmu.evaluate(
                    "http://127.0.0.1:1",
                    data,
                    {"served_model_name": "fixture", "num_questions": 0},
                )

    def test_a_blank_line_in_the_dataset_fails_loudly(self):
        """A damaged dataset raises rather than silently shrinking the question set."""
        with scratch_dir() as directory:
            data = directory / "mmmu_val_mcq.jsonl"
            data.write_text(f"{json.dumps(SAMPLES[0])}\n\n{json.dumps(SAMPLES[1])}\n")
            with self.assertRaises(json.JSONDecodeError):
                mmmu.evaluate("http://127.0.0.1:1", data, {"served_model_name": "fixture"})

    def test_a_service_error_propagates_out_of_the_gate(self):
        """One failed question aborts the run; a partial accuracy is never reported."""
        with self.assertRaises(urllib.error.HTTPError):
            self.evaluate(
                lambda body: 503
                if question_of(body) == SAMPLES[1]["question"]
                else chat_reply("Answer: A")
            )

    def test_questions_are_asked_concurrently(self):
        """The gate keeps PARALLEL requests in flight, which a barrier of that width proves."""
        barrier = threading.Barrier(mmmu.PARALLEL, timeout=60)
        samples = [
            dict(SAMPLES[0], question=f"question {index}") for index in range(mmmu.PARALLEL)
        ]

        def reply(body):
            """Hold each request until PARALLEL of them are being served at once."""
            barrier.wait()
            return chat_reply("Answer: A")

        summary, received = self.evaluate(reply, samples=samples)
        self.assertFalse(barrier.broken)
        self.assertEqual(len(received), mmmu.PARALLEL)
        self.assertEqual(summary["accuracy"], 1.0)

    def test_latency_and_throughput_come_from_the_measured_window(self):
        """Throughput is completion tokens over the wall time of the gate, rounded for the report."""
        outcomes = [(True, False, False, 100), (False, True, False, 50)]
        with scratch_dir() as directory:
            data = write_dataset(directory, SAMPLES[:2])
            with patch.object(mmmu, "ask", side_effect=outcomes), patch.object(
                mmmu.time, "perf_counter", side_effect=[1000.0, 1002.5]
            ):
                summary = mmmu.evaluate(
                    "http://127.0.0.1:1", data, {"served_model_name": "fixture"}
                )
        self.assertEqual(summary["latency_sec"], 2.5)
        self.assertEqual(summary["output_throughput"], 60.0)
        self.assertEqual(summary["accuracy"], 0.5)
        self.assertEqual(summary["invalid_rate"], 0.5)
        self.assertEqual(summary["truncated_rate"], 0.0)


class CommandLineTests(unittest.TestCase):
    """The command line the benchmark job and the agent self-test run writes one summary."""

    def run_main(self, gate, samples=None):
        """Invoke main() with a generated config and return (parsed, raw, printed, requests)."""
        with scratch_dir() as directory:
            data = write_dataset(directory, SAMPLES if samples is None else samples)
            config = directory / "verifier-config.json"
            config.write_text(json.dumps({"served_model_name": "cli-model", "gate": gate}))
            result = directory / "gate-result.json"
            with chat_service(lambda body: chat_reply("Answer: A")) as (endpoint, received):
                argv = ["mmmu_eval.py", endpoint, str(data), str(result), str(config)]
                with patch.object(sys, "argv", argv), contextlib.redirect_stdout(
                    io.StringIO()
                ) as printed:
                    mmmu.main()
            return json.loads(result.read_text()), result.read_text(), printed.getvalue(), received

    def test_the_written_summary_matches_what_is_printed(self):
        """The result file is indented JSON with a trailing newline and the same content as stdout."""
        parsed, raw, printed, received = self.run_main({"kind": "mmmu-openai-chat", "num_questions": 2})
        self.assertEqual(parsed, json.loads(printed))
        self.assertTrue(raw.endswith("\n"))
        self.assertIn('\n  "accuracy"', raw)
        self.assertEqual(parsed["num_questions"], 2)
        self.assertEqual(parsed["accuracy"], 0.5)
        self.assertEqual(len(received), 2)
        self.assertEqual({request["body"]["model"] for request in received}, {"cli-model"})

    def test_a_gate_without_a_question_count_evaluates_everything(self):
        """The scored configuration omits num_questions, so every sample is asked."""
        parsed, _, _, received = self.run_main({"kind": "mmmu-openai-chat"})
        self.assertEqual((parsed["num_questions"], len(received)), (3, 3))

    def test_the_configuration_keys_the_gate_needs_are_required(self):
        """A config missing served_model_name or the gate block fails instead of guessing."""
        for config in ({"gate": {}}, {"served_model_name": "cli-model"}):
            with self.subTest(config=sorted(config)), scratch_dir() as directory:
                data = write_dataset(directory, SAMPLES)
                path = directory / "verifier-config.json"
                path.write_text(json.dumps(config))
                argv = [
                    "mmmu_eval.py",
                    "http://127.0.0.1:1",
                    str(data),
                    str(directory / "out.json"),
                    str(path),
                ]
                with patch.object(sys, "argv", argv), self.assertRaises(KeyError):
                    mmmu.main()

    def test_the_payload_runs_as_a_script(self):
        """The published payload file is executable as the instruction documents it."""
        with scratch_dir() as directory:
            data = write_dataset(directory, SAMPLES)
            config = directory / "verifier-config.json"
            config.write_text(
                json.dumps({"served_model_name": "cli-model", "gate": {"num_questions": 1}})
            )
            result = directory / "gate-result.json"
            with chat_service(lambda body: chat_reply("Answer: A")) as (endpoint, _):
                completed = subprocess.run(
                    [
                        sys.executable,
                        str(payload_file("mmmu_eval.py")),
                        endpoint,
                        str(data),
                        str(result),
                        str(config),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            summary = json.loads(result.read_text())
            self.assertEqual(summary["num_questions"], 1)
            self.assertEqual(summary["accuracy"], 1.0)
            self.assertEqual(json.loads(completed.stdout), summary)


class TaskContractTests(unittest.TestCase):
    """The compiled Qwen3-VL task, its instruction, and the reward formula agree with the gate."""

    @classmethod
    def setUpClass(cls):
        """Read the compiled contract and instruction the task publishes to the agent."""
        cls.config = json.loads((TASK_DIR / "tests/verifier-config.json").read_text())
        cls.instruction = (TASK_DIR / "instruction.md").read_text()

    def test_the_compiled_gate_selects_this_evaluator(self):
        """The only MMMU task routes to this gate kind with a positive question count."""
        gate = self.config["gate"]
        self.assertEqual(gate["kind"], "mmmu-openai-chat")
        self.assertEqual(gate["data"].rsplit("/", 1)[-1], "mmmu_val_mcq.jsonl")
        self.assertIsInstance(gate["num_questions"], int)
        self.assertGreater(gate["num_questions"], 0)

    def test_the_instruction_publishes_the_constants_this_evaluator_uses(self):
        """The agent is told the concurrency, budget, and extraction rule the gate really applies."""
        self.assertIn(f"concurrency {mmmu.PARALLEL}", self.instruction)
        self.assertIn(f"`max_tokens={mmmu.MAX_TOKENS}`", self.instruction)
        self.assertIn("temperature 0, top_p 1", self.instruction)
        self.assertIn("extract 'Answer: $LETTER'", self.instruction)
        center = self.config["gate"]["center"]
        tolerance = self.config["gate"]["tolerance"]
        self.assertIn(f"`{center} ± {tolerance}`", self.instruction)

    def test_the_configured_question_count_bounds_the_requests(self):
        """A larger dataset is truncated to the contract's count, so no extra question is asked."""
        count = self.config["gate"]["num_questions"]
        samples = [dict(SAMPLES[0], question=f"question {index}") for index in range(count + 5)]
        # PARALLEL worker threads call this stub, and a mock's call counter is not thread safe,
        # so the questions asked are recorded by appending to a list instead.
        asked: list[str] = []

        def ask(endpoint, served_model_name, sample):
            """Answer every question correctly and record which one was asked."""
            asked.append(str(sample["question"]))
            return True, False, False, 1

        with scratch_dir() as directory:
            data = write_dataset(directory, samples)
            with patch.object(mmmu, "ask", ask):
                summary = mmmu.evaluate(
                    "http://127.0.0.1:1",
                    data,
                    {
                        "served_model_name": self.config["served_model_name"],
                        "num_questions": count,
                    },
                )
        self.assertEqual(sorted(asked), sorted(sample["question"] for sample in samples[:count]))
        self.assertEqual(summary["num_questions"], count)
        self.assertEqual(summary["accuracy"], 1.0)

    def performance(self, baseline):
        """Build a passing performance block scaled to twice the compiled baseline."""
        return {
            "output_throughput": 2 * baseline,
            "request_success_rate": 1.0,
            "ttft_ms_p50": 1.0,
            "ttft_ms_p99": 2.0,
            "tpot_ms_p50": 3.0,
            "tpot_ms_p99": 4.0,
            "wall_time_sec": 5.0,
        }

    def test_the_gate_band_decides_the_reward(self):
        """Accuracy inside the compiled band pays the throughput ratio; outside it pays zero."""
        center = self.config["gate"]["center"]
        tolerance = self.config["gate"]["tolerance"]
        baseline = self.config["performance_baseline"]["output_throughput"]
        performance = self.performance(baseline)
        for accuracy, accepted in (
            (center, True),
            (round(center - tolerance + 0.001, 4), True),
            (round(center + tolerance - 0.001, 4), True),
            (round(center - tolerance - 0.001, 4), False),
            (round(center + tolerance + 0.001, 4), False),
        ):
            with self.subTest(accuracy=accuracy):
                self.assertIs(
                    _accuracy_passes(accuracy, center, tolerance, "two_sided"), accepted
                )
                rewards = _build_rewards(
                    {"gate": {"accuracy": accuracy}, "performance": performance},
                    baseline,
                    center,
                    tolerance,
                    gate_kind="mmmu-openai-chat",
                )
                self.assertEqual(rewards["accuracy_within_tolerance"], int(accepted))
                self.assertEqual(rewards["performance_score"], 2.0)
                self.assertEqual(rewards["reward"], 2.0 if accepted else 0.0)

    def test_the_band_is_inclusive_in_exact_binary_arithmetic(self):
        """The comparison accepts the edge itself, which only exact binary values can show.

        The published band is written in decimals, and `abs(accuracy - center) <= tolerance`
        is evaluated in binary floating point, so a measured accuracy printed as exactly
        `center + tolerance` can still land a few 1e-17 outside the band. A reviewer reading
        `0.7273 ± 0.05` should treat the edge itself as undecided rather than as accepted;
        the summary rounds accuracy to four decimals, so an edge value is reachable.
        """
        self.assertIs(_accuracy_passes(0.75, 0.5, 0.25, "two_sided"), True)
        self.assertIs(_accuracy_passes(0.25, 0.5, 0.25, "two_sided"), True)
        self.assertIs(_accuracy_passes(0.75 + 2**-20, 0.5, 0.25, "two_sided"), False)
        center = self.config["gate"]["center"]
        tolerance = self.config["gate"]["tolerance"]
        self.assertGreater(abs(round(center + tolerance, 4) - center), tolerance)


if __name__ == "__main__":
    unittest.main()
