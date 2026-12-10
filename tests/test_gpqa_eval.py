"""Hold the GPQA Diamond gate to the simple-evals protocol the reference gate publishes.

Arguments: none. Example: python -m pytest tests/test_gpqa_eval.py -q
Every request is served by a loopback /v1/chat/completions double; no model, accelerator, cloud
credential, or traffic beyond the loopback interface is involved.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from unittest.mock import patch

from schemas.instruction_template import _GPQA_NUM_QUESTIONS, _gate_band, _quick_check
from verify.inference.infer_verifier import _accuracy_passes
from verify.resources import PAYLOADS, payload_file, payload_module

gpqa = payload_module("gpqa_eval.py")

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKDIR = REPO_ROOT / ".agents/workdir"
# The only task that publishes a GPQA reference gate; its scored gate is LongBench v2.
TASK_DIR = REPO_ROOT / "tasks/infer-llada2p1mini-16b"
DATASET = REPO_ROOT / "datasets/gate/gpqa_diamond.jsonl"
KIND = gpqa.GPQA_KINDS[0]
SAMPLES = [json.loads(line) for line in DATASET.read_text().splitlines()]
ANSWERS = {sample["question"]: sample["answer"] for sample in SAMPLES}


def chat_reply(content="Answer: A", finish="stop", tokens=7, **message):
    """Build one chat completion response from content, finish reason, usage, and extra fields."""
    payload: dict[str, object] = {
        "choices": [{"finish_reason": finish, "message": {"content": content, **message}}]
    }
    if tokens is not None:
        payload["usage"] = {"completion_tokens": tokens}
    return payload


def question_of(body: dict) -> str:
    """Return the question of a recorded request using the layout the prompt publishes."""
    return body["messages"][0]["content"].split("\n\n", 1)[1].rsplit("\n\nA) ", 1)[0]


def labelled_reply(body: dict) -> dict:
    """Answer every question with the frozen dataset's own label."""
    return chat_reply(f"Answer: {ANSWERS[question_of(body)]}")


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
    """Write samples as the frozen JSONL the gate reads and return its path."""
    path = directory / "gpqa_diamond.jsonl"
    path.write_text("".join(json.dumps(sample) + "\n" for sample in samples))
    return path


def config_file(directory: Path, config: dict) -> Path:
    """Write a verifier-config.json the evaluator can read and return its path."""
    path = directory / "verifier-config.json"
    path.write_text(json.dumps(config))
    return path


class ConfigTests(unittest.TestCase):
    """The published gate block is the only accepted source of evaluation options."""

    def load(self, served="gate-model", **gate):
        """Read a generated verifier-config.json through the real loader."""
        with scratch_dir() as directory:
            config: dict[str, object] = {"gate": {"kind": KIND, "stop_tokens": [], **gate}}
            if served is not None:
                config["served_model_name"] = served
            return gpqa.load_eval_config(config_file(directory, config))

    def test_the_defaults_match_the_published_protocol(self):
        """A gate that configures nothing asks all 198 questions with the model-card budget."""
        self.assertEqual(
            self.load(),
            {
                "kind": KIND,
                "served_model_name": "gate-model",
                "max_tokens": gpqa.DEFAULT_MAX_TOKENS,
                "num_questions": gpqa.NUM_QUESTIONS,
            },
        )
        self.assertEqual(
            (gpqa.NUM_QUESTIONS, gpqa.PARALLEL, gpqa.DEFAULT_MAX_TOKENS, gpqa.REQUEST_ATTEMPTS),
            (198, 64, 16384, 3),
        )

    def test_explicit_options_pass_through(self):
        """A gate may shorten the run and override the output budget."""
        self.assertEqual(
            self.load(num_questions=10, max_tokens=2048),
            {
                "kind": KIND,
                "served_model_name": "gate-model",
                "max_tokens": 2048,
                "num_questions": 10,
            },
        )

    def test_a_foreign_gate_kind_is_refused(self):
        """Pointing this evaluator at another gate's config fails instead of grading the wrong data."""
        for kind in (
            "gsm8k-openai-chat",
            "longbench-v2-openai-chat",
            "mmmu-openai-chat",
            "gpqa-diamond",
            "",
        ):
            with self.subTest(kind=kind), self.assertRaises(ValueError) as caught:
                self.load(kind=kind)
            self.assertIn("gate.kind must be one of", str(caught.exception))

    def test_the_question_count_must_be_an_integer_within_the_frozen_dataset(self):
        """Only 1..198 is accepted, and a bool is not treated as a question count."""
        for value in (0, -1, 199, 1.5, "10", True, None, [1]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                self.load(num_questions=value)
        for value in (1, gpqa.NUM_QUESTIONS):
            with self.subTest(value=value):
                self.assertEqual(self.load(num_questions=value)["num_questions"], value)

    def test_the_served_model_name_is_required_and_rendered_as_text(self):
        """A missing model name fails loudly; a non-string one is coerced rather than forwarded raw."""
        with self.assertRaises(KeyError):
            self.load(served=None)
        self.assertEqual(self.load(served=7)["served_model_name"], "7")

    def test_the_gate_block_is_required(self):
        """A config without a gate block fails loudly instead of inventing defaults."""
        with scratch_dir() as directory, self.assertRaises(KeyError):
            gpqa.load_eval_config(config_file(directory, {"served_model_name": "gate-model"}))

    def test_the_budget_is_coerced_here_and_validated_later(self):
        """The loader only applies int(); a useless budget is caught by cast_int inside evaluate."""
        for value, expected in (("2048", 2048), (2048.9, 2048), (True, 1), (0, 0), (-5, -5)):
            with self.subTest(value=value):
                self.assertEqual(self.load(max_tokens=value)["max_tokens"], expected)
        with self.assertRaises(ValueError):
            self.load(max_tokens="not-a-number")


class PromptTests(unittest.TestCase):
    """Every question is rendered with the simple-evals single-user-message template."""

    def test_the_prompt_is_the_published_simple_evals_template(self):
        """The rendered text is the instruction block, the question, and four labelled options."""
        sample = {
            "index": "7",
            "question": "Which particle is massless?",
            "options": {"A": "photon", "B": "electron", "C": "proton", "D": "neutron"},
            "answer": "A",
        }
        self.assertEqual(
            gpqa.format_prompt(sample),
            "Answer the following multiple choice question. The last line of your response "
            "should be of the following format: 'Answer: $LETTER' (without quotes) where "
            "LETTER is one of ABCD. Think step by step before answering.\n"
            "\n"
            "Which particle is massless?\n"
            "\n"
            "A) photon\n"
            "B) electron\n"
            "C) proton\n"
            "D) neutron",
        )

    def test_options_are_rendered_as_text(self):
        """Numeric and null options reach the model as text instead of breaking the template."""
        sample = {"question": "q", "options": {"A": 1, "B": 2.5, "C": None, "D": True}, "answer": "A"}
        self.assertEqual(
            gpqa.cast_options(sample), {"A": "1", "B": "2.5", "C": "None", "D": "True"}
        )
        self.assertTrue(gpqa.format_prompt(sample).endswith("\nA) 1\nB) 2.5\nC) None\nD) True"))

    def test_malformed_options_are_refused_with_the_sample_index(self):
        """A sample that is not an A-D multiple choice question fails and names itself."""
        for options in (
            ["photon", "electron"],
            {"A": "a", "B": "b", "C": "c"},
            {"A": "a", "B": "b", "C": "c", "D": "d", "E": "e"},
            {"a": "a", "b": "b", "c": "c", "d": "d"},
            None,
        ):
            with self.subTest(options=options), self.assertRaises(ValueError) as caught:
                gpqa.format_prompt({"index": "42", "question": "q", "options": options})
            self.assertIn("42", str(caught.exception))

    def test_the_question_is_recoverable_from_every_frozen_prompt(self):
        """The layout graders and service doubles rely on holds for all 198 frozen questions."""
        self.assertEqual(
            [question_of({"messages": [{"content": gpqa.format_prompt(s)}]}) for s in SAMPLES],
            [sample["question"] for sample in SAMPLES],
        )

    def test_cast_int_floors_numbers_and_refuses_anything_useless(self):
        """A budget must be a positive number; bools pass as integers because they are integers."""
        self.assertEqual(gpqa.cast_int(2.9), 2)
        self.assertEqual(gpqa.cast_int(True), 1)
        for value in (0, -1, "1024", None, [], float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                gpqa.cast_int(value)


class AnswerExtractionTests(unittest.TestCase):
    """The graded letter comes from the 'Answer: $LETTER' rule and its two fallbacks."""

    def test_the_answer_label_requires_a_colon(self):
        """Unlike the MMMU gate, this evaluator only accepts the colon form simple-evals prints."""
        self.assertEqual(gpqa.extract_answer("Answer: B"), "B")
        self.assertIsNone(gpqa.extract_answer("Answer B"))
        self.assertIsNone(gpqa.extract_answer("The answer is B."))

    def test_the_label_form_is_flexible_and_case_insensitive(self):
        """Case, padding, a dollar sign, parentheses, and a line break around the letter are allowed."""
        cases = {
            "answer:b": "B",
            "ANSWER :$C": "C",
            "Answer:\n(D)": "D",
            "Answer:  D)": "D",
            "Final answer: a": "A",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(gpqa.extract_answer(text), expected)

    def test_the_last_label_wins(self):
        """A model that corrects itself is graded on its final answer."""
        self.assertEqual(gpqa.extract_answer("Answer: A\nwait\nAnswer: C"), "C")

    def test_only_abcd_count_as_letters(self):
        """The frozen dataset has four options, so a fifth letter is an invalid answer."""
        for text in ("Answer: E", "Answer: J", "Answer: 2", "Answer: none", ""):
            with self.subTest(text=text):
                self.assertIsNone(gpqa.extract_answer(text))

    def test_text_before_the_last_thinking_block_is_discarded(self):
        """Only the text after the final </think> is graded, even when reasoning held an answer."""
        self.assertEqual(gpqa.extract_answer("<think>Answer: A</think>\nAnswer: B"), "B")
        self.assertIsNone(gpqa.extract_answer("<think>Answer: A</think>I give up."))
        self.assertEqual(gpqa.extract_answer("Answer: C</think>Answer: D"), "D")
        self.assertIsNone(gpqa.extract_answer("Answer: C</think>no letter here"))

    def test_the_boxed_and_standalone_fallbacks_rank_below_the_label(self):
        """A boxed letter or a bare trailing letter is accepted only when no label is present."""
        self.assertEqual(gpqa.extract_answer("\\boxed{B}"), "B")
        self.assertEqual(gpqa.extract_answer("\\boxed{(C)}"), "C")
        self.assertEqual(gpqa.extract_answer("Answer: A and \\boxed{B}"), "A")
        self.assertEqual(gpqa.extract_answer("long reasoning\n\nC\n"), "C")
        self.assertEqual(gpqa.extract_answer("(D)\n"), "D")
        # Only the labelled pattern carries (?i), so a bare lowercase letter stays invalid.
        self.assertIsNone(gpqa.extract_answer("c\n"))

    def test_prose_after_the_label_keeps_simple_evals_parity(self):
        """A sentence that starts with A-D after the label is read as that letter, as upstream does.

        The published reference band was calibrated with this extractor, so the missing
        lowercase guard that the MMMU gate applies is behaviour to preserve, not a bug to fix:
        tightening it here would move measured accuracy away from the calibrated reference.
        """
        self.assertEqual(gpqa.extract_answer("Answer: According to the figure, it is 3 eV."), "A")
        self.assertEqual(gpqa.extract_answer("Answer: Decreasing the temperature helps."), "D")


class RequestTests(unittest.TestCase):
    """One deterministic request per question, with transport faults retried a fixed number of times."""

    def call(self, reply, max_tokens=256, prompt="question text"):
        """Ask one question through the loopback double and return the recorded interaction."""
        with chat_service(reply) as (endpoint, received):
            with patch.object(gpqa.time, "sleep") as sleep:
                answer, tokens = gpqa.generate_openai_chat(
                    endpoint, prompt, "gate-model", max_tokens
                )
        return answer, tokens, received, [call.args[0] for call in sleep.call_args_list]

    def test_the_request_body_is_the_published_deterministic_contract(self):
        """Temperature 0 and the configured budget are sent; no sampling knob is added."""
        answer, tokens, received, sleeps = self.call(lambda body: chat_reply("Answer: B"))
        self.assertEqual((answer, tokens, sleeps), ("B", 7, []))
        self.assertEqual(len(received), 1)
        self.assertEqual(received[0]["path"], "/v1/chat/completions")
        self.assertEqual(received[0]["content_type"], "application/json")
        self.assertEqual(
            received[0]["body"],
            {
                "model": "gate-model",
                "messages": [{"role": "user", "content": "question text"}],
                "temperature": 0,
                "max_tokens": 256,
                "stream": False,
            },
        )

    def test_a_trailing_slash_on_the_endpoint_is_collapsed(self):
        """An endpoint written with a trailing slash still reaches /v1/chat/completions."""
        with chat_service(lambda body: chat_reply("Answer: A")) as (endpoint, received):
            answer, _ = gpqa.generate_openai_chat(endpoint + "/", "q", "gate-model", 16)
        self.assertEqual(answer, "A")
        self.assertEqual([request["path"] for request in received], ["/v1/chat/completions"])

    def test_system_proxy_settings_are_ignored(self):
        """A proxy exported in the environment cannot divert or break the gate's requests."""
        dead = "http://127.0.0.1:1"
        with patch.dict(
            os.environ, {"http_proxy": dead, "HTTP_PROXY": dead, "ALL_PROXY": dead}
        ):
            # urllib exempts whatever no_proxy lists, and loopback is a common entry, so the
            # exemption is dropped here: only the evaluator's own bypass can save the request.
            for name in ("no_proxy", "NO_PROXY"):
                os.environ.pop(name, None)
            answer, tokens, received, _ = self.call(lambda body: chat_reply("Answer: C"))
        self.assertEqual((answer, tokens, len(received)), ("C", 7, 1))

    def test_the_answer_may_come_from_the_reasoning_channel(self):
        """The visible content is read first, then reasoning_content, then reasoning."""
        cases = (
            (chat_reply("Answer: B"), "B"),
            (chat_reply("", reasoning_content="Answer: C"), "C"),
            (chat_reply("still thinking", reasoning_content="Answer: D"), "D"),
            (chat_reply(None, reasoning="Answer: A"), "A"),
            (chat_reply(None, reasoning_content=None), None),
            (chat_reply("no letter at all"), None),
        )
        for payload, expected in cases:
            with self.subTest(expected=expected):
                answer, tokens, _, _ = self.call(lambda body, p=payload: p)
                # An unparsable answer still reports the tokens the service billed.
                self.assertEqual((answer, tokens), (expected, 7))

    def test_the_usage_block_is_optional(self):
        """A service that omits or mistypes usage counts as zero generated tokens."""
        cases = (
            (chat_reply("Answer: A", tokens=None), 0),
            ({"choices": [{"message": {"content": "Answer: A"}}], "usage": None}, 0),
            ({"choices": [{"message": {"content": "Answer: A"}}], "usage": {}}, 0),
            (
                {
                    "choices": [{"message": {"content": "Answer: A"}}],
                    "usage": {"completion_tokens": "12"},
                },
                12,
            ),
        )
        for payload, expected in cases:
            with self.subTest(expected=expected):
                answer, tokens, _, _ = self.call(lambda body, p=payload: p)
                self.assertEqual((answer, tokens), ("A", expected))

    def test_a_transient_failure_is_retried_and_then_answered(self):
        """Two server errors are survived with a widening backoff before the real answer."""
        attempts: list[int] = []

        def reply(body):
            """Fail the first two attempts, then answer."""
            attempts.append(1)
            return 503 if len(attempts) <= 2 else chat_reply("Answer: D")

        answer, tokens, received, sleeps = self.call(reply)
        self.assertEqual((answer, tokens), ("D", 7))
        self.assertEqual(len(received), gpqa.REQUEST_ATTEMPTS)
        self.assertEqual(sleeps, [5, 10])

    def test_exhausted_retries_count_as_an_invalid_answer(self):
        """A service that never answers yields no letter and no tokens instead of raising.

        The backoff also sleeps after the final attempt, so an unreachable service costs
        5 + 10 + 15 seconds per question on top of the request timeouts.
        """
        answer, tokens, received, sleeps = self.call(lambda body: 503)
        self.assertEqual((answer, tokens), (None, 0))
        self.assertEqual(len(received), gpqa.REQUEST_ATTEMPTS)
        self.assertEqual(sleeps, [5, 10, 15])

    def test_a_malformed_reply_is_indistinguishable_from_a_transport_failure(self):
        """A reply the evaluator cannot parse is retried and then graded invalid, not raised."""
        for payload in (b"not json", {"choices": []}, {"id": "no-choices"}, {"choices": [{}]}):
            with self.subTest(payload=payload):
                answer, tokens, received, sleeps = self.call(lambda body, p=payload: p)
                self.assertEqual((answer, tokens), (None, 0))
                self.assertEqual(len(received), gpqa.REQUEST_ATTEMPTS)
                self.assertEqual(sleeps, [5, 10, 15])


class EvaluateTests(unittest.TestCase):
    """The summary the gate reports is computed from the frozen dataset and the measured window."""

    def run_evaluate(self, reply, samples=None, **eval_config):
        """Evaluate against the loopback double and return (summary, recorded requests)."""
        with scratch_dir() as directory:
            data = write_dataset(directory, SAMPLES if samples is None else samples)
            with chat_service(reply) as (endpoint, received):
                summary = gpqa.evaluate(
                    endpoint, data, {"served_model_name": "gate-model", **eval_config}
                )
            return summary, received

    def test_the_frozen_dataset_matches_the_published_protocol(self):
        """The committed dataset is exactly 198 unique A-D questions with labels in ABCD."""
        self.assertEqual(len(SAMPLES), gpqa.NUM_QUESTIONS)
        self.assertEqual(len(ANSWERS), gpqa.NUM_QUESTIONS)
        self.assertEqual({sample["answer"] for sample in SAMPLES}, set("ABCD"))
        self.assertEqual(
            [sorted(gpqa.cast_options(sample)) for sample in SAMPLES],
            [["A", "B", "C", "D"]] * gpqa.NUM_QUESTIONS,
        )

    def test_a_perfect_run_over_the_frozen_dataset(self):
        """Answering every question with its own label scores 1.0 with nothing invalid."""
        summary, received = self.run_evaluate(labelled_reply)
        self.assertEqual(summary["num_questions"], gpqa.NUM_QUESTIONS)
        self.assertEqual(summary["parallel"], gpqa.PARALLEL)
        self.assertEqual((summary["accuracy"], summary["invalid_rate"]), (1.0, 0.0))
        self.assertEqual(len(received), gpqa.NUM_QUESTIONS)
        self.assertGreater(summary["latency_sec"], 0.0)
        self.assertGreater(summary["output_throughput"], 0.0)

    def test_mixed_outcomes_are_rounded_to_three_decimals(self):
        """One correct, one wrong, and one unparsable answer report a third each."""
        labels = {sample["question"]: sample["answer"] for sample in SAMPLES[:3]}
        questions = list(labels)

        def reply(body):
            """Answer correctly, incorrectly, and unparsably, keyed by question."""
            question = question_of(body)
            if question == questions[0]:
                return chat_reply(f"Answer: {labels[question]}")
            if question == questions[1]:
                wrong = next(letter for letter in "ABCD" if letter != labels[question])
                return chat_reply(f"Answer: {wrong}")
            return chat_reply("I could not decide.")

        summary, received = self.run_evaluate(reply, num_questions=3)
        self.assertEqual(len(received), 3)
        self.assertEqual((summary["accuracy"], summary["invalid_rate"]), (0.333, 0.333))

    def test_the_question_count_bounds_the_requests(self):
        """A shortened run asks the first N frozen questions and nothing else."""
        summary, received = self.run_evaluate(labelled_reply, num_questions=5)
        self.assertEqual(summary["num_questions"], 5)
        self.assertEqual(
            {question_of(request["body"]) for request in received},
            {sample["question"] for sample in SAMPLES[:5]},
        )

    def test_a_dataset_of_the_wrong_size_is_refused(self):
        """A dataset that is not the frozen 198 rows fails instead of grading a subset."""
        for samples in (SAMPLES[:197], SAMPLES + SAMPLES[:1], []):
            with self.subTest(rows=len(samples)), self.assertRaises(ValueError) as caught:
                self.run_evaluate(labelled_reply, samples=samples, num_questions=1)
            self.assertIn(str(gpqa.NUM_QUESTIONS), str(caught.exception))

    def test_a_question_count_outside_the_dataset_is_refused(self):
        """evaluate guards the count itself, so a hand-built eval config cannot overrun the data."""
        for count in (0, -1, gpqa.NUM_QUESTIONS + 1):
            with self.subTest(count=count), self.assertRaises(ValueError):
                self.run_evaluate(labelled_reply, num_questions=count)

    def test_the_configured_budget_reaches_every_request(self):
        """The gate's max_tokens is forwarded verbatim rather than re-derived per request."""
        _, received = self.run_evaluate(labelled_reply, num_questions=4, max_tokens=1234)
        self.assertEqual({request["body"]["max_tokens"] for request in received}, {1234})

    def test_a_useless_budget_is_refused_before_any_request(self):
        """The loader only coerces max_tokens; evaluate is the line of defense that rejects it."""
        with scratch_dir() as directory:
            config = config_file(
                directory,
                {"served_model_name": "gate-model", "gate": {"kind": KIND, "max_tokens": 0}},
            )
            self.assertEqual(gpqa.load_eval_config(config)["max_tokens"], 0)
        with self.assertRaises(ValueError) as caught:
            self.run_evaluate(labelled_reply, num_questions=1, max_tokens=0)
        self.assertIn("max_tokens", str(caught.exception))

    def test_requests_run_at_the_published_concurrency(self):
        """All 64 questions of a full batch are in flight together, as the protocol states."""
        barrier = threading.Barrier(gpqa.PARALLEL, timeout=60)

        def reply(body):
            """Hold every request until the whole published batch has arrived."""
            barrier.wait()
            return labelled_reply(body)

        with patch.object(gpqa.time, "sleep"):
            summary, received = self.run_evaluate(reply, num_questions=gpqa.PARALLEL)
        self.assertEqual(len(received), gpqa.PARALLEL)
        self.assertEqual(summary["accuracy"], 1.0)

    def test_latency_and_throughput_come_from_the_measured_window(self):
        """Throughput is generated tokens over the wall time of the whole batch."""
        with patch.object(gpqa, "generate_openai_chat", return_value=("A", 100)), patch.object(
            gpqa.time, "perf_counter", side_effect=[1000.0, 1002.0]
        ):
            summary = gpqa.evaluate(
                "http://127.0.0.1:1",
                DATASET,
                {"served_model_name": "gate-model", "num_questions": 4},
            )
        self.assertEqual(summary["latency_sec"], 2.0)
        self.assertEqual(summary["output_throughput"], 200.0)


class CommandLineTests(unittest.TestCase):
    """The command line the agent self-test and the quick check run writes one summary."""

    def run_main(self, gate, served="cli-model"):
        """Invoke main() with a generated config and return (parsed, raw, printed, requests)."""
        with scratch_dir() as directory:
            data = write_dataset(directory, SAMPLES)
            config = config_file(directory, {"served_model_name": served, "gate": gate})
            result = directory / "gate-result.json"
            with chat_service(labelled_reply) as (endpoint, received):
                argv = ["gpqa_eval.py", endpoint, str(data), str(result), str(config)]
                with patch.object(sys, "argv", argv), contextlib.redirect_stdout(
                    io.StringIO()
                ) as printed:
                    gpqa.main()
            return json.loads(result.read_text()), result.read_text(), printed.getvalue(), received

    def test_the_written_summary_matches_what_is_printed(self):
        """The result file is indented JSON with a trailing newline and the same content as stdout."""
        parsed, raw, printed, received = self.run_main({"kind": KIND, "num_questions": 2})
        self.assertEqual(parsed, json.loads(printed))
        self.assertTrue(raw.endswith("\n"))
        self.assertIn('\n  "accuracy"', raw)
        self.assertEqual((parsed["num_questions"], parsed["accuracy"]), (2, 1.0))
        self.assertEqual(len(received), 2)
        self.assertEqual({request["body"]["model"] for request in received}, {"cli-model"})

    def test_the_scored_gate_configuration_of_another_task_is_refused(self):
        """Pointing the quick check at the compiled LongBench gate config fails before any request."""
        with self.assertRaises(ValueError):
            gpqa.load_eval_config(TASK_DIR / "tests/verifier-config.json")

    def test_the_payload_runs_as_a_script(self):
        """The published payload file is executable as the instruction documents it."""
        with scratch_dir() as directory:
            data = write_dataset(directory, SAMPLES)
            config = config_file(
                directory,
                {"served_model_name": "cli-model", "gate": {"kind": KIND, "num_questions": 1}},
            )
            result = directory / "gate-result.json"
            with chat_service(labelled_reply) as (endpoint, _):
                completed = subprocess.run(
                    [
                        sys.executable,
                        str(payload_file("gpqa_eval.py")),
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
            self.assertEqual((summary["num_questions"], summary["accuracy"]), (1, 1.0))
            self.assertEqual(json.loads(completed.stdout), summary)


class ReferenceGateContractTests(unittest.TestCase):
    """The reference gate the LLaDA task publishes agrees with this evaluator."""

    @classmethod
    def setUpClass(cls):
        """Read the compiled contract of the only task that publishes a GPQA reference gate."""
        cls.config = json.loads((TASK_DIR / "tests/verifier-config.json").read_text())
        cls.reference = cls.config["gate_gpqa_reference"]

    def test_the_reference_block_selects_this_evaluator_and_dataset(self):
        """The published reference gate names this kind, the frozen dataset, and the default budget."""
        self.assertIn(self.reference["kind"], gpqa.GPQA_KINDS)
        self.assertEqual(self.reference["data"].rsplit("/", 1)[-1], DATASET.name)
        self.assertEqual(self.reference["max_tokens"], gpqa.DEFAULT_MAX_TOKENS)
        self.assertEqual(self.reference["stop_tokens"], [])
        self.assertIsInstance(self.reference["center"], float)
        self.assertIsInstance(self.reference["tolerance"], float)

    def test_the_recorded_reference_accuracy_sits_inside_the_published_band(self):
        """The receipt the task ships would pass its own reference gate."""
        recorded = self.config["performance_baseline"]["gate_reference"]
        self.assertIn(recorded["kind"], gpqa.GPQA_KINDS)
        self.assertIs(
            _accuracy_passes(
                recorded["accuracy"],
                self.reference["center"],
                self.reference["tolerance"],
                "two_sided",
            ),
            True,
        )
        self.assertLess(recorded["invalid_rate"], 0.1)

    def test_the_rendered_quick_check_config_is_loadable_by_this_evaluator(self):
        """The config block the instruction tells the agent to write is accepted verbatim."""
        mounts = {"rsibench": self.reference["data"].rsplit("/", 1)[0]}
        check = _quick_check(self.reference, mounts)
        self.assertEqual(check["script_path"], f"{mounts['rsibench']}/gpqa_eval.py")
        self.assertIn(Path(check["script_path"]).name, PAYLOADS)
        # Mirrors the quick-check heredoc of schemas/templates/instruction.md.tmpl.
        rendered = (
            f'{{"gate": {{"kind": "{check["kind"]}",\n'
            f'          "stop_tokens": {check["stop_tokens_json"]}{check["extra_json"]}}},\n'
            f' "served_model_name": "{self.config["served_model_name"]}"}}'
        )
        with scratch_dir() as directory:
            path = directory / "quick-check-config.json"
            path.write_text(rendered)
            loaded = gpqa.load_eval_config(path)
        self.assertEqual(
            loaded,
            {
                "kind": self.reference["kind"],
                "served_model_name": self.config["served_model_name"],
                "max_tokens": self.reference["max_tokens"],
                "num_questions": gpqa.NUM_QUESTIONS,
            },
        )

    def test_the_published_protocol_and_band_describe_what_the_evaluator_does(self):
        """The question count and band the instruction prints come from this evaluator's constants."""
        mounts = {"rsibench": self.reference["data"].rsplit("/", 1)[0]}
        check = _quick_check(self.reference, mounts)
        self.assertEqual(_GPQA_NUM_QUESTIONS, gpqa.NUM_QUESTIONS)
        self.assertIn(f"{gpqa.NUM_QUESTIONS} questions", check["protocol"])
        self.assertEqual(
            check["band"],
            _gate_band({"center": self.reference["center"], "tolerance": self.reference["tolerance"]}),
        )
        self.assertIn(str(self.reference["center"]), check["band"])
        self.assertIn(str(self.reference["tolerance"]), check["band"])


if __name__ == "__main__":
    unittest.main()
