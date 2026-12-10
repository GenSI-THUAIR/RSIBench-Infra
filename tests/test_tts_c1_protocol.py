"""Hold the single-round C1 Chinese TTS protocol to the contract its task and scorer share.

Arguments: none. Example: python -m pytest tests/test_tts_c1_protocol.py -q
The module under test needs no accelerator, service, or network access: it validates a verifier
configuration, resolves and digest-checks the frozen asset set, and recomputes the rewards Harbor
records. Every asset here is a small opaque file written into a temporary directory, because the
protocol pins asset bytes by digest and never decodes audio itself.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest

from verify.inference.infer_verifier import _build_rewards
from verify.resources import payload_module

protocol = payload_module("tts_c1_protocol.py")

REPO_ROOT = Path(__file__).resolve().parents[1]
# The only task that scores the C1 speech gate.
TASK_DIR = REPO_ROOT / "tasks/infer-qwen3ttsbase-1p7b"
MODEL = "synthetic/tts-protocol-model"
# Case identifier and native reference-audio duration; the protocol reads no samples.
CASES = (("c1", 2.0), ("c2", 3.0), ("c3", 4.0), ("c4", 1.0))
NUMBER_KEYS = ("wer_limit_percent", "request_timeout_sec", "run_timeout_sec", "max_audio_sec")
ASSET_KEYS = ("cases", "reference", "scorer", "asr_weights")
PERCENTILE_KEYS = ("ttfp_ms_p50", "ttfp_ms_p99", "e2e_ms_p50", "e2e_ms_p99", "rtf_p50", "rtf_p99")
# Durations an IEEE double represents exactly, so a boundary case cannot flip on rounding.
SECONDS, WALL_TIME, THROUGHPUT, BASELINE = 10.0, 2.5, 4.0, 2.0
WER_LIMIT = 1.25


def digest(path: Path) -> str:
    """Hash a file without the module under test, so a digest case cannot agree with itself."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pin(path: Path) -> dict:
    """Return the absolute-path and digest pair the protocol accepts for a trusted asset."""
    return {"path": str(path), "sha256": digest(path)}


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def published_case_count() -> int:
    """Return the scored case count of the compiled contract, which conftest builds before use."""
    scoring = json.loads((TASK_DIR / "tests/verifier-config.json").read_text())
    return scoring["tts_benchmark"]["case_count"]


def edit_json(config: dict, key: str, mutate) -> Path:
    """Rewrite one pinned JSON asset in place and re-pin its digest, leaving only the edit visible."""
    ref = config["tts_benchmark"][key]
    path = Path(ref["path"])
    data = json.loads(path.read_text())
    mutate(data)
    write_json(path, data)
    ref["sha256"] = digest(path)
    return path


def edit_cases(config: dict, mutate) -> Path:
    """Rewrite the frozen case rows and keep the count fields of the manifest consistent."""

    def apply(document: dict) -> None:
        mutate(document["cases"])
        document["count"] = len(document["cases"])

    return edit_json(config, "cases", apply)


def build_config(root: Path, *, cases=CASES, calibration=False, baseline=BASELINE,
                 dependencies=False, asset_root=True, output_root=None,
                 wer_limit=WER_LIMIT) -> dict:
    """Write a frozen C1 asset set under root and return the verifier configuration bound to it."""
    assets = root / "tts-c1"
    audio = assets / "audio"
    audio.mkdir(parents=True)
    scorer = assets / "scorer" / "official_run_wer.py"
    scorer.parent.mkdir()
    scorer.write_text("def process_one(hypothesis, truth):\n    return (truth, hypothesis, 0.0, 0, 0, 0)\n")
    weights = root / "asr" / "model.pt"
    weights.parent.mkdir()
    weights.write_bytes(b"synthetic asr weights")
    rows = []
    for index, (case_id, seconds) in enumerate(cases):
        prompt = audio / f"ref-{case_id}.wav"
        prompt.write_bytes(bytes((index + 1, 7)) * 64)
        oracle = audio / f"oracle-{case_id}.wav"
        oracle.write_bytes(bytes((index + 1, 11)) * 64)
        rows.append({"id": case_id, "text": f"text-{case_id}", "ref_text": f"prompt-{case_id}",
                     "oracle_audio_seconds": seconds,
                     "reference_audio_path": f"audio/{prompt.name}",
                     "oracle_audio_path": f"audio/{oracle.name}",
                     "oracle_audio_sha256": digest(oracle)})
    cases_path = assets / "cases.json"
    write_json(cases_path, {"language": "zh", "count": len(rows), "cases": rows})
    reference_path = assets / "oracle.json"
    write_json(reference_path, {"language": "zh", "case_count": len(rows),
                                "metric": {"name": "wer_percent", "value": 0.5}})
    benchmark = {
        "protocol": protocol.PROTOCOL, "calibration_only": calibration, "concurrency": 1,
        "rounds": 1, "warmup_requests": 1, "case_count": len(rows),
        "wer_limit_percent": wer_limit, "request_timeout_sec": 30.0, "run_timeout_sec": 600.0,
        "max_audio_sec": 180.0, "asr_device": "cpu",
        "cases": pin(cases_path), "reference": pin(reference_path),
        "scorer": pin(scorer), "asr_weights": pin(weights),
        "request": {"model": MODEL, "task_type": "Base", "language": "auto",
                    "response_format": "pcm", "stream_format": "audio", "speed": 1.0,
                    "max_new_tokens": 2048, "seed": 42},
    }
    if asset_root:
        benchmark["asset_root"] = str(assets)
    if dependencies:
        lock = assets / "requirements.lock"
        lock.write_text("funasr==1.2.6\n")
        benchmark["dependencies"] = pin(lock)
    if output_root is not None:
        benchmark["output_root"] = str(output_root)
    return {"served_model_name": MODEL,
            "gate": {"kind": "tts-c1-wer", "data": str(cases_path), "center": 1, "tolerance": 0},
            "performance_baseline": {"unit": protocol.UNIT, "higher_is_better": True,
                                     "output_throughput": None if calibration else baseline},
            "tts_benchmark": benchmark}


def build_summary(**performance) -> dict:
    """Return a self-consistent measurement summary, overriding single performance fields."""
    return {
        "protocol": protocol.PROTOCOL,
        "gate": {"passed": True, "accuracy": 1, "wer_percent": 1.0,
                 "wer_limit_percent": WER_LIMIT, "count": len(CASES)},
        "performance": {
            "throughput_unit": protocol.UNIT, "output_throughput": THROUGHPUT,
            "reference_audio_seconds": SECONDS, "wall_time_sec": WALL_TIME,
            "actual_audio_seconds": 9.5, "request_success_rate": 1, "completed": len(CASES),
            "concurrency": 1, "rounds": 1, "ttfp_ms_p50": 120.0, "ttfp_ms_p99": 170.0,
            "e2e_ms_p50": 600.0, "e2e_ms_p99": 850.0, "rtf_p50": 0.1, "rtf_p99": 0.12,
            **performance,
        },
    }


class ProtocolCase(unittest.TestCase):
    """Base class handing each case a private asset tree and freshly written configurations."""

    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="tts-c1-protocol-"))
        self.addCleanup(shutil.rmtree, self.root)
        self.sets = 0

    def config(self, **kwargs) -> dict:
        """Write one more independent asset set under this case's temporary directory."""
        self.sets += 1
        return build_config(self.root / f"set-{self.sets}", **kwargs)


class NumberTests(unittest.TestCase):
    """Only finite JSON numbers pass the shared measurement guard."""

    def test_an_integer_is_accepted_and_widened(self):
        value = protocol.number(3, "value")
        self.assertIsInstance(value, float)
        self.assertEqual(value, 3.0)

    def test_zero_is_a_non_negative_number(self):
        self.assertEqual(protocol.number(0, "value"), 0.0)

    def test_zero_is_rejected_where_a_positive_number_is_required(self):
        with self.assertRaisesRegex(ValueError, "value must be positive"):
            protocol.number(0.0, "value", positive=True)

    def test_a_negative_number_is_rejected(self):
        for value in (-1, -0.5):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "value must be non-negative"):
                    protocol.number(value, "value")

    def test_non_finite_and_non_numeric_values_are_rejected(self):
        # A JSON boolean is not a measurement, so the guard compares exact types.
        for value in (float("nan"), math.inf, -math.inf, "2.0", None, True, [2.0], {"v": 2.0}):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "value must be a finite number"):
                    protocol.number(value, "value")


class DigestTests(unittest.TestCase):
    """Trusted assets are bound to their bytes, whatever their size."""

    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="tts-c1-digest-"))
        self.addCleanup(shutil.rmtree, self.root)

    def test_a_payload_larger_than_one_read_chunk_hashes_to_the_same_digest(self):
        path = self.root / "large.bin"
        payload = (b"rsibench-tts" * 700_000)[: 8 * 1024 * 1024 + 7]
        path.write_bytes(payload)
        self.assertGreater(len(payload), 8 * 1024 * 1024)
        self.assertEqual(protocol.sha256(path), hashlib.sha256(payload).hexdigest())

    def test_asset_returns_the_path_it_verified(self):
        path = self.root / "scorer.py"
        path.write_text("process_one = None\n")
        self.assertEqual(protocol.asset(pin(path)), path)

    def test_asset_rejects_a_replaced_payload(self):
        path = self.root / "weights.pt"
        path.write_bytes(b"original")
        spec = pin(path)
        path.write_bytes(b"replaced")
        with self.assertRaisesRegex(ValueError, "Trusted asset SHA-256 mismatch"):
            protocol.asset(spec)

    def test_asset_requires_the_file_to_be_present(self):
        with self.assertRaises(FileNotFoundError):
            protocol.asset({"path": str(self.root / "absent.json"), "sha256": "0" * 64})


class JsonTests(unittest.TestCase):
    """Manifest parsing accepts strict JSON objects only."""

    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="tts-c1-json-"))
        self.addCleanup(shutil.rmtree, self.root)

    def read(self, text: str) -> dict:
        path = self.root / "document.json"
        path.write_text(text)
        return protocol.read_json(path)

    def test_a_json_object_is_returned_as_a_mapping(self):
        self.assertEqual(self.read('{"language": "zh", "count": 2}'), {"language": "zh", "count": 2})

    def test_a_document_that_is_not_an_object_is_rejected(self):
        for text in ("[]", "3", '"zh"', "null", "true"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "must be a JSON object"):
                    self.read(text)

    def test_the_non_finite_json_extensions_are_rejected(self):
        for literal in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(literal=literal):
                with self.assertRaisesRegex(ValueError, "JSON does not allow"):
                    self.read('{"value": %s}' % literal)

    def test_malformed_json_is_rejected(self):
        with self.assertRaises(json.JSONDecodeError):
            self.read('{"language": "zh",}')


class ShaReferenceTests(unittest.TestCase):
    """Every trusted asset reference names an absolute path and a lower-case SHA-256."""

    def test_a_well_formed_reference_is_accepted(self):
        self.assertIsNone(protocol._validate_sha_ref({"path": "/mnt/x/cases.json", "sha256": "a" * 64}, "cases"))

    def test_a_reference_must_be_a_mapping(self):
        for ref in ([], "", None, 7, ("/mnt/x", "a" * 64)):
            with self.subTest(ref=ref):
                with self.assertRaisesRegex(ValueError, "cases must be a mapping"):
                    protocol._validate_sha_ref(ref, "cases")

    def test_a_reference_without_both_fields_is_rejected(self):
        for ref in ({}, {"path": "/mnt/x/cases.json"}, {"sha256": "a" * 64}):
            with self.subTest(ref=ref):
                with self.assertRaises(KeyError):
                    protocol._validate_sha_ref(ref, "cases")

    def test_the_path_must_be_absolute_and_normalized(self):
        for path in ("cases.json", "mnt/x/cases.json", "/mnt/x/../cases.json", "/mnt/../cases.json"):
            with self.subTest(path=path):
                with self.assertRaisesRegex(ValueError, r"cases\.path must be an absolute normalized path"):
                    protocol._validate_sha_ref({"path": path, "sha256": "a" * 64}, "cases")

    def test_the_digest_must_be_sixty_four_lower_case_hex_characters(self):
        for sha in ("a" * 63, "a" * 65, "A" * 64, "g" * 64, "a" * 63 + "-", "", 7, None, ["a" * 64]):
            with self.subTest(sha=sha):
                with self.assertRaisesRegex(ValueError, r"cases\.sha256 is invalid"):
                    protocol._validate_sha_ref({"path": "/mnt/x/cases.json", "sha256": sha}, "cases")


class ValidateTests(ProtocolCase):
    """The verifier configuration carries a binary gate, a fixed timing shape, and pinned assets."""

    def test_a_valid_configuration_returns_the_benchmark_block_itself(self):
        config = self.config()
        self.assertIs(protocol.validate(config), config["tts_benchmark"])

    def test_the_gate_kind_and_the_protocol_version_must_match(self):
        for mutate in (lambda c: c["gate"].__setitem__("kind", "text-exact"),
                       lambda c: c["tts_benchmark"].__setitem__("protocol", "tts-c1-wer/2")):
            with self.subTest(mutate=mutate):
                config = self.config()
                mutate(config)
                with self.assertRaisesRegex(ValueError, "gate/protocol mismatch"):
                    protocol.validate(config)

    def test_the_gate_must_be_binary(self):
        for center, tolerance in ((0.99, 0), (1, 0.01), (0, 0), (1, 1)):
            with self.subTest(center=center, tolerance=tolerance):
                config = self.config()
                config["gate"].update(center=center, tolerance=tolerance)
                with self.assertRaisesRegex(ValueError, "binary pass/fail gate"):
                    protocol.validate(config)

    def test_the_timing_shape_is_fixed_to_one_serial_round(self):
        for key, value in (("concurrency", 2), ("rounds", 2), ("warmup_requests", 0),
                           ("warmup_requests", 2)):
            with self.subTest(key=key, value=value):
                config = self.config()
                config["tts_benchmark"][key] = value
                with self.assertRaisesRegex(ValueError, "fixes concurrency=1, rounds=1, warmup_requests=1"):
                    protocol.validate(config)

    def test_the_case_count_must_be_a_positive_integer(self):
        for value in (0, -4, 4.0, True, "4", None):
            with self.subTest(value=value):
                config = self.config()
                config["tts_benchmark"]["case_count"] = value
                with self.assertRaisesRegex(ValueError, "case_count must be a positive integer"):
                    protocol.validate(config)

    def test_the_four_budgets_must_be_positive_numbers(self):
        for key in NUMBER_KEYS:
            for value in (0, -1.0, float("nan"), math.inf, "30"):
                with self.subTest(key=key, value=value):
                    config = self.config()
                    config["tts_benchmark"][key] = value
                    with self.assertRaisesRegex(ValueError, key):
                        protocol.validate(config)

    def test_a_missing_budget_is_rejected(self):
        for key in NUMBER_KEYS:
            with self.subTest(key=key):
                config = self.config()
                del config["tts_benchmark"][key]
                with self.assertRaises(KeyError):
                    protocol.validate(config)

    def test_every_trusted_asset_must_be_pinned(self):
        for key in ASSET_KEYS:
            for ref in ({"path": "cases.json", "sha256": "a" * 64},
                        {"path": "/mnt/x/cases.json", "sha256": "A" * 64},
                        "/mnt/x/cases.json"):
                with self.subTest(key=key, ref=ref):
                    config = self.config()
                    config["tts_benchmark"][key] = ref
                    with self.assertRaisesRegex(ValueError, key):
                        protocol.validate(config)

    def test_the_dependency_lock_is_optional_but_pinned_when_present(self):
        self.assertIsNotNone(protocol.validate(self.config(dependencies=True)))
        absent = self.config()
        self.assertNotIn("dependencies", absent["tts_benchmark"])
        self.assertIsNotNone(protocol.validate(absent))
        null = self.config()
        null["tts_benchmark"]["dependencies"] = None
        self.assertIsNotNone(protocol.validate(null))
        invalid = self.config(dependencies=True)
        invalid["tts_benchmark"]["dependencies"]["path"] = "requirements.lock"
        with self.assertRaisesRegex(ValueError, "dependencies"):
            protocol.validate(invalid)

    def test_the_timing_transport_contract_is_fixed(self):
        for key, value in (("response_format", "wav"), ("response_format", "mp3"),
                           ("stream_format", "sse"), ("speed", 1.25), ("speed", 0.9)):
            with self.subTest(key=key, value=value):
                config = self.config()
                config["tts_benchmark"]["request"][key] = value
                with self.assertRaisesRegex(ValueError, "raw PCM streaming at speed=1.0"):
                    protocol.validate(config)

    def test_prompt_text_and_prompt_audio_cannot_come_from_the_configuration(self):
        for key in ("input", "ref_text", "ref_audio"):
            with self.subTest(key=key):
                config = self.config()
                config["tts_benchmark"]["request"][key] = "injected"
                with self.assertRaisesRegex(ValueError, "must come from the frozen manifest"):
                    protocol.validate(config)

    def test_the_requested_model_must_be_the_served_model(self):
        config = self.config()
        config["tts_benchmark"]["request"]["model"] = MODEL + "-other"
        with self.assertRaisesRegex(ValueError, "request.model must match served_model_name"):
            protocol.validate(config)

    def test_the_trusted_driver_transcribes_on_the_cpu_only(self):
        for device in ("cuda", "cuda:0", "CPU", "npu"):
            with self.subTest(device=device):
                config = self.config()
                config["tts_benchmark"]["asr_device"] = device
                with self.assertRaisesRegex(ValueError, "CPU ASR only"):
                    protocol.validate(config)

    def test_the_asset_and_output_roots_must_be_absolute_normalized_paths(self):
        for key in ("asset_root", "output_root"):
            for value in ("relative/assets", "/mnt/x/../assets", ""):
                with self.subTest(key=key, value=value):
                    config = self.config()
                    config["tts_benchmark"][key] = value
                    with self.assertRaisesRegex(ValueError, f"{key} must be an absolute normalized path"):
                        protocol.validate(config)

    def test_the_output_root_is_optional(self):
        self.assertIsNotNone(protocol.validate(self.config(output_root="/tmp/tts-out")))
        null = self.config()
        null["tts_benchmark"]["output_root"] = None
        self.assertIsNotNone(protocol.validate(null))

    def test_the_asset_root_may_be_absent_so_the_manifest_directory_applies(self):
        config = self.config(asset_root=False)
        self.assertNotIn("asset_root", config["tts_benchmark"])
        self.assertIsNotNone(protocol.validate(config))
        null = self.config()
        null["tts_benchmark"]["asset_root"] = None
        self.assertIsNotNone(protocol.validate(null))

    def test_the_calibration_flag_must_be_a_boolean(self):
        for value in (1, 0, "false", None, []):
            with self.subTest(value=value):
                config = self.config()
                config["tts_benchmark"]["calibration_only"] = value
                with self.assertRaisesRegex(ValueError, "calibration_only must be a boolean"):
                    protocol.validate(config)

    def test_calibration_mode_omits_the_performance_baseline(self):
        self.assertIsNotNone(protocol.validate(self.config(calibration=True)))
        populated = self.config(calibration=True)
        populated["performance_baseline"]["output_throughput"] = 9.5
        with self.assertRaisesRegex(ValueError, "Calibration mode cannot populate"):
            protocol.validate(populated)

    def test_scoring_mode_requires_a_positive_baseline(self):
        for value in (None, 0, -1.0, float("nan"), "9.5"):
            with self.subTest(value=value):
                config = self.config()
                config["performance_baseline"]["output_throughput"] = value
                with self.assertRaisesRegex(ValueError, "baseline must be"):
                    protocol.validate(config)

    def test_a_configuration_without_a_baseline_block_is_rejected(self):
        for mutate in (lambda c: c.pop("performance_baseline"),
                       lambda c: c["performance_baseline"].pop("output_throughput"),
                       lambda c: c.pop("tts_benchmark")):
            with self.subTest(mutate=mutate):
                config = self.config()
                mutate(config)
                with self.assertRaises(KeyError):
                    protocol.validate(config)


class CaseAssetTests(ProtocolCase):
    """A case row addresses audio relative to the trusted asset root only."""

    def test_a_relative_path_resolves_under_the_asset_root(self):
        benchmark = self.config()["tts_benchmark"]
        root = Path(benchmark["asset_root"])
        self.assertEqual(protocol.resolve_case_asset("audio/ref-c1.wav", benchmark),
                         root / "audio/ref-c1.wav")
        self.assertEqual(protocol.resolve_case_asset("audio/nested/ref.wav", benchmark),
                         root / "audio/nested/ref.wav")

    def test_the_manifest_directory_applies_when_no_asset_root_is_declared(self):
        for benchmark in (self.config(asset_root=False)["tts_benchmark"],
                          {**self.config()["tts_benchmark"], "asset_root": ""},
                          {**self.config()["tts_benchmark"], "asset_root": None}):
            with self.subTest(asset_root=benchmark.get("asset_root")):
                manifest_dir = Path(benchmark["cases"]["path"]).parent
                self.assertEqual(protocol.resolve_case_asset("audio/ref-c1.wav", benchmark),
                                 manifest_dir / "audio/ref-c1.wav")

    def test_an_absolute_or_escaping_path_is_rejected(self):
        benchmark = self.config()["tts_benchmark"]
        for rel_path in ("", "/etc/passwd", "../outside.wav", "audio/../../outside.wav",
                         "..", "audio/.."):
            with self.subTest(rel_path=rel_path):
                with self.assertRaisesRegex(ValueError, "must be a normalized relative path"):
                    protocol.resolve_case_asset(rel_path, benchmark)


class LoadAssetsTests(ProtocolCase):
    """Loading the frozen case set verifies every pinned byte and every case row."""

    def test_a_frozen_asset_set_loads_every_case_row(self):
        rows = protocol.load_assets(self.config()["tts_benchmark"])
        self.assertEqual([row["id"] for row in rows], [case_id for case_id, _ in CASES])
        self.assertEqual([row["oracle_audio_seconds"] for row in rows],
                         [seconds for _, seconds in CASES])

    def test_a_dependency_lock_is_verified_when_declared(self):
        config = self.config(dependencies=True)
        self.assertEqual(len(protocol.load_assets(config["tts_benchmark"])), len(CASES))
        Path(config["tts_benchmark"]["dependencies"]["path"]).write_text("funasr==1.2.7\n")
        with self.assertRaisesRegex(ValueError, "Trusted asset SHA-256 mismatch"):
            protocol.load_assets(config["tts_benchmark"])

    def test_every_pinned_asset_is_verified(self):
        for key in ASSET_KEYS:
            with self.subTest(key=key):
                config = self.config()
                path = Path(config["tts_benchmark"][key]["path"])
                path.write_bytes(path.read_bytes() + b"\n")
                with self.assertRaisesRegex(ValueError, "Trusted asset SHA-256 mismatch"):
                    protocol.load_assets(config["tts_benchmark"])

    def test_only_a_chinese_case_set_is_accepted(self):
        for key, mutate in (("cases", lambda d: d.__setitem__("language", "en")),
                            ("reference", lambda d: d.__setitem__("language", "en"))):
            with self.subTest(key=key):
                config = self.config()
                edit_json(config, key, mutate)
                with self.assertRaisesRegex(ValueError, "Chinese cases only"):
                    protocol.load_assets(config["tts_benchmark"])

    def test_the_case_count_must_agree_across_the_contract_and_both_manifests(self):
        mutations = {
            "contract": lambda c: c["tts_benchmark"].__setitem__("case_count", len(CASES) + 1),
            "cases-count": lambda c: edit_json(c, "cases", lambda d: d.__setitem__("count", len(CASES) + 1)),
            "cases-rows": lambda c: edit_json(c, "cases", lambda d: d["cases"].pop()),
            "reference-count": lambda c: edit_json(
                c, "reference", lambda d: d.__setitem__("case_count", len(CASES) + 1)),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label):
                config = self.config()
                mutate(config)
                with self.assertRaisesRegex(ValueError, "Frozen case count mismatch"):
                    protocol.load_assets(config["tts_benchmark"])

    def test_a_duplicate_case_identifier_is_rejected(self):
        config = self.config()
        edit_cases(config, lambda rows: rows.__setitem__(1, dict(rows[0])))
        with self.assertRaisesRegex(ValueError, "Duplicate case ID"):
            protocol.load_assets(config["tts_benchmark"])

    def test_a_case_identifier_cannot_name_a_path(self):
        for case_id in ("", "c1/c2", ".", "..", "sub/", "/c1"):
            with self.subTest(case_id=case_id):
                config = self.config()
                edit_cases(config, lambda rows: rows[0].__setitem__("id", case_id))
                with self.assertRaisesRegex(ValueError, "Case id cannot contain path separators"):
                    protocol.load_assets(config["tts_benchmark"])

    def test_the_case_text_and_the_prompt_text_must_carry_content(self):
        for key in ("text", "ref_text"):
            for value in ("", "   ", "\t\n"):
                with self.subTest(key=key, value=value):
                    config = self.config()
                    edit_cases(config, lambda rows: rows[2].__setitem__(key, value))
                    with self.assertRaisesRegex(ValueError, "must be non-empty"):
                        protocol.load_assets(config["tts_benchmark"])

    def test_the_native_reference_duration_must_be_positive(self):
        for value in (0, -2.0, "2.0", None):
            with self.subTest(value=value):
                config = self.config()
                edit_cases(config, lambda rows: rows[1].__setitem__("oracle_audio_seconds", value))
                with self.assertRaisesRegex(ValueError, "oracle_audio_seconds"):
                    protocol.load_assets(config["tts_benchmark"])

    def test_a_non_finite_duration_cannot_enter_the_manifest_at_all(self):
        # A manifest that spells NaN is refused while it is parsed, before any row is inspected,
        # because the throughput numerator is the sum of these durations.
        config = self.config()
        edit_cases(config, lambda rows: rows[1].__setitem__("oracle_audio_seconds", float("nan")))
        with self.assertRaisesRegex(ValueError, "JSON does not allow NaN"):
            protocol.load_assets(config["tts_benchmark"])

    def test_a_missing_prompt_audio_file_is_rejected(self):
        config = self.config()
        benchmark = config["tts_benchmark"]
        rows = json.loads(Path(benchmark["cases"]["path"]).read_text())["cases"]
        protocol.resolve_case_asset(rows[0]["reference_audio_path"], benchmark).unlink()
        with self.assertRaises(FileNotFoundError):
            protocol.load_assets(benchmark)

    def test_a_replaced_oracle_audio_file_is_rejected(self):
        config = self.config()
        benchmark = config["tts_benchmark"]
        rows = json.loads(Path(benchmark["cases"]["path"]).read_text())["cases"]
        oracle = protocol.resolve_case_asset(rows[-1]["oracle_audio_path"], benchmark)
        oracle.write_bytes(oracle.read_bytes() + b"\0")
        with self.assertRaisesRegex(ValueError, "Native oracle audio SHA-256 mismatch"):
            protocol.load_assets(benchmark)

    def test_a_case_row_cannot_address_audio_outside_the_asset_root(self):
        for key in ("reference_audio_path", "oracle_audio_path"):
            with self.subTest(key=key):
                config = self.config()
                edit_cases(config, lambda rows: rows[0].__setitem__(key, "../outside.wav"))
                with self.assertRaisesRegex(ValueError, "must be a normalized relative path"):
                    protocol.load_assets(config["tts_benchmark"])

    def test_the_prompt_audio_is_bound_by_the_mount_manifest_rather_than_the_case_row(self):
        """Only the oracle audio carries a per-case digest; the prompt audio needs to exist here.

        The replayed prompt waveforms stay pinned one layer out: every file of the mounted asset
        set is listed with its size and SHA-256 in the task data manifest, which the Modal input
        identity check and the standalone asset preparation both verify before an evaluation runs.
        """
        config = self.config()
        benchmark = config["tts_benchmark"]
        rows = json.loads(Path(benchmark["cases"]["path"]).read_text())["cases"]
        prompt = protocol.resolve_case_asset(rows[0]["reference_audio_path"], benchmark)
        prompt.write_bytes(b"replaced prompt audio")
        self.assertEqual(len(protocol.load_assets(benchmark)), len(CASES))
        manifest = json.loads((TASK_DIR / "runtimes/open-data.json").read_text())
        waveforms = [entry for entry in manifest["files"] if entry["path"].endswith(".wav")]
        self.assertGreaterEqual(len(waveforms), published_case_count())
        for entry in waveforms:
            self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
            self.assertGreater(entry["bytes"], 0)


class RewardTests(unittest.TestCase):
    """Recorded rewards follow from the gate verdict and the reference-audio throughput ratio."""

    def test_a_calibration_measurement_scores_the_gate_only(self):
        rewards = protocol.rewards(build_summary(), None)
        self.assertNotIn("performance_score", rewards)
        self.assertEqual(rewards, {"reward": 1, "deploy_success": 1, "gate_accuracy": 1,
                                   "accuracy_within_tolerance": 1, "wer_percent": 1.0,
                                   "output_throughput": THROUGHPUT, "request_success_rate": 1,
                                   "benchmark_wall_time_sec": WALL_TIME, "calibration_only": 1,
                                   "ttfp_ms_p50": 120.0, "ttfp_ms_p99": 170.0, "e2e_ms_p50": 600.0,
                                   "e2e_ms_p99": 850.0, "rtf_p50": 0.1, "rtf_p99": 0.12})

    def test_a_scored_measurement_pays_the_throughput_ratio(self):
        rewards = protocol.rewards(build_summary(), BASELINE)
        self.assertEqual(rewards["performance_score"], THROUGHPUT / BASELINE)
        self.assertEqual(rewards["reward"], THROUGHPUT / BASELINE)
        self.assertEqual(rewards["calibration_only"], 0)
        self.assertEqual(rewards["gate_accuracy"], 1)

    def test_a_failed_gate_voids_the_reward_and_keeps_the_measurement(self):
        summary = build_summary()
        summary["gate"].update(passed=False, wer_percent=2.0, accuracy=0)
        rewards = protocol.rewards(summary, BASELINE)
        self.assertEqual(rewards["reward"], 0.0)
        self.assertEqual(rewards["performance_score"], THROUGHPUT / BASELINE)
        self.assertEqual(rewards["gate_accuracy"], 0)
        self.assertEqual(rewards["accuracy_within_tolerance"], 0)
        self.assertEqual(rewards["wer_percent"], 2.0)

    def test_a_failed_gate_in_calibration_mode_scores_zero(self):
        summary = build_summary()
        summary["gate"].update(passed=False, wer_percent=2.0, accuracy=0)
        rewards = protocol.rewards(summary, None)
        self.assertEqual(rewards["reward"], 0)
        self.assertEqual(rewards["calibration_only"], 1)

    def test_the_word_error_rate_passes_exactly_at_the_limit(self):
        summary = build_summary()
        summary["gate"]["wer_percent"] = WER_LIMIT
        self.assertEqual(protocol.rewards(summary, BASELINE)["gate_accuracy"], 1)

    def test_the_recorded_verdict_must_agree_with_the_measured_rate(self):
        for passed, wer in ((True, WER_LIMIT + 0.25), (False, WER_LIMIT), (False, 0.5),
                            (1, 1.0), ("true", 1.0), (None, 1.0)):
            with self.subTest(passed=passed, wer=wer):
                summary = build_summary()
                summary["gate"].update(passed=passed, wer_percent=wer)
                with self.assertRaisesRegex(ValueError, "WER and gate pass verdict disagree"):
                    protocol.rewards(summary, BASELINE)

    def test_the_measured_rate_and_the_limit_must_be_numbers(self):
        for key, value, message in (("wer_percent", -0.5, "WER must be non-negative"),
                                    ("wer_percent", "1.0", "WER must be a finite number"),
                                    ("wer_limit_percent", 0, "wer_limit_percent must be positive"),
                                    ("wer_limit_percent", float("nan"),
                                     "wer_limit_percent must be a finite number")):
            with self.subTest(key=key, value=value):
                summary = build_summary()
                summary["gate"][key] = value
                with self.assertRaisesRegex(ValueError, message):
                    protocol.rewards(summary, BASELINE)

    def test_a_measurement_of_another_protocol_is_rejected(self):
        for value in ("tts-c1-wer/2", "video-reference/1", None):
            with self.subTest(value=value):
                summary = build_summary()
                summary["protocol"] = value
                with self.assertRaisesRegex(ValueError, "Measurement protocol mismatch"):
                    protocol.rewards(summary, BASELINE)

    def test_a_formal_measurement_requires_the_published_unit_and_every_request(self):
        for key, value in (("throughput_unit", "tokens/s"), ("throughput_unit", None),
                           ("request_success_rate", 0.995), ("request_success_rate", 0)):
            with self.subTest(key=key, value=value):
                with self.assertRaisesRegex(ValueError, "100% request success"):
                    protocol.rewards(build_summary(**{key: value}), BASELINE)

    def test_the_scored_case_count_must_equal_the_completed_requests(self):
        for completed in (len(CASES) - 1, len(CASES) + 1, 0, -1, float(len(CASES)), True, None):
            with self.subTest(completed=completed):
                with self.assertRaisesRegex(ValueError, "Scored case count and completed request count disagree"):
                    protocol.rewards(build_summary(completed=completed), BASELINE)

    def test_an_empty_run_cannot_be_scored(self):
        summary = build_summary(completed=0)
        summary["gate"]["count"] = 0
        with self.assertRaisesRegex(ValueError, "Scored case count and completed request count disagree"):
            protocol.rewards(summary, BASELINE)

    def test_the_timing_window_and_its_numerator_must_be_positive(self):
        for key in ("wall_time_sec", "reference_audio_seconds", "output_throughput"):
            for value in (0, -1.0, float("nan"), math.inf, "4.0"):
                with self.subTest(key=key, value=value):
                    with self.assertRaisesRegex(ValueError, key):
                        protocol.rewards(build_summary(**{key: value}), BASELINE)

    def test_the_throughput_must_be_the_ratio_the_protocol_defines(self):
        for throughput in (THROUGHPUT * 1.000001, THROUGHPUT * 0.9, SECONDS, WALL_TIME):
            with self.subTest(throughput=throughput):
                with self.assertRaisesRegex(ValueError, "Throughput disagrees with reference_audio_seconds"):
                    protocol.rewards(build_summary(output_throughput=throughput), BASELINE)

    def test_the_throughput_comparison_tolerates_a_rounding_step(self):
        rewards = protocol.rewards(build_summary(output_throughput=THROUGHPUT * (1 + 1e-13)), None)
        self.assertAlmostEqual(rewards["output_throughput"], THROUGHPUT, places=9)

    def test_every_published_percentile_must_be_a_positive_number(self):
        for key in PERCENTILE_KEYS:
            for value in (0, -1.0, float("nan"), "120"):
                with self.subTest(key=key, value=value):
                    with self.assertRaisesRegex(ValueError, key):
                        protocol.rewards(build_summary(**{key: value}), BASELINE)
            with self.subTest(key=key, value="absent"):
                summary = build_summary()
                del summary["performance"][key]
                with self.assertRaises(KeyError):
                    protocol.rewards(summary, BASELINE)

    def test_the_baseline_must_be_a_positive_number(self):
        for baseline in (0, -2.0, float("nan"), math.inf, "2.0"):
            with self.subTest(baseline=baseline):
                with self.assertRaisesRegex(ValueError, "baseline must be"):
                    protocol.rewards(build_summary(), baseline)

    def test_an_integer_baseline_is_accepted(self):
        self.assertEqual(protocol.rewards(build_summary(), 2)["performance_score"], 2.0)

    def test_the_verifier_routes_the_speech_gate_to_this_protocol(self):
        summary = build_summary()
        # The gate centre and tolerance of the generic path are ignored for this gate kind.
        routed = _build_rewards(summary, BASELINE, 0.0, 0.0, "two_sided", gate_kind="tts-c1-wer")
        self.assertEqual(routed, protocol.rewards(summary, BASELINE))
        self.assertEqual(routed["reward"], THROUGHPUT / BASELINE)


class TaskContractTests(unittest.TestCase):
    """The compiled task artifacts of the C1 speech task satisfy and publish this protocol."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.scoring = json.loads((TASK_DIR / "tests/verifier-config.json").read_text())
        cls.instruction = (TASK_DIR / "instruction.md").read_text()

    def config(self) -> dict:
        return copy.deepcopy(self.scoring)

    def test_the_compiled_configuration_satisfies_the_protocol(self):
        config = self.config()
        benchmark = protocol.validate(config)
        self.assertIs(benchmark, config["tts_benchmark"])
        self.assertEqual(benchmark["case_count"], 202)
        self.assertEqual(benchmark["wer_limit_percent"], 1.4)
        self.assertEqual((benchmark["concurrency"], benchmark["rounds"], benchmark["warmup_requests"]),
                         (1, 1, 1))
        self.assertEqual(benchmark["asr_device"], "cpu")
        self.assertIs(benchmark["calibration_only"], False)
        self.assertEqual(config["performance_baseline"]["unit"], protocol.UNIT)

    def test_the_published_instruction_quotes_the_compiled_contract(self):
        benchmark = self.scoring["tts_benchmark"]
        baseline = self.scoring["performance_baseline"]["output_throughput"]
        for quoted in (f"{benchmark['case_count']} ",
                       f"{benchmark['wer_limit_percent']}%",
                       f"{int(benchmark['request_timeout_sec'])} seconds",
                       f"{int(benchmark['run_timeout_sec'])} seconds",
                       f"{benchmark['warmup_requests']} separate warmup",
                       repr(baseline),
                       protocol.UNIT):
            with self.subTest(quoted=quoted):
                self.assertIn(quoted, self.instruction)

    def test_the_gate_source_publishes_the_limit_it_enforces(self):
        self.assertIn(f"maximum {self.scoring['tts_benchmark']['wer_limit_percent']} percent",
                      self.scoring["gate"]["source"])

    def test_the_recorded_baseline_run_scores_itself_as_one(self):
        baseline = self.scoring["performance_baseline"]
        extra = baseline["extra"]
        summary = {
            "protocol": protocol.PROTOCOL,
            "gate": {"passed": True, "accuracy": 1, "wer_percent": extra["wer_percent"],
                     "wer_limit_percent": self.scoring["tts_benchmark"]["wer_limit_percent"],
                     "count": self.scoring["tts_benchmark"]["case_count"]},
            "performance": {
                "throughput_unit": baseline["unit"],
                "output_throughput": extra["reference_audio_seconds"] / extra["wall_time_sec"],
                "reference_audio_seconds": extra["reference_audio_seconds"],
                "wall_time_sec": extra["wall_time_sec"],
                "request_success_rate": extra["request_success_rate"],
                "completed": self.scoring["tts_benchmark"]["case_count"],
                **{key: extra[key] for key in PERCENTILE_KEYS},
            },
        }
        rewards = protocol.rewards(summary, baseline["output_throughput"])
        self.assertAlmostEqual(rewards["performance_score"], 1.0, places=12)
        self.assertAlmostEqual(rewards["reward"], 1.0, places=12)
        self.assertEqual(rewards["gate_accuracy"], 1)

    def test_a_relaxed_compiled_contract_is_rejected(self):
        mutations = {
            "calibration-with-baseline": lambda c: c["tts_benchmark"].__setitem__("calibration_only", True),
            "concurrent-timing": lambda c: c["tts_benchmark"].__setitem__("concurrency", 2),
            "extra-round": lambda c: c["tts_benchmark"].__setitem__("rounds", 2),
            "disabled-gate": lambda c: c["tts_benchmark"].__setitem__("wer_limit_percent", 0),
            "graded-gate": lambda c: c["gate"].update(center=0.98, tolerance=0.02),
            "other-model": lambda c: c["tts_benchmark"]["request"].__setitem__("model", "other/model"),
            "gpu-asr": lambda c: c["tts_benchmark"].__setitem__("asr_device", "cuda"),
            "unpinned-cases": lambda c: c["tts_benchmark"]["cases"].__setitem__("sha256", "0" * 63),
            "relative-scorer": lambda c: c["tts_benchmark"]["scorer"].__setitem__("path", "scorer.py"),
            "injected-text": lambda c: c["tts_benchmark"]["request"].__setitem__("input", "hello"),
            "non-streaming": lambda c: c["tts_benchmark"]["request"].__setitem__("stream_format", "sse"),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label):
                config = self.config()
                mutate(config)
                with self.assertRaises(ValueError):
                    protocol.validate(config)

    def test_a_shortened_workload_is_caught_against_the_frozen_manifest_not_the_contract(self):
        """Lowering the case count alone passes validation and fails when the assets are loaded.

        Loading the mounted manifest is the layer that compares the contract against the frozen
        case rows, so a shortened workload is rejected on the evaluation node rather than at
        compile time. This offline check demonstrates both halves: the compiled contract accepts
        the lowered count, and a synthetic asset set with the same discrepancy refuses to load.
        """
        config = self.config()
        config["tts_benchmark"]["case_count"] = 20
        self.assertEqual(protocol.validate(config)["case_count"], 20)
        root = Path(tempfile.mkdtemp(prefix="tts-c1-workload-"))
        self.addCleanup(shutil.rmtree, root)
        synthetic = build_config(root)
        synthetic["tts_benchmark"]["case_count"] = len(CASES) - 1
        with self.assertRaisesRegex(ValueError, "Frozen case count mismatch"):
            protocol.load_assets(protocol.validate(synthetic))

if __name__ == "__main__":
    unittest.main()
