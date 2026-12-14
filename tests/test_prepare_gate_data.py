"""The builder that freezes the context-tiered accuracy-gate subsets of LongBench v2.

Arguments: none. Every case synthesizes its own questions in a temporary directory and, where a
tokenizer is needed, builds a tiny real one with the `tokenizers` package, so nothing downloads a
dataset or reads the mounted reference tokenizers; the cases that need that package skip when it is
absent, and the one that measures across worker processes also needs a `fork` start method.

Why this exists: `scripts/prepare/build_longbench_gate_data.py` decides which questions the
accuracy gate of every long-context task ever sees, and the digests it records are what the frozen
mount manifests pin. A tier that silently loses questions, a prompt longer than the serving context
it was selected for, or a record the gate evaluator cannot render would weaken a calibrated gate
without changing any task contract, so the selection rule, the recorded index, and the shape of
each written record are all asserted here. The builder is run by hand, once per frozen subset, so
the sentence it refuses with is the whole of what its operator is given: each refusal is driven by
a case named for the source defect it plants and read back against the module, so a reworded or
newly added refusal cannot ship undriven.

Example:
  python3 -m pytest tests/test_prepare_gate_data.py -q
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
from pathlib import Path
import re
import sys

import pytest

from scripts.prepare import build_longbench_gate_data as builder
from tests.guide_tables import driven, named_cases, rejections, stem
from verify.resources import payload_dir

sys.path.insert(0, str(payload_dir()))
import longbench_eval  # noqa: E402 - the trusted gate payload the builder renders prompts with

ROOT = Path(__file__).resolve().parents[1]
BUILDER = "scripts/prepare/build_longbench_gate_data.py"
SUITE = "tests/test_prepare_gate_data.py"
OFFICIAL_COUNT = 503
CHOICES = ("A", "B", "C", "D")


def official_item(index: int, **overrides) -> dict:
    """One entry in the shape of the official `data.json`."""
    item = {"_id": f"q{index:04d}", "domain": "Single-Document QA", "sub_domain": "Academic",
            "difficulty": "hard", "length": "long", "question": f"question {index}?",
            "choice_A": "first", "choice_B": "second", "choice_C": "third", "choice_D": "fourth",
            "answer": CHOICES[index % 4], "context": f"context {index}", "citation": "unused"}
    item.update(overrides)
    return item


def sample(index: int, tokens: int) -> dict:
    """One converted sample carrying the token count the selection rule reads."""
    return dict(builder.to_sample(official_item(index)), prompt_tokens_max=tokens)


def write_official(tmp_path: Path, count: int = OFFICIAL_COUNT, **overrides) -> Path:
    path = tmp_path / "data.json"
    items = [official_item(index, **overrides) for index in range(count)]
    path.write_text(json.dumps(items))
    return path


def tokenizer_file(tmp_path: Path, name: str, split: str) -> Path:
    """Build a tiny real tokenizer so token counting is exercised, not simulated."""
    tokenizers = pytest.importorskip("tokenizers", reason="tokenizers is not installed")
    from tokenizers.processors import TemplateProcessing

    vocab = {"[UNK]": 0, "[CLS]": 1, "context": 2, "question": 3}
    tokenizer = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    if split == "words-and-punctuation":
        tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    else:
        tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.CharDelimiterSplit(" ")
    tokenizer.post_processor = TemplateProcessing(single="[CLS] $A", special_tokens=[("[CLS]", 1)])
    path = tmp_path / f"{name}.json"
    tokenizer.save(str(path))
    return path


def count_with(path: Path, text: str, special: bool = False) -> int:
    tokenizers = pytest.importorskip("tokenizers", reason="tokenizers is not installed")
    return len(tokenizers.Tokenizer.from_file(str(path)).encode(text, add_special_tokens=special).ids)


# --- Converting the official entries ----------------------------------------------------------


def test_one_official_entry_becomes_a_gate_sample():
    assert builder.to_sample(official_item(7)) == {
        "_id": "q0007", "domain": "Single-Document QA", "sub_domain": "Academic",
        "difficulty": "hard", "length": "long", "question": "question 7?",
        "choices": {"A": "first", "B": "second", "C": "third", "D": "fourth"},
        "answer": "D", "context": "context 7"}


def test_an_unrelated_official_column_is_left_out_of_the_frozen_subset():
    assert "citation" not in builder.to_sample(official_item(0))


def test_the_context_is_carried_over_untouched():
    context = "  leading and trailing space is the evaluator's business  "
    assert builder.to_sample(official_item(0, context=context))["context"] == context


@pytest.mark.parametrize(
    "missing",
    ["_id", "question", "answer", "context", "choice_C", "difficulty"],
    ids=["an_entry_with_no_identifier", "an_entry_with_no_question", "an_entry_with_no_answer",
         "an_entry_with_no_context", "an_entry_missing_one_choice", "an_entry_with_no_difficulty"],
)
def test_an_entry_missing_an_official_field_is_refused(missing):
    item = official_item(0)
    del item[missing]
    with pytest.raises(KeyError) as caught:
        builder.to_sample(item)
    # The column itself, not a substring of it: a bare field name also reads as a piece of the
    # sentences the builder refuses a whole source file with, and would stand in for one of them.
    assert caught.value.args == (missing,), "the refusal names the official column that is absent"


# --- Selecting one tier ------------------------------------------------------------------------


def test_a_tier_takes_the_longest_questions_that_fit_its_cap():
    samples = [sample(index, 1000 + index) for index in range(20)]
    chosen = builder.select_tier(samples, 1009)
    assert sorted(item["_id"] for item in chosen) == [f"q{index:04d}" for index in range(10)]


def test_a_question_exactly_at_the_cap_is_kept_and_one_token_over_is_dropped():
    samples = [sample(0, 1024), sample(1, 1025)]
    assert [item["_id"] for item in builder.select_tier(samples, 1024)] == ["q0000"]


def test_a_tier_is_capped_at_the_published_subset_size():
    samples = [sample(index, 1000) for index in range(builder.PER_TIER + 25)]
    chosen = builder.select_tier(samples, 1000)
    assert len(chosen) == builder.PER_TIER == 100


def test_the_selection_boundary_breaks_ties_by_identifier():
    samples = [sample(index, 1000) for index in range(builder.PER_TIER + 1)]
    chosen = {item["_id"] for item in builder.select_tier(samples, 1000)}
    assert f"q{builder.PER_TIER:04d}" not in chosen, "the last identifier is the one dropped"


def test_every_selected_question_carries_its_position_in_the_file():
    samples = [sample(index, 1000 + index) for index in range(12)]
    chosen = builder.select_tier(samples, 2000)
    assert [item["index"] for item in chosen] == list(range(12))


def test_the_published_order_is_the_seeded_shuffle_and_repeats_exactly():
    samples = [sample(index, 1000 + index) for index in range(12)]
    first = [item["_id"] for item in builder.select_tier(samples, 2000)]
    second = [item["_id"] for item in builder.select_tier(samples, 2000)]
    assert first == second and builder.SEED == 42
    descending = [f"q{index:04d}" for index in reversed(range(12))]
    assert first != descending, "a prefix slice must not be the longest questions only"


def test_selecting_a_tier_leaves_the_converted_samples_alone():
    samples = [sample(index, 1000 + index) for index in range(3)]
    builder.select_tier(samples, 2000)
    assert all("index" not in item for item in samples)


def test_a_cap_that_fits_nothing_selects_nothing():
    assert builder.select_tier([sample(0, 1000)], 999) == []


# --- Counting prompt tokens --------------------------------------------------------------------


def test_a_prompt_is_counted_with_the_named_tokenizer_and_without_special_tokens(tmp_path, monkeypatch):
    path = tokenizer_file(tmp_path, "wide", "words-and-punctuation")
    monkeypatch.setattr(builder, "TOKENIZERS", {"wide": str(path)})
    monkeypatch.setattr(builder, "_tokenizers", {})
    text = "context 1, question 2!"
    assert builder.count_tokens(("wide", text)) == count_with(path, text)
    assert count_with(path, text, special=True) == count_with(path, text) + 1


def test_a_tokenizer_is_loaded_once_per_worker_process(tmp_path, monkeypatch):
    path = tokenizer_file(tmp_path, "wide", "words-and-punctuation")
    monkeypatch.setattr(builder, "TOKENIZERS", {"wide": str(path)})
    monkeypatch.setattr(builder, "_tokenizers", {})
    first = builder.count_tokens(("wide", "context question"))
    path.unlink()
    assert builder.count_tokens(("wide", "context question")) == first
    assert list(builder._tokenizers) == ["wide"]


def test_an_undeclared_tokenizer_name_is_refused(monkeypatch):
    pytest.importorskip("tokenizers", reason="tokenizers is not installed")
    monkeypatch.setattr(builder, "TOKENIZERS", {"wide": "unused"})
    monkeypatch.setattr(builder, "_tokenizers", {})
    with pytest.raises(KeyError, match="narrow"):
        builder.count_tokens(("narrow", "text"))


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
def test_a_prompt_is_measured_by_the_tokenizer_that_makes_it_longest(tmp_path, monkeypatch):
    # The case, not the builder, loads a tokenizer before the pool forks: computing the expected
    # counts here starts the Rust worker threads that make the fork warning fire.
    if multiprocessing.get_start_method() != "fork":
        pytest.skip("the worker pool only inherits the patched tokenizer table through fork")
    wide = tokenizer_file(tmp_path, "wide", "words-and-punctuation")
    narrow = tokenizer_file(tmp_path, "narrow", "spaces-only")
    monkeypatch.setattr(builder, "TOKENIZERS", {"narrow": str(narrow), "wide": str(wide)})
    monkeypatch.setattr(builder, "_tokenizers", {})
    samples = [sample(index, 0) for index in range(3)]
    prompts = [longbench_eval.format_prompt(item) for item in samples]
    expected = [max(count_with(wide, prompt), count_with(narrow, prompt)) for prompt in prompts]
    assert builder.prompt_tokens_max(samples) == expected
    assert expected == [count_with(wide, prompt) for prompt in prompts], "punctuation decides"


# --- Freezing the tiered subsets ---------------------------------------------------------------


def run_builder(tmp_path: Path, monkeypatch, tokens, count: int = OFFICIAL_COUNT, **overrides):
    """Drive the entry point with a stand-in measurement, as the real run needs mounted models."""
    data_json = write_official(tmp_path, count, **overrides)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(builder, "prompt_tokens_max",
                        lambda samples: [tokens(index) for index in range(len(samples))])
    monkeypatch.setattr(sys, "argv", ["build_longbench_gate_data.py", str(data_json), str(out_dir)])
    builder.main()
    return data_json, out_dir


def spread(index: int) -> int:
    """Token counts that leave the smallest tier short of a full subset and the rest capped."""
    return 1000 + index * 400


def read_index(out_dir: Path) -> dict:
    return json.loads((out_dir / f"longbench_v2-gate-index-{builder.VERSION}.json").read_text())


@pytest.mark.parametrize(
    "count",
    [0, 1, 502, 504],
    ids=["a_source_file_with_no_questions", "a_source_file_with_one_question",
         "a_source_file_one_question_short", "a_source_file_one_question_long"],
)
def test_a_source_file_that_is_not_the_official_question_set_is_refused(tmp_path, monkeypatch, count):
    with pytest.raises(ValueError, match=re.escape(
            f"Official LongBench v2 must contain 503 questions, got {count}")):
        run_builder(tmp_path, monkeypatch, spread, count)
    assert not (tmp_path / "out").exists(), "nothing is written before the source is accepted"


def test_the_index_records_the_source_the_subsets_were_cut_from(tmp_path, monkeypatch):
    data_json, out_dir = run_builder(tmp_path, monkeypatch, spread)
    index = read_index(out_dir)
    assert index["source_sha256"] == hashlib.sha256(data_json.read_bytes()).hexdigest()
    assert index["version"] == builder.VERSION == "v1"
    assert (index["seed"], index["per_tier"], index["prompt_ratio"]) == (42, 100, 0.75)
    assert index["tokenizers"] == builder.TOKENIZERS
    assert list(index["tiers"]) == list(builder.TIERS)


def test_every_tier_file_matches_the_identity_the_index_records(tmp_path, monkeypatch):
    _, out_dir = run_builder(tmp_path, monkeypatch, spread)
    index = read_index(out_dir)
    for tier, recorded in index["tiers"].items():
        body = (out_dir / recorded["file"]).read_bytes()
        rows = [json.loads(line) for line in body.decode().split("\n") if line]
        assert recorded["sha256"] == hashlib.sha256(body).hexdigest()
        assert recorded["bytes"] == len(body) and recorded["num_questions"] == len(rows)
        assert recorded["ids"] == [row["_id"] for row in rows]
        assert recorded["file"] == f"longbench_v2-gate-{tier}-{builder.VERSION}.jsonl"
        tokens = [row["prompt_tokens_max"] for row in rows]
        assert (recorded["prompt_tokens_min"], recorded["prompt_tokens_max"]) == (min(tokens), max(tokens))
        assert recorded["prompt_tokens_sum"] == sum(tokens)


def test_no_published_prompt_exceeds_the_context_share_its_tier_reserves(tmp_path, monkeypatch):
    _, out_dir = run_builder(tmp_path, monkeypatch, spread)
    index = read_index(out_dir)
    for tier, recorded in index["tiers"].items():
        assert recorded["context"] == builder.TIERS[tier]
        assert recorded["prompt_cap"] == int(recorded["context"] * 0.75)
        assert recorded["prompt_tokens_max"] <= recorded["prompt_cap"]


def test_the_published_caps_are_the_documented_context_shares(tmp_path, monkeypatch):
    _, out_dir = run_builder(tmp_path, monkeypatch, spread)
    caps = {tier: recorded["prompt_cap"] for tier, recorded in read_index(out_dir)["tiers"].items()}
    assert caps == {"24k": 18432, "64k": 49152, "128k": 98304, "256k": 196608}


def test_a_tier_is_capped_at_the_subset_size_and_a_short_tier_keeps_everything(tmp_path, monkeypatch):
    _, out_dir = run_builder(tmp_path, monkeypatch, spread)
    counts = {tier: recorded["num_questions"] for tier, recorded in read_index(out_dir)["tiers"].items()}
    assert counts == {"24k": 44, "64k": 100, "128k": 100, "256k": 100}


def test_every_published_record_is_one_the_gate_evaluator_can_score(tmp_path, monkeypatch):
    _, out_dir = run_builder(tmp_path, monkeypatch, spread)
    for recorded in read_index(out_dir)["tiers"].values():
        for line in (out_dir / recorded["file"]).read_text().splitlines():
            row = json.loads(line)
            assert longbench_eval.cast_choices(row) == row["choices"]
            assert row["answer"] in CHOICES
            assert row["context"].strip() in longbench_eval.format_prompt(row)


def test_a_context_holding_a_unicode_line_separator_stays_one_record(tmp_path, monkeypatch):
    context = "first part \u2028 second part \u2029 third part"
    _, out_dir = run_builder(tmp_path, monkeypatch, spread, context=context)
    for recorded in read_index(out_dir)["tiers"].values():
        text = (out_dir / recorded["file"]).read_text()
        assert context in text, "the separators are written literally, as the evaluator expects"
        assert len(text.split("\n")) == recorded["num_questions"] + 1
        assert len(text.splitlines()) > recorded["num_questions"], "splitlines would over-count"


def test_a_tier_that_no_question_fits_is_refused_instead_of_published_empty(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="No question fits the 24k prompt cap of 18432 tokens"):
        run_builder(tmp_path, monkeypatch, lambda index: 300000)
    out_dir = tmp_path / "out"
    assert sorted(path.name for path in out_dir.iterdir()) == []


def test_every_refusal_of_the_gate_builder_is_driven_by_a_named_case():
    """The frozen subsets this builder writes are pinned by digest in every long-context manifest,
    so a defect it admits scores a calibrated gate against questions nobody selected. Each refusal
    it spells is therefore driven here by a case named for the source defect it plants, read back
    against the module so a reworded or newly added refusal cannot ship undriven."""
    found = driven(rejections(BUILDER), named_cases(SUITE))

    assert found.read, f"{BUILDER} must build the refusals this suite drives"
    assert [stem(built) for built in found.undriven()] == []
    assert [stem(built) for built in found.positional()] == []
    assert found.unspecific() == {}


def test_the_file_names_the_task_manifests_mount_are_the_names_the_builder_writes():
    published = {f"longbench_v2-gate-{tier}-{builder.VERSION}.jsonl" for tier in builder.TIERS}
    mounted = set()
    for manifest in sorted(ROOT.glob("tasks/*/runtimes/*.json")):
        for entry in json.loads(manifest.read_text()).get("files", []):
            name = Path(entry["path"]).name
            if name.startswith("longbench_v2-gate-"):
                mounted.add(name)
    assert mounted and mounted <= published
