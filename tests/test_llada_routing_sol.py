"""Hold the LLaDA routing recost to the formulas, the gates, and the receipt it publishes.

`scripts/analysis/reprice_llada_routing_sol.py` reprices one audited single-round LLaDA run on an
H200 hardware model. Unlike the four-task recost beside it, it publishes without an external
simulator: the retained AISimulate operator budgets travel inside the committed workload bundle,
and every other phase is a formula written into the calculator itself. The external build is only
ever asked to re-evaluate the retained operators, so that arm is driven against a stand-in build
here, since the real one is not vendored, and the two H200 rates it compares a retained budget
against - which it restates rather than reads - are held to the systems file the published side is
priced from.

The receipt is the reason the calculator is effectively frozen: `docs/evidence/sol/llada.json`
records the SHA-256 of the calculator itself, `docs/evidence/sol/h200.json` pins the receipt
digest, and `assets/sol-presets.json` pins that document in turn. Editing the calculator is
therefore a recost and a republication of all three, never an edit on its own, and the first check
below is what reports that.

Four things are checked separately, because they fail for different reasons:
  * the published receipt against the inputs it records having read in this checkout, including
    the model geometry every inlined formula constant is written against;
  * each phase formula, driven over stand-in workloads on stand-in hardware models whose rates are
    powers of two, so a term can be recomputed from the quantity it charges for;
  * the entry point run as a command: the H20 control it reproduces before publishing, the receipt
    it writes, and the stand-in build it hands the retained operators to;
  * the extractor run over a stand-in native audit directory: the digests it holds its inputs to,
    the shapes it refuses, and the aggregates it writes.
"""
from __future__ import annotations

import ast
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from schemas.sol_presets import sol_reference
from scripts.analysis.reprice_llada_routing_sol import DEFAULT, calculate, extract

ROOT = Path(__file__).resolve().parents[1]
CALCULATOR = ROOT / 'scripts/analysis/reprice_llada_routing_sol.py'
EVIDENCE = ROOT / 'docs/evidence/sol'
RECEIPT = EVIDENCE / 'llada.json'
PUBLISHED = EVIDENCE / 'h200.json'
H200_SYSTEM = EVIDENCE / 'systems/h200_sxm.yaml'
MODEL_CONFIG = EVIDENCE / 'models/infer-llada2p1mini-16b/config.json'
TASK = 'infer-llada2p1mini-16b'

# The H20 side is priced from constants written into the calculator rather than from a systems
# file, because the control it reproduces was captured on that machine.
H20_HARDWARE = {'mem_bw': 4022784000000, 'bfloat16_tc_flops': 148e12, 'fp32_flops': 44e12}

# The geometry every inlined formula constant is written against, read from the model
# configuration committed beside the workload. A revision that changes any of it is a recost.
GEOMETRY = json.loads(MODEL_CONFIG.read_text())
HIDDEN = GEOMETRY['hidden_size']
VOCAB = GEOMETRY['vocab_size']
HEADS = GEOMETRY['num_attention_heads']
KV_HEADS = GEOMETRY['num_key_value_heads']
HEAD_DIM = GEOMETRY['head_dim']
KV_CHANNELS = KV_HEADS * HEAD_DIM
EXPERTS = GEOMETRY['num_experts']
EXPERTS_PER_TOKEN = GEOMETRY['num_experts_per_tok']
EXPERT_WIDTH = GEOMETRY['moe_intermediate_size']
BLOCKS = GEOMETRY['num_hidden_layers']
ROUTED_LAYERS = BLOCKS - GEOMETRY['first_k_dense_replace']
# The masked block the single-round protocol denoises. This is a protocol choice recorded in every
# captured forward shape, not model geometry, so it stays written here.
QUERY = 32

# Stand-in hardware models. Every rate is a power of two so a term recomputed here is bit for bit
# the term the calculator reports. ROUTER_PROBE differs from STAND_IN only in its FP32 peak, which
# is slow enough to make the router the one phase that is compute bound on it.
STAND_IN = {'mem_bw': 2.0 ** 40, 'bfloat16_tc_flops': 2.0 ** 50, 'fp32_flops': 2.0 ** 46}
ROUTER_PROBE = dict(STAND_IN, fp32_flops=2.0 ** 30)

# The phases the committed bundle publishes, in the order the calculator assembles them: the
# retained operator rows of a capture first, then the formulas, then sampling.
RETAINED_PHASES = ('context_embedding', 'context_add_norm_1', 'context_qkv_gemm',
                   'context_proj_gemm', 'context_add_norm_2', 'context_dense_gate_up_gemm',
                   'context_dense_act_gate', 'context_dense_ffn2_gemm',
                   'context_shared_gate_up_gemm', 'context_shared_act_gate',
                   'context_shared_ffn2_gemm', 'context_moe_pre_dispatch',
                   'context_moe_post_dispatch')
FORMULA_PHASES = ('block_bidirectional_attention', 'qk_norm_partial_rope_kv_write',
                  'full_logits_projection', 'final_norm', 'logits_fp32_cast', 'router_fp32_gemm',
                  'router_precision_casts', 'context_moe')
SAMPLING_PHASES = ('sampling_argmax', 'sampling_softmax', 'sampling_gather_threshold_edit')


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def h200_hardware() -> dict:
    return yaml.safe_load(H200_SYSTEM.read_text())['gpu']


def restated_check_rates() -> dict:
    """The two rates `check_operators` writes into the budget it expects a build to report.

    `calculate` reads its rates from the committed systems file; the independent arm restates them,
    so reading the literals back out of the source is the only way to compare the two. The reading
    is deliberately narrow: the one `max` of that function whose arguments are both divisions, which
    are the roofline limbs in the order the calculator prices them.
    """
    [function] = [node for node in ast.parse(CALCULATOR.read_text()).body
                  if isinstance(node, ast.FunctionDef) and node.name == 'check_operators']
    [limbs] = [node.args for node in ast.walk(function)
               if isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'max'
               and all(isinstance(argument, ast.BinOp) and isinstance(argument.op, ast.Div)
                       for argument in node.args)]
    assert all(isinstance(limb.right, ast.Constant) for limb in limbs), limbs
    return dict(zip(('bfloat16_tc_flops', 'mem_bw'), [limb.right.value for limb in limbs]))


def committed_workload() -> dict:
    return json.loads(gzip.decompress(DEFAULT.read_bytes()))


def published_row() -> dict:
    [row] = [item for item in json.loads(PUBLISHED.read_text())['results']
             if item['task'] == TASK]
    return row


def roofline(flops: float, memory: float, hardware: dict, peak: str = 'bfloat16_tc_flops'):
    """Milliseconds at whichever limb of the roofline is slower, the way the calculator prices."""
    return max(flops / hardware[peak], memory / hardware['mem_bw']) * 1000


def traffic(memory: float, hardware: dict) -> float:
    """Milliseconds for a phase the calculator charges bytes for and no arithmetic."""
    return memory / hardware['mem_bw'] * 1000


# --------------------------------------------------------------------------------------------
# The published receipt against the inputs it names in this checkout
# --------------------------------------------------------------------------------------------


def test_the_receipt_names_the_calculator_and_input_bytes_in_this_checkout():
    """The calculator, the workload bundle, and the H200 hardware model are the calculation
    identity. Editing any of them is a recost: rerun it, republish `llada.json`, update the
    receipt digest in `h200.json`, and update the evidence digest in `assets/sol-presets.json`."""
    receipt = json.loads(RECEIPT.read_text())
    assert receipt['source_sha256']['calculator'] == digest(CALCULATOR)
    assert receipt['source_sha256']['workload'] == digest(DEFAULT)
    assert receipt['source_sha256']['h200_system'] == digest(H200_SYSTEM)


def test_the_published_evidence_document_pins_the_receipt_digest():
    document = json.loads(PUBLISHED.read_text())
    assert 'llada.json' in document['calculation_receipts']
    for name, value in document['calculation_receipts'].items():
        assert digest(EVIDENCE / name) == value, name


def test_the_geometry_the_formulas_are_written_against_is_the_committed_model_config():
    """Every magic number in the formulas is one of these. The model configuration the receipt
    digests is the only place they are declared, so a revision bump reports here first."""
    assert (HIDDEN, VOCAB, HEADS, KV_HEADS, HEAD_DIM) == (2048, 157184, 16, 4, 128)
    assert (EXPERTS, EXPERTS_PER_TOKEN, EXPERT_WIDTH) == (256, 8, 512)
    assert (BLOCKS, ROUTED_LAYERS) == (20, 19)
    assert HEADS * HEAD_DIM == HIDDEN and KV_CHANNELS == 512
    receipt = json.loads(RECEIPT.read_text())
    assert receipt['independent_operator_check']['model_sha256'] == digest(MODEL_CONFIG)


def test_the_receipt_recomputes_from_the_committed_bundle_phase_for_phase():
    """Both hardware recosts follow from the committed bundle and the two hardware models, so the
    document can be reproduced here without the original audit directory."""
    workload, receipt = committed_workload(), json.loads(RECEIPT.read_text())
    for side, hardware in (('h20', H20_HARDWARE), ('h200', h200_hardware())):
        recost = calculate(workload, hardware)
        assert receipt[side]['phase_ms'] == recost['phase_ms']
        assert receipt[side]['per_layer_moe_ms'] == recost['per_layer_moe_ms']
        assert receipt[side]['total_ms'] == recost['total_ms']
        assert receipt[side]['sol_throughput_estimate'] == recost['sol_throughput_estimate']
    assert receipt['sol_throughput_estimate'] == receipt['h200']['sol_throughput_estimate']
    assert receipt['h20_reproduction_error_ms'] == (receipt['h20']['total_ms']
                                                   - workload['h20_reference_ms'])


def test_the_receipt_reports_the_native_counts_the_bundle_carries():
    workload, receipt = committed_workload(), json.loads(RECEIPT.read_text())
    assert receipt['task'] == workload['task'] == TASK
    assert receipt['native_forward_count'] == workload['forward_count']
    assert receipt['moe_layer_histograms'] == ROUTED_LAYERS * workload['forward_count']
    assert receipt['output_tokens'] == workload['output_tokens']
    assert receipt['completed_requests'] == workload['completed_requests']
    assert len(workload['layer_unique_expert_histograms']) == ROUTED_LAYERS
    assert receipt['independent_operator_check']['contexts'] == len(workload['contexts'])


def test_the_receipt_names_the_hardware_parameters_it_priced_the_h200_side_with():
    receipt = json.loads(RECEIPT.read_text())
    assert receipt['hardware_parameters'] == {key: h200_hardware()[key] for key in H20_HARDWARE}


def test_the_receipt_withholds_a_native_h200_capture_and_a_physical_traffic_claim():
    """The three flags are what keep an analytical estimate from reading as a measurement."""
    receipt = json.loads(RECEIPT.read_text())
    assert receipt['moe_routing_validated'] is True
    assert receipt['physical_hbm_traffic_validated'] is False
    assert receipt['native_h200_capture'] is False
    assert receipt['official_reward'] is None
    assert receipt['status'] == 'native_single_round_routing_analytical'
    assert 'not native H200 execution' in receipt['limitation']


def test_every_receipt_field_is_republished_verbatim_in_the_evidence_row():
    """`h200.json` carries the receipt field for field and adds the baseline-derived columns, so a
    recost that is not republished shows up as a field that disagrees rather than as a stale row."""
    receipt, row = json.loads(RECEIPT.read_text()), published_row()
    assert {key: row[key] for key in receipt} == receipt
    assert set(row) - set(receipt) == {'baseline_source', 'baseline_source_sha256',
                                       'h200_baseline_throughput', 'sol_baseline_ratio_estimate'}
    assert row['sol_baseline_ratio_estimate'] == (receipt['sol_throughput_estimate']
                                                  / row['h200_baseline_throughput'])


def test_the_preset_carries_the_published_row_to_the_scorer():
    preset = sol_reference(TASK, 'H200')
    receipt = json.loads(RECEIPT.read_text())
    assert preset['sol_throughput_estimate'] == receipt['sol_throughput_estimate']
    assert preset['unit'] == receipt['unit'] == 'tokens/s'
    assert preset['protocol'] == receipt['protocol'] == 'single_round_140_requests'
    assert preset['evidence_status'] == receipt['status']
    assert preset['limitations'] == receipt['limitation']


def test_native_h20_control_and_h200_component_costs():
    workload = committed_workload()
    h20 = calculate(workload, H20_HARDWARE)
    assert h20['sol_throughput_estimate'] == pytest.approx(642.2888515233753, rel=1e-10)
    assert h20['phase_ms'] == pytest.approx(workload['h20_reference_phase_ms'], rel=1e-10)
    h200 = calculate(workload, h200_hardware())
    # All observed expert counts are bandwidth-bound on H200. Independently
    # total bytes over the 768,702 layer calls, rather than summing per-op costs.
    histograms = workload['layer_unique_expert_histograms']
    calls = sum(sum(h.values()) for h in histograms)
    experts = sum(int(u) * n for h in histograms for u, n in h.items())
    assert calls == 768702
    assert h200['phase_ms']['context_moe'] == pytest.approx(
        (experts * 6291456 + calls * 2883584) / 4.8e12 * 1000)
    assert h200['total_ms'] == pytest.approx(sum(h200['phase_ms'].values()))
    assert h200['sol_throughput_estimate'] == pytest.approx(57329000 / h200['total_ms'])
    preset = sol_reference(workload['task'], 'H200')
    assert preset['protocol'] == 'single_round_140_requests'
    assert preset['sol_throughput_estimate'] == h200['sol_throughput_estimate']


def test_recalculation_receipts_and_inputs_are_bound():
    directory = EVIDENCE
    receipt = json.loads((directory / 'h200.json').read_text())
    for name, value in receipt['calculation_receipts'].items():
        assert digest(directory / name) == value
    llada = json.loads((directory / 'llada.json').read_text())
    assert digest(DEFAULT) == llada['source_sha256']['workload']
    assert digest(CALCULATOR) == llada['source_sha256']['calculator']
    assert llada['independent_operator_check']['passed']
    assert llada['independent_operator_check']['operator_checks'] == 12987
    assert llada['native_h200_capture'] is False


def test_the_committed_bundle_publishes_exactly_the_phases_the_calculator_assembles():
    """A new term is a new phase name, and a phase name is what the receipt, the reference phase
    table, and the gate the entry point applies before publishing are all keyed by. The recorded
    reference keeps the MoE phase in its captured graph position while the recost appends it after
    the formulas, so the two agree on names and not on order."""
    workload = committed_workload()
    assert tuple(calculate(workload, H20_HARDWARE)['phase_ms']) == (
        *RETAINED_PHASES, *FORMULA_PHASES, *SAMPLING_PHASES)
    assert tuple(workload['h20_reference_phase_ms']) == (
        *RETAINED_PHASES[:12], 'context_moe', RETAINED_PHASES[12], *FORMULA_PHASES[:7],
        *SAMPLING_PHASES)
    assert set(RETAINED_PHASES).isdisjoint(FORMULA_PHASES + SAMPLING_PHASES)


# --------------------------------------------------------------------------------------------
# The formulas, driven over stand-in workloads
# --------------------------------------------------------------------------------------------


def context(past: int, count: int = 1, operations=()) -> dict:
    """One capture row: the retained operator budgets priced at a given past-context length."""
    return {str(past): {'count': count, 'operations': [list(row) for row in operations]}}


def stand_in_workload(contexts: dict, *, histograms=None, sampling_count: int = 0,
                      output_tokens: int = 1024, task: str = 'infer-stand-in-1b') -> dict:
    """A bundle in the shape the extractor writes, carrying only what `calculate` reads."""
    forwards = sum(row['count'] for row in contexts.values())
    if histograms is None:
        histograms = [{str(EXPERTS_PER_TOKEN): forwards} for _ in range(ROUTED_LAYERS)]
    return {'task': task, 'output_tokens': output_tokens, 'completed_requests': 1,
            'forward_count': forwards, 'sampling_count': sampling_count, 'contexts': contexts,
            'layer_unique_expert_histograms': histograms, 'h20_reference_ms': 0.0,
            'h20_reference_phase_ms': {}, 'source_sha256': {},
            'method': 'Stand-in aggregates written for these checks.'}


def phases(contexts: dict, hardware: dict = STAND_IN, **fields) -> dict:
    return calculate(stand_in_workload(contexts, **fields), hardware)['phase_ms']


def moe_call_ms(unique: int, hardware: dict) -> float:
    """One routed layer of one forward: three GEMMs over the selected experts, the activations
    they read and write, and one read of each distinct expert's three BF16 matrices."""
    flops = 2 * 3 * QUERY * EXPERTS_PER_TOKEN * HIDDEN * EXPERT_WIDTH
    memory = (2 * (2 * QUERY * EXPERTS_PER_TOKEN * HIDDEN
                   + 3 * QUERY * EXPERTS_PER_TOKEN * EXPERT_WIDTH)
              + unique * 3 * HIDDEN * EXPERT_WIDTH * 2)
    return roofline(flops, memory, hardware)


def test_each_retained_operator_row_is_priced_at_the_roofline_of_the_budget_it_records():
    """A retained row carries the FLOPs and the bytes AISimulate charged that operator; the recost
    reprices it by moving the same work onto the hardware model it is handed."""
    rows = [['stand_in_memory_bound', 2.0 ** 20, 2.0 ** 39],
            ['stand_in_math_bound', 2.0 ** 51, 2.0 ** 20],
            ['stand_in_free', 0.0, 0.0]]
    measured = phases(context(64, 1, rows))
    assert measured['stand_in_memory_bound'] == 500.0
    assert measured['stand_in_math_bound'] == 2000.0
    assert measured['stand_in_free'] == 0.0


def test_a_retained_operator_row_is_charged_once_for_every_forward_the_capture_counted():
    """A capture row stands for every forward observed at that past length, so its cost is the
    weight the row carries, not one call."""
    rows = [['stand_in_memory_bound', 0.0, 2.0 ** 39]]
    assert phases(context(64, 3, rows))['stand_in_memory_bound'] == 1500.0
    assert phases({**context(64, 3, rows), **context(128, 5, rows)})[
        'stand_in_memory_bound'] == 4000.0


def test_the_arithmetic_limb_of_a_retained_row_is_priced_at_the_bf16_tensor_core_peak():
    """The retained rows are BF16 GEMMs or ideal byte traffic, so the FP32 peak must not price
    them; only the router does arithmetic the calculator charges at the FP32 rate."""
    rows = [['stand_in_math_bound', 2.0 ** 51, 2.0 ** 20]]
    assert phases(context(64, 1, rows))['stand_in_math_bound'] == 2000.0
    assert phases(context(64, 1, rows), ROUTER_PROBE)['stand_in_math_bound'] == 2000.0


def test_the_block_attention_phase_prices_every_block_over_the_full_context():
    """Bidirectional attention reads the whole sequence: the masked block attends to the context
    before it and to itself, so the cost grows with the past length the capture recorded."""
    for past in (64, 4096):
        full = past + QUERY
        expected = BLOCKS * roofline(
            4 * HEADS * HEAD_DIM * QUERY * full,
            2 * (2 * HEADS * QUERY * HEAD_DIM + 2 * KV_HEADS * full * HEAD_DIM), STAND_IN)
        assert phases(context(past))['block_bidirectional_attention'] == expected
    assert (phases(context(4096))['block_bidirectional_attention']
            > phases(context(64))['block_bidirectional_attention'])


def test_either_roofline_limb_of_the_block_attention_phase_can_set_its_cost():
    """How much of the context the block attends to is fixed by the capture, but whether reading
    the cache or multiplying it dominates is a property of the hardware model: the phase does at
    most 128 FLOPs per byte of cache it reads, so it is bandwidth bound on a machine balanced
    above that and compute bound on one balanced below it."""
    balanced_low = dict(STAND_IN, bfloat16_tc_flops=2.0 ** 44)
    full = 64 + QUERY
    flops = BLOCKS * 4 * HEADS * HEAD_DIM * QUERY * full
    memory = BLOCKS * 2 * (2 * HEADS * QUERY * HEAD_DIM + 2 * KV_HEADS * full * HEAD_DIM)
    assert phases(context(64))['block_bidirectional_attention'] == traffic(memory, STAND_IN)
    assert (phases(context(64), balanced_low)['block_bidirectional_attention']
            == flops / balanced_low['bfloat16_tc_flops'] * 1000)


def test_the_qk_norm_and_kv_write_phase_charges_bytes_and_does_not_follow_the_context():
    """The phase touches the block being denoised, never the past, so one capture row costs the
    same whatever past length it was observed at."""
    channels = HIDDEN + KV_CHANNELS
    expected = traffic(BLOCKS * QUERY * (8 * channels + 4 * 0.5 * channels
                                         + 2 * 2 * KV_CHANNELS), STAND_IN)
    for past in (0, 64, 4096):
        assert phases(context(past))['qk_norm_partial_rope_kv_write'] == expected


def test_the_full_logits_projection_is_priced_over_the_whole_vocabulary():
    """LLaDA projects every position of the block onto the full vocabulary each forward, so the
    weights, the activations, and the logits are all charged."""
    expected = roofline(2 * QUERY * VOCAB * HIDDEN,
                        2 * (QUERY * HIDDEN + HIDDEN * VOCAB + QUERY * VOCAB), STAND_IN)
    assert phases(context(64))['full_logits_projection'] == expected


def test_the_final_norm_phase_charges_the_residual_stream_and_its_weights():
    expected = traffic(8 * QUERY * HIDDEN + 2 * HIDDEN, STAND_IN)
    assert phases(context(64))['final_norm'] == expected


def test_the_logits_cast_phase_charges_a_bf16_read_and_an_fp32_write_of_every_logit():
    """The captured forwards record FP32 logits, which is what makes this phase and the FP32
    sampling phases part of the cost at all."""
    expected = traffic(QUERY * VOCAB * (2 + 4), STAND_IN)
    assert phases(context(64))['logits_fp32_cast'] == expected


def test_the_router_phase_is_the_only_one_priced_at_the_fp32_peak():
    """The router is strict FP32, so it is the one phase that moves when only the FP32 peak of the
    hardware model changes. Everything else is BF16 arithmetic or byte traffic."""
    rows = [['stand_in_math_bound', 2.0 ** 51, 2.0 ** 20]]
    measured, probed = phases(context(64, 1, rows)), phases(context(64, 1, rows), ROUTER_PROBE)
    assert {name for name in measured if measured[name] != probed[name]} == {'router_fp32_gemm'}
    assert probed['router_fp32_gemm'] == ROUTED_LAYERS * roofline(
        2 * QUERY * EXPERTS * HIDDEN,
        4 * (QUERY * HIDDEN + HIDDEN * EXPERTS + QUERY * EXPERTS), ROUTER_PROBE, 'fp32_flops')


def test_the_router_cast_phase_charges_every_routed_layer():
    expected = traffic(ROUTED_LAYERS * 6 * QUERY * (HIDDEN + EXPERTS), STAND_IN)
    assert phases(context(64))['router_precision_casts'] == expected


def test_the_moe_phase_is_summed_per_routed_layer_from_the_expert_counts_it_observed():
    """The MoE cost is the only phase the recost rebuilds from the native routing record: each
    routed layer is totalled over its own histogram of distinct expert counts."""
    histograms = [{'8': 3, '40': 1} for _ in range(ROUTED_LAYERS)]
    workload = stand_in_workload(context(64, 4), histograms=histograms)
    recost = calculate(workload, STAND_IN)
    layer = 3 * moe_call_ms(8, STAND_IN) + 1 * moe_call_ms(40, STAND_IN)
    assert recost['per_layer_moe_ms'] == pytest.approx([layer] * ROUTED_LAYERS, rel=1e-12)
    assert recost['phase_ms']['context_moe'] == pytest.approx(layer * ROUTED_LAYERS, rel=1e-12)


def test_the_moe_phase_charges_one_read_of_each_distinct_expert_a_forward_touched():
    """Every accessed expert weight is assumed read once per forward, which is the assumption the
    receipt publishes as a limitation. A forward that touched more experts costs more."""
    one = moe_call_ms(EXPERTS_PER_TOKEN, STAND_IN)
    many = moe_call_ms(EXPERTS, STAND_IN)
    assert many - one == (EXPERTS - EXPERTS_PER_TOKEN) * 3 * HIDDEN * EXPERT_WIDTH * 2 / (
        STAND_IN['mem_bw']) * 1000
    busy = [{str(EXPERTS): 1} for _ in range(ROUTED_LAYERS)]
    idle = [{str(EXPERTS_PER_TOKEN): 1} for _ in range(ROUTED_LAYERS)]
    assert (phases(context(64), histograms=busy)['context_moe']
            == pytest.approx(ROUTED_LAYERS * many, rel=1e-12))
    assert (phases(context(64), histograms=idle)['context_moe']
            == pytest.approx(ROUTED_LAYERS * one, rel=1e-12))


def test_the_moe_phase_does_not_follow_the_context_length_of_the_capture():
    """Routing is recorded per forward, not per capture row, so the MoE phase is already totalled
    over every forward and must not be multiplied by a capture weight a second time."""
    histograms = [{'8': 4} for _ in range(ROUTED_LAYERS)]
    spread = phases({**context(64, 1), **context(4096, 3)}, histograms=histograms)
    together = phases(context(64, 4), histograms=histograms)
    assert spread['context_moe'] == together['context_moe']
    assert spread['block_bidirectional_attention'] != together['block_bidirectional_attention']


@pytest.mark.parametrize('name,per_sample', (
    ('sampling_argmax', QUERY * VOCAB * 4),
    ('sampling_softmax', QUERY * VOCAB * 8),
    ('sampling_gather_threshold_edit', QUERY * (4 + 8 + 4 + 128)),
))
def test_each_sampling_phase_is_charged_once_per_audited_sampling_call(name, per_sample):
    """Sampling runs once per denoising step, not once per forward, so it carries the sampling
    count the capture audited and not the forward count."""
    assert phases(context(64, 7), sampling_count=0)[name] == 0.0
    assert phases(context(64, 7), sampling_count=5)[name] == traffic(5 * per_sample, STAND_IN)


def test_the_total_is_the_sum_of_the_phases_and_the_throughput_divides_the_output_tokens():
    recost = calculate(stand_in_workload(context(64, 2), sampling_count=3, output_tokens=4096),
                       STAND_IN)
    assert recost['total_ms'] == pytest.approx(sum(recost['phase_ms'].values()), rel=1e-12)
    assert recost['sol_throughput_estimate'] == 4096 * 1000 / recost['total_ms']


def test_a_capture_table_whose_weights_do_not_account_for_every_forward_is_refused():
    """The capture rows and the routing record are two independent views of the same run; if their
    forward counts disagree the aggregates do not describe one run."""
    workload = stand_in_workload(context(64, 4))
    workload['forward_count'] = 5
    with pytest.raises(AssertionError):
        calculate(workload, STAND_IN)


def test_a_routing_histogram_that_does_not_account_for_every_forward_is_refused():
    histograms = [{'8': 4} for _ in range(ROUTED_LAYERS)]
    histograms[7] = {'8': 3}
    with pytest.raises(AssertionError):
        calculate(stand_in_workload(context(64, 4), histograms=histograms), STAND_IN)


def test_a_routing_record_that_does_not_cover_every_routed_layer_is_refused():
    histograms = [{'8': 4} for _ in range(ROUTED_LAYERS - 1)]
    with pytest.raises(AssertionError):
        calculate(stand_in_workload(context(64, 4), histograms=histograms), STAND_IN)


# --------------------------------------------------------------------------------------------
# The entry point, run as a command against a stand-in build
# --------------------------------------------------------------------------------------------

# One capture row per roofline limb, two past lengths, and a routing record whose layers differ,
# so a receipt written over this bundle exercises every phase the calculator assembles.
STAND_IN_CONTEXTS = {
    **context(64, 3, [['stand_in_memory_bound', 2.0 ** 20, 2.0 ** 39],
                      ['stand_in_math_bound', 2.0 ** 51, 2.0 ** 20],
                      ['stand_in_free', 0.0, 0.0]]),
    **context(512, 1, [['stand_in_memory_bound', 2.0 ** 20, 2.0 ** 38],
                       ['stand_in_math_bound', 2.0 ** 50, 2.0 ** 20],
                       ['stand_in_free', 0.0, 0.0]]),
}
STAND_IN_HISTOGRAMS = [{'8': 3, str(16 + layer): 1} for layer in range(ROUTED_LAYERS)]

BUILD_INIT = '''\
"""Stand in for the external AISimulate package the recost imports from its source tree."""
import json
import os
import sys

probe = os.environ.get('LLADA_FIXTURE_PROBE')
if probe:
    with open(probe, 'a', encoding='utf-8') as stream:
        json.dump({'event': 'import',
                   'allow_unlisted_versions': os.environ.get('AIC_ALLOW_UNLISTED_VERSIONS'),
                   'first_sys_path': sys.path[0]}, stream)
        stream.write('\\n')
'''

BUILD_RUNTIME = '''\
"""Stand in for the built native module whose digest belongs to the calculation identity."""
VERSION = 'stand-in'
'''

BUILD_SDK = '''\
"""Stand in for the AISimulate model the recost re-evaluates its retained operators with."""
import json
import os


def record(event):
    probe = os.environ.get('LLADA_FIXTURE_PROBE')
    if probe:
        with open(probe, 'a', encoding='utf-8') as stream:
            json.dump(event, stream)
            stream.write('\\n')


class RustForwardPassPerfModel:
    def __init__(self, config):
        self.config = config
        self.table = json.loads(os.environ['LLADA_FIXTURE_OPERATORS'])
        self.defect = os.environ.get('LLADA_FIXTURE_DEFECT', '')
        record({'event': 'open', 'config': config})

    @classmethod
    def best_available(cls, config):
        return cls(config)

    def static_phase_diagnostics(self, batch_size, context_length, prefix, prefill):
        record({'event': 'diagnostics', 'batch_size': batch_size, 'prefill': prefill,
                'context_length': context_length, 'prefix': prefix})
        rows = []
        for name, latency in self.table[str(prefix)].items():
            source = 'sol'
            fallbacks = []
            if self.defect == 'fallback':
                fallbacks = ['stand-in fallback']
            if self.defect == 'source':
                source = 'empirical'
            if self.defect == 'empirical-zero' and latency == 0:
                source = 'empirical'
            if self.defect == 'latency':
                latency = latency * 2 + 1
            rows.append({'name': name, 'latency_ms': latency, 'source': source,
                         'details': {'fallbacks': fallbacks}})
        return rows

    def close(self):
        record({'event': 'close'})
'''


def write_build(root: Path, *, separate_runtime: bool = False) -> tuple[Path, Path | None]:
    """Write a stand-in AISimulate source tree, optionally leaving the runtime module elsewhere."""
    source = root / 'build/python/aisimulate/src'
    (source / 'aisimulate').mkdir(parents=True)
    (source / 'aisimulate_core').mkdir(parents=True)
    (source / 'aisimulate/__init__.py').write_text(BUILD_INIT)
    (source / 'aisimulate_core/__init__.py').write_text('')
    (source / 'aisimulate_core/sdk.py').write_text(BUILD_SDK)
    native = None
    if separate_runtime:
        native = root / 'native/python/aisimulate/src'
        (native / 'aisimulate').mkdir(parents=True)
        (native / 'aisimulate/_runtime.py').write_text(BUILD_RUNTIME)
    else:
        (source / 'aisimulate/_runtime.py').write_text(BUILD_RUNTIME)
    return source, native


def operator_table(workload: dict, hardware: dict | None = None) -> dict:
    """What a build that agrees with the retained budgets reports, at the H200 rates the recost
    compares against. They are read from the committed systems file rather than restated here, so a
    rate the recost no longer prices at makes the stand-in build one that disagrees."""
    hardware = hardware or h200_hardware()
    return {past: {name: roofline(flops, memory, hardware)
                   for name, flops, memory in row['operations']}
            for past, row in workload['contexts'].items()}


def write_workload(path: Path, workload: dict) -> dict:
    """Seal a bundle with the H20 control the entry point reproduces before it publishes."""
    sealed = dict(workload)
    control = calculate(sealed, H20_HARDWARE)
    sealed['h20_reference_ms'] = control['total_ms']
    sealed['h20_reference_phase_ms'] = control['phase_ms']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress((json.dumps(sealed, separators=(',', ':')) + '\n').encode(),
                                   mtime=0))
    return sealed


def run_calculator(*arguments: str, cwd: Path, environment=None):
    """Run the calculator the way the evidence guide documents it: a child interpreter and a
    pruned environment, so a stand-in build has to come from the source tree it is given."""
    pruned = {'PATH': os.environ.get('PATH', ''), 'HOME': os.environ.get('HOME', ''),
              'PYTHONDONTWRITEBYTECODE': '1', **(environment or {})}
    return subprocess.run([sys.executable, str(CALCULATOR), *arguments], capture_output=True,
                          text=True, cwd=str(cwd), env=pruned, timeout=300)


def fixture_recost(root: Path, *arguments: str, workload=None, build: bool = False,
                   separate_runtime: bool = False, defect: str = '', build_hardware=None,
                   **fields):
    """Reprice a stand-in bundle, optionally handing the retained operators to a stand-in build."""
    workload = workload or stand_in_workload(STAND_IN_CONTEXTS,
                                             histograms=STAND_IN_HISTOGRAMS,
                                             sampling_count=2, output_tokens=4096, **fields)
    bundle, output = root / 'bundle/stand-in-workload.json.gz', root / 'out/recost.json'
    sealed = write_workload(bundle, workload)
    environment, build_arguments, source, native = {}, [], None, None
    if build:
        source, native = write_build(root, separate_runtime=separate_runtime)
        build_arguments = ['--aisimulate-source', str(source)]
        if native:
            build_arguments += ['--native-package-source', str(native)]
        environment = {'LLADA_FIXTURE_OPERATORS': json.dumps(operator_table(sealed,
                                                                           build_hardware)),
                       'LLADA_FIXTURE_PROBE': str(root / 'probe.jsonl'),
                       'LLADA_FIXTURE_DEFECT': defect}
    process = run_calculator('--workload', str(bundle), '--output', str(output),
                             *build_arguments, *arguments, cwd=root, environment=environment)
    return {'process': process, 'workload': sealed, 'bundle': bundle, 'output': output,
            'source': source, 'native': native, 'probe': root / 'probe.jsonl',
            'document': json.loads(output.read_text()) if output.is_file() else None}


def probe_events(recost: dict) -> list:
    return [json.loads(line) for line in recost['probe'].read_text().splitlines()]


@pytest.fixture(scope='module')
def recost(tmp_path_factory):
    """One successful recost of a stand-in bundle, shared by the checks that read its receipt."""
    result = fixture_recost(tmp_path_factory.mktemp('recost'))
    assert result['process'].returncode == 0, result['process'].stderr
    return result


def test_the_entry_point_publishes_the_recost_of_both_hardware_models(recost):
    document, workload = recost['document'], recost['workload']
    for side, hardware in (('h20', H20_HARDWARE), ('h200', h200_hardware())):
        expected = calculate(workload, hardware)
        assert document[side]['phase_ms'] == expected['phase_ms']
        assert document[side]['per_layer_moe_ms'] == expected['per_layer_moe_ms']
        assert document[side]['total_ms'] == expected['total_ms']
    assert document['sol_throughput_estimate'] == document['h200']['sol_throughput_estimate']
    assert document['sol_throughput_estimate'] == (workload['output_tokens'] * 1000
                                                  / document['h200']['total_ms'])


def test_the_published_receipt_carries_the_counts_and_flags_of_the_bundle_it_read(recost):
    document, workload = recost['document'], recost['workload']
    assert document['task'] == workload['task']
    assert document['hardware'] == 'H200' and document['unit'] == 'tokens/s'
    assert document['protocol'] == 'single_round_140_requests'
    assert document['status'] == 'native_single_round_routing_analytical'
    assert document['native_forward_count'] == workload['forward_count']
    assert document['moe_layer_histograms'] == ROUTED_LAYERS * workload['forward_count']
    assert document['output_tokens'] == workload['output_tokens']
    assert document['completed_requests'] == workload['completed_requests']
    assert document['official_reward'] is None
    assert document['native_h200_capture'] is False
    assert document['physical_hbm_traffic_validated'] is False
    assert document['moe_routing_validated'] is True


def test_the_published_receipt_names_the_bundle_it_was_pointed_at(recost):
    document = recost['document']
    assert document['source_sha256']['workload'] == digest(recost['bundle'])
    assert document['source_sha256']['calculator'] == digest(CALCULATOR)
    assert document['source_sha256']['h200_system'] == digest(H200_SYSTEM)
    assert document['hardware_parameters'] == {key: h200_hardware()[key] for key in H20_HARDWARE}


def test_the_entry_point_reports_the_h20_reproduction_error_it_measured(recost):
    document = recost['document']
    assert document['h20_reproduction_error_ms'] == (document['h20']['total_ms']
                                                     - recost['workload']['h20_reference_ms'])
    assert abs(document['h20_reproduction_error_ms']) < 1e-6


def test_the_entry_point_prints_the_estimate_and_the_reproduction_error_it_published(recost):
    """The printed summary is what an operator reads from a terminal; it must name the same two
    numbers the receipt records rather than a rounded restatement of them."""
    printed = json.loads(recost['process'].stdout)
    assert printed == {key: recost['document'][key]
                       for key in ('sol_throughput_estimate', 'h20_reproduction_error_ms')}


def test_the_receipt_withholds_an_operator_check_when_no_build_is_offered(recost):
    assert 'independent_operator_check' not in recost['document']


def test_a_bundle_whose_h20_total_is_not_reproduced_is_refused(tmp_path):
    """The control is the gate: if the calculator cannot reproduce the native total the audit
    recorded, nothing is published for either hardware model."""
    workload = stand_in_workload(STAND_IN_CONTEXTS, histograms=STAND_IN_HISTOGRAMS,
                                 sampling_count=2)
    bundle, output = tmp_path / 'bundle.json.gz', tmp_path / 'out/recost.json'
    sealed = write_workload(bundle, workload)
    sealed['h20_reference_ms'] *= 1.000001
    bundle.write_bytes(gzip.compress(json.dumps(sealed).encode(), mtime=0))
    process = run_calculator('--workload', str(bundle), '--output', str(output), cwd=tmp_path)
    assert process.returncode != 0
    assert 'AssertionError' in process.stderr
    assert not output.exists()


def test_a_bundle_whose_reference_omits_a_phase_is_refused(tmp_path):
    workload = stand_in_workload(STAND_IN_CONTEXTS, histograms=STAND_IN_HISTOGRAMS,
                                 sampling_count=2)
    bundle, output = tmp_path / 'bundle.json.gz', tmp_path / 'out/recost.json'
    sealed = write_workload(bundle, workload)
    del sealed['h20_reference_phase_ms']['final_norm']
    bundle.write_bytes(gzip.compress(json.dumps(sealed).encode(), mtime=0))
    process = run_calculator('--workload', str(bundle), '--output', str(output), cwd=tmp_path)
    assert process.returncode != 0
    assert not output.exists()


def test_a_bundle_whose_reference_disagrees_on_one_phase_is_refused_by_name(tmp_path):
    """A recost whose total happens to land on the recorded one is still refused if any phase
    moved, and the refusal names the phase so the recost can be compared term by term."""
    workload = stand_in_workload(STAND_IN_CONTEXTS, histograms=STAND_IN_HISTOGRAMS,
                                 sampling_count=2)
    bundle, output = tmp_path / 'bundle.json.gz', tmp_path / 'out/recost.json'
    sealed = write_workload(bundle, workload)
    sealed['h20_reference_phase_ms']['block_bidirectional_attention'] *= 1.001
    bundle.write_bytes(gzip.compress(json.dumps(sealed).encode(), mtime=0))
    process = run_calculator('--workload', str(bundle), '--output', str(output), cwd=tmp_path)
    assert process.returncode != 0
    assert 'block_bidirectional_attention' in process.stderr
    assert not output.exists()


def test_the_receipt_is_written_under_a_directory_the_entry_point_creates(recost):
    assert recost['output'].parent.is_dir()
    assert recost['output'].read_text().endswith('\n')


# --------------------------------------------------------------------------------------------
# The retained operators, re-evaluated by a stand-in build
# --------------------------------------------------------------------------------------------


@pytest.fixture(scope='module')
def checked(tmp_path_factory):
    """One recost that also hands the retained operators to a stand-in build."""
    result = fixture_recost(tmp_path_factory.mktemp('checked'), build=True)
    assert result['process'].returncode == 0, result['process'].stderr
    return result


def test_the_operator_check_counts_every_retained_row_of_every_capture(checked):
    check = checked['document']['independent_operator_check']
    rows = sum(len(row['operations']) for row in checked['workload']['contexts'].values())
    assert check['passed'] is True
    assert check['contexts'] == len(checked['workload']['contexts'])
    assert check['operator_checks'] == rows
    assert check['max_error_ms'] == 0.0


def test_the_build_is_asked_for_the_static_prefill_phase_of_each_captured_context(checked):
    """The retained rows were recorded on the static prefill phase of one sequence, so the check
    has to ask the build for the same phase at the same past length, not for a whole run."""
    asked = [event for event in probe_events(checked) if event['event'] == 'diagnostics']
    assert [event['prefix'] for event in asked] == [int(past) for past
                                                    in checked['workload']['contexts']]
    for event in asked:
        assert event['batch_size'] == 1 and event['prefill'] is True
        assert event['context_length'] == event['prefix'] + QUERY


def test_the_build_is_opened_on_the_committed_model_and_hardware_model(checked):
    """The configuration is part of the calculation identity: an operator-level SOL database with
    corrections disabled and fallbacks denied is what makes a retained budget comparable."""
    [opened] = [event for event in probe_events(checked) if event['event'] == 'open']
    config = opened['config']
    assert config['model'] == str(EVIDENCE / f'models/{TASK}')
    assert config['systems_paths'] == [str(EVIDENCE / 'systems')]
    assert config['system'] == 'h200_sxm'
    assert config['estimation_mode'] == 'op_level'
    assert config['database_mode'] == 'SOL'
    assert config['fallback_policy'] == 'deny'
    assert config['estimator_config'] == {'correction': {'enabled': False}}
    assert config['backend'] == 'sglang' and config['backend_version'] == '0.5.11'
    assert config['tp'] == config['moe_tp_size'] == config['moe_ep_size'] == 1
    assert all(config[f'{kind}_quant_mode'] == 'bfloat16'
               for kind in ('gemm', 'moe', 'kvcache', 'fmha'))


def test_the_rates_the_operator_check_restates_are_the_ones_the_systems_file_declares():
    """`calculate` prices the published H200 side from the committed systems file, while
    `check_operators` restates the same two rates, and the recost itself holds the pair to nothing.
    A systems-file edit that was not carried into the restatement would leave the independent arm
    re-evaluating the retained budgets at the rates of the machine it replaced - and because that
    arm only runs when a build is offered, a recost without one would never report it. Should the
    restatement ever be replaced by the rates the recost has already read, there is nothing left
    here to hold and this check goes with it.
    """
    hardware = h200_hardware()
    assert restated_check_rates() == {key: hardware[key]
                                      for key in ('bfloat16_tc_flops', 'mem_bw')}


def test_the_operator_check_is_driven_at_the_costs_the_published_side_charges(checked):
    """The retained rows are the one part of the recost priced twice: once by the calculator for
    the published H200 side, and once by the build the check hands them to. One pair of rates has
    to serve both, so the latencies the build had to agree with are the costs the receipt charges
    for those rows, forward for forward."""
    contexts, document = checked['workload']['contexts'], checked['document']
    table = operator_table(checked['workload'])
    rows = {tuple(name for name, *_ in row['operations']) for row in contexts.values()}
    assert len(rows) == 1, f'every stand-in capture must retain the same rows: {rows}'
    [names] = rows
    assert names, 'the stand-in captures must retain rows for the build to be asked about'
    for name in names:
        charged = math.fsum(table[past][name] * row['count'] for past, row in contexts.items())
        assert document['h200']['phase_ms'][name] == charged, name


def test_the_check_records_the_build_bytes_and_the_model_config_it_read(checked):
    check, source = checked['document']['independent_operator_check'], checked['source']
    assert check['loaded_source_sha256'] == {
        'aisimulate_core/__init__.py': digest(source / 'aisimulate_core/__init__.py'),
        'aisimulate_core/sdk.py': digest(source / 'aisimulate_core/sdk.py'),
    }
    assert check['native_module_sha256'] == digest(source / 'aisimulate/_runtime.py')
    assert check['model_sha256'] == digest(MODEL_CONFIG)


def test_the_build_is_imported_from_the_source_tree_with_unlisted_engine_versions_allowed(checked):
    """SOL uses analytical operators, so the captured engine version does not have to appear in
    the build's maintained version list."""
    [imported] = [event for event in probe_events(checked) if event['event'] == 'import']
    assert imported['allow_unlisted_versions'] == '1'
    assert imported['first_sys_path'] == str(checked['source'])


def test_the_native_runtime_module_may_be_supplied_from_a_second_source_tree(tmp_path):
    """A built native module does not always live in the source tree the Python package is read
    from; the digest of whichever one is loaded belongs to the calculation identity."""
    result = fixture_recost(tmp_path, build=True, separate_runtime=True)
    assert result['process'].returncode == 0, result['process'].stderr
    check = result['document']['independent_operator_check']
    assert check['native_module_sha256'] == digest(result['native'] / 'aisimulate/_runtime.py')
    assert not (result['source'] / 'aisimulate/_runtime.py').exists()


@pytest.mark.parametrize('defect', ('fallback', 'source', 'latency'))
def test_a_build_that_disagrees_with_a_retained_budget_is_refused(tmp_path, defect):
    """Any of three disagreements voids the check: a fallback estimate, a cost that did not come
    from the operator database, or a latency that is not the retained budget."""
    result = fixture_recost(tmp_path, build=True, defect=defect)
    assert result['process'].returncode != 0
    assert 'AssertionError' in result['process'].stderr
    assert result['document'] is None


@pytest.mark.parametrize('rate', ('bfloat16_tc_flops', 'mem_bw'))
def test_a_build_that_priced_a_retained_budget_at_another_rate_is_refused(tmp_path, rate):
    """A build answering at rates other than the ones the recost compares at is re-evaluating a
    different machine, which is the shape a systems-file edit the check did not follow takes.
    Either limb of the roofline can carry the disagreement: the stand-in captures hold one
    compute-bound row and one bandwidth-bound row, so moving either rate moves a latency."""
    hardware = dict(h200_hardware())
    hardware[rate] = hardware[rate] * 2
    result = fixture_recost(tmp_path, build=True, build_hardware=hardware)
    assert result['process'].returncode != 0
    assert 'AssertionError' in result['process'].stderr
    assert result['document'] is None


def test_an_operator_the_build_prices_at_zero_may_be_reported_from_outside_the_database(tmp_path):
    """A retained row that costs nothing carries no database entry to disagree with, which is the
    one case the check accepts a source other than the operator database for."""
    result = fixture_recost(tmp_path, build=True, defect='empirical-zero')
    assert result['process'].returncode == 0, result['process'].stderr
    assert result['document']['independent_operator_check']['passed'] is True


def test_the_build_is_closed_even_when_it_disagrees_with_a_retained_budget(tmp_path):
    """The model holds a process-wide handle, so a refusal has to release it before the command
    exits, or a caller that retries in the same process inherits it."""
    result = fixture_recost(tmp_path, build=True, defect='latency')
    assert result['process'].returncode != 0
    assert [event['event'] for event in probe_events(result)][-1] == 'close'


# --------------------------------------------------------------------------------------------
# The extractor, run over a stand-in native audit directory
# --------------------------------------------------------------------------------------------

# The counts the accepted native audit recorded. The extractor holds a directory to them, so a
# stand-in directory has to carry exactly as many forwards and sampling calls.
NATIVE_FORWARDS = 40458
NATIVE_SAMPLINGS = 31840
NATIVE_CONTEXTS = ((0, 9), (64, 40000), (1998, 449))
NATIVE_OUTPUT_TOKENS = 57329
NATIVE_REQUESTS = 140
# The operator names the recomputed graph replaces; the extractor drops them from the capture it
# retains, because the formulas price them from the routing record instead.
EXCLUDED_OPERATORS = ('context_attention', 'context_logits_gemm', 'context_router_gemm',
                      'context_moe')
# Retained rows, as milliseconds on the H20 model the cost table was recorded with. Each is exact
# in binary, so the FLOPs and bytes the extractor recovers from them are exact too.
NATIVE_OPERATORS = (('context_embedding', 0.0, 0.25),
                    ('context_qkv_gemm', 0.5, 0.125),
                    ('context_moe_pre_dispatch', 0.0, 0.0))
AUDIT_FILES = ('capture-audit.json', 'routing-audit.json', 'sol-result.json', 'cost-table.json',
               'audited-forwards.jsonl', 'routing-summary.jsonl', 'audited-sampling.json')


def native_experts(index: int, layer: int) -> int:
    """A distinct expert count inside the range the extractor accepts."""
    return EXPERTS_PER_TOKEN + ((index + layer) % 4) * 8


def native_records() -> dict:
    """The four data records of a stand-in native audit directory."""
    pasts = [past for past, count in NATIVE_CONTEXTS for _ in range(count)]
    forwards = [{'index': index, 'input_shape': [QUERY], 'logits_shape': [QUERY, VOCAB],
                 'logits_dtype': 'torch.float32', 'seq_lens': [QUERY + past]}
                for index, past in enumerate(pasts)]
    routes = [{'index': index,
               'unique_experts': [native_experts(index, layer) for layer in range(ROUTED_LAYERS)]}
              for index in range(len(pasts))]
    samples = [{'shape': [QUERY, VOCAB], 'input_dtype': 'torch.float32',
                'output_dtype': 'torch.float32'} for _ in range(NATIVE_SAMPLINGS)]
    operations = [{'name': name, 'source': 'sol', 'latency_ms': max(math_ms, memory_ms),
                   'details': {'fallbacks': [], 'sol': {'math_ms': math_ms,
                                                        'memory_ms': memory_ms}}}
                  for name, math_ms, memory_ms in NATIVE_OPERATORS]
    excluded = [{'name': name, 'source': 'sol', 'latency_ms': 8.0,
                 'details': {'fallbacks': ['recomputed'], 'sol': {'math_ms': 1.0,
                                                                  'memory_ms': 2.0}}}
                for name in EXCLUDED_OPERATORS]
    table = {str(past): {'old_operations': [*excluded, *operations]}
             for past, _ in NATIVE_CONTEXTS}
    return {'audited-forwards.jsonl': forwards, 'routing-summary.jsonl': routes,
            'audited-sampling.json': samples, 'cost-table.json': table}


def write_native_evidence(root: Path, records=None, *, passed: bool = True,
                          all_cuda_graph: bool = True, forward_count: int = NATIVE_FORWARDS,
                          sampling_count: int = NATIVE_SAMPLINGS, reference=(0.0, {}),
                          tamper: str = '') -> Path:
    """Write a stand-in native audit directory whose audits name the digests of the data beside
    them, the way the accepted audit did."""
    source = (root / 'native-evidence').resolve()
    source.mkdir(parents=True, exist_ok=True)
    records = records or native_records()
    for name, payload in records.items():
        text = ('\n'.join(json.dumps(row) for row in payload) + '\n'
                if name.endswith('.jsonl') else json.dumps(payload))
        (source / name).write_text(text)

    def declared(name: str) -> str:
        value = digest(source / name)
        return 'f' * 64 if tamper == name else value

    total, phase = reference
    audits = {
        'capture-audit.json': {
            'passed': passed, 'forward_count': forward_count, 'sampling_count': sampling_count,
            'output_tokens': NATIVE_OUTPUT_TOKENS, 'requests': NATIVE_REQUESTS,
            'source_sha256': {str(source / 'audited-forwards.jsonl'):
                              declared('audited-forwards.jsonl'),
                              str(source / 'audited-sampling.json'):
                              declared('audited-sampling.json'),
                              # A provenance entry outside the directory is not re-read here.
                              '/archive/native-capture.tar': 'not-a-digest'},
        },
        'routing-audit.json': {
            'passed': passed, 'all_cuda_graph': all_cuda_graph,
            'source_sha256': {str(source / 'routing-summary.jsonl'):
                              declared('routing-summary.jsonl')},
        },
        'sol-result.json': {
            'task': TASK, 'analytical_total_ms': total, 'phase_ms': phase,
            'source_sha256': {str(source / 'cost-table.json'): declared('cost-table.json')},
        },
    }
    for name, payload in audits.items():
        (source / name).write_text(json.dumps(payload))
    return source


def extracted(root: Path, **fields) -> dict:
    """Extract a stand-in native audit directory and read the bundle it wrote."""
    source = write_native_evidence(root, **fields)
    output = root / 'bundle/stand-in-workload.json.gz'
    extract(source, output)
    return json.loads(gzip.decompress(output.read_bytes()))


@pytest.fixture(scope='module')
def native(tmp_path_factory):
    """One successful extraction of a stand-in native audit directory, with the directory it read,
    since the audits name their inputs by absolute path and so are particular to one directory."""
    root = tmp_path_factory.mktemp('native')
    source = write_native_evidence(root)
    output = root / 'bundle/stand-in-workload.json.gz'
    extract(source, output)
    return {'source': source, 'output': output,
            'workload': json.loads(gzip.decompress(output.read_bytes()))}


def test_the_extractor_carries_the_audited_counts_into_the_bundle(native):
    workload = native['workload']
    assert workload['task'] == TASK
    assert workload['forward_count'] == NATIVE_FORWARDS
    assert workload['sampling_count'] == NATIVE_SAMPLINGS
    assert workload['output_tokens'] == NATIVE_OUTPUT_TOKENS
    assert workload['completed_requests'] == NATIVE_REQUESTS
    assert 'Aggregation preserves additive cost, not execution order.' in workload['method']


def test_the_extractor_counts_the_forwards_of_each_past_length_in_ascending_order(native):
    """A capture row is one past length and the number of forwards observed at it; the bundle is
    keyed by that length so a recost can price each shape once and weight it."""
    workload = native['workload']
    assert [(int(past), row['count']) for past, row in workload['contexts'].items()] \
        == sorted(NATIVE_CONTEXTS)
    assert sum(row['count'] for row in workload['contexts'].values()) \
        == workload['forward_count']


def test_the_extractor_recovers_the_flops_and_bytes_of_each_retained_operator(native):
    """The cost table records milliseconds on the H20 model; the bundle has to carry the work
    itself, so each limb is multiplied back out by the rate it was divided by."""
    for row in native['workload']['contexts'].values():
        assert [name for name, _, _ in row['operations']] == [name for name, _, _
                                                              in NATIVE_OPERATORS]
        for (name, math_ms, memory_ms), (_, flops, memory) in zip(NATIVE_OPERATORS,
                                                                  row['operations']):
            assert flops == math_ms * H20_HARDWARE['bfloat16_tc_flops'] / 1000, name
            assert memory == memory_ms * H20_HARDWARE['mem_bw'] / 1000, name


def test_the_extractor_drops_the_operators_the_formulas_replace(native):
    """The recomputed graph prices attention, the logits projection, the router, and the MoE from
    the routing record, so retaining the old budgets too would double-charge them."""
    retained = {name for row in native['workload']['contexts'].values()
                for name, _, _ in row['operations']}
    assert retained.isdisjoint(EXCLUDED_OPERATORS)
    assert retained == {name for name, _, _ in NATIVE_OPERATORS}


def test_the_extractor_builds_one_expert_count_histogram_per_routed_layer(native):
    """Routing is kept as a histogram per layer rather than per forward, which is what makes the
    bundle anonymous while still pricing each forward's distinct expert reads."""
    histograms = native['workload']['layer_unique_expert_histograms']
    assert len(histograms) == ROUTED_LAYERS
    for layer, histogram in enumerate(histograms):
        expected: dict[str, int] = {}
        for index in range(NATIVE_FORWARDS):
            key = str(native_experts(index, layer))
            expected[key] = expected.get(key, 0) + 1
        assert histogram == {key: expected[key] for key in sorted(expected, key=int)}
        assert sum(histogram.values()) == NATIVE_FORWARDS


def test_the_extractor_names_the_digest_of_every_audit_file_it_read(native):
    """The bundle is what travels; the digests are how a reader ties it back to the audit
    directory that is not published with it."""
    assert native['workload']['source_sha256'] == {name: digest(native['source'] / name)
                                                   for name in AUDIT_FILES}


def test_the_extractor_carries_the_reference_the_audit_recorded(tmp_path):
    workload = extracted(tmp_path, reference=(1234.5, {'context_embedding': 1234.5}))
    assert workload['h20_reference_ms'] == 1234.5
    assert workload['h20_reference_phase_ms'] == {'context_embedding': 1234.5}


def test_the_extractor_writes_the_same_bytes_for_the_same_audit_directory(tmp_path):
    """The bundle digest is published in the receipt, so extracting twice has to produce one
    artifact; a timestamp in the gzip header would make every re-extraction a new input."""
    source = write_native_evidence(tmp_path)
    first, second = tmp_path / 'first.json.gz', tmp_path / 'second.json.gz'
    extract(source, first)
    extract(source, second)
    assert first.read_bytes() == second.read_bytes()


def test_a_tampered_audit_input_is_refused_and_names_the_file(tmp_path):
    with pytest.raises(AssertionError) as error:
        extracted(tmp_path, tamper='routing-summary.jsonl')
    assert 'routing-summary.jsonl' in str(error.value)


@pytest.mark.parametrize('name', ('audited-forwards.jsonl', 'audited-sampling.json',
                                  'cost-table.json'))
def test_each_declared_audit_input_is_re_read_before_it_is_aggregated(tmp_path, name):
    with pytest.raises(AssertionError) as error:
        extracted(tmp_path, tamper=name)
    assert name in str(error.value)


@pytest.mark.parametrize('fields', ({'passed': False}, {'all_cuda_graph': False}))
def test_an_audit_that_did_not_pass_is_refused(tmp_path, fields):
    """The capture audit and the routing audit are the two acceptance records of the native run;
    neither an unaccepted capture nor a partially captured graph may be repriced."""
    with pytest.raises(AssertionError):
        extracted(tmp_path, **fields)


def test_a_record_count_that_disagrees_with_the_capture_audit_is_refused(tmp_path):
    with pytest.raises(AssertionError):
        extracted(tmp_path, forward_count=NATIVE_FORWARDS - 1)


def test_a_sampling_count_that_disagrees_with_the_capture_audit_is_refused(tmp_path):
    with pytest.raises(AssertionError):
        extracted(tmp_path, sampling_count=NATIVE_SAMPLINGS - 1)


def test_a_routing_record_that_does_not_cover_the_captured_forwards_is_refused(tmp_path):
    """The two records are joined by forward index; if they do not describe the same forwards the
    histograms do not belong to the capture rows."""
    records = native_records()
    records['routing-summary.jsonl'][-1]['index'] = -1
    with pytest.raises(AssertionError):
        extracted(tmp_path, records=records)


@pytest.mark.parametrize('field,value', (
    ('input_shape', [16]),
    ('logits_shape', [QUERY, VOCAB - 1]),
    ('logits_dtype', 'torch.bfloat16'),
))
def test_a_forward_whose_shape_is_not_the_audited_one_is_refused(tmp_path, field, value):
    """Every formula is written for one block width, one vocabulary, and FP32 logits, so a forward
    recorded with another shape cannot be priced by them."""
    records = native_records()
    records['audited-forwards.jsonl'][7][field] = value
    with pytest.raises(AssertionError):
        extracted(tmp_path, records=records)


@pytest.mark.parametrize('field,value', (
    ('shape', [QUERY, VOCAB - 1]),
    ('input_dtype', 'torch.bfloat16'),
    ('output_dtype', 'torch.bfloat16'),
))
def test_a_sampling_call_whose_shape_is_not_the_audited_one_is_refused(tmp_path, field, value):
    records = native_records()
    records['audited-sampling.json'][11] = dict(records['audited-sampling.json'][11],
                                                **{field: value})
    with pytest.raises(AssertionError):
        extracted(tmp_path, records=records)


@pytest.mark.parametrize('experts', (EXPERTS_PER_TOKEN - 1, EXPERTS + 1))
def test_a_distinct_expert_count_outside_the_routed_range_is_refused(tmp_path, experts):
    """A forward cannot touch fewer distinct experts than it selects per token, nor more than the
    layer has, so a count outside that range is a misread routing record."""
    records = native_records()
    records['routing-summary.jsonl'][5]['unique_experts'][2] = experts
    with pytest.raises(AssertionError):
        extracted(tmp_path, records=records)


def test_a_routing_row_that_does_not_cover_every_routed_layer_is_refused(tmp_path):
    records = native_records()
    records['routing-summary.jsonl'][5]['unique_experts'].pop()
    with pytest.raises(AssertionError):
        extracted(tmp_path, records=records)


def retained_operation(records: dict, past: int, name: str) -> dict:
    """One row of the recorded cost table, so a defect can be written where it is readable."""
    [operation] = [item for item in records['cost-table.json'][str(past)]['old_operations']
                   if item['name'] == name]
    return operation


def test_a_retained_operator_estimated_through_a_fallback_is_refused(tmp_path):
    """A retained budget is only comparable if it came from the operator database; the dropped
    operators are the only rows whose fallbacks are allowed to stand."""
    records = native_records()
    retained_operation(records, 64, 'context_qkv_gemm')['details']['fallbacks'] = ['padding']
    with pytest.raises(AssertionError):
        extracted(tmp_path, records=records)


def test_a_retained_operator_whose_latency_is_not_its_roofline_is_refused(tmp_path):
    """The bundle carries the two limbs, not the latency, so a table whose latency is not the
    slower limb would publish work the recost cannot reproduce."""
    records = native_records()
    retained_operation(records, 0, 'context_qkv_gemm')['latency_ms'] = 9.5
    with pytest.raises(AssertionError):
        extracted(tmp_path, records=records)


def test_a_retained_operator_costed_outside_the_database_is_refused(tmp_path):
    records = native_records()
    retained_operation(records, 1998, 'context_qkv_gemm')['source'] = 'empirical'
    with pytest.raises(AssertionError):
        extracted(tmp_path, records=records)


def test_an_operator_priced_at_zero_may_be_costed_outside_the_database(tmp_path):
    """A row that costs nothing carries no database entry to disagree with, the same allowance the
    independent operator check makes."""
    records = native_records()
    zero = [operation for operation in records['cost-table.json']['0']['old_operations']
            if operation['latency_ms'] == 0]
    assert zero, 'the stand-in cost table is expected to retain a free operator'
    for operation in zero:
        operation['source'] = 'empirical'
    workload = extracted(tmp_path, records=records)
    assert [name for name, _, _ in workload['contexts']['0']['operations']] \
        == [name for name, _, _ in NATIVE_OPERATORS]


def test_the_entry_point_extracts_a_native_audit_directory_and_prices_what_it_wrote(tmp_path):
    """The two halves are one command: the extraction writes the bundle the recost then reads, so
    an operator with the original audit directory can reproduce the published receipt in one run."""
    source = write_native_evidence(tmp_path)
    bundle, output = tmp_path / 'bundle/stand-in-workload.json.gz', tmp_path / 'out/recost.json'
    extract(source, bundle)
    control = calculate(json.loads(gzip.decompress(bundle.read_bytes())), H20_HARDWARE)
    source = write_native_evidence(tmp_path, reference=(control['total_ms'], control['phase_ms']))
    bundle.unlink()
    process = run_calculator('--native-evidence', str(source), '--workload', str(bundle),
                             '--output', str(output), cwd=tmp_path)
    assert process.returncode == 0, process.stderr
    document = json.loads(output.read_text())
    assert bundle.is_file()
    assert document['source_sha256']['workload'] == digest(bundle)
    assert document['native_forward_count'] == NATIVE_FORWARDS
    assert document['h20']['total_ms'] == control['total_ms']
    assert abs(document['h20_reproduction_error_ms']) < 1e-9
