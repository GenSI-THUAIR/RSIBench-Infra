"""Hold the four-task analytical recost to its calculator, its inputs, and the references it feeds.

`scripts/analysis/reprice_lite_sol.py` reprices four retained Lite workloads on an H200 hardware
model. It needs an external AISimulate build, which is not vendored here, so the aggregation is
driven against a stand-in forward-pass model and the entry point against a stand-in build, while
the published receipt is held to the files in this checkout it records having read.

The receipt is the reason the calculator is effectively frozen: it records the SHA-256 of the
calculator itself, `docs/evidence/sol/h200.json` pins the receipt digest, and
`assets/sol-presets.json` pins that document in turn. Editing the calculator is therefore a recost
and a republication of all three, never an edit on its own, and the first check below is what
reports that.
"""
from __future__ import annotations

import functools
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

from schemas.sol_presets import sol_reference
from scripts.analysis.reprice_lite_sol import reprice, sha256
from tests.guide_tables import driven, named_cases, rejections, stem

ROOT = Path(__file__).resolve().parents[1]
REPRICER = 'scripts/analysis/reprice_lite_sol.py'
SUITE = 'tests/test_reprice_lite_sol.py'
CALCULATOR = ROOT / REPRICER
EVIDENCE = ROOT / 'docs/evidence/sol'
# The selection the calculator makes over the evidence directory. The LLaDA capture is named
# outside this pattern because it is repriced by the routing calculator beside it.
CAPTURE_GLOB = 'infer-*-workload.json.gz'
H200_SYSTEM = 'h200_sxm'

# A capture row carries eight columns. The calculator unpacks the first six positionally into the
# scheduled-batch record the estimator reads and treats the last two as the weight of that row,
# so a reordered capture header would reprice silently against the wrong fields.
SCHEDULED_FIELDS = (
    ('prefill_requests', 'num_prefill_requests'),
    ('prefill_tokens', 'sum_prefill_tokens'),
    ('prefill_kv_tokens', 'sum_prefill_kv_tokens'),
    ('decode_requests', 'num_decode_requests'),
    ('decode_kv_tokens', 'sum_decode_kv_tokens'),
)
IMAGE_COLUMN = 'new_images'
WEIGHT_COLUMNS = ('selected_count', 'available_count')
CAPTURE_COLUMNS = (*(column for column, _ in SCHEDULED_FIELDS), IMAGE_COLUMN, *WEIGHT_COLUMNS)

# Rates for the stand-in forward-pass model. Any positive rate would do; these are exact in binary
# so a total recomputed row by row here matches the total the calculator sums over its own cache.
STUB_RATES = {'num_prefill_requests': 8.0, 'sum_prefill_tokens': 0.25,
              'sum_prefill_kv_tokens': 0.0625, 'num_decode_requests': 4.0,
              'sum_decode_kv_tokens': 0.015625}
STUB_VISION = (('patch_embed', 4.0), ('vision_blocks', 12.5))


# --------------------------------------------------------------------------------------------
# Readers over the published evidence
# --------------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def receipt() -> dict:
    """Return the published four-task recost receipt."""
    return json.loads((EVIDENCE / 'four-tasks.json').read_text())


@functools.lru_cache(maxsize=None)
def receipt_rows() -> dict:
    """Return the receipt result rows by task."""
    return {row['task']: row for row in receipt()['results']}


@functools.lru_cache(maxsize=None)
def published_rows() -> dict:
    """Return the H200 reference rows the receipt feeds, by task."""
    document = json.loads((EVIDENCE / 'h200.json').read_text())
    return {row['task']: row for row in document['results']}


@functools.lru_cache(maxsize=None)
def capture(task: str) -> dict:
    """Return the retained workload aggregate of one task."""
    return json.loads(gzip.decompress((EVIDENCE / f'{task}-workload.json.gz').read_bytes()))


def tasks() -> tuple[str, ...]:
    """Return the tasks the calculator reprices, read off the captures it selects."""
    return tuple(sorted(path.name.split('-workload.json.gz')[0]
                        for path in EVIDENCE.glob(CAPTURE_GLOB)))


TASKS = tasks()


# --------------------------------------------------------------------------------------------
# Stand-in forward-pass model
# --------------------------------------------------------------------------------------------


def batch_cost(batch: dict) -> float:
    """Price one scheduled batch at a declared rate per field."""
    scheduled = batch['scheduled_requests']
    return 1.0 + math.fsum(rate * scheduled[field] for field, rate in STUB_RATES.items())


class StubEstimator:
    """Stand in for the external AISimulate forward-pass model the recost drives.

    The external build is not vendored, so every check of the aggregation prices a scheduled
    batch with declared rates and records the configuration, batches, and vision shapes it was
    handed, plus whether the calculator closed it.
    """

    instances: list = []
    cost = staticmethod(batch_cost)
    mode = 'op_level'
    vision = STUB_VISION

    def __init__(self, config):
        self.config = config
        self.batches = []
        self.vision_shapes = []
        self.closed = False

    @classmethod
    def best_available(cls, config):
        instance = cls(config)
        cls.instances.append(instance)
        return instance

    def vision_operations(self, shapes):
        self.vision_shapes.extend(shapes)
        return [[name, value] for name, value in self.vision]

    def estimate_forward_pass_time_ms(self, batch):
        self.batches.append(batch)
        return type(self).cost(batch)

    def diagnostics(self):
        return {'provenance': {'selected_estimation_mode': self.mode}}

    def close(self):
        self.closed = True


def estimator_class(*, cost=batch_cost, mode: str = 'op_level', vision=STUB_VISION):
    """Return a fresh stand-in class, so one check cannot read another check's calls."""
    return type('StubForwardPassPerfModel', (StubEstimator,),
                {'instances': [], 'cost': staticmethod(cost), 'mode': mode,
                 'vision': tuple(vision)})


def rows_of(workload: dict) -> list[dict]:
    """Return the capture rows as mappings, read through the column header the capture declares."""
    return [dict(zip(workload['columns'], row)) for row in workload['queries']]


def vision_ms(workload: dict, *, operations=STUB_VISION) -> float:
    """Return the per-call vision cost the stand-in reports for this capture."""
    return math.fsum(value for _, value in operations) if workload.get('vision_shape') else 0.0


def row_ms(values: dict, vision: float) -> float:
    """Price one capture row the way the calculator does, row by row instead of through a cache."""
    batch = {'scheduled_requests': {field: values[column] for column, field in SCHEDULED_FIELDS}}
    return batch_cost(batch) + values[IMAGE_COLUMN] * vision


# --------------------------------------------------------------------------------------------
# The receipt against the inputs it names in this checkout
# --------------------------------------------------------------------------------------------


def test_the_receipt_names_the_calculator_bytes_in_this_checkout():
    """A recost is identified by the calculator that produced it, so the receipt carries its
    digest. A calculator edit without a republished receipt leaves the evidence describing code
    that no longer exists; this is the check that reports it."""
    assert receipt()['provenance']['calculator_sha256'] == sha256(CALCULATOR), (
        'editing scripts/analysis/reprice_lite_sol.py requires re-running the recost and '
        'republishing docs/evidence/sol/four-tasks.json, the receipt digest in h200.json, and '
        'the evidence digest in assets/sol-presets.json')


def test_the_receipt_names_the_baseline_denominators_and_hardware_models_it_read():
    provenance = receipt()['provenance']
    assert provenance['baselines_sha256'] == sha256(EVIDENCE / 'baselines.json')
    committed = {path.name: sha256(path) for path in sorted((EVIDENCE / 'systems').glob('*.yaml'))}
    assert provenance['hardware_sha256'] == committed
    assert provenance['allow_unlisted_engine_versions'] is True
    assert provenance['correction_enabled'] is False


def test_the_receipt_rows_are_exactly_the_captures_the_calculator_selects():
    assert set(receipt_rows()) == set(TASKS)
    assert len(TASKS) == 4, 'the receipt is published for four tasks; a fifth needs a new recost'
    assert not Path('llada-routing-workload.json.gz').match(CAPTURE_GLOB), \
        'the LLaDA capture is repriced by the routing calculator and must stay out of this glob'


@pytest.mark.parametrize('task', TASKS)
def test_each_receipt_row_reads_back_from_the_capture_it_names(task):
    """The row restates what the capture froze. Repricing a new capture under an old row's
    numbers is the drift these fields are carried for."""
    row, workload = receipt_rows()[task], capture(task)
    assert row['workload_file'] == f'{task}-workload.json.gz'
    assert row['workload_sha256'] == sha256(EVIDENCE / row['workload_file'])
    assert row['protocol'] == workload['protocol']
    assert row['limitation'] == workload['limitation']
    assert row['selected_output_tokens'] == workload['output_tokens']
    assert row['h20_published_throughput'] == workload['h20_published_throughput']
    assert row['hardware'] == 'H200' and row['official_reward'] is None


@pytest.mark.parametrize('task', TASKS)
def test_each_capture_names_the_model_geometry_and_hardware_model_committed_beside_it(task):
    """A capture is only reproducible against the geometry and hardware model it was taken with,
    which is why it carries the digest of one and the name of the other."""
    workload = capture(task)
    assert workload['config']['model'] == f'models/{task}'
    geometry = EVIDENCE / workload['config']['model'] / 'config.json'
    assert workload['model_config_sha256'] == sha256(geometry)
    assert (EVIDENCE / 'systems' / f"{workload['h20_system']}.yaml").is_file()
    assert (EVIDENCE / 'systems' / f'{H200_SYSTEM}.yaml').is_file()


@pytest.mark.parametrize('task', TASKS)
def test_each_receipt_row_passes_the_gates_the_calculator_applies_before_publishing(task):
    """Both gates are promises the evidence guide makes: the H20 control reproduces, and no result
    is published from an estimator that fell back off the operator level."""
    row, workload = receipt_rows()[task], capture(task)
    assert math.isclose(row['h20']['selected_ms'], workload['h20_selected_ms'],
                        rel_tol=1e-9, abs_tol=1e-5)
    assert row['h20_reproduction_error_ms'] == pytest.approx(
        row['h20']['selected_ms'] - workload['h20_selected_ms'], rel=1e-9, abs=1e-12)
    assert row['h20']['estimator'] == row['h200']['estimator'] == 'op_level'


@pytest.mark.parametrize('task', TASKS)
def test_each_published_number_follows_from_the_costs_the_row_records(task):
    """The row carries both hardware totals, so every number derived from them is checkable
    without the external build. The derivation itself is pinned by the calculator digest above:
    a formula change turns that check red before this one."""
    row = receipt_rows()[task]
    baselines = json.loads((EVIDENCE / 'baselines.json').read_text())
    video = row['protocol'] == 'fixed_video_graph'
    work = 3_600_000 if video else row['selected_output_tokens'] * 1000
    assert row['unit'] == ('videos/hour' if video else 'tokens/s')
    assert row['sol_throughput_estimate'] == pytest.approx(
        work / row['h200']['selected_ms'], rel=1e-12)
    assert row['h200_baseline_throughput'] == baselines[task]['output_throughput']
    assert row['sol_baseline_ratio_estimate'] == pytest.approx(
        row['sol_throughput_estimate'] / row['h200_baseline_throughput'], rel=1e-12)
    assert row['hardware_speedup_same_work'] == pytest.approx(
        row['h20']['selected_ms'] / row['h200']['selected_ms'], rel=1e-12)
    if row['protocol'] == 'fixed_window_3600':
        assert row['status'] == 'historical_prefix_rate_only'
        assert row['h200_record_coverage_seconds'] == pytest.approx(
            row['h200']['available_ms'] / 1000, rel=1e-12)
        assert row['missing_window_seconds'] == pytest.approx(
            max(0.0, 3600 - row['h200']['available_ms'] / 1000), rel=1e-12)
    else:
        assert row['status'] == 'fixed_workload_analytical'
        assert 'h200_record_coverage_seconds' not in row


def test_each_baseline_denominator_reads_back_from_the_committed_runtime_record():
    """The denominator of a published ratio belongs to a measurement record in this repository,
    not to the receipt: the receipt only froze which record it divided by."""
    baselines = json.loads((EVIDENCE / 'baselines.json').read_text())
    for task, row in baselines.items():
        source = ROOT / row['baseline_source']
        assert sha256(source) == row['baseline_sha256'], f'{task} baseline record changed'
        assert sha256(ROOT / 'tasks' / task / 'task.yaml') == row['task_yaml_sha256']
        baseline = json.loads(source.read_text())['performance_baseline']
        assert baseline['output_throughput'] == row['output_throughput']
        assert baseline['unit'] == row['unit']
        resources = baseline['baseline_conditions']['resources']
        assert (resources['gpu'], resources['gpus']) == (row['gpu'], row['gpus'])


@pytest.mark.parametrize('task', TASKS)
def test_the_published_reference_carries_the_receipt_row_field_for_field(task):
    """`h200.json` republishes the receipt row with the capture path re-rooted at the repository
    and the baseline record named. Any other difference means the two copies have drifted."""
    row, published = receipt_rows()[task], published_rows()[task]
    rerooted = dict(row, workload_file=f"docs/evidence/sol/{row['workload_file']}")
    assert {key: published[key] for key in rerooted} == rerooted
    assert set(published) - set(rerooted) == {'baseline_source', 'baseline_source_sha256'}
    assert published['baseline_source']['path'] == \
        json.loads((EVIDENCE / 'baselines.json').read_text())[task]['baseline_source']


@pytest.mark.parametrize('task', TASKS)
def test_the_preset_carries_the_same_row_to_the_scorer(task):
    """The preset is the only binding between this evidence and a reported score, and it restates
    the protocol, status, limitation, and coverage the recost published."""
    row = receipt_rows()[task]
    preset = sol_reference(task, 'H200', root=ROOT)
    assert preset['sol_throughput_estimate'] == row['sol_throughput_estimate']
    assert preset['unit'] == row['unit']
    assert preset['protocol'] == row['protocol']
    assert preset['evidence_status'] == row['status']
    assert preset['limitations'] == capture(task)['limitation']
    assert preset['baseline_throughput'] == row['h200_baseline_throughput']
    assert preset['record_coverage_seconds'] == row.get('h200_record_coverage_seconds')


# --------------------------------------------------------------------------------------------
# The aggregation, driven over the committed captures
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize('task', TASKS)
def test_the_estimator_is_handed_the_hardware_model_and_geometry_the_capture_names(task):
    """The recost keeps the captured engine configuration and replaces only the hardware model,
    the geometry directory, and the search path the hardware models are read from."""
    workload = capture(task)
    for system in (workload['h20_system'], H200_SYSTEM):
        model = estimator_class()
        reprice(workload, system, EVIDENCE, model)
        [instance] = model.instances
        assert instance.config['system'] == system
        assert instance.config['model'] == str((EVIDENCE / f'models/{task}').resolve())
        assert instance.config['systems_paths'] == [str((EVIDENCE / 'systems').resolve())]
        carried = {key: value for key, value in instance.config.items()
                   if key not in ('system', 'model', 'systems_paths')}
        assert carried == {key: value for key, value in workload['config'].items()
                           if key not in ('system', 'model')}
        assert instance.closed, 'the calculator closes the estimator it opened'


@pytest.mark.parametrize('task', TASKS)
def test_every_captured_column_reaches_the_scheduled_field_it_is_declared_for(task):
    """The capture declares a column header and the calculator unpacks it positionally. Holding
    the two together is what keeps a reordered or extended header from repricing silently."""
    workload = capture(task)
    assert tuple(workload['columns']) == CAPTURE_COLUMNS
    model = estimator_class()
    reprice(workload, workload['h20_system'], EVIDENCE, model)
    [instance] = model.instances
    for batch in instance.batches:
        assert batch['version'] == 1 and batch['queued_requests'] == {}
        assert set(batch['scheduled_requests']) == {field for _, field in SCHEDULED_FIELDS} | {
            'var_prefill_length', 'var_decode_kv_tokens'}
    priced = {tuple(batch['scheduled_requests'][field] for _, field in SCHEDULED_FIELDS)
              for batch in instance.batches}
    assert priced == {tuple(values[column] for column, _ in SCHEDULED_FIELDS)
                      for values in rows_of(workload)}


@pytest.mark.parametrize('task', TASKS)
def test_each_total_sums_the_rows_of_the_capture_under_its_own_weight_column(task):
    """Selected and available totals weigh the same priced rows by different columns: the
    selected trace is the part of the window the capture retained."""
    workload = capture(task)
    model = estimator_class()
    result = reprice(workload, workload['h20_system'], EVIDENCE, model)
    vision = vision_ms(workload)
    values = rows_of(workload)
    expected = {column: math.fsum(row_ms(row, vision) * row[column] for row in values)
                for column in WEIGHT_COLUMNS}
    if workload['protocol'] == 'fixed_video_graph':
        expected = dict.fromkeys(WEIGHT_COLUMNS, vision)
    assert result['selected_ms'] == pytest.approx(expected['selected_count'], rel=1e-12)
    assert result['available_ms'] == pytest.approx(expected['available_count'], rel=1e-12)
    assert result['selected_prefill_ms'] == pytest.approx(math.fsum(
        (row_ms(row, vision) - row[IMAGE_COLUMN] * vision) * row['selected_count']
        for row in values if row['prefill_requests']), rel=1e-12)
    assert result['selected_decode_ms'] == pytest.approx(math.fsum(
        row_ms(row, vision) * row['selected_count']
        for row in values if row['decode_requests']), rel=1e-12)
    assert result['selected_vision_ms'] == pytest.approx(math.fsum(
        row[IMAGE_COLUMN] * vision * row['selected_count'] for row in values), rel=1e-12)
    assert result['estimator'] == 'op_level'


@pytest.mark.parametrize('task', TASKS)
def test_each_request_shape_is_priced_once_for_every_total_the_recost_reports(task):
    """The calculator walks the retained rows once per total — selected, available, prefill, and
    decode — and prices each shape once for all of them. Measured over the committed captures no
    row repeats a shape, so the cost cache earns its place across those passes rather than across
    duplicate rows: a capture of N rows costs N estimator calls, not four times that."""
    workload = capture(task)
    model = estimator_class()
    reprice(workload, workload['h20_system'], EVIDENCE, model)
    [instance] = model.instances
    shapes = {tuple(row[:6]) for row in workload['queries']}
    assert len(instance.batches) == len(shapes) == len(workload['queries'])


def test_a_repeated_request_shape_is_priced_once_whatever_weight_it_carries():
    """Weights are not part of the shape: two rows that schedule the same batch under different
    selected and available counts share one forward-pass estimate."""
    task = next(name for name in TASKS if capture(name)['queries'])
    workload = capture(task)
    shape = workload['queries'][0][:6]
    repeated = dict(workload, queries=[[*shape, 1, 2], [*shape, 3, 4], [*shape, 5, 6]])
    model = estimator_class()
    result = reprice(repeated, H200_SYSTEM, EVIDENCE, model)
    [instance] = model.instances
    assert len(instance.batches) == 1
    cost = row_ms(dict(zip(CAPTURE_COLUMNS, [*shape, 1, 2])), vision_ms(repeated))
    assert result['selected_ms'] == pytest.approx(cost * (1 + 3 + 5), rel=1e-12)
    assert result['available_ms'] == pytest.approx(cost * (2 + 4 + 6), rel=1e-12)


def test_the_vision_graph_is_priced_once_per_call_and_reported_per_operation():
    [task] = [name for name in TASKS if capture(name).get('vision_shape')
              and capture(name)['queries']]
    workload = capture(task)
    model = estimator_class()
    result = reprice(workload, workload['h20_system'], EVIDENCE, model)
    [instance] = model.instances
    assert instance.vision_shapes == [workload['vision_shape']]
    assert result['vision_operations'] == [list(operation) for operation in STUB_VISION]
    assert result['vision_ms_per_call'] == math.fsum(value for _, value in STUB_VISION)
    assert result['selected_vision_ms'] > 0


@pytest.mark.parametrize('task', [name for name in TASKS if not capture(name).get('vision_shape')])
def test_a_capture_without_a_vision_shape_prices_no_vision(task):
    model = estimator_class()
    result = reprice(capture(task), H200_SYSTEM, EVIDENCE, model)
    [instance] = model.instances
    assert instance.vision_shapes == [] and result['vision_operations'] == []
    assert result['vision_ms_per_call'] == 0.0 and result['selected_vision_ms'] == 0.0


def test_the_video_graph_protocol_reports_the_graph_cost_as_both_totals():
    """The diffusion capture retains no request rows: its cost is the graph, and the window it
    would otherwise report coverage over does not apply."""
    [task] = [name for name in TASKS if capture(name)['protocol'] == 'fixed_video_graph']
    workload = capture(task)
    assert workload['queries'] == []
    result = reprice(workload, H200_SYSTEM, EVIDENCE, model := estimator_class())
    assert model.instances[0].vision_shapes == [workload['vision_shape']]
    assert result['selected_ms'] == result['available_ms'] == result['vision_ms_per_call'] > 0


def test_a_first_round_total_is_reported_only_for_a_capture_that_retained_one():
    for task in TASKS:
        assert not capture(task).get('first_round_queries'), \
            'no committed capture retains a first round; the branch is driven synthetically below'
        assert reprice(capture(task), H200_SYSTEM, EVIDENCE,
                       estimator_class())['first_round_ms'] is None
    task = next(name for name in TASKS if capture(name)['queries'])
    workload = dict(capture(task), first_round_queries=capture(task)['queries'][:4])
    result = reprice(workload, H200_SYSTEM, EVIDENCE, estimator_class())
    vision = vision_ms(workload)
    assert result['first_round_ms'] == pytest.approx(math.fsum(
        row_ms(row, vision) * row['selected_count']
        for row in rows_of(dict(workload, queries=workload['first_round_queries']))), rel=1e-12)


@pytest.mark.parametrize('cost', [0.0, -1.0, float('nan'), float('inf')])
def test_a_forward_cost_that_is_not_positive_and_finite_is_refused(cost):
    """A hardware model that prices a batch at zero, below zero, or off the number line would
    otherwise publish a throughput of its own invention."""
    task = next(name for name in TASKS if capture(name)['queries'])
    model = estimator_class(cost=lambda batch: cost)
    with pytest.raises(ValueError, match='Invalid forward cost'):
        reprice(capture(task), H200_SYSTEM, EVIDENCE, model)
    [instance] = model.instances
    assert instance.closed, 'the estimator is closed even when pricing fails'


def test_the_estimator_is_closed_when_the_hardware_model_itself_fails():
    def refuse(batch):
        raise RuntimeError('hardware model unavailable')

    task = next(name for name in TASKS if capture(name)['queries'])
    model = estimator_class(cost=refuse)
    with pytest.raises(RuntimeError, match='hardware model unavailable'):
        reprice(capture(task), H200_SYSTEM, EVIDENCE, model)
    assert model.instances[0].closed


# --------------------------------------------------------------------------------------------
# The entry point, run as a command against a stand-in build
# --------------------------------------------------------------------------------------------

# Rates of the stand-in build below, mirrored for the checks. The H200 model is twice as fast as
# the H20 fixture model, so a recost of the same work is expected to report a speedup of two.
BUILD_RATES = {'h20-fixture': 4.0, H200_SYSTEM: 2.0}

BUILD_INIT = '''\
"""Stand in for the external AISimulate package the recost imports from its source tree."""
import json
import os
import sys

probe = os.environ.get('RECOST_FIXTURE_PROBE')
if probe:
    with open(probe, 'w', encoding='utf-8') as stream:
        json.dump({'allow_unlisted_versions': os.environ.get('AIC_ALLOW_UNLISTED_VERSIONS'),
                   'first_sys_path': sys.path[0]}, stream)
'''

BUILD_RUNTIME = '''\
"""Stand in for the built native module whose digest belongs to the calculation identity."""
VERSION = 'stand-in'
'''

BUILD_SDK = '''\
"""Stand in for the AISimulate forward-pass model the recost prices its captures with."""
RATES = {'h20-fixture': 4.0, 'h200_sxm': 2.0}


class RustForwardPassPerfModel:
    def __init__(self, config):
        self.rate = RATES[config['system']]
        self.mode = config.get('estimation_mode', 'op_level')

    @classmethod
    def best_available(cls, config):
        return cls(config)

    def vision_operations(self, shapes):
        return [['graph', self.rate * sum(shape['patch_tokens'] for shape in shapes)]]

    def estimate_forward_pass_time_ms(self, batch):
        scheduled = batch['scheduled_requests']
        return self.rate * (scheduled['sum_prefill_tokens']
                            + scheduled['sum_decode_kv_tokens'] + 1)

    def diagnostics(self):
        return {'provenance': {'selected_estimation_mode': self.mode}}

    def close(self):
        pass
'''

# One synthetic capture per branch the published row assembly takes. The retained rows are tiny;
# the token counts are chosen so one window capture falls short of the hour and the other overruns.
FIXTURE_CAPTURES = (
    {'task': 'infer-window-demo-1b', 'protocol': 'fixed_window_3600', 'baseline': 120.0,
     'queries': [[0, 0, 0, 4, 820_000, 0, 1, 2], [2, 4_000, 1_000, 0, 0, 0, 1, 1]],
     'output_tokens': 480_000},
    {'task': 'infer-window-full-1b', 'protocol': 'fixed_window_3600', 'baseline': 90.0,
     'queries': [[0, 0, 0, 4, 1_000_000, 0, 2, 2]], 'output_tokens': 900_000},
    {'task': 'infer-repeat-demo-1b', 'protocol': 'repeated_trace_240', 'baseline': 60.0,
     'queries': [[1, 2_048, 0, 0, 0, 0, 3, 3]], 'output_tokens': 61_440},
    {'task': 'infer-round-demo-1b', 'protocol': 'fixed_workload_32_requests', 'baseline': 75.0,
     'queries': [[1, 1_024, 0, 0, 0, 0, 2, 2], [0, 0, 0, 2, 8_192, 0, 2, 2]],
     'output_tokens': 16_384, 'first_round_queries': [[1, 1_024, 0, 0, 0, 0, 1, 1]],
     'first_round_output_tokens': 2_048},
    {'task': 'infer-graph-demo-1b', 'protocol': 'fixed_video_graph', 'baseline': 18.0,
     'queries': [], 'output_tokens': None,
     'vision_shape': {'images': 1, 'sequences': 1, 'patch_tokens': 1_200}},
)


def fixture_ms(system: str, workload: dict, weight: str = 'selected_count', queries=None) -> float:
    """Mirror the cost rule of the stand-in build, so a capture can carry a control it reproduces."""
    rate = BUILD_RATES[system]
    vision = (rate * workload['vision_shape']['patch_tokens']
              if workload.get('vision_shape') else 0.0)
    if queries is None and workload['protocol'] == 'fixed_video_graph':
        return vision
    rows = [dict(zip(CAPTURE_COLUMNS, row))
            for row in (workload['queries'] if queries is None else queries)]
    return math.fsum((rate * (row['prefill_tokens'] + row['decode_kv_tokens'] + 1)
                      + row[IMAGE_COLUMN] * vision) * row[weight] for row in rows)


def write_capture(evidence: Path, *, task: str, baseline: float, control_offset: float = 0.0,
                  estimation_mode: str = 'op_level', **fields) -> dict:
    """Write one synthetic capture carrying the H20 control the stand-in build reproduces."""
    workload = {'task': task, 'columns': list(CAPTURE_COLUMNS), 'h20_system': 'h20-fixture',
                'h20_published_throughput': baseline * 2,
                'limitation': f'Synthetic capture written for {task}.',
                'config': {'model': f'models/{task}', 'system': H200_SYSTEM,
                           'estimation_mode': estimation_mode, 'tp': 1},
                'model_config_sha256': hashlib.sha256(task.encode()).hexdigest(), **fields}
    workload['h20_selected_ms'] = fixture_ms('h20-fixture', workload) + control_offset
    (evidence / f'models/{task}').mkdir(parents=True)
    (evidence / f'models/{task}/config.json').write_text(json.dumps({'task': task}))
    (evidence / f'{task}-workload.json.gz').write_bytes(
        gzip.compress(json.dumps(workload).encode()))
    return workload


def write_evidence(root: Path, captures=FIXTURE_CAPTURES) -> Path:
    """Write a synthetic evidence directory the calculator can be pointed at."""
    evidence = root / 'evidence'
    (evidence / 'systems').mkdir(parents=True)
    for name in sorted(BUILD_RATES):
        (evidence / 'systems' / f'{name}.yaml').write_text(f'gpu:\n  name: {name}\n')
    baselines = {}
    for entry in captures:
        workload = write_capture(evidence, **entry)
        baselines[workload['task']] = {'output_throughput': entry['baseline'],
                                       'unit': 'videos/hour'
                                       if workload['protocol'] == 'fixed_video_graph'
                                       else 'tokens/s'}
    (evidence / 'baselines.json').write_text(json.dumps(baselines, indent=2))
    return evidence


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


def commit_build(source: Path) -> str:
    """Return the commit of the stand-in build; the receipt records the source commit it read."""
    def git(*arguments):
        return subprocess.run(['git', *arguments], check=True, capture_output=True, text=True)

    git('init', '-q', '-b', 'main', str(source))
    git('-C', str(source), '-c', 'user.email=build@example.invalid', '-c', 'user.name=Stand-in',
        '-c', 'commit.gpgsign=false', 'commit', '-q', '--allow-empty', '-m', 'stand-in build')
    return git('-C', str(source), 'rev-parse', 'HEAD').stdout.strip()


def run_calculator(*arguments: str, cwd: Path, probe: Path | None = None):
    """Run the calculator the way the evidence guide documents it: a child interpreter, a pruned
    environment, and no PYTHONPATH, so the build has to come from the source tree it is given."""
    environment = {'PATH': os.environ.get('PATH', ''), 'HOME': os.environ.get('HOME', ''),
                   'PYTHONDONTWRITEBYTECODE': '1'}
    if probe is not None:
        environment['RECOST_FIXTURE_PROBE'] = str(probe)
    return subprocess.run([sys.executable, str(CALCULATOR), *arguments], capture_output=True,
                          text=True, cwd=str(cwd), env=environment, timeout=300)


def fixture_recost(root: Path, captures=FIXTURE_CAPTURES, *arguments: str,
                   separate_runtime: bool = False):
    """Reprice a synthetic evidence directory with a stand-in build and return everything read."""
    source, native = write_build(root, separate_runtime=separate_runtime)
    commit = commit_build(source)
    evidence, output, probe = write_evidence(root, captures), root / 'out/recost.json', \
        root / 'probe.json'
    native_arguments = ['--native-package-source', str(native)] if native else []
    process = run_calculator('--aisimulate-source', str(source), '--evidence', str(evidence),
                             '--output', str(output), *native_arguments, *arguments,
                             cwd=root, probe=probe)
    return {'process': process, 'source': source, 'native': native, 'commit': commit,
            'evidence': evidence, 'output': output, 'probe': probe,
            'document': json.loads(output.read_text()) if output.is_file() else None}


@pytest.fixture(scope='module')
def recost(tmp_path_factory):
    """One successful recost of every synthetic capture, shared by the checks that read it."""
    result = fixture_recost(tmp_path_factory.mktemp('recost'))
    assert result['process'].returncode == 0, result['process'].stderr
    return result


def row_of(recost: dict, task: str) -> dict:
    """Return the published row of one task."""
    [row] = [item for item in recost['document']['results'] if item['task'] == task]
    return row


def test_the_entry_point_publishes_one_row_per_capture_it_selects(recost):
    """The captures are repriced in the order the evidence directory lists them, and each one is
    announced before it is priced so a long recost can be followed."""
    order = sorted(entry['task'] for entry in FIXTURE_CAPTURES)
    assert [row['task'] for row in recost['document']['results']] == order
    assert [line.split(' ', 1)[1] for line in recost['process'].stdout.splitlines()
            if line.startswith('Repricing ')] == order
    reported = [json.loads(line) for line in recost['process'].stdout.splitlines()
                if line.startswith('{')]
    assert [row['task'] for row in reported] == order
    assert all('h20' not in row and 'h200' not in row for row in reported), \
        'the printed summary leaves the per-hardware cost blocks to the written receipt'


@pytest.mark.parametrize('entry', FIXTURE_CAPTURES, ids=lambda entry: entry['task'])
def test_each_published_row_reports_the_totals_the_build_priced(recost, entry):
    workload = json.loads(gzip.decompress(
        (recost['evidence'] / f"{entry['task']}-workload.json.gz").read_bytes()))
    row = row_of(recost, entry['task'])
    for hardware, system in (('h20', 'h20-fixture'), ('h200', H200_SYSTEM)):
        assert row[hardware]['selected_ms'] == pytest.approx(
            fixture_ms(system, workload), rel=1e-12)
        assert row[hardware]['available_ms'] == pytest.approx(
            fixture_ms(system, workload, 'available_count'), rel=1e-12)
        assert row[hardware]['estimator'] == 'op_level'
    assert row['h20_reproduction_error_ms'] == pytest.approx(0.0, abs=1e-9)
    assert row['hardware_speedup_same_work'] == pytest.approx(2.0, rel=1e-12), \
        'the stand-in H200 model is twice as fast on the same work'
    video = entry['protocol'] == 'fixed_video_graph'
    work = 3_600_000 if video else entry['output_tokens'] * 1000
    assert row['unit'] == ('videos/hour' if video else 'tokens/s')
    assert row['sol_throughput_estimate'] == pytest.approx(
        work / row['h200']['selected_ms'], rel=1e-12)
    assert row['h200_baseline_throughput'] == entry['baseline']
    assert row['sol_baseline_ratio_estimate'] == pytest.approx(
        row['sol_throughput_estimate'] / entry['baseline'], rel=1e-12)
    assert row['workload_sha256'] == sha256(
        recost['evidence'] / f"{entry['task']}-workload.json.gz")
    assert row['limitation'] == workload['limitation']


def test_a_window_capture_reports_the_seconds_its_record_covers_and_the_seconds_it_misses(recost):
    """A retained hour that stops short publishes the shortfall; one that overruns the hour
    publishes no negative gap."""
    short = row_of(recost, 'infer-window-demo-1b')
    assert short['status'] == 'historical_prefix_rate_only'
    assert short['h200_record_coverage_seconds'] == pytest.approx(
        short['h200']['available_ms'] / 1000, rel=1e-12)
    assert short['h200_record_coverage_seconds'] < 3600
    assert short['missing_window_seconds'] == pytest.approx(
        3600 - short['h200_record_coverage_seconds'], rel=1e-12)
    full = row_of(recost, 'infer-window-full-1b')
    assert full['h200_record_coverage_seconds'] > 3600
    assert full['missing_window_seconds'] == 0.0


def test_a_repeated_trace_capture_is_published_as_a_repeated_trace_rate(recost):
    assert row_of(recost, 'infer-repeat-demo-1b')['status'] == 'historical_repeated_trace_rate'
    assert 'h200_record_coverage_seconds' not in row_of(recost, 'infer-repeat-demo-1b')


def test_a_capture_with_a_retained_first_round_publishes_its_own_rate(recost):
    [entry] = [item for item in FIXTURE_CAPTURES if item.get('first_round_queries')]
    workload = json.loads(gzip.decompress(
        (recost['evidence'] / f"{entry['task']}-workload.json.gz").read_bytes()))
    row = row_of(recost, entry['task'])
    assert row['status'] == 'fixed_workload_analytical'
    expected = fixture_ms(H200_SYSTEM, workload, queries=entry['first_round_queries'])
    assert row['h200']['first_round_ms'] == pytest.approx(expected, rel=1e-12)
    assert row['first_round_output_tokens'] == entry['first_round_output_tokens']
    assert row['first_round_sol_throughput'] == pytest.approx(
        entry['first_round_output_tokens'] * 1000 / expected, rel=1e-12)
    others = [item['task'] for item in FIXTURE_CAPTURES if not item.get('first_round_queries')]
    assert all('first_round_sol_throughput' not in row_of(recost, task) for task in others)


def test_the_video_graph_capture_is_published_in_videos_per_hour(recost):
    row = row_of(recost, 'infer-graph-demo-1b')
    assert row['unit'] == 'videos/hour' and row['selected_output_tokens'] is None
    assert row['h200']['selected_ms'] == row['h200']['available_ms']
    assert row['h200']['vision_operations'] == [['graph', BUILD_RATES[H200_SYSTEM] * 1_200]]
    assert row['sol_throughput_estimate'] == pytest.approx(
        3_600_000 / row['h200']['selected_ms'], rel=1e-12)


def test_the_receipt_names_the_build_the_hardware_models_and_the_baselines_it_read(recost):
    """The commit alone does not identify a build, so the receipt also carries the digest of every
    core source file that was loaded and of the native module behind it."""
    provenance = recost['document']['provenance']
    source = recost['source']
    assert provenance['source_commit'] == recost['commit']
    assert provenance['loaded_source_sha256'] == {
        'aisimulate_core/__init__.py': sha256(source / 'aisimulate_core/__init__.py'),
        'aisimulate_core/sdk.py': sha256(source / 'aisimulate_core/sdk.py')}
    assert provenance['native_module_sha256'] == sha256(source / 'aisimulate/_runtime.py')
    assert provenance['calculator_sha256'] == sha256(CALCULATOR)
    assert provenance['baselines_sha256'] == sha256(recost['evidence'] / 'baselines.json')
    assert provenance['hardware_sha256'] == {
        f'{name}.yaml': sha256(recost['evidence'] / 'systems' / f'{name}.yaml')
        for name in sorted(BUILD_RATES)}
    assert provenance['allow_unlisted_engine_versions'] is True
    assert provenance['correction_enabled'] is False


def test_the_captured_engine_versions_are_retained_when_the_build_loads(recost):
    """The recost prices the engine versions the capture was taken with instead of refusing them,
    and reads the build from the source tree it was given rather than an installed package."""
    probe = json.loads(recost['probe'].read_text())
    assert probe['allow_unlisted_versions'] == '1'
    assert probe['first_sys_path'] == str(recost['source'].resolve())


def test_a_task_filter_publishes_only_the_requested_capture(tmp_path):
    result = fixture_recost(tmp_path, FIXTURE_CAPTURES, '--task', 'infer-repeat-demo-1b')
    assert result['process'].returncode == 0, result['process'].stderr
    assert [row['task'] for row in result['document']['results']] == ['infer-repeat-demo-1b']
    assert 'Repricing infer-window-demo-1b' not in result['process'].stdout


def test_a_capture_whose_h20_control_does_not_reproduce_is_refused(tmp_path):
    """The H20 control is the promise that the build still prices the captured workload the way it
    was priced when the number was published, so a mismatch stops the recost."""
    captures = [dict(FIXTURE_CAPTURES[2], control_offset=1.0)]
    result = fixture_recost(tmp_path, captures)
    assert result['process'].returncode != 0
    assert 'H20 reproduction mismatch' in result['process'].stderr
    assert result['document'] is None, 'an unreproduced capture publishes no row'


def test_an_estimator_that_falls_back_off_the_operator_level_is_refused(tmp_path):
    """An operator-level estimate is what makes the result analytical; a build that answers from a
    timing database instead would publish a number of a different kind under the same name."""
    captures = [dict(FIXTURE_CAPTURES[2], estimation_mode='database')]
    result = fixture_recost(tmp_path, captures)
    assert result['process'].returncode != 0
    assert 'Unexpected estimator fallback' in result['process'].stderr
    assert result['document'] is None


def test_a_refusal_withholds_the_capture_it_refused_and_keeps_the_rows_before_it(tmp_path):
    """The receipt is rewritten after each capture, so a refusal leaves the rows already
    reproduced in place and the refused capture out."""
    captures = [FIXTURE_CAPTURES[2], dict(FIXTURE_CAPTURES[3], control_offset=1.0)]
    result = fixture_recost(tmp_path, captures)
    assert result['process'].returncode != 0
    assert [row['task'] for row in result['document']['results']] == ['infer-repeat-demo-1b']
    assert result['document']['provenance']['source_commit'] == result['commit']


def test_every_refusal_of_the_recost_is_driven_by_a_named_case():
    """A refusal of this calculator stops a published number from being republished, so each one is
    driven here by a case whose name states what about the recost it refuses.

    The refusals reach whoever runs the recost two ways: one is raised at the caller that priced a
    batch, and the two that stop a capture from being published are printed on the error stream of
    the command the cases above drive. Both are read, because what the operator is handed is the
    sentence either way. Keeping this complete is what makes a reworded refusal part of the recost
    it belongs to rather than a silent edit: the calculator is frozen by the digest the receipt
    records, so a change here is republished with the evidence or not made at all.
    """
    found = driven(rejections(REPRICER), named_cases(SUITE))

    assert found.read, f'{REPRICER} must build the refusals this suite drives'
    assert [stem(built) for built in found.undriven()] == []
    assert [stem(built) for built in found.positional()] == []
    assert found.unspecific() == {}


def test_the_native_package_source_supplies_the_runtime_module_the_receipt_digests(tmp_path):
    """A built native module usually lives outside the source checkout, so the recost accepts it
    separately and still records the digest of the module it actually loaded."""
    result = fixture_recost(tmp_path, FIXTURE_CAPTURES, separate_runtime=True)
    assert result['process'].returncode == 0, result['process'].stderr
    assert not (result['source'] / 'aisimulate/_runtime.py').exists()
    assert result['document']['provenance']['native_module_sha256'] == sha256(
        result['native'] / 'aisimulate/_runtime.py')
