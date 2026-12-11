"""Verify the launch-time compiler resolves read-only Modal input groups and refuses a malformed contract or run.

The extended task compiled here is the only one that declares an extra model and a nested engine
overlay, so it exercises the asset resolution and payload installation the Lite selection never reaches.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest
import yaml

from schemas.build import is_training_scoring, load_yaml
from schemas.modal_recipe import input_mounts
from schemas.run_config import RESOURCE_KEYS, modal_files, prepare_run, resources
import schemas.run_config as run_config
from scripts.release.check_repo_health import PUBLIC_MOUNT_ROOT as PUBLIC_ROOT

ROOT = Path(__file__).resolve().parents[1]
EXTENDED = ROOT / 'tasks/infer-qwen3ttsbase-1p7b'
PHASES = ('agent', 'benchmark', 'serve')
# The extended task declares its own H20 allocation; only the unsupported Modal storage limit is dropped.
EXTENDED_OVERRIDES = {phase: {'storage_mb': None} for phase in PHASES}
# Training tasks declare no platforms.modal block; they are scored by the training verifier instead.
INFERENCE_TASKS = [task for task in sorted(ROOT.glob('tasks/*/task.yaml'))
                   if not is_training_scoring(load_yaml(task)['verifier']['scoring'])]


def compile_extended(platform_edit=None, overrides=None, mode='calibrate'):
    cfg = load_yaml(EXTENDED / 'task.yaml')
    if platform_edit is not None:
        platform_edit(cfg['platforms']['modal'])
    return modal_files(EXTENDED, cfg, overrides or EXTENDED_OVERRIDES, mode)


def run_job(task='tasks/infer-qwen3p8-27b'):
    job = yaml.safe_load((ROOT / 'configs/harbor-modal-smoke.yaml').read_text())
    job['tasks'] = [{'path': task}]
    return job


def test_extended_task_resolves_every_input_group_and_installs_a_nested_overlay():
    files = compile_extended()
    runtime = json.loads(files[Path('tests/runtime.json')])
    groups = {group['mount']: group for group in runtime['inputs']}
    assert [(group['kind'], mount) for mount, group in groups.items()] == [
        ('model', '/mnt/rsibench/tts-base-model'),
        ('data', '/mnt/rsibench/rsibench'),
        ('model', '/mnt/rsibench/tts-asr'),
    ]
    for group in groups.values():
        # Both Modal adapters and the standalone bundler read these fields without a fallback.
        assert group['volume'] and group['files'] and group['manifest_sha256']
        assert group['mount'].startswith('/mnt/rsibench/')
    assert groups['/mnt/rsibench/tts-asr']['repository'] and groups['/mnt/rsibench/tts-asr']['revision']
    setup = files[Path('steps/optimize/workdir/setup.sh')].decode()
    nested = 'vllm_omni/model_executor/models/qwen3_tts/qwen3_tts_code2wav.py'
    engine = runtime['engine_repo']
    assert f'mkdir -p {engine}/vllm_omni/model_executor/models/qwen3_tts' in setup
    assert setup.index(f'mkdir -p {engine}/vllm_omni') < setup.index(f'install -m 0644 ./{nested}')
    assert f'install -m 0755 ./launch.sh {engine}/launch.sh' in setup
    assert files[Path(f'steps/optimize/workdir/{nested}')] == (EXTENDED / 'environment' / nested).read_bytes()


def resolved_groups(task: Path) -> list[dict]:
    """Resolve the asset groups of one published contract the way modal_files does at launch."""
    source, cfg = task.parent, load_yaml(task)
    platform = cfg['platforms']['modal']
    mounts = input_mounts(platform, cfg['verifier']['scoring'])
    groups = [run_config.input_group(source, kind, kind, platform[kind], mounts[kind])
              for kind in ('model', 'data')]
    return groups + [run_config.input_group(source, f'extra model {index}', 'model', extra)
                     for index, extra in enumerate(platform.get('extra_models', []))]


@pytest.mark.parametrize('task', INFERENCE_TASKS, ids=lambda task: task.parent.name)
def test_every_published_inference_task_resolves_its_asset_groups(task):
    """A published contract must pass the launch-time validator, not only the task compiled above.

    modal_files runs at launch, so neither task.yaml compilation nor `schemas.build --check`
    reaches this validator; without this case a new task could declare an unreadable asset group
    and only fail once a run had allocated its sandboxes.
    """
    groups = resolved_groups(task)
    assert [group['kind'] for group in groups[:2]] == ['model', 'data']
    mounts = [group['mount'] for group in groups]
    # Two groups sharing one path would leave the read-only Volume plan a volume it cannot mount;
    # a mount outside the public root would not be addressable by the rendered instruction.
    assert len(set(mounts)) == len(mounts)
    assert all(mount == PUBLIC_ROOT or mount.startswith(f'{PUBLIC_ROOT}/') for mount in mounts)
    assert all(group['files'] and group['volume'] and group['manifest_sha256'] for group in groups)


@pytest.mark.parametrize('task', INFERENCE_TASKS, ids=lambda task: task.parent.name)
def test_every_resolved_asset_group_reaches_a_read_only_volume_mount(task):
    """Each declared volume must appear in the Agent plan exactly once, mounted or staged.

    Modal refuses nested Volume mount paths, so a data mount that is an ancestor of a model mount
    is staged beside it and linked into place after start; a group dropped by that rewrite would
    leave the agent without its weights or its evaluation data.
    """
    pytest.importorskip('modal')
    from harbor_envs.modal.environment import _plan_agent_readonly_volumes

    groups = resolved_groups(task)
    volumes, linked = _plan_agent_readonly_volumes(groups)
    assert sorted(volumes.values()) == sorted(group['volume'] for group in groups)
    staged = dict(linked)
    for group in groups:
        source = volumes.get(group['mount']) or volumes[staged[group['mount']]]
        assert source == group['volume']


def test_the_extended_task_needs_no_staged_data_mount():
    pytest.importorskip('modal')
    from harbor_envs.modal.environment import _plan_agent_readonly_volumes

    runtime = json.loads(compile_extended()[Path('tests/runtime.json')])
    volumes, linked = _plan_agent_readonly_volumes(runtime['inputs'])
    assert linked == []
    assert volumes == {group['mount']: group['volume'] for group in runtime['inputs']}


@pytest.mark.parametrize('invalid,message', [
    ('absent-model', 'mapping for each asset group'),
    ('unmapped-data', 'mapping for each asset group'),
    ('mistyped-mount', 'has unknown fields'),
    ('absent-volume', 'is missing required fields'),
    ('empty-volume', 'must be a nonempty string'),
    ('numeric-revision', 'must be a nonempty string'),
    ('unknown-platform-field', 'Unknown Modal task fields'),
    ('tampered-data-manifest', 'data manifest SHA mismatch'),
    ('extra-not-a-mapping', 'must be a mapping of asset fields'),
    ('extra-unknown-field', 'has unknown fields'),
    ('extra-without-mount', 'requires an explicit mount path'),
    ('extra-relative-mount', 'mount must be an absolute path'),
    ('extra-tampered-manifest', 'extra model 0 manifest SHA mismatch'),
    ('shared-mount', 'share the mount path'),
])
def test_rejects_a_malformed_modal_asset_group(invalid, message):
    def edit(platform):
        extra = platform['extra_models'][0]
        if invalid == 'absent-model':
            platform.pop('model')
        elif invalid == 'unmapped-data':
            platform['data'] = 'rsibench'
        elif invalid == 'mistyped-mount':
            platform['data']['mnt'] = platform['data'].pop('mount')
        elif invalid == 'absent-volume':
            platform['data'].pop('volume')
        elif invalid == 'empty-volume':
            platform['model']['volume'] = ''
        elif invalid == 'numeric-revision':
            platform['model']['revision'] = 40
        elif invalid == 'unknown-platform-field':
            platform['storage'] = {'size_mb': 1}
        elif invalid == 'tampered-data-manifest':
            platform['data']['manifest_sha256'] = '0' * 64
        elif invalid == 'extra-not-a-mapping':
            platform['extra_models'] = [extra['volume']]
        elif invalid == 'extra-unknown-field':
            extra['files'] = []
        elif invalid == 'extra-without-mount':
            extra.pop('mount')
        elif invalid == 'extra-relative-mount':
            extra['mount'] = 'mnt/rsibench/tts-asr'
        elif invalid == 'extra-tampered-manifest':
            extra['manifest_sha256'] = '0' * 64
        else:
            extra['mount'] = platform['data']['mount']

    with pytest.raises(ValueError, match=message):
        compile_extended(edit)


def test_rejects_a_task_without_modal_assets():
    cfg = load_yaml(EXTENDED / 'task.yaml')
    cfg['platforms'].pop('modal')
    with pytest.raises(ValueError, match='no platforms.modal assets'):
        modal_files(EXTENDED, cfg, EXTENDED_OVERRIDES, 'calibrate')


@pytest.mark.parametrize('allocation,message', [
    ({'gpus': 0}, 'one GPU type and at least one GPU'),
    ({'gpu_types': ['NVIDIA_H20', 'H200']}, 'one GPU type and at least one GPU'),
    ({'gpu_types': []}, 'gpu_types is required for a GPU allocation'),
    ({'gpu_types': 'NVIDIA_H20'}, 'gpu_types must be a list of nonempty strings'),
    ({'gpu_types': ['']}, 'gpu_types must be a list of nonempty strings'),
])
def test_rejects_a_serve_allocation_that_cannot_deploy(allocation, message):
    overrides = {phase: dict(EXTENDED_OVERRIDES[phase]) for phase in PHASES}
    overrides['serve'].update(allocation)
    with pytest.raises(ValueError, match=message):
        compile_extended(overrides=overrides)


@pytest.mark.parametrize('invalid,message', [
    ('runtime-field', 'Unknown runtime fields'),
    ('evaluation-mode', 'Unknown evaluation_mode'),
    ('baseline-policy', 'Unknown baseline_policy'),
    ('resource-phase', 'only accepts agent, benchmark, serve'),
    ('environment', 'configured ML platform provider'),
    ('datasets', 'Use explicit tasks paths'),
    ('no-task', 'at least one task'),
    ('task-field', 'only a local path'),
    ('duplicate-task', 'Duplicate task name'),
    ('mode', 'Unknown verification mode'),
])
def test_rejects_a_malformed_run_configuration(tmp_path, invalid, message):
    job = run_job()
    if invalid == 'runtime-field':
        job['runtime']['storage'] = {}
    elif invalid == 'evaluation-mode':
        job['runtime']['evaluation_mode'] = 'remote'
    elif invalid == 'baseline-policy':
        job['runtime']['baseline_policy'] = 'reuse_everything'
    elif invalid == 'resource-phase':
        job['runtime']['resources']['judge'] = {}
    elif invalid == 'environment':
        job['environment']['import_path'] = 'harbor.environments.local:LocalEnvironment'
    elif invalid == 'datasets':
        job['datasets'] = ['rsibench-infra-lite']
    elif invalid == 'no-task':
        job['tasks'] = []
    elif invalid == 'task-field':
        job['tasks'][0]['name'] = 'infer-qwen3p8-27b'
    elif invalid == 'duplicate-task':
        job['tasks'] = job['tasks'] * 2
    else:
        job['verifier']['kwargs']['mode'] = 'audit'
    with pytest.raises(ValueError, match=message):
        prepare_run(job, directory=tmp_path)


@pytest.mark.parametrize('section,value,shape', [
    ('verifier', 'disable', 'a str'),
    ('verifier', None, 'an empty section'),
    ('verifier.kwargs', ['mode=score'], 'a list'),
    ('verifier.kwargs', 'mode=score', 'a str'),
    ('runtime', 5, 'an int'),
    ('runtime', ['resources'], 'a list'),
    ('runtime', None, 'an empty section'),
    ('runtime.resources', 'agent', 'a str'),
    ('runtime.resources', None, 'an empty section'),
    ('runtime.resources.agent', 'cpus', 'a str'),
    ('runtime.resources.agent', ['cpus=2'], 'a list'),
    ('runtime.resources.agent', None, 'an empty section'),
    ('environment', 'harbor_envs.modal:ModalEnvironment', 'a str'),
    ('environment', None, 'an empty section'),
    ('environment.kwargs', 'app_name=rsibench-open-lite', 'a str'),
    ('environment.kwargs', ['app_name'], 'a list'),
    ('environment.kwargs', None, 'an empty section'),
])
def test_a_mis_shaped_run_section_is_named_rather_than_read_blindly(tmp_path, section, value, shape):
    """A section written as a scalar, a list, or an empty line must name itself in the refusal.

    The launcher reads each of these sections with .get before Harbor validates the configuration,
    so a block written as a scalar used to surface as "'str' object has no attribute 'get'", or as
    a list of single characters in an unknown-field report, neither of which names the section the
    author has to fix.
    """
    job = run_job()
    parent = job
    *path, leaf = section.split('.')
    for key in path:
        parent = parent[key]
    parent[leaf] = value
    with pytest.raises(ValueError, match=rf'^{re.escape(section)} must be a mapping of .+, not {shape}$'):
        prepare_run(job, directory=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_scalar_runtime_section_cannot_select_the_training_route(tmp_path):
    """The route is chosen from a resolved mapping, not from a substring of whatever was written.

    The training route is selected by a 'training' key in runtime, so a bare string containing
    that word used to reach the training compiler and fail there, reporting a training contract
    rule for a run configuration that declares an inference task.
    """
    job = run_job()
    job['runtime'] = 'training'
    with pytest.raises(ValueError, match='^runtime must be a mapping') as refusal:
        prepare_run(job, directory=tmp_path)
    assert 'Training runtime' not in str(refusal.value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('section', ['environment', 'environment.kwargs'])
def test_local_mode_names_the_section_it_edits_in_place(tmp_path, section):
    """Local mode writes its resource guard into these two sections, so it reads them first.

    configure_local_job inspects environment.override_gpus and environment.kwargs.local_mode before
    Harbor ever sees the configuration, so both sections are resolved ahead of that edit rather than
    letting a scalar surface from inside the resource guard.
    """
    job = run_job()
    job['runtime']['evaluation_mode'] = 'local'
    parent = job
    *path, leaf = section.split('.')
    for key in path:
        parent = parent[key]
    parent[leaf] = 'local'
    with pytest.raises(ValueError, match=rf'^{re.escape(section)} must be a mapping of .+, not a str$'):
        prepare_run(job, directory=tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('entry', ['tasks/infer-qwen3p8-27b', {}, {'path': None}, ['tasks/infer-qwen3p8-27b'], 1])
def test_a_task_entry_that_is_not_a_single_path_is_refused(tmp_path, entry):
    # Every shape other than one {path: ...} mapping used to surface while resolving the task
    # directory, as a KeyError on the missing key or a TypeError on the path operand.
    job = run_job()
    job['tasks'] = [entry]
    with pytest.raises(ValueError, match='only a local path'):
        prepare_run(job, directory=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_task_name_claimed_twice_is_refused_before_a_snapshot_exists(tmp_path):
    """Two entries resolving to one task name must leave nothing behind, half-built or otherwise.

    The snapshot holds one directory per task name, so this used to be found inside the compile
    loop: by then the run source and the first compiled task were already on disk, and the next
    compilation of the same configuration failed with FileExistsError on that leftover directory.
    """
    job = run_job()
    job['tasks'] = [{'path': 'tasks/infer-qwen3p8-27b'}, {'path': 'tasks/./infer-qwen3p8-27b'}]
    with pytest.raises(ValueError, match='Duplicate task name: infer-qwen3p8-27b') as refusal:
        prepare_run(job, directory=tmp_path)
    # Both spellings are named, because the two entries that collide are what the author must fix.
    assert str(ROOT / 'tasks/infer-qwen3p8-27b') in str(refusal.value)
    assert list(tmp_path.iterdir()) == []


def test_task_entries_resolve_to_one_source_each_in_the_order_they_were_written():
    # prepare_run zips the resolved sources onto config['tasks'], so the resolution keeps one
    # source per entry in entry order; a dropped or reordered source would compile the wrong task.
    entries = [{'path': 'tasks/infer-qwen3p8-27b'}, {'path': './tasks/infer-qwen3vl-32b'}]
    assert run_config.task_sources(entries, root=ROOT) == [ROOT / 'tasks/infer-qwen3p8-27b',
                                                           ROOT / 'tasks/infer-qwen3vl-32b']


def test_an_unknown_verification_mode_is_refused_before_a_snapshot_exists(tmp_path):
    # The mode is a property of the run, not of one task, so it is resolved before any task
    # directory is created and a typo leaves no half-built snapshot behind.
    job = run_job()
    job['verifier']['kwargs']['mode'] = 'audit'
    with pytest.raises(ValueError, match='Unknown verification mode'):
        prepare_run(job, directory=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_an_absent_section_keeps_its_default(tmp_path):
    # Only a section the run YAML writes is shape-checked; an omitted one still takes its default,
    # which for the verifier kwargs is a scored run.
    job = run_job()
    job['verifier'].pop('kwargs')
    compiled = prepare_run(job, directory=tmp_path)
    scoring = json.loads((Path(compiled['tasks'][0]['path']) / 'tests/modal-scoring.json').read_text())
    assert 'sol_reference' in scoring


def test_rejects_a_relaxed_baseline_policy_outside_modal_inference(tmp_path, monkeypatch):
    # The backend table has one entry today; a second platform must still be calibrated on its own runs.
    monkeypatch.setitem(run_config.BACKENDS, 'harbor_envs.other:OtherEnvironment', 'other')
    job = run_job()
    job['environment']['import_path'] = 'harbor_envs.other:OtherEnvironment'
    job['runtime']['baseline_policy'] = 'reuse_resources'
    with pytest.raises(ValueError, match='applies only to Modal inference'):
        prepare_run(job, directory=tmp_path)


def test_allocation_field_order_does_not_depend_on_the_interpreter_hash_seed():
    environment = load_yaml(EXTENDED / 'task.yaml')['environment']
    allocation = resources(environment, {})
    assert list(allocation) == [key for key in RESOURCE_KEYS if key in allocation]
    probe = (
        'import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]);'
        'from schemas.build import load_yaml;'
        'from schemas.run_config import modal_files;'
        "source = Path(sys.argv[1]) / 'tasks/infer-qwen3p8-27b';"
        "overrides = {p: {'gpu_types': ['H200'], 'storage_mb': None}"
        " for p in ('agent', 'benchmark', 'serve')};"
        "files = modal_files(source, load_yaml(source / 'task.yaml'), overrides, 'calibrate');"
        "sys.stdout.buffer.write(files[Path('task.toml')])"
    )
    compiled = []
    for seed in ('1', '2'):  # Two seeds that iterate a six-element string set in a different order.
        result = subprocess.run([sys.executable, '-c', probe, str(ROOT)], cwd=ROOT,
                                capture_output=True, env={'PYTHONHASHSEED': seed, 'PATH': '/usr/bin:/bin'})
        assert result.returncode == 0, result.stderr.decode()
        compiled.append(result.stdout)
    assert compiled[0] and compiled[0] == compiled[1]


def test_input_group_resolution_keeps_the_declared_descriptor_fields():
    platform = deepcopy(load_yaml(EXTENDED / 'task.yaml')['platforms']['modal'])
    group = run_config.input_group(EXTENDED, 'data', 'data', platform['data'], platform['data']['mount'])
    assert {key: group[key] for key in platform['data']} == platform['data']
    assert group['kind'] == 'data' and len(group['files']) > 1
