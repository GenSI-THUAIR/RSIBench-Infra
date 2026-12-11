"""Verify the Modal image recipe renders a deterministic Dockerfile and refuses an input it cannot interpolate.

`cpu_image_recipe` renders both the agent sandbox image and the trusted verifier image of every
compiled snapshot, and `input_mounts` is the single place where the Modal compiler, the standalone
bundle, and the Harbor Hub package agree on where a read-only asset lands. Neither runs during
`schemas.build --check`, so without these cases a value that reshapes a directive, or a mount no
contract could address, would surface only once a scored run had built its images.
"""
from __future__ import annotations

import json
from pathlib import Path
import tomllib

import pytest

from schemas.build import is_training_scoring, load_yaml
from schemas.modal_recipe import (DEFAULT_DATA_MOUNT, MODAL_CLIENT_PIN, cpu_image_recipe,
                                  input_mounts, sha)
from schemas.run_config import modal_files

ROOT = Path(__file__).resolve().parents[1]
IMAGE = f'docker.io/library/example@sha256:{"0" * 64}'
REPO = '/sgl-workspace/sglang'
SCORING = {'model_path': '/mnt/rsibench/example-model'}
# The extended task is the one published contract that ships an engine overlay and an extra model.
EXTENDED = ROOT / 'tasks/infer-qwen3ttsbase-1p7b'
EXTENDED_OVERRIDES = {phase: {'storage_mb': None} for phase in ('agent', 'benchmark', 'serve')}
# Training tasks declare no platforms.modal block and build no Modal image.
INFERENCE_TASKS = [task for task in sorted(ROOT.glob('tasks/*/task.yaml'))
                   if not is_training_scoring(load_yaml(task)['verifier']['scoring'])]
DIRECTIVES = {'FROM', 'USER', 'RUN', 'COPY', 'ENV', 'ENTRYPOINT'}
BASE = (f'FROM {IMAGE}\n'
        'USER root\n'
        'RUN apt-get update && apt-get install -y --no-install-recommends git sudo ca-certificates'
        ' && rm -rf /var/lib/apt/lists/*\n'
        f'RUN python3 -m pip install {MODAL_CLIENT_PIN}\n')
SETUP = ('COPY runtime-setup.sh /tmp/runtime-setup.sh\n'
         'RUN bash /tmp/runtime-setup.sh\n'
         f'ENV PYTHONPATH={REPO}\n')
BOOTSTRAP = ('COPY sandbox_bootstrap.py /tmp/sandbox_bootstrap.py\n'
             f'RUN python3 /tmp/sandbox_bootstrap.py {REPO}\n')
# A value that is not one plain word changes the meaning of the directive it lands in.
MALFORMED_WORDS = [pytest.param('/example\nUSER nobody', id='newline-opens-a-directive'),
                   pytest.param('/example tag', id='whitespace-changes-the-arity'),
                   pytest.param('/example:$TAG', id='dollar-is-substituted-by-the-builder'),
                   pytest.param('/example;id', id='shell-metacharacter'),
                   pytest.param('"/example"', id='quoted-word'),
                   pytest.param('/example\x7f', id='control-character'),
                   pytest.param('', id='empty'),
                   pytest.param(None, id='undeclared'),
                   pytest.param(7, id='not-a-string'),
                   pytest.param(['/example'], id='list')]


def test_the_minimal_recipe_installs_the_modal_client_and_the_bootstrap_only():
    assert cpu_image_recipe(IMAGE, REPO, False) == BASE + BOOTSTRAP


def test_a_declared_setup_script_runs_before_the_bootstrap_and_exports_the_engine_path():
    """The overlay must be installed before `sandbox_bootstrap.py` freezes the clean engine tree.

    The bootstrap commits the baseline the verifier later compares a submitted layer against, so an
    overlay applied after it would be read as an agent edit on every run.
    """
    assert cpu_image_recipe(IMAGE, REPO, True) == BASE + SETUP + BOOTSTRAP


def test_an_entrypoint_override_is_emitted_as_a_json_array():
    recipe = cpu_image_recipe(IMAGE, REPO, False, ['/bin/bash', '-lc'])
    assert recipe == BASE + BOOTSTRAP + 'ENTRYPOINT ["/bin/bash", "-lc"]\n'


def test_an_empty_entrypoint_list_resets_the_inherited_entrypoint():
    """Two published tasks declare `entrypoint: []` to drop an engine entrypoint that would
    otherwise swallow the sandbox command, so the empty list must stay distinct from no override."""
    assert cpu_image_recipe(IMAGE, REPO, False, []) == BASE + BOOTSTRAP + 'ENTRYPOINT []\n'
    assert 'ENTRYPOINT' not in cpu_image_recipe(IMAGE, REPO, False, None)


def test_the_same_inputs_render_the_same_image_digest():
    # run_config pins dockerfile_sha256 into the runtime spec, which the verifier reads back.
    recipe = cpu_image_recipe(IMAGE, REPO, True, ['/bin/bash'])
    assert sha(recipe.encode()) == sha(cpu_image_recipe(IMAGE, REPO, True, ['/bin/bash']).encode())


def test_the_compiled_snapshot_builds_both_images_from_this_recipe():
    """The agent sandbox and the trusted verifier must be the same image, pinned by one digest.

    A verifier image that drifted from the agent image would measure a submitted layer on a
    different base than the one the agent optimized.
    """
    cfg = load_yaml(EXTENDED / 'task.yaml')
    platform = cfg['platforms']['modal']
    expected = cpu_image_recipe(platform['image'], cfg['verifier']['scoring']['engine_repo'],
                                bool(platform.get('setup')), platform.get('entrypoint')).encode()
    files = modal_files(EXTENDED, cfg, EXTENDED_OVERRIDES, 'calibrate')
    assert files[Path('environment/Dockerfile')] == expected
    assert files[Path('tests/Dockerfile')] == expected
    assert json.loads(files[Path('tests/runtime.json')])['dockerfile_sha256'] == sha(expected)


@pytest.mark.parametrize('task', INFERENCE_TASKS, ids=lambda task: task.parent.name)
def test_every_published_contract_renders_one_known_directive_per_line(task):
    """A published image reference and engine path must already satisfy the recipe rules.

    The recipe runs at launch time, so neither `schemas.build --check` nor the health check reaches
    it; a new task could otherwise pin a reference that only fails once a run builds the image.
    """
    cfg = load_yaml(task)
    platform = cfg['platforms']['modal']
    repo = cfg['verifier']['scoring']['engine_repo']
    recipe = cpu_image_recipe(platform['image'], repo, bool(platform.get('setup')),
                              platform.get('entrypoint'))
    lines = recipe.splitlines()
    assert recipe.endswith('\n') and all(line.strip() for line in lines)
    assert all(line.split(' ', 1)[0] in DIRECTIVES for line in lines)
    assert lines[0] == f'FROM {platform["image"]}' and '@sha256:' in lines[0]
    # The overlay installs into the engine repository, so the export belongs to those tasks only.
    assert (f'ENV PYTHONPATH={repo}' in lines) == bool(platform.get('setup'))
    assert f'RUN python3 /tmp/sandbox_bootstrap.py {repo}' in lines


@pytest.mark.parametrize('value', MALFORMED_WORDS)
def test_a_base_reference_the_recipe_cannot_interpolate_is_refused(value):
    """`FROM` takes its argument verbatim, and this recipe also builds the trusted verifier image,
    so an accepted newline would add a directive that runs with verifier trust."""
    with pytest.raises(ValueError, match='Image base reference must be') as error:
        cpu_image_recipe(value, REPO, False)
    # The refusal quotes the rejected value and stays one log line.
    assert '\n' not in str(error.value)


@pytest.mark.parametrize('value', MALFORMED_WORDS)
def test_an_engine_repository_the_recipe_cannot_interpolate_is_refused(value):
    with pytest.raises(ValueError, match='Image engine repository must be') as error:
        cpu_image_recipe(IMAGE, value, True)
    assert '\n' not in str(error.value)


def test_a_relative_engine_repository_is_refused():
    # Both the bootstrap argument and PYTHONPATH address the engine by absolute container path.
    with pytest.raises(ValueError, match='must be an absolute container path'):
        cpu_image_recipe(IMAGE, 'sgl-workspace/sglang', True)


@pytest.mark.parametrize('entrypoint', [pytest.param('/bin/bash', id='string'),
                                        pytest.param(['/bin/bash', 3], id='non-string-element'),
                                        pytest.param([['/bin/bash']], id='nested-list'),
                                        pytest.param(('/bin/bash',), id='tuple'),
                                        pytest.param({'cmd': '/bin/bash'}, id='mapping')])
def test_an_entrypoint_override_that_is_not_a_string_list_is_refused(entrypoint):
    with pytest.raises(ValueError, match='Image entrypoint override must be a list of strings'):
        cpu_image_recipe(IMAGE, REPO, False, entrypoint)


def test_the_sandbox_modal_client_matches_the_project_pin():
    """The sandbox client drives the same Modal control plane as the launcher, so one pin serves."""
    extras = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']['optional-dependencies']
    pins = {spec.split('[')[0]: spec for spec in extras['modal']}
    assert MODAL_CLIENT_PIN == f'modal=={pins["modal"].split("==")[1]}'
    assert f'RUN python3 -m pip install {MODAL_CLIENT_PIN}\n' in cpu_image_recipe(IMAGE, REPO, False)


def test_a_group_without_a_mount_falls_back_to_the_shared_defaults():
    # The service loads the weights from scoring.model_path, and every task reads the same data root.
    assert input_mounts({'model': {}, 'data': {}}, SCORING) == {'model': SCORING['model_path'],
                                                                'data': DEFAULT_DATA_MOUNT}


def test_an_explicit_mount_overrides_the_default_of_its_group():
    platform = {'model': {'mount': '/mnt/rsibench/pinned-model'}, 'data': {'mount': '/mnt/rsibench'}}
    assert input_mounts(platform, SCORING) == {'model': '/mnt/rsibench/pinned-model',
                                               'data': '/mnt/rsibench'}


def test_an_empty_mount_is_read_as_undeclared():
    """The launch-time validator refuses an empty asset field upstream; resolving the default here
    keeps an empty string from reaching a published artifact as the asset location."""
    assert input_mounts({'model': {'mount': ''}, 'data': {'mount': None}}, SCORING) == {
        'model': SCORING['model_path'], 'data': DEFAULT_DATA_MOUNT}


@pytest.mark.parametrize('group,value,message', [
    pytest.param('model', 'mnt/rsibench/model', 'model mount must be an absolute path',
                 id='model-relative'),
    pytest.param('data', 'rsibench', 'data mount must be an absolute path', id='data-relative'),
    pytest.param('model', 7, 'model mount must be a nonempty string', id='model-not-a-string'),
    pytest.param('data', ['/mnt/rsibench'], 'data mount must be a nonempty string', id='data-list'),
    pytest.param('model', True, 'model mount must be a nonempty string', id='model-boolean')])
def test_a_mount_no_contract_could_address_is_refused(group, value, message):
    """Both release packagers write the resolved mount into a published artifact as it stands: the
    standalone bundle manifest and the Hub `task-meta.json` carry it with no second check."""
    platform = {'model': {}, 'data': {}}
    platform[group]['mount'] = value
    with pytest.raises(ValueError, match=message):
        input_mounts(platform, SCORING)


def test_a_service_model_path_that_is_not_absolute_is_refused():
    with pytest.raises(ValueError, match='model mount must be an absolute path'):
        input_mounts({'model': {}, 'data': {}}, {'model_path': 'models/example'})
