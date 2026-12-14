"""Verify trusted SFT LR scheduler pre-update indexing, negative controls, and Gate continuity."""
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from verify.resources import payload_dir
sys.path.insert(0, str(payload_dir()))
from sft_train_driver import scheduled_adam_params
from train_curve_driver import optimizer_steps


def workload():
    return {'loss_fn': 'cross_entropy', 'adam': {'learning_rate': 1e-5},
            'lr_schedule': {'style': 'cosine', 'warmup_init': 0, 'warmup_steps': 10,
                            'total_steps': 110, 'min_lr': 1e-6}}


def test_megatron_update_before_scheduler_step():
    config = workload()
    assert scheduled_adam_params(config, 0)['learning_rate'] == 0
    assert scheduled_adam_params(config, 5)['learning_rate'] == pytest.approx(5e-6)
    assert scheduled_adam_params(config, 10)['learning_rate'] == pytest.approx(1e-5)
    assert scheduled_adam_params(config, 60)['learning_rate'] == pytest.approx(5.5e-6)
    assert scheduled_adam_params(config, 109)['learning_rate'] > 1e-6
    with pytest.raises(ValueError, match='schedule length'):
        scheduled_adam_params(config, 110)


@pytest.mark.parametrize('step', [0, 1, 9, 10, 50, 109])
def test_controls_scale_entire_curve(step):
    config = workload()
    reference = scheduled_adam_params(config, step)['learning_rate']
    assert scheduled_adam_params(config, step, 0)['learning_rate'] == 0
    assert scheduled_adam_params(config, step, 1e-4)['learning_rate'] == pytest.approx(reference * 10)
    assert config['adam']['learning_rate'] == 1e-5


def test_curve_continues_schedule_between_batches():
    rates = []
    client = SimpleNamespace(forward_backward=lambda *args: 'forward',
                             optim_step=lambda adam: rates.append(adam['learning_rate']))
    tinker = SimpleNamespace(types=SimpleNamespace(AdamParams=lambda **kwargs: kwargs))
    schedule = SimpleNamespace(ppo_epochs=1, minibatch_size=2)
    for offset in range(12):
        list(optimizer_steps(client, tinker, workload(), schedule, [1, 2], step_offset=offset))
    assert rates == [scheduled_adam_params(workload(), n)['learning_rate'] for n in range(12)]
    assert rates[11] < rates[10]


def test_legacy_constant_lr_unchanged():
    config = {'adam': {'learning_rate': 2e-6, 'beta1': 0.9}}
    assert scheduled_adam_params(config, 30) == config['adam']
    assert scheduled_adam_params(config, 3, 0) == {'learning_rate': 0, 'beta1': 0.9}


@pytest.mark.parametrize('step,peak,error', [
    (-1, None, 'optimizer step must be a non-negative integer'),
    (1.0, None, 'optimizer step must be a non-negative integer'),
    (True, None, 'optimizer step must be a non-negative integer'),
    (0, -1e-5, 'learning rate must be finite and non-negative'),
    (0, float('nan'), 'learning rate must be finite and non-negative'),
    (0, float('inf'), 'learning rate must be finite and non-negative'),
])
def test_unusable_step_or_negative_control_is_rejected(step, peak, error):
    with pytest.raises(ValueError, match=error):
        scheduled_adam_params(workload(), step, peak)


@pytest.mark.parametrize('override,error', [
    ({'style': 'linear'}, 'only cosine scheduler warming up from 0'),
    ({'warmup_init': 1e-7}, 'only cosine scheduler warming up from 0'),
    ({'warmup_steps': 110}, 'invalid cosine scheduler parameters'),
    ({'warmup_steps': -1}, 'invalid cosine scheduler parameters'),
    ({'warmup_steps': 10.0}, 'invalid cosine scheduler parameters'),
    ({'total_steps': 110.0}, 'invalid cosine scheduler parameters'),
    ({'min_lr': 1e-4}, 'invalid cosine scheduler parameters'),
    ({'min_lr': -1e-9}, 'invalid cosine scheduler parameters'),
])
def test_unusable_schedule_parameters_are_rejected(override, error):
    config = workload()
    config['lr_schedule'].update(override)
    with pytest.raises(ValueError, match=error):
        scheduled_adam_params(config, 0)


def test_cosine_schedule_requires_a_positive_peak():
    config = workload()
    config['adam']['learning_rate'] = 0.0
    config['lr_schedule']['min_lr'] = 0.0
    with pytest.raises(ValueError, match='invalid cosine scheduler parameters'):
        scheduled_adam_params(config, 0)


def test_a_workload_that_declares_no_adam_block_names_the_workload():
    """Two routes resolve these rates - the trusted driver and the host contract that recomputes
    them from the same workload - and neither reaches this through the contract check. A workload
    short of the block would otherwise raise a bare key error naming `adam` and nothing about the
    document it is missing from, after a branch has already paid for its timed window."""
    config = workload()
    del config['adam']
    with pytest.raises(ValueError, match=re.escape('verifier config workload declares no adam')):
        scheduled_adam_params(config, 0)


def test_an_adam_block_that_declares_no_peak_rate_names_the_block():
    config = workload()
    del config['adam']['learning_rate']
    with pytest.raises(ValueError, match=re.escape(
            'verifier config workload.adam declares no learning_rate')):
        scheduled_adam_params(config, 0)


@pytest.mark.parametrize('block', ['adam', 'lr_schedule'], ids=[
    'an_adam_block_written_as_the_peak_rate_itself',
    'a_schedule_written_as_the_style_it_declares',
])
def test_a_block_the_scheduler_reads_key_by_key_is_named_rather_than_subscripted(block):
    config = workload()
    config[block] = 'cosine'
    with pytest.raises(TypeError, match=re.escape(
            f'verifier config workload.{block} must be a JSON object, not a str')):
        scheduled_adam_params(config, 0)


@pytest.mark.parametrize('field', ['style', 'warmup_init', 'warmup_steps', 'total_steps', 'min_lr'])
def test_a_declared_schedule_short_of_a_field_names_the_schedule_it_belongs_to(field):
    """A declared schedule owes all five, and the block is named because two of them - the warmup
    step count, and a total the workload states as its own step counts - read as field names the
    operator can find under `workload` as well. Only a workload declaring `lr_schedule` is held to
    them: one that declares none keeps the constant rate the Adam block carries."""
    config = workload()
    del config['lr_schedule'][field]
    with pytest.raises(ValueError, match=re.escape(
            f'verifier config workload.lr_schedule declares no {field}')):
        scheduled_adam_params(config, 0)
