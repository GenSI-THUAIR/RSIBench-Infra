"""Rejections and side paths of the Modal adapter, its network conventions, and the Lite launcher.

Arguments: none. Example: PYTHONPATH=. .venv/bin/python3 -m pytest tests/test_modal_platform_branches.py -q
Covers the branches the lifecycle suite does not reach: the read-only mount plan and the links that
complete a staged one, the evaluation factory, the single execution target, trusted input
preparation, the service network contract, the video calibration guards, and the configuration each
launcher mode selects. Every platform call is replaced by a local double, the linker runs against a
temporary tree, and the launcher never reaches its exec, so no cloud resource is used.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import pytest

from harbor.environments.base import NetworkMode, NetworkPolicy
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.paths import TrialPaths
from harbor_envs.modal.network import (SERVICE_HOST_ENV, configure_job_network, modal_driver_env,
                                       modal_network_env)
from harbor_envs.modal.video_calibration import apply_video_calibration
from scripts.run import run_modal_lite
from verify.delivery.patch_eval import exec_detail

HAS_MODAL = importlib.util.find_spec('modal') is not None
if HAS_MODAL:
    import modal
    from harbor_envs.modal import ModalEnvironment
    from harbor_envs.modal.environment import _plan_agent_readonly_volumes

ROOT = Path(__file__).resolve().parents[1]
LITE_VERIFIER = 'verify.inference.runtime_infer_verifier:RuntimeInferVerifier'


def build_environment(root: Path, **kwargs):
    """Construct the adapter against a local environment directory, as Harbor does per phase."""
    environment_dir = root / 'environment'
    environment_dir.mkdir(exist_ok=True)
    (environment_dir / 'Dockerfile').write_text('FROM debian:bookworm-slim\n')
    kwargs.setdefault('task_env_config', EnvironmentConfig(workdir='/app'))
    return ModalEnvironment(environment_dir=environment_dir, environment_name='test',
                            session_id='test__patched_serve',
                            trial_paths=TrialPaths(trial_dir=root), **kwargs)


# --- Service network conventions -------------------------------------------------------------


def test_only_a_modal_backend_receives_the_service_network():
    config = {'environment': {'import_path': 'harbor.environments.docker:DockerEnvironment'}}
    assert configure_job_network(config) is False
    assert config == {'environment': {'import_path': 'harbor.environments.docker:DockerEnvironment'}}
    assert configure_job_network({}) is False


@pytest.mark.parametrize('config,environment', [
    ({'environment': {'import_path': 'harbor_envs.modal:ModalEnvironment'}}, None),
    ({'environment': {'import_path': 'harbor.environments.modal:ModalEnvironment'}}, None),
    ({'environment': {'type': 'modal'}}, None),
    ({'environment': {'env': {'KEEP': '1'}}}, 'modal'),
    ({}, 'modal'),
])
def test_resolved_modal_backend_keeps_existing_environment_entries(config, environment):
    existing = dict(config.get('environment', {}).get('env', {}))
    assert configure_job_network(config, environment) is True
    assert config['environment']['env'] == {**existing, **modal_network_env()}


@pytest.mark.parametrize('port,message', [
    (8000.0, 'integer between'), (True, 'integer between'), ('8000', 'integer between'),
    (1023, 'integer between'), (65536, 'integer between'),
    (29500, 'overlaps distributed'), (29501, 'overlaps distributed'),
])
def test_service_port_must_be_usable_and_clear_of_distributed_ports(port, message):
    with pytest.raises(ValueError, match=message):
        modal_network_env(port)


def test_alternate_service_port_keeps_the_frozen_distributed_ports():
    env = modal_network_env(8080)
    assert env[SERVICE_HOST_ENV] == '0.0.0.0'
    assert env['HARBOR_SERVICE_PORT'] == '8080'
    assert env['HARBOR_DIST_PORT'] == env['VLLM_PORT'] == '29500'
    assert env['HARBOR_DP_RPC_PORT'] == '29501'


def test_only_vllm_disables_the_cuda_compatibility_override():
    assert modal_driver_env('vllm') == {'HARBOR_CUDA_COMPATIBILITY': '0'}
    assert modal_driver_env('sglang') == {}


# --- Video calibration guards ----------------------------------------------------------------


def test_video_calibration_requires_a_video_task_and_known_fields():
    with pytest.raises(ValueError, match='requires a video-reference task'):
        apply_video_calibration({'gate': {'kind': 'tts-c1-wer'}}, {})
    with pytest.raises(ValueError, match='Unknown Modal video calibration fields'):
        apply_video_calibration({'gate': {'kind': 'video-reference'}}, {'bench_serving': {}})


# --- Lite launcher mode selection ------------------------------------------------------------


def launch(monkeypatch, argv: list[str]) -> dict:
    """Run the launcher up to the hand-off and return the command it would have executed."""
    recorded: dict = {}
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(run_modal_lite.os, 'execvpe',
                        lambda file, args, env: recorded.update(file=file, args=args, env=env))
    monkeypatch.setattr(sys, 'argv', ['run_modal_lite.py', *argv])
    run_modal_lite.main()
    return recorded


@pytest.mark.parametrize('mode,config', [
    ([], 'configs/harbor-modal-smoke.yaml'),
    (['--mode', 'smoke'], 'configs/harbor-modal-smoke.yaml'),
    (['--mode', 'score'], 'configs/harbor-modal.yaml'),
    (['--mode', 'calibrate'], 'configs/harbor-modal-calibrate.yaml'),
    (['--mode', 'cpu'], 'configs/harbor-modal-cpu.yaml'),
])
def test_each_launcher_mode_selects_one_committed_configuration(monkeypatch, mode, config):
    recorded = launch(monkeypatch, mode)
    assert recorded['file'] == 'bash'
    assert recorded['args'] == ['bash', 'scripts/run/run_task.sh', '--config', config,
                                '--verifier', LITE_VERIFIER]
    assert (ROOT / config).is_file()


def test_launcher_forwards_harbor_arguments_and_names_the_job(monkeypatch):
    recorded = launch(monkeypatch, ['--mode', 'score', '--local-mode', '--',
                                    '--path', 'tasks/infer-qwen3vl-32b'])
    assert recorded['args'] == ['bash', 'scripts/run/run_task.sh', '--config',
                                'configs/harbor-modal.yaml', '--verifier', LITE_VERIFIER,
                                '--local-mode', '--path', 'tasks/infer-qwen3vl-32b']
    assert recorded['env']['RUN_TASK_JOB_NAME'].startswith('modal-lite-score-')
    assert Path.cwd() == ROOT


def test_launcher_keeps_an_externally_chosen_job_name(monkeypatch):
    monkeypatch.setenv('RUN_TASK_JOB_NAME', 'operator-chosen')
    assert launch(monkeypatch, [])['env']['RUN_TASK_JOB_NAME'] == 'operator-chosen'


# --- Read-only mount planning ----------------------------------------------------------------


@unittest.skipUnless(HAS_MODAL, 'requires Modal extra')
class ReadonlyMountPlanTest(unittest.TestCase):
    def test_overlapping_model_mounts_are_rejected(self):
        inputs = [{'kind': 'model', 'mount': '/mnt/rsibench/model', 'volume': 'vol-a'},
                  {'kind': 'model', 'mount': '/mnt/rsibench/model/stage2', 'volume': 'vol-b'}]
        with self.assertRaisesRegex(ValueError, 'Overlapping Modal model mount path'):
            _plan_agent_readonly_volumes(inputs)

    def test_data_mount_cannot_reuse_a_model_mount_path(self):
        inputs = [{'kind': 'model', 'mount': '/mnt/rsibench', 'volume': 'vol-model'},
                  {'kind': 'data', 'mount': '/mnt/rsibench', 'volume': 'vol-data'}]
        with self.assertRaisesRegex(ValueError, 'Conflicting Modal data mount path'):
            _plan_agent_readonly_volumes(inputs)

    def test_data_mount_inside_a_model_mount_is_unsupported(self):
        inputs = [{'kind': 'model', 'mount': '/mnt/rsibench', 'volume': 'vol-model'},
                  {'kind': 'data', 'mount': '/mnt/rsibench/data', 'volume': 'vol-data'}]
        with self.assertRaisesRegex(ValueError, 'Unsupported nested Modal data mount'):
            _plan_agent_readonly_volumes(inputs)

    def test_each_staged_data_ancestor_gets_its_own_sibling_path(self):
        inputs = [{'kind': 'model', 'mount': '/mnt/a/model', 'volume': 'vol-model-a'},
                  {'kind': 'model', 'mount': '/mnt/b/model', 'volume': 'vol-model-b'},
                  {'kind': 'data', 'mount': '/mnt/a', 'volume': 'vol-data-a'},
                  {'kind': 'data', 'mount': '/mnt/b', 'volume': 'vol-data-b'},
                  {'kind': 'data', 'mount': '/mnt/c', 'volume': 'vol-data-c'}]
        volumes, linked = _plan_agent_readonly_volumes(inputs)
        self.assertEqual(volumes, {'/mnt/a/model': 'vol-model-a', '/mnt/b/model': 'vol-model-b',
                                   '/mnt/.rsibench-readonly-data-0': 'vol-data-a',
                                   '/mnt/.rsibench-readonly-data-1': 'vol-data-b',
                                   '/mnt/c': 'vol-data-c'})
        self.assertEqual(linked, [('/mnt/a', '/mnt/.rsibench-readonly-data-0'),
                                  ('/mnt/b', '/mnt/.rsibench-readonly-data-1')])


# --- Adapter rejections and side paths -------------------------------------------------------


@unittest.skipUnless(HAS_MODAL, 'requires Modal extra')
class ModalAdapterBranchTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / '.agents/workdir')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.env = build_environment(self.root)

    def runtime(self, **overrides):
        return {'gpus': 1, 'gpu': 'H200', 'serve_cpus': 8, 'serve_memory_mb': 4096,
                'sha256': 'runtime-digest', 'network': modal_network_env(),
                'driver_env': {'HARBOR_CUDA_COMPATIBILITY': '0'},
                'inputs': [{'kind': 'model', 'mount': '/mnt/model', 'volume': 'vol-model'},
                           {'kind': 'data', 'mount': '/mnt/data', 'volume': 'vol-data'}],
                **overrides}

    def task(self, timeout_sec=60):
        return SimpleNamespace(short_name='fixture', config=SimpleNamespace(
            verifier=SimpleNamespace(timeout_sec=timeout_sec)),
            paths=SimpleNamespace(environment_dir=self.env.environment_dir))

    def test_each_sandbox_is_isolated_from_a_shared_pod_workdir(self):
        self.assertFalse(self.env._requires_workdir_lock())

    def test_published_service_requires_a_direct_public_sandbox(self):
        for policy in (NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
                       NetworkPolicy(network_mode=NetworkMode.ALLOWLIST,
                                     allowed_hosts=['example.invalid'])):
            with self.assertRaisesRegex(ValueError, 'direct public Modal sandbox'):
                build_environment(self.root, encrypted_ports=[8000], network_policy=policy)
        # The same restricted policy is accepted for an Agent or Benchmark container, which publishes no port.
        self.assertEqual(build_environment(
            self.root, network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK))._encrypted_ports, [])

    def test_evaluation_factory_refuses_a_training_profile_and_an_unverified_runtime(self):
        with self.assertRaisesRegex(NotImplementedError, 'training evaluation is not configured'):
            self.env.create_evaluation_environment(task=self.task(), trial_paths=self.env.trial_paths,
                                                   logger=self.env.logger, profile={'name': 'sft'})
        for runtime, scoring in [(None, {}), (self.runtime(), None)]:
            with self.assertRaisesRegex(ValueError, 'verified runtime and scoring configuration'):
                self.env.create_evaluation_environment(task=self.task(), trial_paths=self.env.trial_paths,
                                                       logger=self.env.logger, runtime=runtime,
                                                       scoring=scoring)

    def test_serve_environment_publishes_one_port_and_mounts_models_read_only(self):
        self.env._sandbox = SimpleNamespace(object_id='sb-benchmark')
        serve = self.env.create_evaluation_environment(
            task=self.task(), trial_paths=self.env.trial_paths, logger=self.env.logger,
            runtime=self.runtime(), scoring={'gate': {'kind': 'text-reference'}})
        self.assertEqual(serve._encrypted_ports, [8000])
        self.assertEqual(serve._readonly_volumes, {'/mnt/model': 'vol-model'})
        self.assertEqual(serve.task_env_config.env,
                         {**modal_network_env(), 'HARBOR_CUDA_COMPATIBILITY': '0'})
        self.assertEqual(serve.task_env_config.workdir, '/workspace/deploy')
        self.assertEqual(serve._sandbox_timeout, 660)
        self.assertEqual(serve.lifecycle, {
            'backend': 'modal', 'runtime_spec_sha256': 'runtime-digest',
            'evaluation_mode': 'separate', 'agent_runtime': 'harbor_envs.modal.ModalEnvironment',
            'benchmark_session_id': self.env.session_id, 'benchmark_sandbox_id': 'sb-benchmark'})
        # A verifier budget beyond one day cannot outlive the Modal sandbox limit.
        long_serve = self.env.create_evaluation_environment(
            task=self.task(timeout_sec=10**6), trial_paths=self.env.trial_paths,
            logger=self.env.logger, runtime=self.runtime(), scoring={})
        self.assertEqual(long_serve._sandbox_timeout, 86400)

    async def test_only_one_execution_target_is_accepted_and_output_is_forwarded(self):
        self.env.exec = AsyncMock(return_value=SimpleNamespace(
            return_code=0, stdout='ready\n', stderr='warning\n'))
        with self.assertRaisesRegex(ValueError, 'pod_name is unsupported'):
            await self.env._exec_cmd_platform('true', pod_name='head-1')
        self.env.exec.assert_not_awaited()
        seen = []
        result = await self.env._exec_cmd_platform('true', cwd='/tmp', timeout_sec=5,
                                                   on_output=AsyncMock(side_effect=
                                                                       lambda text, stream: seen.append((stream, text))))
        self.assertEqual(result.return_code, 0)
        self.assertEqual(seen, [('stdout', 'ready\n'), ('stderr', 'warning\n')])
        self.env.exec.assert_awaited_once_with('true', cwd='/tmp', env=None, timeout_sec=5, user=None)

    async def test_quiet_command_forwards_nothing(self):
        self.env.exec = AsyncMock(return_value=SimpleNamespace(return_code=0, stdout='', stderr=''))
        on_output = AsyncMock()
        await self.env._exec_cmd_platform('true', on_output=on_output)
        on_output.assert_not_awaited()

    async def test_terminal_state_is_unknown_without_a_sandbox_and_reported_when_it_is_gone(self):
        self.assertIsNone(self.env._sandbox)
        self.assertIsNone(await self.env.terminal_state_reason())
        self.env._sandbox = SimpleNamespace(object_id='sb-gone', poll=SimpleNamespace(
            aio=AsyncMock(side_effect=modal.exception.NotFoundError('sandbox removed'))))
        self.assertEqual(await self.env.terminal_state_reason(),
                         'Modal sandbox sb-gone no longer exists')

    async def test_a_sandbox_that_keeps_running_after_termination_is_an_error(self):
        sandbox = SimpleNamespace(object_id='sb-stuck', terminate=SimpleNamespace(aio=AsyncMock()),
                                  wait=SimpleNamespace(aio=AsyncMock()),
                                  poll=SimpleNamespace(aio=AsyncMock(return_value=None)))
        self.env._sandbox = sandbox
        with self.assertRaisesRegex(RuntimeError, 'did not terminate: sb-stuck'):
            await self.env._stop_owned_job()
        # The sandbox stays claimed, so a later stop retries the termination instead of leaking it.
        self.assertIs(self.env._sandbox, sandbox)

    async def test_stopping_an_unowned_job_is_a_no_op(self):
        self.env._sandbox = None
        self.env.lifecycle = {}
        await self.env._stop_owned_job()
        self.assertEqual(self.env.lifecycle, {})

    async def test_terminal_status_is_recorded_in_the_lifecycle_receipt(self):
        self.env._sandbox = SimpleNamespace(object_id='sb-done',
                                            terminate=SimpleNamespace(aio=AsyncMock()),
                                            wait=SimpleNamespace(aio=AsyncMock()),
                                            poll=SimpleNamespace(aio=AsyncMock(return_value=0)))
        self.env.lifecycle = {'backend': 'modal'}
        await self.env._stop_owned_job()
        receipt = json.loads((self.env.trial_paths.verifier_dir / 'runtime-lifecycle.json').read_text())
        self.assertEqual(receipt['serve_terminal_status'], 0)
        self.assertEqual(receipt['backend'], 'modal')
        self.assertIn('finished_at', receipt)

    async def test_service_endpoint_is_read_from_the_sandbox_tunnel(self):
        tunnel = SimpleNamespace(url='https://service.modal.host')
        self.env._sandbox = SimpleNamespace(object_id='sb-serve', tunnels=SimpleNamespace(
            aio=AsyncMock(return_value={8000: tunnel})))
        self.assertEqual(await self.env.service_endpoint(8000), 'https://service.modal.host')
        self.assertEqual(self.env.sandbox_id, 'sb-serve')

    async def test_model_service_requires_the_standard_gpu_runtime(self):
        self.env._encrypted_ports = [8000]
        with self.assertRaisesRegex(ValueError, 'standard GPU-capable Modal runtime'):
            await self.env._create_sandbox(experimental_options={'enable_gvisor_gpu': False})

    async def test_trusted_input_preparation_needs_credentials(self):
        from modal.config import config
        self.env.exec = AsyncMock()
        for tokens in ({'token_id': None, 'token_secret': 'secret'},
                       {'token_id': 'identifier', 'token_secret': ''}):
            with patch.object(config, 'get', side_effect=lambda key: tokens[key]):
                with self.assertRaisesRegex(ValueError, 'credentials unavailable'):
                    await self.env.prepare_inputs(self.root / 'runtime.json', self.root / 'inputs.py')
        self.env.exec.assert_not_awaited()

    async def test_input_preparation_reports_the_container_failure_and_keeps_the_report(self):
        from modal.config import config
        self.env.upload_file = AsyncMock()
        self.env.download_file = AsyncMock()
        runtime_path, script_path = self.root / 'runtime.json', self.root / 'inputs.py'
        with patch.object(config, 'get', side_effect=lambda key: 'value'):
            self.env.exec = AsyncMock(return_value=SimpleNamespace(
                return_code=1, stdout='', stderr='manifest digest mismatch'))
            with self.assertRaisesRegex(RuntimeError, 'manifest digest mismatch'):
                await self.env.prepare_inputs(runtime_path, script_path)
            self.env.download_file.assert_not_awaited()
            self.env.exec = AsyncMock(return_value=SimpleNamespace(
                return_code=0, stdout='', stderr=''))
            await self.env.prepare_inputs(runtime_path, script_path)
        self.assertEqual([call.args for call in self.env.upload_file.await_args_list],
                         [(script_path, '/logs/verifier/modal_inputs.py'),
                          (runtime_path, '/logs/verifier/runtime.json'),
                          (script_path, '/logs/verifier/modal_inputs.py'),
                          (runtime_path, '/logs/verifier/runtime.json')])
        self.env.download_file.assert_awaited_once_with(
            '/logs/verifier/inputs.json', self.env.trial_paths.verifier_dir / 'inputs.json')
        self.assertEqual(self.env.exec.await_args.kwargs['env'],
                         {'MODAL_TOKEN_ID': 'value', 'MODAL_TOKEN_SECRET': 'value'})


# --- Staged read-only data links -------------------------------------------------------------


@unittest.skipUnless(HAS_MODAL, 'requires Modal extra')
class StagedReadonlyLinkTest(unittest.IsolatedAsyncioTestCase):
    """Run the linker the adapter sends into a started sandbox, against a local tree.

    The plan above decides which data mount is staged; these links are what an agent then reads at
    the path its contract declares, and they are written by a program this module builds as one
    command string. Asserting on that string holds almost nothing - it reads the same whichever
    direction the pairs are unpacked in and whichever entries are skipped - so every case here
    executes the command the adapter built, with this interpreter standing in for the sandbox's
    `python3`, and reads back the tree it left behind.
    """

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / '.agents/workdir')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.env = build_environment(self.root)
        self.commands: list[str] = []

    def stage(self, *names, mount='mnt/rsibench', staged='mnt/.staged-data'):
        """Publish files *names* in a staged read-only directory, declared for the mount path."""
        source = self.root / staged
        source.mkdir(parents=True)
        for name in names:
            (source / name).write_text(f'{name} bytes\n')
        destination = self.root / mount
        self.env._linked_readonly_mounts = [(str(destination), str(source))]
        return destination, source

    async def link(self, result=None):
        """Drive `_ensure_job`, running the linker locally unless a canned *result* replaces it."""
        async def exec_locally(command, **kwargs):
            self.commands.append(command)
            if result is not None:
                return result
            argv = shlex.split(command)
            self.assertEqual(argv[0], 'python3')
            # The adapter runs the linker from a directory of the sandbox image, so it is driven
            # from one here too: every path it touches has to come from the pairs it was handed.
            finished = subprocess.run([sys.executable, *argv[1:]], cwd=kwargs['cwd'],
                                      capture_output=True, text=True)
            return SimpleNamespace(return_code=finished.returncode,
                                   stdout=finished.stdout, stderr=finished.stderr)

        self.env.exec = exec_locally
        with patch('harbor.environments.modal.ModalEnvironment.start', new=AsyncMock()):
            await self.env._ensure_job()

    async def test_staged_entries_are_linked_beside_the_model_mount_mounted_under_them(self):
        destination, source = self.stage('prompts.json', '.rsibench-ready.json', 'wan22-model')
        (source / 'videos').mkdir()
        (source / 'videos' / 'clip.mp4').write_bytes(b'media')
        (destination / 'wan22-model').mkdir(parents=True)
        (destination / 'wan22-model' / 'config.json').write_text('{}\n')
        await self.link()
        # Each link points from the declared path into the staged volume, never the other way.
        self.assertEqual(os.readlink(destination / 'videos'), str(source / 'videos'))
        self.assertEqual((destination / 'videos' / 'clip.mp4').read_bytes(), b'media')
        self.assertEqual((destination / 'prompts.json').read_text(), 'prompts.json bytes\n')
        # The readiness marker belongs to the asset volume, not to the data tree a task reads.
        self.assertFalse((destination / '.rsibench-ready.json').exists())
        self.assertFalse((destination / '.rsibench-ready.json').is_symlink())
        # The model Volume Modal mounted under the declared path keeps its own contents, even
        # though the staged volume carries an entry of that name for the linker to trip over.
        self.assertFalse((destination / 'wan22-model').is_symlink())
        self.assertEqual((destination / 'wan22-model' / 'config.json').read_text(), '{}\n')

    async def test_a_declared_path_nothing_mounted_is_created_and_relinking_changes_nothing(self):
        destination, source = self.stage('prompts.json')
        self.assertFalse(destination.exists())
        await self.link()
        await self.link()
        self.assertEqual(len(self.commands), 2)
        self.assertEqual(sorted(entry.name for entry in destination.iterdir()), ['prompts.json'])
        self.assertEqual(os.readlink(destination / 'prompts.json'), str(source / 'prompts.json'))

    async def test_a_failed_link_pass_names_the_staged_pair_it_was_populating(self):
        destination, source = self.stage('prompts.json')
        shutil.rmtree(source)
        with self.assertRaises(RuntimeError) as caught:
            await self.link()
        message = str(caught.exception)
        self.assertIn(f'({source} -> {destination})', message)
        self.assertIn('FileNotFoundError', message)
        # The declared directory is created before the staged volume is read, so a failed pass
        # leaves it empty rather than half-linked - and the raised verdict is what aborts the run.
        self.assertEqual(list(destination.iterdir()), [])

    async def test_a_silent_linker_is_still_named_by_its_exit_code(self):
        destination, source = self.stage('prompts.json')
        for stdout, stderr, code, expected in [
                ('ignored\n', 'permission denied\n', 1, 'permission denied'),
                ('read-only file system\n', '', 1, 'read-only file system'),
                ('', '   \n', 137, 'rc=137, no output')]:
            with self.subTest(expected=expected):
                result = SimpleNamespace(return_code=code, stdout=stdout, stderr=stderr)
                with self.assertRaises(RuntimeError) as caught:
                    await self.link(result=result)
                message = str(caught.exception)
                self.assertIn(f'({source} -> {destination})', message)
                self.assertIn(expected, message)
                # harbor_envs imports nothing from verify/, so the wording of a failed exec is
                # mirrored there; this holds the copy to the helper every verifier reads it through.
                self.assertTrue(message.endswith(f': {exec_detail(result)}'), message)

    async def test_nothing_is_executed_when_no_data_mount_had_to_be_staged(self):
        self.env._linked_readonly_mounts = []
        await self.link()
        self.assertEqual(self.commands, [])

    def test_the_environment_guide_names_the_staged_path_an_operator_will_meet(self):
        """A staged path is in no contract: an operator meets it in a mount listing and in a failed
        link pass, so the adapter guide is the only place to look it up. Holding that sentence to
        the path the plan builds is what keeps a renamed stage from outliving its explanation."""
        guide = (ROOT / 'harbor_envs' / 'README.md').read_text()
        _, linked = _plan_agent_readonly_volumes(
            [{'kind': 'model', 'mount': '/mnt/rsibench/model', 'volume': 'vol-model'},
             {'kind': 'data', 'mount': '/mnt/rsibench', 'volume': 'vol-data'}])
        staged_prefix = linked[0][1].rsplit('-', 1)[0] + '-'
        self.assertIn(staged_prefix, guide)


if __name__ == '__main__':
    unittest.main()
