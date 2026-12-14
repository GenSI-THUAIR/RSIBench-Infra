"""Derivation rules the source runner applies before it hands a job over to the Harbor CLI.

Arguments: none. Example: PYTHONPATH=. .venv/bin/python3 -m pytest tests/test_run_task_model_derivation.py -q
Every case drives the launcher in process with its subprocess call replaced by a recorder, so both
the derived configuration and the forwarded command line are observed and no Harbor run ever starts.
The task-compiling cases replace the compiler as well, because what is under test is the selection
in front of it rather than the snapshot it writes.
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from harbor.cli.utils import resolve_environment_spec
from harbor.models.environment_type import EnvironmentType
from scripts.run import run_task_model
from tests.guide_tables import driven, named_cases, rejections, stem

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = 'scripts/run/run_task_model.py'
SUITE = 'tests/test_run_task_model_derivation.py'
MODAL_ADAPTER = 'harbor_envs.modal:ModalEnvironment'
UPSTREAM_MODAL = 'harbor.environments.modal:ModalEnvironment'
TRAIN_TASK = 'tasks/train-mimo-7b-sft-fp8'
TRAIN_VERIFIER = 'verify.training.train_verifier:TrainVerifier'
BASE_CONFIG = 'jobs_dir: jobs\nagents:\n- name: opencode\ntasks: []\n'
TWO_AGENT_CONFIG = 'jobs_dir: jobs\nagents:\n- name: opencode\n- name: oracle\ntasks: []\n'
TASK_CONFIG = f'jobs_dir: jobs\nagents:\n- name: opencode\ntasks:\n- path: {TRAIN_TASK}\n'


def launch(*arguments: str, config_text: str = BASE_CONFIG, compiles: bool = False):
    """Drive the launcher once and report what the Harbor CLI would have received."""
    recorded: dict[str, object] = {'argv': None, 'config_path': None, 'config': None}

    def record(command: list[str]) -> int:
        recorded['argv'] = list(command)
        paths = [command[index + 1] for index, item in enumerate(command) if item == '--config']
        recorded['config_path'] = paths[-1] if paths else None
        recorded['config'] = yaml.safe_load(Path(paths[-1]).read_text()) if paths else None
        return 0

    stderr = io.StringIO()
    with tempfile.TemporaryDirectory() as temporary:
        config = Path(temporary) / 'run.yaml'
        config.write_text(config_text)
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(run_task_model.subprocess, 'call', record))
            if compiles:
                # prepare_run has its own suite; here it must not write a task snapshot.
                stack.enter_context(patch.object(run_task_model, 'prepare_run',
                                                 lambda config, root: config))
            stack.enter_context(contextlib.redirect_stderr(stderr))
            try:
                run_task_model.main('harbor', ['--config', str(config), *arguments])
            except SystemExit as exit_request:
                code = exit_request.code
            else:  # pragma: no cover - the launcher always exits through SystemExit
                raise AssertionError('the launcher returned without exiting')
    path = recorded['config_path']
    return SimpleNamespace(
        code=code,
        argv=recorded['argv'],
        config=recorded['config'],
        # A derived configuration is the temporary file the launcher appends, not the given one.
        derived=path is not None and Path(path).name.startswith('run-task-model-'),
        stderr=stderr.getvalue(),
    )


def rejection(stderr: str) -> str:
    """Flatten a Typer error panel so a refusal reads as one line regardless of where it wrapped."""
    return ' '.join(stderr.replace('│', ' ').split())


def forwarded_value(argv: list[str], names: tuple[str, ...]) -> str | None:
    """Read back the value the launcher forwarded for an option, whatever spelling it used."""
    iterator = iter(argv)
    for item in iterator:
        if item in names:
            return next(iterator, None)
        for name in names:
            if item.startswith(f'{name}='):
                return item.split('=', 1)[1]
            if not name.startswith('--') and item.startswith(name) and item != name:
                return item[len(name):]
    return None


class EnvironmentSelectionTest(unittest.TestCase):
    """A bare `modal` environment type must reach the Harbor CLI as this repository's adapter."""

    def test_the_upstream_rule_this_launcher_has_to_work_around(self):
        # The CLI applies --env after every configuration file and a bare type clears import_path,
        # so forwarding `modal` unchanged would select the upstream environment instead.
        self.assertEqual(resolve_environment_spec('modal'), (EnvironmentType.MODAL, None))
        self.assertEqual(resolve_environment_spec(MODAL_ADAPTER), (None, MODAL_ADAPTER))

    def test_a_bare_modal_type_selects_the_adapter_in_both_the_config_and_the_command_line(self):
        result = launch('--env', 'modal')
        self.assertEqual(result.code, 0)
        self.assertTrue(result.derived)
        self.assertEqual(result.config['environment']['import_path'], MODAL_ADAPTER)
        self.assertEqual(forwarded_value(result.argv, ('-e', '--env')), MODAL_ADAPTER)
        self.assertNotIn('modal', result.argv)
        self.assertEqual(resolve_environment_spec(forwarded_value(result.argv, ('-e', '--env'))),
                         (None, MODAL_ADAPTER))

    def test_every_accepted_spelling_of_the_option_is_rewritten(self):
        for spelling in (['--env', 'modal'], ['--env=modal'], ['-e', 'modal'], ['-emodal']):
            with self.subTest(spelling=' '.join(spelling)):
                result = launch(*spelling)
                self.assertEqual(result.code, 0)
                self.assertEqual(result.config['environment']['import_path'], MODAL_ADAPTER)
                self.assertEqual(forwarded_value(result.argv, ('-e', '--env')), MODAL_ADAPTER)

    def test_the_selected_environment_receives_the_service_network_convention(self):
        result = launch('--env', 'modal')
        self.assertEqual(result.config['environment']['env']['HARBOR_SERVICE_PORT'], '8000')
        self.assertEqual(result.config['environment']['env']['HARBOR_DIST_PORT'], '29500')

    def test_an_explicitly_named_environment_is_forwarded_untouched(self):
        result = launch('--env', UPSTREAM_MODAL)
        self.assertEqual(forwarded_value(result.argv, ('-e', '--env')), UPSTREAM_MODAL)
        # The named import path is the caller's choice; only the network convention is added.
        self.assertNotIn('import_path', result.config['environment'])
        self.assertEqual(result.config['environment']['env']['HARBOR_SERVICE_HOST'], '0.0.0.0')

    def test_the_deprecated_import_path_flag_still_reaches_the_derived_config(self):
        result = launch('--environment-import-path', MODAL_ADAPTER)
        self.assertEqual(result.config['environment']['import_path'], MODAL_ADAPTER)
        self.assertIn('HARBOR_SERVICE_PORT', result.config['environment']['env'])

    def test_an_unrelated_environment_type_derives_nothing(self):
        result = launch('--env', 'docker')
        self.assertEqual(result.code, 0)
        self.assertFalse(result.derived)
        self.assertEqual(forwarded_value(result.argv, ('-e', '--env')), 'docker')


class VerifierDerivationTest(unittest.TestCase):
    """A compiled task contributes its declared verifier only when the caller named none."""

    def test_a_single_task_contributes_the_verifier_it_declares(self):
        result = launch(config_text=TASK_CONFIG, compiles=True)
        self.assertEqual(result.code, 0)
        self.assertEqual(result.config['verifier']['import_path'], TRAIN_VERIFIER)

    def test_a_named_verifier_keeps_the_task_declaration_out(self):
        for flag in ('--verifier', '--verifier-import-path'):
            with self.subTest(flag=flag):
                result = launch(flag, MODAL_ADAPTER, config_text=TASK_CONFIG, compiles=True)
                self.assertEqual(result.code, 0)
                self.assertNotIn('verifier', result.config)

    def test_verifier_kwargs_merge_into_the_derived_config(self):
        result = launch('--env', 'modal', '--verifier-kwarg', 'mode=score',
                        '--verifier-kwarg', 'strict=true')
        self.assertEqual(result.config['verifier']['kwargs'], {'mode': 'score', 'strict': True})

    def test_a_run_that_skips_verification_says_so_in_the_derived_config(self):
        for flag in ('--disable-verification', '--install-only'):
            with self.subTest(flag=flag):
                result = launch('--env', 'modal', flag)
                self.assertEqual(result.code, 0)
                self.assertIs(result.config['verifier']['disable'], True)


class ModelOverrideTest(unittest.TestCase):
    """The model-only override replaces one configured agent model and refuses every ambiguous call."""

    def test_one_model_replaces_the_single_configured_agent_model(self):
        result = launch('--model', 'provider/model')
        self.assertEqual(result.code, 0)
        self.assertEqual(result.config['agents'], [{'name': 'opencode', 'model_name': 'provider/model'}])

    def test_two_models_without_an_agent_are_refused_before_the_run_starts(self):
        result = launch('--model', 'provider/one', '--model', 'provider/two')
        self.assertEqual(result.code, 2)
        self.assertIsNone(result.argv)
        self.assertIn('one non-empty model', rejection(result.stderr))

    def test_a_blank_model_is_refused(self):
        result = launch('--model', '   ')
        self.assertEqual(result.code, 2)
        self.assertIsNone(result.argv)
        self.assertIn('one non-empty model', rejection(result.stderr))

    def test_two_configured_agents_cannot_take_a_model_only_override(self):
        result = launch('--model', 'provider/model', config_text=TWO_AGENT_CONFIG)
        self.assertEqual(result.code, 2)
        self.assertIsNone(result.argv)
        self.assertIn('exactly one configured agent', rejection(result.stderr))

    def test_naming_an_agent_hands_the_model_to_the_harbor_cli(self):
        for flag in ('--agent', '--agent-import-path'):
            with self.subTest(flag=flag):
                result = launch(flag, 'oracle', '--model', 'provider/model',
                                config_text=TWO_AGENT_CONFIG)
                self.assertEqual(result.code, 0)
                self.assertFalse(result.derived)
                self.assertIn('provider/model', result.argv)


class RefusalCompletenessTest(unittest.TestCase):
    """Every refusal this launcher spells must be driven by a case named for the call it refuses."""

    def test_every_refusal_of_the_launcher_is_driven_by_a_named_case(self):
        """This is the only command a scored run is started through, and a run it derives wrongly
        costs the GPU hours it takes to find that out, so each ambiguous call it refuses is driven
        here by a case whose name states what about the call cannot be resolved.

        A refusal reaches the operator as the error panel the command-line framework prints rather
        than as an exception a caller catches, which is why the cases above hold their sentences
        against the error stream and the reading credits them from there. The statement that hands
        the exit status of the Harbor run back spells no sentence to drive: what it carries is the
        status of the child, and the run it started has already reported whatever failed in it.
        """
        found = driven(rejections(LAUNCHER), named_cases(SUITE))

        self.assertTrue(found.read, f'{LAUNCHER} must build the refusals this suite drives')
        self.assertEqual([stem(built) for built in found.undriven()], [])
        self.assertEqual([stem(built) for built in found.positional()], [])
        self.assertEqual(found.unspecific(), {})


if __name__ == '__main__':
    unittest.main()
