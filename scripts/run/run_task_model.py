"""Derive a runtime Harbor JobConfig with model overrides, network injection, and isolated task snapshots.

Args: Harbor binary path, optional --local-mode, followed by `harbor run` arguments (including --config).
Example: python3 scripts/run/run_task_model.py .venv/bin/harbor --config configs/harbor-modal.yaml --print-config
"""

import subprocess
import sys
import tempfile
from contextlib import ExitStack
from functools import wraps
from pathlib import Path

import typer
import yaml
from harbor.cli.config_sources import load_config_source
from harbor.cli.jobs import start
from harbor.cli.jobs import parse_kwargs
from harbor_envs.agents import strict_opencode_notice
from harbor_envs.modal.network import configure_job_network
from schemas.run_config import prepare_run
from schemas.build import load_yaml


def _rewrite_option_value(argv: list[str], names: tuple[str, ...], value: str) -> list[str]:
    """Replace the value of an already-parsed option so the forwarded command line matches the derived config."""
    rewritten: list[str] = []
    iterator = iter(argv)
    for item in iterator:
        if item in names:
            next(iterator, None)
            rewritten += [item, value]
            continue
        spelled = next((name for name in names if item.startswith(f'{name}=')), None)
        if spelled is not None:
            rewritten.append(f'{spelled}={value}')
            continue
        # Click also accepts a short option with its value attached, as in -emodal.
        attached = next((name for name in names
                         if not name.startswith('--') and item.startswith(name)), None)
        rewritten.append(f'{attached}{value}' if attached else item)
    return rewritten


def main(harbor_bin: str, args: list[str]) -> None:
    """Reuse Harbor CLI argument parsing and pass derived runtime settings via a temporary config file."""
    local_mode = '--local-mode' in args
    args = [arg for arg in args if arg != '--local-mode']

    @wraps(start)
    def launch(**params) -> None:
        """Override the single configured agent model when no --agent is specified; cleans up temp config on exit."""
        models = params["model_names"]
        forwarded = list(args)
        with ExitStack() as stack:
            override = []
            config = load_config_source(params["config_path"]) if params["config_path"] else {}
            if local_mode:
                config.setdefault('runtime', {})['evaluation_mode'] = 'local'
            if config.get('runtime', {}).get('evaluation_mode') == 'local':
                # Apply CLI values before validation; Harbor applies them again downstream.
                if params.get('n_concurrent_trials') is not None:
                    config['n_concurrent_trials'] = params['n_concurrent_trials']
                if params.get('override_gpus') is not None:
                    config.setdefault('environment', {})['override_gpus'] = params['override_gpus']
                if params.get('environment_kwargs'):
                    config.setdefault('environment', {}).setdefault('kwargs', {}).update(
                        parse_kwargs(params['environment_kwargs']))
            root = Path(__file__).resolve().parents[2]
            selected_path = params.get('path')
            if selected_path is not None and (Path(selected_path)/'task.yaml').is_file():
                config['tasks'] = [{'path':str(Path(selected_path).resolve())}]
                config.pop('datasets',None)
                # Replace resolved --path with the compiled snapshot so Harbor CLI does not revert to the source tree.
                forwarded = []
                iterator = iter(args)
                for value in iterator:
                    if value in ('--path','-p'):
                        next(iterator)
                    elif not value.startswith('--path='):
                        forwarded.append(value)
            selected_environment = params['environment_import_path']
            if selected_environment:
                config.setdefault('environment',{})['import_path'] = selected_environment
            if params['environment'] is not None:
                platform = str(params['environment'])
                platform = getattr(params['environment'],'value',platform)
                if platform == 'modal':
                    provider = 'ModalEnvironment'
                    adapter = f'harbor_envs.{platform}:{provider}'
                    config.setdefault('environment',{})['import_path'] = adapter
                    # Harbor CLI applies --env after the derived config and a bare environment type
                    # clears import_path, so forward the adapter path to keep this adapter selected.
                    forwarded = _rewrite_option_value(forwarded, ('-e', '--env'), adapter)
            yaml_tasks = config.get('tasks',[])
            compile_tasks = 'runtime' in config or any((root/t['path']/'task.yaml').is_file() for t in yaml_tasks)
            if compile_tasks and len(yaml_tasks)==1 and not (params.get('verifier_import_path') or params.get('verifier')):
                source = load_yaml(root/yaml_tasks[0]['path']/'task.yaml')
                task_verifier = source.get('verifier',{}).get('scoring',{}).get('verifier')
                if task_verifier:
                    config.setdefault('verifier',{})['import_path'] = task_verifier
            if params.get('verifier_kwargs'):
                config.setdefault('verifier',{}).setdefault('kwargs',{}).update(parse_kwargs(params['verifier_kwargs']))
            if params.get('disable_verification') or params.get('install_only'):
                config.setdefault('verifier',{})['disable'] = True
            changed = configure_job_network(
                config, params["environment"] or params["environment_import_path"]
            )
            if compile_tasks:
                config = prepare_run(config,root=root)
                changed = True
            if (
                models
                and params["agent_name"] is None
                and params["agent_import_path"] is None
            ):
                if len(models) != 1 or not models[0].strip():
                    raise typer.BadParameter(
                        "model-only override requires one non-empty model; "
                        "use separate runs or an explicit --agent",
                        param_hint="--model",
                    )
                agents = config.get("agents")
                if not isinstance(agents, list) or len(agents) != 1:
                    raise typer.BadParameter(
                        "model-only override requires exactly one configured agent",
                        param_hint="--config",
                    )
                agents[0]["model_name"] = models[0]
                changed = True
            if changed:
                workdir = Path(__file__).resolve().parents[2] / ".agents/workdir"
                workdir.mkdir(parents=True, exist_ok=True)
                stream = stack.enter_context(
                    tempfile.NamedTemporaryFile(
                        mode="w",
                        encoding="utf-8",
                        dir=workdir,
                        prefix="run-task-model-",
                        suffix=".yaml",
                    )
                )
                yaml.safe_dump(config, stream, sort_keys=False)
                stream.flush()
                # Append last so Harbor CLI applies the derived config via its last---config-wins rule.
                override = ["--config", stream.name]
            # Advisory only: the strict upstream exit handling remains whatever the run selected.
            notice = strict_opencode_notice(
                config, params["agent_name"], params["agent_import_path"]
            )
            if notice is not None:
                print(notice, file=sys.stderr)
            raise SystemExit(subprocess.call([harbor_bin, "run", *forwarded, *override]))

    app = typer.Typer(context_settings={"help_option_names": ["-h", "--help"]})
    app.command()(launch)
    app(args=args, prog_name="harbor run")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
