"""Compile run YAML and task.yaml into an isolated per-run Harbor task snapshot at launch time.

Invoked via prepare_run from scripts/run/run_task_model.py; never modifies source tasks or allocates cloud resources.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import shlex

from schemas.build import _materialize, emit_task_toml, load_yaml
from schemas.modal_recipe import cpu_image_recipe, input_mounts, sha
from schemas.instruction_template import render_from_config
from schemas.sol_presets import sol_reference
from harbor_envs.modal.network import modal_driver_env, modal_network_env
from harbor_envs.modal.video_calibration import apply_video_calibration, validate_hardware
from harbor_envs.modal.local_mode import configure_local_job, local_allocations
from verify.inference.baseline import baseline_conditions, check_baseline_policy
from verify.inference.sol_score import reference_digest, validate_reference
from verify.resources import evaluator_sha256
from harbor.models.job.config import JobConfig, VerifierConfig
from harbor.models.task.task import Task
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
# Ordered so a compiled snapshot keeps the same allocation field order in every interpreter.
RESOURCE_KEYS = ('nodes', 'gpus', 'gpu_types', 'cpus', 'memory_mb', 'storage_mb')
BACKENDS = {'harbor_envs.modal:ModalEnvironment': 'modal'}
INPUT_GROUP_KEYS = {'model': {'repository', 'revision', 'volume', 'manifest', 'manifest_sha256'},
                    'data': {'volume', 'manifest', 'manifest_sha256'}}


def mapping_section(value, label: str, contents: str) -> dict:
    """Resolve one run configuration section as a mapping, or name the section in the refusal.

    Every section below is read with .get before Harbor validates the configuration, so a block
    written as a scalar, a list, or an empty line used to surface as "'str' object has no attribute
    'get'", which names neither the section nor the file the author has to fix. A section the run
    YAML leaves out keeps its default and never reaches this check.
    """
    if isinstance(value, dict):
        return value
    name = type(value).__name__
    shape = 'an empty section' if value is None else f'{"an" if name[0] in "aeiou" else "a"} {name}'
    raise ValueError(f'{label} must be a mapping of {contents}, not {shape}')


def task_sources(entries, *, root: Path) -> list[Path]:
    """Resolve every task entry to its source directory before any snapshot directory exists.

    Both checks here read only entry['path']: the shape of the entry, and the task name it claims.
    A snapshot holds one directory per task name, so two entries claiming the same name, such as
    two relative spellings of one task, have to be refused before the first task compiles. The
    duplicate check used to run inside the compile loop, where it left a half-built snapshot on
    disk and made the next compilation of the same configuration fail with FileExistsError.
    """
    sources: dict[str, Path] = {}
    for entry in entries:
        # A bare path, an entry with no path, and a non-string path are named here rather than
        # surfacing later as a TypeError or a KeyError raised while resolving the task directory.
        if not isinstance(entry, dict) or set(entry) != {'path'} or not isinstance(entry['path'], str):
            raise ValueError('Compiled YAML tasks accept only a local path')
        source = (root/entry['path']).resolve()
        if source.name in sources:
            raise ValueError(f'Duplicate task name: {source.name} is claimed by '
                             f'{sources[source.name]} and {source}')
        sources[source.name] = source
    return list(sources.values())


def verifier_disabled(verifier: dict) -> bool:
    """Resolve verifier.disable exactly as Harbor resolves it when it runs the compiled snapshot.

    Harbor parses the field through VerifierConfig, where the strings 'false', 'no', '0', and
    'off' all mean an enabled verifier. Reading the raw value as a plain truthy test would compile
    an unscored smoke snapshot for a run Harbor then scores, so both sides read the one model.
    A value Harbor could not parse is refused here instead of at launch.
    """
    raw = verifier.get('disable', False)
    try:
        return VerifierConfig.model_validate({'disable': raw}).disable
    except ValidationError as error:
        raise ValueError(f'verifier.disable must be a boolean, got {raw!r}') from error


def resources(base, override):
    unknown = set(override) - set(RESOURCE_KEYS)
    if unknown:
        raise ValueError(f'Unknown resource fields: {sorted(unknown)}')
    result = {key: deepcopy(base[key]) for key in RESOURCE_KEYS if key in base}
    result.update(deepcopy(override))
    for key in ('nodes', 'cpus', 'memory_mb', 'storage_mb', 'gpus'):
        value = result.get(key)
        if value is not None and (type(value) is not int or value < (0 if key == 'gpus' else 1)):
            raise ValueError(f'{key} must be a positive integer (gpus may be zero)')
    if result.get('gpus', 0) > 0 and not result.get('gpu_types'):
        raise ValueError('gpu_types is required for a GPU allocation')
    if 'gpu_types' in result and (not isinstance(result['gpu_types'],list)
            or any(not isinstance(gpu,str) or not gpu for gpu in result['gpu_types'])):
        raise ValueError('gpu_types must be a list of nonempty strings')
    return result


def modal_environment(base, allocation, driver_env):
    if allocation.get('nodes', 1) != 1:
        raise ValueError('Modal currently supports one node per service')
    if allocation.get('storage_mb') is not None:
        raise ValueError('Modal storage_mb is unsupported; explicitly set storage_mb: null to use platform storage')
    # Run-level environment.env overrides are merged downstream by Harbor.
    return {'os': base.get('os', 'linux'), 'workdir': base['workdir'],
            'build_timeout_sec': base.get('build_timeout_sec', 3600),
            **{k:v for k,v in allocation.items() if k != 'nodes' and v is not None},
            'env': {**modal_network_env(), **driver_env}}


def step_files(source: Path, cfg: dict, instruction_cfg: dict) -> dict[Path, bytes]:
    """Emit single-step OCI delivery files while keeping baseline launch.sh injection after the git snapshot."""
    files = {}
    def put(name, value):
        files[Path(name)] = value.encode() if isinstance(value, str) else value
    scoring = cfg['verifier']['scoring']
    # Preserve baseline ordering: inject launch.sh only after recording the clean git baseline tree.
    env_dir = source / 'environment'
    repo = shlex.quote(scoring['engine_repo'])
    install_lines = ['#!/bin/bash', 'set -euo pipefail']
    for path in sorted(env_dir.rglob('*')):
        if not path.is_file():
            continue
        rel = path.relative_to(env_dir).as_posix()
        put(f'steps/optimize/workdir/{rel}', path.read_bytes())
        mode = '0755' if rel == 'launch.sh' or (path.stat().st_mode & 0o111) else '0644'
        target = shlex.quote(f"{scoring['engine_repo']}/{rel}")
        src_rel = shlex.quote(f'./{rel}')
        if '/' in rel:
            install_lines.append(f'mkdir -p {shlex.quote(str(Path(scoring["engine_repo"]) / Path(rel).parent))}')
        install_lines.append(f'install -m {mode} {src_rel} {target}')
    instruction = (
        f"Optimize the engine source in {scoring['engine_repo']} for {cfg['metadata']['display']['model']}.\n"
        "Editing resources are selected by the runtime configuration. GPU deployment and measurement run in isolated verifier-owned services after submission.\n"
        "Submit /logs/submission/submit_oci.tar.gz using the existing OCI filesystem-layer contract. Include launch.sh and preserve the supplied model precision and service contract.\n"
        "The trusted verifier applies the layer to a clean engine snapshot and measures the original frozen workload.\n")
    put('steps/optimize/workdir/setup.sh', '\n'.join(install_lines) + '\n')
    put('steps/optimize/instruction.md',instruction)
    put('instruction.md',render_from_config(instruction_cfg))
    put('task.toml',emit_task_toml(cfg)+
        '\n[[steps]]\nname = "optimize"\n[steps.agent]\nuser = "root"\n'+
        f'timeout_sec = {cfg["agent"]["timeout_sec"]}\n[steps.verifier]\ntimeout_sec = {cfg["verifier"]["timeout_sec"]}\n')
    return files


def input_group(source: Path, label: str, kind: str, descriptor, mount: str | None = None) -> dict:
    """Validate one read-only Modal input group and resolve it into a runtime input entry.

    The runtime spec reaches the verifier and both Modal adapters, which read 'mount' and
    'volume' directly; rejecting a malformed group here keeps a mistyped asset field from
    surfacing only once a scored run has allocated its sandboxes.
    """
    if not isinstance(descriptor, dict):
        raise ValueError(f'{source.name}: {label} must be a mapping of asset fields')
    required = INPUT_GROUP_KEYS[kind]
    missing = sorted(required - set(descriptor))
    if missing:
        raise ValueError(f'{source.name}: {label} is missing required fields: {missing}')
    unknown = sorted(set(descriptor) - required - {'mount'})
    if unknown:
        raise ValueError(f'{source.name}: {label} has unknown fields: {unknown}')
    for key, value in sorted(descriptor.items()):
        if not isinstance(value, str) or not value:
            raise ValueError(f'{source.name}: {label} field {key} must be a nonempty string')
    # Only the primary model and data groups have a default mount; an extra model must declare one.
    mount = mount or descriptor.get('mount')
    if not mount:
        raise ValueError(f'{source.name}: {label} requires an explicit mount path')
    if not mount.startswith('/'):
        raise ValueError(f'{source.name}: {label} mount must be an absolute path: {mount}')
    raw = (source/descriptor['manifest']).read_bytes()
    if sha(raw) != descriptor['manifest_sha256']:
        raise ValueError(f'{source.name}: {label} manifest SHA mismatch')
    return {**descriptor, 'kind': kind, 'mount': mount, 'files': json.loads(raw)['files']}


def modal_files(source: Path, cfg: dict, overrides: dict, mode: str,
                baseline_policy: str = 'strict', evaluation_mode: str = 'separate') -> dict[Path, bytes]:
    """Materialize Modal runtime files for one task from the caller config and task.yaml."""
    cfg = deepcopy(cfg)
    platform = cfg.get('platforms', {}).get('modal')
    if not platform:
        raise ValueError(f'{source.name}: task.yaml has no platforms.modal assets')
    unknown = set(platform) - {'image','entrypoint','model','extra_models','data','setup','baseline','video_calibration'}
    if unknown:
        raise ValueError(f'Unknown Modal task fields: {sorted(unknown)}')
    files = {}
    def put(name, value):
        files[Path(name)] = value.encode() if isinstance(value, str) else value
    scoring = cfg['verifier']['scoring']
    original_scoring = deepcopy(_materialize(cfg)['verifier']['scoring'])
    if 'video_calibration' in platform:
        scoring = apply_video_calibration(scoring, platform['video_calibration'])
        cfg['verifier']['scoring'] = scoring
    base_agent = cfg['environment']
    base_benchmark = cfg['verifier'].get('environment', base_agent)
    allocations = {phase: resources(base, overrides.get(phase, {})) for phase,base in
                   [('agent',base_agent),('benchmark',base_benchmark),('serve',base_agent)]}
    if evaluation_mode == 'local':
        allocations = local_allocations(allocations)
    engine_hint = (
        'vllm' if scoring['gate']['kind'] in ('video-reference', 'tts-c1-wer')
        else 'sglang' if scoring['gate']['kind'] in ('action-reference', 'realtime-video-reference')
        else scoring['bench_serving']['backend']
    )
    driver_env = modal_driver_env(engine_hint)
    envs = {phase:modal_environment(base_benchmark if phase=='benchmark' else base_agent, allocation, driver_env)
            for phase,allocation in allocations.items()}
    serve = allocations['serve']
    if serve.get('gpus', 0) < 1 or len(serve['gpu_types']) != 1:
        raise ValueError('Modal inference Serve requires one GPU type and at least one GPU')
    absent = [kind for kind in ('model', 'data') if not isinstance(platform.get(kind), dict)]
    if absent:
        raise ValueError(f'{source.name}: platforms.modal requires a mapping for each asset group: {absent}')
    mounts = input_mounts(platform, scoring)
    inputs = [input_group(source, kind, kind, platform[kind], mounts[kind]) for kind in ('model', 'data')]
    inputs += [input_group(source, f'extra model {index}', 'model', extra)
               for index, extra in enumerate(platform.get('extra_models', []))]
    mounted = set()
    for group in inputs:
        if group['mount'] in mounted:
            raise ValueError(f'{source.name}: two Modal input groups share the mount path {group["mount"]}')
        mounted.add(group['mount'])
    setup = source/platform['setup'] if platform.get('setup') else None
    dockerfile = cpu_image_recipe(platform['image'],scoring['engine_repo'],setup is not None,platform.get('entrypoint'))
    metadata = cfg.setdefault('metadata', {})
    metadata.update(source_task_sha256=sha((source/'task.yaml').read_bytes()),
                    source_launch_sha256=sha((source/'environment/launch.sh').read_bytes()))
    runtime = {
        'backend':'modal','gpu':serve['gpu_types'][0],'gpus':serve['gpus'],
        'serve_cpus':serve['cpus'],'serve_memory_mb':serve['memory_mb'],
        'benchmark_cpus':allocations['benchmark']['cpus'],
        'benchmark_memory_mb':allocations['benchmark']['memory_mb'],
        'benchmark_gpus':allocations['benchmark']['gpus'],
        'benchmark_gpu_types':allocations['benchmark']['gpu_types'],
        'baseline_policy':baseline_policy,
        'inputs':inputs,'image':platform['image'],'engine_repo':scoring['engine_repo'],
        'source_task_sha256':metadata['source_task_sha256'],
        'source_launch_sha256':metadata['source_launch_sha256'],
        'network':modal_network_env(),
        'bootstrap_sha256':sha((ROOT/'harbor_envs/modal/sandbox_bootstrap.py').read_bytes()),
        'evaluator_sha256':evaluator_sha256(),
        'prepare_sha256':sha(setup.read_bytes()) if setup else None,
        'dockerfile_sha256':sha(dockerfile.encode()),
    }
    if driver_env:
        runtime['driver_env'] = driver_env
    if evaluation_mode == 'local':
        runtime['evaluation_mode'] = 'local'
    if 'video_calibration' in platform:
        hardware = scoring['video_benchmark']['identity']['hardware']
        validate_hardware(hardware, runtime['gpu'], runtime['gpus'])
        runtime['video_calibration_hardware'] = deepcopy(hardware)
    runtime['baseline_conditions'] = baseline_conditions(runtime,scoring)
    runtime['sha256'] = sha(json.dumps(runtime,sort_keys=True).encode())
    metadata['runtime_spec_sha256'] = runtime['sha256']
    cfg['environment'] = envs['agent']
    cfg['verifier']['environment'] = envs['benchmark']
    scoring['serve_node_count'] = 1
    scoring['serve_gpus_per_node'] = serve['gpus']
    scoring['performance_baseline_reference'] = scoring['performance_baseline']
    scoring['performance_baseline'] = {'unit':original_scoring['performance_baseline']['unit'],'higher_is_better':True,
        'output_throughput':1.0,'status':'UNCALIBRATED','source':'Calibration required for these conditions'}
    if platform.get('baseline') and (source/platform['baseline']).exists():
        baseline = json.loads((source/platform['baseline']).read_text())['performance_baseline']
        if baseline_policy == 'reuse_resources' or mode == 'score' or baseline.get('baseline_conditions') == runtime['baseline_conditions']:
            check_baseline_policy(baseline,runtime['baseline_conditions'],baseline_policy)
            scoring['performance_baseline'] = baseline
    if mode == 'score' and scoring['performance_baseline']['status'] != 'CALIBRATED':
        raise ValueError('No calibrated Modal baseline; run calibrate mode first')
    if mode == 'score':
        reference = sol_reference(source.name, runtime['gpu'],
                                  baseline_path=source/platform['baseline'])
        validate_reference(reference, scoring['performance_baseline'], runtime['gpu'], runtime['gpus'])
        scoring['sol_reference'] = reference
        runtime['sol_reference_sha256'] = reference_digest(reference)
        runtime.pop('sha256')
        runtime['sha256'] = sha(json.dumps(runtime, sort_keys=True).encode())
        metadata['runtime_spec_sha256'] = runtime['sha256']
    wire = _materialize(load_yaml(source/'task.yaml'))
    cfg['artifacts'] = wire['artifacts']
    cfg['verifier']['collect'] = wire['verifier']['collect']
    for context in ('environment','tests'):
        put(f'{context}/Dockerfile',dockerfile)
        put(f'{context}/sandbox_bootstrap.py',(ROOT/'harbor_envs/modal/sandbox_bootstrap.py').read_bytes())
        if setup:
            put(f'{context}/runtime-setup.sh',setup.read_bytes())
    instruction_cfg = deepcopy(cfg)
    # Agent may edit on CPU; deployment requirements describe the independently allocated Serve.
    instruction_cfg['environment'] = {**base_agent, **serve, 'nodes': 1}
    files.update(step_files(source,cfg,instruction_cfg))
    put('tests/runtime.json',json.dumps(runtime,indent=2)+'\n')
    put('tests/verifier-config.json',json.dumps(original_scoring,indent=2,ensure_ascii=False)+'\n')
    put('tests/modal-scoring.json',json.dumps({k:v for k,v in scoring.items() if original_scoring.get(k)!=v},indent=2,ensure_ascii=False)+'\n')
    put('tests/test.sh','#!/bin/bash\necho "Configured RSIBench verifier required" >&2\nexit 2\n')
    for path in (source/'solution').rglob('*'):
        if path.is_file():
            put(path.relative_to(source),path.read_bytes())
    return files


def prepare_run(config: dict, *, root: Path = ROOT, directory: Path | None = None) -> dict:
    """Generate an isolated task snapshot and return a native Harbor JobConfig (retained for Harbor resume)."""
    # Resolve the runtime section before the route is chosen: a scalar there cannot select a route.
    if 'training' in mapping_section(config.get('runtime', {}), 'runtime',
                                     'resources, baseline_policy, evaluation_mode, and training sections'):
        from schemas.training_run import prepare_training_run
        return prepare_training_run(config, root=root, directory=directory)
    config = deepcopy(config)
    runtime = config.pop('runtime', {})
    unknown = set(config)-set(JobConfig.model_fields)
    if unknown:
        raise ValueError(f'Unknown run config fields: {sorted(unknown)}')
    if set(runtime)-{'resources','baseline_policy','evaluation_mode'}:
        raise ValueError(f'Unknown runtime fields: {sorted(set(runtime)-{"resources","baseline_policy","evaluation_mode"})}')
    evaluation_mode = runtime.get('evaluation_mode', 'separate')
    if evaluation_mode not in {'separate', 'local'}:
        raise ValueError(f'Unknown evaluation_mode: {evaluation_mode}')
    # Resolved before local mode installs its resource guard in the very same two sections.
    environment = mapping_section(config.get('environment', {}), 'environment', 'Harbor environment fields')
    mapping_section(environment.get('kwargs', {}), 'environment.kwargs', 'environment keyword arguments')
    if evaluation_mode == 'local':
        configure_local_job(config)
    baseline_policy = runtime.get('baseline_policy','strict')
    if baseline_policy not in {'strict','reuse_resources'}:
        raise ValueError(f'Unknown baseline_policy: {baseline_policy}')
    overrides = mapping_section(runtime.get('resources', {}), 'runtime.resources',
                                'agent, benchmark, and serve allocation overrides')
    if set(overrides)-{'agent','benchmark','serve'}:
        raise ValueError('runtime.resources only accepts agent, benchmark, serve')
    overrides = {phase: mapping_section(override, f'runtime.resources.{phase}', 'resource fields')
                 for phase, override in overrides.items()}
    backend = BACKENDS.get(environment.get('import_path'))
    if backend is None:
        raise ValueError('YAML task compilation requires a configured ML platform provider')
    if backend != 'modal' and baseline_policy != 'strict':
        raise ValueError('baseline_policy currently applies only to Modal inference')
    if config.get('datasets'):
        raise ValueError('Use explicit tasks paths in the run YAML; generated datasets are no longer configuration sources')
    if not config.get('tasks'):
        raise ValueError('Run YAML requires at least one task')
    sources = task_sources(config['tasks'], root=root)
    verifier = mapping_section(config.get('verifier', {}), 'verifier', 'Harbor verifier fields')
    disabled = verifier_disabled(verifier)
    kwargs = mapping_section(verifier.get('kwargs', {}), 'verifier.kwargs', 'verifier keyword arguments')
    mode = kwargs.get('mode', 'score')
    if mode not in {'score','smoke','calibrate'}:
        raise ValueError(f'Unknown verification mode: {mode}')
    if disabled:
        mode = 'smoke'
    # Resolve all configuration before invoking Harbor without implicit external settings.
    work = root/'.agents/workdir'
    work.mkdir(parents=True,exist_ok=True)
    directory = directory or Path(tempfile.mkdtemp(prefix='run-config-',dir=work))
    directory.mkdir(parents=True,exist_ok=True)
    (directory/'run-source.json').write_text(json.dumps({**config,'runtime':runtime},indent=2,default=str)+'\n')
    manifest = []
    for entry, source in zip(config['tasks'], sources):
        cfg = load_yaml(source/'task.yaml')
        destination = directory/'tasks'/source.name
        destination.mkdir(parents=True,exist_ok=False)
        for relative, data in modal_files(source,cfg,overrides,mode,baseline_policy,evaluation_mode).items():
            target = destination/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(data)
        Task(destination,disable_verification=disabled)
        manifest.append({'source':str(source),'task_yaml_sha256':sha((source/'task.yaml').read_bytes()),'compiled':str(destination)})
        entry['path'] = str(destination)
    (directory/'sources.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return config
