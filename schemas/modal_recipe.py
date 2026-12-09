"""Deterministic container recipe for Modal task assets: image Dockerfile and input mount targets.

Invoked by schemas.run_config at compile time and by the release packagers in scripts/release.
"""
import hashlib
import json
import shlex

DEFAULT_DATA_MOUNT = '/mnt/rsibench/rsibench'


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def input_mounts(platform: dict, scoring: dict) -> dict[str, str]:
    """Resolve where the model weights and the evaluation data of one task are mounted.

    platforms.modal may pin an explicit mount per input group; otherwise the weights land on the
    service model path and the evaluation data on DEFAULT_DATA_MOUNT. Modal runs, standalone
    bundles, and the Harbor Hub package must agree here, because the verifier contract and the
    rendered instruction address every input by absolute path.
    """
    return {'model': str(platform['model'].get('mount') or scoring['model_path']),
            'data': str(platform['data'].get('mount') or DEFAULT_DATA_MOUNT)}


def cpu_image_recipe(image: str, repo: str, has_setup: bool, entrypoint=None) -> str:
    text=(f'FROM {image}\nUSER root\n'
          'RUN apt-get update && apt-get install -y --no-install-recommends git sudo ca-certificates && rm -rf /var/lib/apt/lists/*\n'
          'RUN python3 -m pip install modal==1.6.1\n')
    if has_setup:
        text+='COPY runtime-setup.sh /tmp/runtime-setup.sh\nRUN bash /tmp/runtime-setup.sh\n'
        text+=f'ENV PYTHONPATH={repo}\n'
    text+=f'COPY sandbox_bootstrap.py /tmp/sandbox_bootstrap.py\nRUN python3 /tmp/sandbox_bootstrap.py {shlex.quote(repo)}\n'
    if entrypoint is not None:
        if not isinstance(entrypoint,list) or any(not isinstance(x,str) for x in entrypoint):
            raise ValueError('Image entrypoint override must be a list of strings')
        text+='ENTRYPOINT '+json.dumps(entrypoint)+'\n'
    return text


