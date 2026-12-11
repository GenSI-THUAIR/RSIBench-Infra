"""Deterministic container recipe for Modal task assets: image Dockerfile and input mount targets.

Invoked by schemas.run_config at compile time and by the release packagers in scripts/release.
"""
import hashlib
import json
import re
import shlex

DEFAULT_DATA_MOUNT = '/mnt/rsibench/rsibench'
# The sandbox drives the same Modal control plane as the launcher, so the client installed into the
# image tracks the pin declared by the project's modal extra.
MODAL_CLIENT_PIN = 'modal==1.6.1'
# FROM and ENV receive their argument verbatim: a newline opens another directive, whitespace changes
# the arity of the directive, and Dockerfile substitution expands $VAR inside an ENV value. Only a
# plain registry reference or container path is accepted, so neither input can reshape the recipe.
RECIPE_WORD = re.compile(r'[A-Za-z0-9._:@/+-]+')


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def recipe_word(label: str, value) -> str:
    """Reject a recipe input that would not survive verbatim interpolation into a directive."""
    if not isinstance(value, str) or not RECIPE_WORD.fullmatch(value):
        raise ValueError(f'{label} must be a registry reference or path without whitespace, '
                         f'quoting, or substitution: {value!r}')
    return value


def mount_target(label: str, value) -> str:
    """Reject a mount path the verifier contract and the rendered instruction could not address."""
    if not isinstance(value, str) or not value:
        raise ValueError(f'{label} mount must be a nonempty string: {value!r}')
    if not value.startswith('/'):
        raise ValueError(f'{label} mount must be an absolute path: {value}')
    return value


def input_mounts(platform: dict, scoring: dict) -> dict[str, str]:
    """Resolve where the model weights and the evaluation data of one task are mounted.

    platforms.modal may pin an explicit mount per input group; otherwise the weights land on the
    service model path and the evaluation data on DEFAULT_DATA_MOUNT. Modal runs, standalone
    bundles, and the Harbor Hub package must agree here, because the verifier contract and the
    rendered instruction address every input by absolute path.
    """
    return {'model': mount_target('model', platform['model'].get('mount') or scoring['model_path']),
            'data': mount_target('data', platform['data'].get('mount') or DEFAULT_DATA_MOUNT)}


def cpu_image_recipe(image: str, repo: str, has_setup: bool, entrypoint=None) -> str:
    """Render the Dockerfile that builds both the agent sandbox and the trusted verifier image."""
    image = recipe_word('Image base reference', image)
    repo = recipe_word('Image engine repository', repo)
    if not repo.startswith('/'):
        raise ValueError(f'Image engine repository must be an absolute container path: {repo}')
    text=(f'FROM {image}\nUSER root\n'
          'RUN apt-get update && apt-get install -y --no-install-recommends git sudo ca-certificates && rm -rf /var/lib/apt/lists/*\n'
          f'RUN python3 -m pip install {MODAL_CLIENT_PIN}\n')
    if has_setup:
        text+='COPY runtime-setup.sh /tmp/runtime-setup.sh\nRUN bash /tmp/runtime-setup.sh\n'
        text+=f'ENV PYTHONPATH={repo}\n'
    text+=f'COPY sandbox_bootstrap.py /tmp/sandbox_bootstrap.py\nRUN python3 /tmp/sandbox_bootstrap.py {shlex.quote(repo)}\n'
    if entrypoint is not None:
        if not isinstance(entrypoint,list) or any(not isinstance(x,str) for x in entrypoint):
            raise ValueError('Image entrypoint override must be a list of strings')
        text+='ENTRYPOINT '+json.dumps(entrypoint)+'\n'
    return text
