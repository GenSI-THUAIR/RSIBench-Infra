"""Load a callable from an immutable trusted source asset; never reads candidate deliverables.

Accepts a configuration mapping with path, source_sha256, and function; returns the verified callable.
Every refusal names the declaring block, the asset, or the asset's own bytes, because this loader is
reached from three unrelated contract blocks (a reward, a batch order, and an image transform) and a
bare key error or a mismatch reported against a correct asset sends the operator to the wrong one.
Example: function = load_function(config['reward']).
"""
import hashlib
import importlib.util
import re
from collections.abc import Mapping
from pathlib import Path

HEX_DIGEST = re.compile(r"[0-9a-f]{64}")


def declared(config, field):
    """Return one declared field of a trusted source block, naming a block that omits it."""
    if not isinstance(config, Mapping):
        raise TypeError("trusted source block must be a JSON object")
    if field not in config:
        raise ValueError(f"trusted source block declares no {field}: {sorted(map(str, config))}")
    return config[field]


def load_function(config):
    path = Path(str(declared(config, "path")))
    expected = declared(config, "source_sha256")
    name = str(declared(config, "function"))
    if not path.is_absolute() or path.is_symlink():
        raise ValueError(f"trusted source must be an absolute path that is not a symlink: {path}")
    if not path.is_file():
        raise ValueError(f"trusted source is not an existing regular file: {path}")
    if not isinstance(expected, str) or not HEX_DIGEST.fullmatch(expected):
        raise ValueError("trusted source source_sha256 must contain 64 lowercase hex digits")
    contents = path.read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    if digest != expected:
        raise ValueError(f"trusted source SHA256 mismatch: {path} hashes to {digest}")
    spec = importlib.util.spec_from_file_location(f"trusted_source_{digest}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load trusted source: {path}")
    module = importlib.util.module_from_spec(spec)
    exec(compile(contents, str(path), "exec"), module.__dict__)
    if not hasattr(module, name):
        raise AttributeError(f"trusted source defines no {name}: {path}")
    function = getattr(module, name)
    if not callable(function):
        raise TypeError(f"trusted source function is not callable: {name} of {path}")
    return function
