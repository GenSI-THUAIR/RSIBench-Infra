"""Load a callable from an immutable trusted source asset; never reads candidate deliverables.

Accepts a configuration mapping with path, source_sha256, and function; returns the verified callable.
Example: function = load_function(config['reward']).
"""
import hashlib
import importlib.util
from pathlib import Path


def load_function(config):
    path = Path(str(config["path"]))
    if not path.is_absolute() or path.is_symlink():
        raise ValueError("trusted source must be an absolute path to a regular file")
    contents = path.read_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    if digest != config["source_sha256"]:
        raise ValueError("trusted source SHA256 mismatch")
    spec = importlib.util.spec_from_file_location(f"trusted_source_{digest}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load trusted source: {path}")
    module = importlib.util.module_from_spec(spec)
    exec(compile(contents, str(path), "exec"), module.__dict__)
    function = getattr(module, str(config["function"]))
    if not callable(function):
        raise TypeError("trusted source function is not callable")
    return function
