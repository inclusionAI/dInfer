"""Load the declared stack publication bridge; no directory/glob fallback."""

import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path

from .configuration import ConfigurationError


def load_extension(name, path):
    """Load one declared extension; a second file cannot reuse its module name."""
    path = Path(path).resolve(strict=True)
    old = sys.modules.get(name)
    if old is not None:
        if Path(old.__file__).resolve() != path:
            raise ConfigurationError("different native extension already loaded: " + name)
        return old
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ConfigurationError("invalid native extension: " + name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


@lru_cache(maxsize=1)
def stack_bridge():
    try:
        path = Path(os.environ["DCONSTRAIN_STACK_BRIDGE_EXTENSION"]).resolve(strict=True)
    except (KeyError, FileNotFoundError) as error:
        raise ConfigurationError("the stack method requires a declared stack_bridge binary") from error
    return load_extension("stack_bridge", path)
