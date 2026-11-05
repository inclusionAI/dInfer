"""Load optional CPU extensions; a broken installed binary is an error."""

import os
import sys
from importlib import import_module, util


def load_optional_extension(name, environment):
    module_name = f"{__package__}.{name}"
    configured = os.environ.get(environment)
    if configured is None:
        try:
            return import_module(module_name)
        except ModuleNotFoundError as error:
            if error.name != module_name:
                raise
            return None
    spec = util.spec_from_file_location(module_name, configured)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {module_name} from {configured}")
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[module_name] = module
    return module
