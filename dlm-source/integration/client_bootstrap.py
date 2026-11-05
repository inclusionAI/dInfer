"""Checked client bootstrap; uses the same package and input contract."""

import os
import runpy

from .configuration import runtime_contract
from .source_tree import activate


def main():
    plan, _ = runtime_contract()
    activate(deployment=plan["identity"]["deployment"], xgrammar=True, role="client")
    os.environ["OURS_DISABLE_NATIVE_CERTIFICATION"] = "1"
    runpy.run_module("llada_runtime.client", run_name="__main__")


if __name__ == "__main__":
    main()
