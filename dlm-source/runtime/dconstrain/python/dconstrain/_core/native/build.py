"""Explicit optional CUDA build for an already installed DLM add-on."""

from __future__ import annotations

import json


def build_cuda():
    import torch

    if torch.version.cuda is None:
        raise RuntimeError("CUDA build requires CUDA-enabled Torch in the DLM environment")
    from . import cooperative_beta

    # Build this installed add-on's sources, not an extension selected by a
    # historical FA_DECODE_COOPERATIVE_BETA_EXTENSION override.
    module = cooperative_beta._jit_module()
    if not hasattr(module, "make_planner_viterbi_context"):
        raise RuntimeError("compiled CUDA solver lacks the planner MAP entry point")
    return {"extension": module.__file__, "torch": torch.__version__, "cuda": torch.version.cuda}


def main():
    print(json.dumps({"cuda": build_cuda()}, indent=2))


if __name__ == "__main__":
    main()
