"""Explicit CUDA build; never imported by a generation request."""
from pathlib import Path
import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', required=True)
    args = parser.parse_args()
    import torch
    if torch.version.cuda is None:
        raise RuntimeError('CUDA-enabled Torch and a matching CUDA toolkit are required')
    from torch.utils.cpp_extension import load
    root = Path(__file__).resolve().parent
    build = Path(args.build_dir).expanduser().resolve()
    build.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MAX_JOBS', '2')
    module = load(name='dconstrain_native_fp32',
                  sources=[str(root / 'cuda/tiled_fp32.cu')],
                  extra_include_paths=[str(root / 'cpp'), str(root / 'cuda')],
                  extra_cflags=['-O3', '-std=c++17'],
                  extra_cuda_cflags=['-O3', '-std=c++17', '--expt-relaxed-constexpr'],
                  build_directory=str(build), with_cuda=True, verbose=True)
    print(json.dumps({'extension': module.__file__, 'torch': torch.__version__,
                      'cuda': torch.version.cuda, 'numeric_backend': 'native_fp32_tiled'}, indent=2))


if __name__ == '__main__':
    main()
