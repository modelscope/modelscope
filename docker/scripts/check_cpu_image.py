# Copyright (c) Alibaba, Inc. and its affiliates.
"""Fail the CPU build if a parent or a late pip install brought CUDA back."""
import os
from importlib.metadata import distributions
from pathlib import Path

import torch

cuda_dirs = list(Path('/usr/local').glob('cuda*'))
nvidia = sorted(d.name for d in distributions()
                if d.name and d.name.lower().startswith('nvidia-'))
if cuda_dirs or os.getenv('CUDA_VERSION') or nvidia or torch.version.cuda:
    raise SystemExit(f'Unexpected CUDA in CPU image: {cuda_dirs}, '
                     f'{nvidia}, torch CUDA {torch.version.cuda}')
print(f'CPU image verified: torch {torch.__version__}')
