# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

import os
import torch

from megatron.core.utils import is_torch_min_version

jit_fuser = torch.jit.script
# nvFuser is deprecated in PyTorch JIT starting from 2.2

try:
    if is_torch_min_version("2.2.0a0") and os.environ.get("MEGATRON_JIT_EAGER", "") != "1":
        # 使用 eager 后端避免依赖 Triton；若需加速可安装 triton 并设 MEGATRON_JIT_EAGER=0
        jit_fuser = lambda fn: torch.compile(fn, backend="eager")
except ImportError:

    def noop_decorator(func):
        return func

    jit_fuser = noop_decorator
