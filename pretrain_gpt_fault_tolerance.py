# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.

"""Pretrain GPT with fault tolerance support.

This script wraps pretrain_gpt.py with fault tolerance capabilities from
trainer_wrapper.py, enabling Manager-Agent-Trainer (MAT) architecture support.

The wrapper provides:
1. Signal handling (SIGUSR1) for reconfiguration notifications
2. NCCL error detection and handling
3. Process group destruction and reinitialization
4. Integration with HotSwap for state migration

Usage:
    # With launch_mat_training.py (recommended):
    python scripts/launch_mat_training.py \
        --role all \
        --world-size 4 \
        --trainer-script pretrain_gpt_fault_tolerance.py \
        [other args...]
"""

from functools import partial

from gpt_builders import gpt_builder
from megatron.core.enums import ModelType
from megatron.fault_tolerance import wrap_pretrain_for_fault_tolerance
from megatron.training import inprocess_restart, pretrain
from model_provider import model_provider

# Import from pretrain_gpt.py
from pretrain_gpt import (
    forward_step,
    train_valid_test_datasets_provider,
)

try:
    from megatron.post_training.arguments import add_modelopt_args

    has_nvidia_modelopt = True
except ImportError:
    has_nvidia_modelopt = False
    add_modelopt_args = None


if __name__ == "__main__":
    # Temporary for transition to core datasets
    train_valid_test_datasets_provider.is_distributed = True

    # Optionally enable inprocess restart on pretrain
    pretrain, store = inprocess_restart.maybe_wrap_for_inprocess_restart(pretrain)

    # Wrap pretrain function with fault tolerance support
    # This adds:
    # - Signal handlers for reconfiguration
    # - NCCL environment validation
    # - Status file management for Agent communication
    pretrain = wrap_pretrain_for_fault_tolerance(pretrain)

    pretrain(
        train_valid_test_datasets_provider,
        partial(model_provider, gpt_builder),
        ModelType.encoder_or_decoder,
        forward_step,
        args_defaults={'tokenizer_type': 'GPT2BPETokenizer'},
        extra_args_provider=add_modelopt_args if has_nvidia_modelopt else None,
        store=store,
    )
