"""Unified transition entry point for dynamic topology changes.

Post-commit steps (rebuild, dataloader, DDP, final sync) are run by the fault-tolerance
path (run_post_commit_steps_ft_merge or execute_rebuild) when applicable.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, TYPE_CHECKING

import torch
import torch.distributed as dist

from .registry import TopologyRegistry

if TYPE_CHECKING:
    from .api.context import DynamicTopologyContext

logger = logging.getLogger(__name__)


def update_post_commit_state(context: "DynamicTopologyContext") -> None:
    """Update args/RNG/GAS after commit.

    This function updates training state that depends on the new topology:
    - args.data_parallel_size
    - RNG seeds (if config.reseed_rngs is True)
    - Gradient accumulation steps / num_microbatches_calculator

    Note: MPU globals (_MPU_PIPELINE_*, etc.) are already set by
    the FT path's _commit_degraded_topology / _apply_snapshot_to_global_state.

    Args:
        context: DynamicTopologyContext with config and model refs.
    """
    rank = dist.get_rank() if dist.is_initialized() else 0
    registry = TopologyRegistry.get_instance()
    active_snapshot = registry.active()

    if active_snapshot is None:
        logger.warning(f"[Rank {rank}] No active snapshot after commit, skipping state update")
        return

    new_rank_to_stage = active_snapshot.rank_to_stage or {}
    if rank not in new_rank_to_stage:
        raise RuntimeError(f"Rank {rank} is missing from new topology")

    try:
        from megatron.training import get_args
        args = get_args()

        # Update data_parallel_size
        new_dp_size = active_snapshot.mpu_data_parallel_world_size
        if new_dp_size is not None and new_dp_size > 0:
            args.data_parallel_size = new_dp_size

        # Reseed RNGs if configured
        config = getattr(context, 'config', None)
        if config is not None and getattr(config, 'reseed_rngs', False):
            _reseed_rngs(getattr(args, "seed", 1234), rank)

        # Adjust GAS for DP change
        _adjust_gas_for_dp_change(args, config)

    except Exception as e:
        logger.warning(f"[Rank {rank}] Post-commit state update error: {e}")


def _reseed_rngs(base_seed: int, rank: int) -> None:
    """Reseed all RNGs with rank-specific seeds."""
    import random
    import numpy as np

    seed = int(base_seed) + int(rank)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _adjust_gas_for_dp_change(args: Any, config: Optional[Any] = None) -> None:
    """Adjust gradient accumulation steps for DP size change."""
    from megatron.core import mpu
    from megatron.core.num_microbatches_calculator import (
        destroy_num_microbatches_calculator,
        init_num_microbatches_calculator,
    )

    gbs = getattr(args, "global_batch_size", None)
    mbs = getattr(args, "micro_batch_size", None)
    dp = getattr(args, "data_parallel_size", None)

    if gbs and mbs and dp:
        product = mbs * dp
        if gbs % product == 0:
            new_gas = gbs // product
            args.gradient_accumulation_steps = new_gas

            # Disable batch rampup if configured
            if config is not None and getattr(config, 'disable_batch_rampup', False):
                if getattr(args, "rampup_batch_size", None) is not None:
                    args.rampup_batch_size = None
                if hasattr(args, "batch_size_rampup_steps"):
                    args.batch_size_rampup_steps = 0

            destroy_num_microbatches_calculator()
            init_num_microbatches_calculator(
                args.rank,
                args.rampup_batch_size,
                args.global_batch_size,
                args.micro_batch_size,
                mpu.get_data_parallel_world_size(check_initialized=False),
                args.decrease_batch_size_if_needed,
            )
