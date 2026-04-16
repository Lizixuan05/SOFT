"""TrainingWorld abstraction for dynamic topology.

This module centralizes the notion of the root training process group
("TrainingWorld") while preserving a stable API for the dynamic topology
stack. With a fixed ``world_size`` the TrainingWorld is simply an alias for
``dist.group.WORLD`` (created with the NCCL backend). Child groups (DP/TP/PP)
are constructed *from* this root but the abstraction remains in place to keep
future shrink/expand work scoped to this module.
"""

from typing import Optional

import torch.distributed as dist

_TRAINING_PG: Optional[dist.ProcessGroup] = None
_TRAINING_WORLD_SIZE: Optional[int] = None
_TRAINING_RANK: Optional[int] = None


def init_training_pg(pg: Optional[dist.ProcessGroup] = None) -> dist.ProcessGroup:
    """
    Initialize the training process group.

    In this fixed-world variant, TrainingWorld is always the default WORLD
    process group and the set of training ranks is static for the entire job.
    """

    global _TRAINING_PG, _TRAINING_WORLD_SIZE, _TRAINING_RANK
    if _TRAINING_PG is not None:
        return _TRAINING_PG

    world_pg = dist.group.WORLD  # Ignore custom pg; TrainingWorld == WORLD
    world_size = dist.get_world_size()

    _TRAINING_PG = world_pg
    _TRAINING_WORLD_SIZE = world_size
    _TRAINING_RANK = dist.get_rank(world_pg)

    return _TRAINING_PG


def set_training_pg(pg: Optional[dist.ProcessGroup]) -> None:
    """Update TrainingWorld when runtimes switch.

    In the fixed-world variant this should only be called with WORLD or None.
    """

    global _TRAINING_PG, _TRAINING_WORLD_SIZE, _TRAINING_RANK
    _TRAINING_PG = pg

    if pg is None:
        _TRAINING_WORLD_SIZE = None
        _TRAINING_RANK = None
        return

    _TRAINING_WORLD_SIZE = dist.get_world_size(pg)
    _TRAINING_RANK = dist.get_rank(pg)


def get_training_pg() -> dist.ProcessGroup:
    """Return the current TrainingWorld process group."""

    assert _TRAINING_PG is not None, "Training PG is not initialized on this rank"
    return _TRAINING_PG


def try_get_training_pg() -> Optional[dist.ProcessGroup]:
    """Return TrainingWorld if available; otherwise ``None`` when unset."""

    return _TRAINING_PG


def is_training_rank() -> bool:
    """Check if this rank participates in TrainingWorld."""

    return _TRAINING_PG is not None


def get_training_world_size() -> Optional[int]:
    """Return TrainingWorld size (``None`` when unset)."""

    return _TRAINING_WORLD_SIZE


def get_training_rank() -> Optional[int]:
    """Return this rank's index within TrainingWorld (``None`` when unset)."""

    return _TRAINING_RANK


def get_training_root_pg_for_rank() -> Optional[dist.ProcessGroup]:
    """Return the TrainingWorld PG for active ranks, otherwise ``None``."""

    return try_get_training_pg()
