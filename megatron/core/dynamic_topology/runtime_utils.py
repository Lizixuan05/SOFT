"""Helpers for runtime-aware process groups: active ProcessGroupCollection and training-rank predicate."""
import logging
from typing import Optional

import torch.distributed as dist

from megatron.core.dynamic_topology.runtime import get_runtime_manager
from megatron.core.process_groups_config import ProcessGroupCollection
from .training_pg import try_get_training_pg

logger = logging.getLogger(__name__)


def get_current_pg_collection() -> Optional[ProcessGroupCollection]:
    """Return the ProcessGroupCollection for the active runtime, or None."""
    rm = get_runtime_manager()
    if hasattr(rm, "get_active_pg_collection"):
        return rm.get_active_pg_collection()
    runtime = rm.get_active_runtime() if hasattr(rm, "get_active_runtime") else getattr(rm, "active_runtime", None)
    return runtime.get_pg_collection() if runtime else None


def is_current_training_rank() -> bool:
    """Return True if this rank is in the current training world."""
    if not dist.is_available() or not dist.is_initialized():
        return True
    pg = get_current_pg_collection()
    if pg is None:
        logger.warning("ProcessGroupCollection not initialized; treating rank as non-training.")
        return False
    return bool(getattr(pg, "is_training_rank", False))

FORBID_DEFAULT_GROUP_IN_DYNAMIC_TOPOLOGY = True


def assert_no_world_default_group(
    group: Optional[dist.ProcessGroup], op: str = "collective"
) -> None:
    """Raise if group is None or WORLD (dynamic topology requires explicit training PG)."""
    if not FORBID_DEFAULT_GROUP_IN_DYNAMIC_TOPOLOGY:
        return
    training_pg = try_get_training_pg()
    if group is None:
        raise AssertionError(
            f"{op} called with group=None in dynamic topology; use explicit TrainingWorld or subgroup."
        )
    if group is dist.group.WORLD and group is not training_pg:
        raise AssertionError(
            f"{op} called with WORLD in dynamic topology; use get_training_pg() for training collectives."
        )

