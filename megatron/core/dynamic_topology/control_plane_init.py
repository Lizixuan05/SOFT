"""Control plane Gloo process group: init, get, reset (separate from NCCL WORLD)."""

from __future__ import annotations

import logging
from typing import Optional

import torch.distributed as dist

logger = logging.getLogger(__name__)

_CONTROL_PG: Optional[dist.ProcessGroup] = None


def init_control_plane_group(parent_pg: Optional[dist.ProcessGroup] = None) -> dist.ProcessGroup:
    """Install control plane PG; if parent_pg is None, create a new Gloo group spanning all ranks."""
    global _CONTROL_PG
    if _CONTROL_PG is not None:
        return _CONTROL_PG
    if parent_pg is None:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before installing the control plane group")
        parent_pg = dist.new_group(ranks=list(range(dist.get_world_size())), backend="gloo")
    _CONTROL_PG = parent_pg
    try:
        backend = dist.get_backend(_CONTROL_PG)
    except TypeError:
        backend = dist.get_backend()
        logger.warning("Cannot verify control plane backend; ensure the group uses Gloo.")
    return _CONTROL_PG


def get_control_plane_group() -> dist.ProcessGroup:
    if _CONTROL_PG is None:
        raise RuntimeError("Control plane group not initialized. Call init_control_plane_group() first.")
    return _CONTROL_PG


def is_control_plane_initialized() -> bool:
    return _CONTROL_PG is not None


def reset_control_plane_group() -> None:
    global _CONTROL_PG
    _CONTROL_PG = None


