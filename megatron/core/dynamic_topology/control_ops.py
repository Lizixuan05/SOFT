"""Control-plane collectives on the dedicated Gloo PG (barrier, all_reduce, broadcast)."""

from __future__ import annotations

from typing import Any, Iterable, Optional

import torch.distributed as dist

from .control_plane_init import get_control_plane_group, is_control_plane_initialized


def get_control_pg(explicit_pg: Optional[dist.ProcessGroup] = None) -> dist.ProcessGroup:
    """Return control-plane PG: explicit_pg if given, else global Gloo group, else WORLD if backend is Gloo."""
    if explicit_pg is not None:
        return explicit_pg
    if is_control_plane_initialized():
        return get_control_plane_group()

    if dist.is_available() and dist.is_initialized():
        backend = dist.get_backend()
        if backend == "gloo":
            return dist.group.WORLD

    raise RuntimeError(
        "Control plane group not initialized and default group is not Gloo. "
        "Call init_control_plane_group() before using control-plane collectives."
    )


def control_barrier(tag: str = "", group: Optional[dist.ProcessGroup] = None, *, async_op: bool = False):
    _ = tag
    return dist.barrier(group=get_control_pg(group), async_op=async_op)


def control_all_reduce(tensor, *, op: dist.ReduceOp = dist.ReduceOp.SUM, group: Optional[dist.ProcessGroup] = None):
    return dist.all_reduce(tensor, op=op, group=get_control_pg(group))


def control_broadcast_object(obj_list: Iterable[Any], src: int = 0, group: Optional[dist.ProcessGroup] = None) -> None:
    dist.broadcast_object_list(obj_list, src=src, group=get_control_pg(group))
