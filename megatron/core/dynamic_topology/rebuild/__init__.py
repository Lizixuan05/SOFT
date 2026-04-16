# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""Rebuild layer for dynamic topology transitions: model, optimizer, scheduler, DDP."""

from .model_rebuild import ModelRebuildService
from .ddp_finalize import update_ddp_process_groups, update_optimizer_process_groups

__all__ = [
    "ModelRebuildService",
    "update_ddp_process_groups",
    "update_optimizer_process_groups",
    "rebuild_optimizer_and_scheduler",
]


def __getattr__(name: str):
    """Lazy import optim_rebuild to avoid circular import (optim_rebuild -> optimizer -> utils)."""
    if name == "rebuild_optimizer_and_scheduler":
        from .optim_rebuild import rebuild_optimizer_and_scheduler
        return rebuild_optimizer_and_scheduler
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

