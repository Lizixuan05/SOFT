"""Bootstrap dynamic topology during Megatron init: TrainingWorld + initial snapshot + runtime."""

from __future__ import annotations

import torch
import torch.distributed as dist

from megatron.core.dynamic_topology.builder import (
    build_initial_route_plan_from_args,
    build_topology_snapshot_from_plan,
)
from megatron.core.dynamic_topology.registry import TopologyRegistry
from megatron.core.dynamic_topology.runtime import TopologyRuntime, RuntimeManager
from megatron.core.dynamic_topology.training_pg import init_training_pg
from megatron.core.dynamic_topology.control_plane import get_control_plane
from megatron.core.dynamic_topology.control_plane_init import get_control_plane_group


def bootstrap_dynamic_topology(
    *,
    args,
    get_embedding_ranks=None,
    get_position_embedding_ranks=None,
):
    """Create TrainingWorld, build initial snapshot, install registry and runtime; returns (runtime_mgr, control_plane)."""
    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("torch.distributed must be initialized before bootstrapping topology")

    training_ranks = list(range(dist.get_world_size()))
    # TrainingWorld is the NCCL default group; record it for helper utilities.
    raw_training_pg = init_training_pg(dist.group.WORLD)
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.local_rank}")
    else:
        device = None
    # Lazy import to avoid circular dependency
    from megatron.training import inprocess_restart
    inprocess_restart.maybe_force_nccl_backend_init(device, pg=raw_training_pg)

    get_control_plane_group()  # ensure control plane init (from _initialize_distributed)
    control_plane = get_control_plane()

    route_plan = build_initial_route_plan_from_args(
        args,
        training_ranks=training_ranks,
        get_embedding_ranks=get_embedding_ranks,
        get_position_embedding_ranks=get_position_embedding_ranks,
    )

    snapshot = build_topology_snapshot_from_plan(
        plan=route_plan,
        parent_pg=raw_training_pg,
        build_pg=True,
        use_split_group=True,
        strict_mode=True,
    )

    TopologyRegistry.get_instance().install_initial(snapshot)

    runtime = TopologyRuntime(snapshot=snapshot)
    runtime._apply_snapshot_to_global_state()

    from megatron.core.parallel_state import _set_global_memory_buffer
    _set_global_memory_buffer()  # required for attention; normally in initialize_model_parallel()

    runtime_mgr = RuntimeManager.get_instance()
    runtime_mgr.initialize_active(runtime, training_root_pg=raw_training_pg)

    return runtime_mgr, control_plane
