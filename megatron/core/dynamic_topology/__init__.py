# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""Dynamic topology management for Megatron.

This module provides infrastructure for dynamic topology changes during training,
enabling GPU elasticity and fault tolerance.

Key Components:
- DynamicTopologyConfig: Configuration for topology transitions
- DynamicTopologyContext: Runtime context for dependency injection
- ParallelTopologySnapshot: Immutable data container for topology configuration
- TopologyRuntime: Behavior context bound to a specific snapshot
- RuntimeManager: Manager for active/next topology runtimes with iteration-level switching
- TopologyRegistry: Thread-safe registry for topology snapshots
- NcclHotSwapProtocol: Three-phase protocol for topology hot-swapping

"""

from .snapshot import ParallelTopologySnapshot

# High-level API (new modular interface)
from .api import (
    DynamicTopologyConfig,
    DynamicTopologyState,
    DynamicTopologyContext,
    TransitionPhase,
    TransitionTiming,
    get_global_context,
    set_global_context,
    create_context,
    get_or_create_global_context,
)
from .planning import compute_stage_layer_ranges
from .rebuild import ModelRebuildService, update_ddp_process_groups
from .data import (
    DataIteratorManager,
    build_or_fix_attention_mask,
)
from .registry import (
    TopologyRegistry,
    TopologyMode,
)
from .runtime import (
    TopologyRuntime,
    RuntimeManager,
    get_runtime_manager,
    get_active_runtime,
    get_next_runtime,
)
from .runtime_utils import get_current_pg_collection, is_current_training_rank
from .builder import (
    TopologyPlan,
    build_topology_snapshot_from_plan,
    build_initial_route_plan_from_args,
)
from .bootstrap import bootstrap_dynamic_topology
from .route_plan import RoutePlan
from .route_plan_builder import (
    RoutePlanBuilder,
    HomogeneousSpec,
    RecoverySpec,
    PrebuiltSpec,
    BuildContext,
    build_route_plan,
    build_homogeneous_route_plan,
    build_recovery_route_plan,
    get_route_plan_builder,
)
from .control_plane import (
    ControlPlane,
    NcclControlPlane,  # Backward compatibility alias
    init_default_control_plane,
    get_control_plane,
    is_control_plane_initialized,
)
from .control_plane_init import (
    init_control_plane_group,
    get_control_plane_group,
    is_control_plane_initialized as is_control_plane_group_initialized,
)
from .nccl_manager import (
    NcclTopologyManager,
    NcclAsyncError,
    get_topology_manager,
    reset_topology_manager,
)
from .hotswap import NcclHotSwapProtocol
from .transition import update_post_commit_state
from .training_pg import (
    init_training_pg,
    set_training_pg,
    get_training_pg,
    try_get_training_pg,
    is_training_rank,
    get_training_world_size,
    get_training_rank,
    get_training_root_pg_for_rank,
)

# Heterogeneous Pipeline Support
from .heterogeneous_pipeline import (
    StageSpec,
    PipelineReplicaSpec,
    SyncBucket,
    GradSyncPlan,
    HeterogeneousRoutePlan,
    compute_layer_distribution,
    create_heterogeneous_route_plan,
)
from .heterogeneous_builder import (
    build_heterogeneous_topology_snapshot,
)

__all__ = [
    # ============ High-level API (recommended) ============
    # Configuration
    "DynamicTopologyConfig",
    "DynamicTopologyState",
    "DynamicTopologyContext",
    "TransitionPhase",
    "TransitionTiming",
    # Context management
    "get_global_context",
    "set_global_context",
    "create_context",
    "get_or_create_global_context",
    # Planning
    "compute_stage_layer_ranges",
    # Rebuild
    "ModelRebuildService",
    "update_ddp_process_groups",
    # Data pipeline
    "DataIteratorManager",
    "build_or_fix_attention_mask",
    # ============ Low-level Infrastructure ============
    # Core snapshot and registry
    "ParallelTopologySnapshot",
    "TopologyRegistry",
    "TopologyMode",
    # Runtime layer
    "TopologyRuntime",
    "RuntimeManager",
    "get_runtime_manager",
    "get_active_runtime",
    "get_next_runtime",
    "get_current_pg_collection",
    "is_current_training_rank",
    # Builder and plan
    "bootstrap_dynamic_topology",
    "build_initial_route_plan_from_args",
    "build_topology_snapshot_from_plan",
    "RoutePlan",
    "TopologyPlan",
    # Unified route plan builder
    "RoutePlanBuilder",
    "HomogeneousSpec",
    "RecoverySpec",
    "PrebuiltSpec",
    "BuildContext",
    "build_route_plan",
    "build_homogeneous_route_plan",
    "build_recovery_route_plan",
    "get_route_plan_builder",
    # Control plane
    "ControlPlane",
    "NcclControlPlane",
    "init_default_control_plane",
    "get_control_plane",
    "is_control_plane_initialized",
    # Control plane group initialization
    "init_control_plane_group",
    "get_control_plane_group",
    "is_control_plane_group_initialized",
    # NCCL manager
    "NcclTopologyManager",
    "NcclAsyncError",
    "get_topology_manager",
    "reset_topology_manager",
    # Hot-swap protocol
    "NcclHotSwapProtocol",
    # Unified transition
    "update_post_commit_state",
    # Training PG helpers
    "init_training_pg",
    "set_training_pg",
    "get_training_pg",
    "try_get_training_pg",
    "is_training_rank",
    "get_training_world_size",
    "get_training_rank",
    "get_training_root_pg_for_rank",
    # ============ Heterogeneous Pipeline Support ============
    "StageSpec",
    "PipelineReplicaSpec",
    "SyncBucket",
    "GradSyncPlan",
    "HeterogeneousRoutePlan",
    "compute_layer_distribution",
    "create_heterogeneous_route_plan",
    "build_heterogeneous_topology_snapshot",
]
