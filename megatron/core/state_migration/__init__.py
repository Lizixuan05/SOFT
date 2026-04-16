"""State migration primitives for dynamic topology expansion."""

from .types import (
    MigrationConfig,
    MigrationPhase,
    MigrationPlan,
    MigrationResult,
    MigrationStatus,
    ShardCopyTask,
    StateKind,
    TensorView,
    make_global_fqn,
    parse_global_fqn,
    load_migrated_state_zero_copy,
)
from .planner import StateMigrationPlanner
from .executor import StateMigrationExecutor
from .service import StateMigrationService
from .layer_mapping import unwrap_model_for_migration
from .rebuild import (
    LayerMapping,
    build_layer_mapping,
    build_model_under_runtime,
    rebuild_model_after_migration,
    rebuild_model_and_optimizer_zero_copy,
    rebuild_optimizer_states_after_migration,
    get_layer_offset_for_runtime,
)
from .topology import (
    LayerOwnership,
    MinimalTopologySnapshot,
    OwnerGroup,
    build_layer_ownership,
    build_layer_ownership_from_stage_mapping,
    filter_layer_ownership_to_survivors,
)

__all__ = [
    # Types
    "MigrationConfig",
    "MigrationPhase",
    "MigrationPlan",
    "MigrationResult",
    "MigrationStatus",
    "ShardCopyTask",
    "StateKind",
    "TensorView",
    "make_global_fqn",
    "parse_global_fqn",
    # Core classes
    "StateMigrationPlanner",
    "StateMigrationExecutor",
    "StateMigrationService",
    # Zero-copy loading
    "load_migrated_state_zero_copy",
    "rebuild_model_and_optimizer_zero_copy",
    # Utilities
    "unwrap_model_for_migration",
    "LayerMapping",
    "build_layer_mapping",
    "build_model_under_runtime",
    "rebuild_model_after_migration",
    "rebuild_optimizer_states_after_migration",
    "get_layer_offset_for_runtime",
    # Topology utilities for fault recovery
    "LayerOwnership",
    "MinimalTopologySnapshot",
    "OwnerGroup",
    "build_layer_ownership",
    "build_layer_ownership_from_stage_mapping",
    "filter_layer_ownership_to_survivors",
]
