# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""Planning utilities for dynamic topology transitions.

This module provides functions for building route plans and layer mappings
for topology transitions.

Note: For new code, prefer using the unified route_plan_builder module:
    from megatron.core.dynamic_topology import (
        build_route_plan,
        build_homogeneous_route_plan,
        HomogeneousSpec,
        BuildContext,
    )
"""

from .layer_mapping import compute_stage_layer_ranges

# Re-export from unified builder for convenience
from ..route_plan_builder import (
    build_homogeneous_route_plan,
    build_recovery_route_plan,
)

__all__ = [
    "compute_stage_layer_ranges",
    # New unified builder (recommended)
    "build_homogeneous_route_plan",
    "build_recovery_route_plan",
]

