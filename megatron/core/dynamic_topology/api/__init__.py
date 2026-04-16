# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""Public API for dynamic topology management.

This module provides the high-level API for configuring and executing
dynamic topology transitions during distributed training.
"""

from .config import DynamicTopologyConfig
from .state import DynamicTopologyState, TransitionPhase, TransitionTiming
from .context import (
    DynamicTopologyContext,
    get_global_context,
    set_global_context,
    create_context,
    get_or_create_global_context,
)

__all__ = [
    # Configuration
    "DynamicTopologyConfig",
    # State
    "DynamicTopologyState",
    "TransitionPhase",
    "TransitionTiming",
    # Context
    "DynamicTopologyContext",
    "get_global_context",
    "set_global_context",
    "create_context",
    "get_or_create_global_context",
]
