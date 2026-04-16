# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""Configuration for dynamic topology transitions.

This module defines the configuration dataclass for dynamic topology changes,
providing a clean, serializable interface for specifying transition parameters.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Callable


@dataclass
class DynamicTopologyConfig:
    """Configuration for dynamic topology transitions.

    This class encapsulates all parameters needed to configure a topology
    transition, including trigger conditions, target topology, timeout settings,
    and rebuild strategies.

    Attributes:
        trigger_iter: Iteration at which to trigger topology change.
        target_pp_size: Target pipeline parallel size after transition.
        target_tp_size: Target tensor parallel size (None = keep unchanged).
        target_dp_size: Target data parallel size (None = auto-derive from world_size).
        timeout_seconds: Timeout for topology transition phases.
        barrier_timeout: Timeout for control plane barriers.
        enable_zero_copy_rebuild: Use zero-copy model rebuild strategy.
        reseed_rngs: Reseed RNGs after topology change.
        rebuild_data_iterators: Rebuild data iterators after transition.
        disable_batch_rampup: Disable batch size rampup after DP change.
        debug_mode: Enable detailed debug logging.
    """

    # Trigger conditions
    trigger_iter: int = 10
    trigger_condition: Optional[Callable[..., bool]] = None

    # Target topology
    target_pp_size: int = 2
    target_tp_size: Optional[int] = None
    target_dp_size: Optional[int] = None

    # Timeout settings
    timeout_seconds: float = 300.0
    barrier_timeout: float = 300.0

    # Rebuild strategies
    enable_zero_copy_rebuild: bool = True
    reseed_rngs: bool = True
    rebuild_data_iterators: bool = True
    disable_batch_rampup: bool = True

    # Debug settings
    debug_mode: bool = False

    # Callbacks (not serialized)
    on_transition_start: Optional[Callable[[], None]] = field(default=None, repr=False)
    on_transition_complete: Optional[Callable[[Dict[str, float]], None]] = field(default=None, repr=False)
    on_transition_error: Optional[Callable[[Exception], None]] = field(default=None, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize config to dictionary (excluding callbacks)."""
        result = asdict(self)
        # Remove non-serializable callback fields
        for key in ['trigger_condition', 'on_transition_start', 
                    'on_transition_complete', 'on_transition_error']:
            result.pop(key, None)
        return result

    def to_json(self) -> str:
        """Serialize config to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DynamicTopologyConfig':
        """Create config from dictionary."""
        # Filter to only known fields
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def from_json(cls, json_str: str) -> 'DynamicTopologyConfig':
        """Create config from JSON string."""
        return cls.from_dict(json.loads(json_str))

    @classmethod
    def from_args(cls, args) -> 'DynamicTopologyConfig':
        """Create config from argparse namespace (Megatron args)."""
        return cls(
            trigger_iter=getattr(args, 'scaling_trigger_iter', 10),
            target_pp_size=getattr(args, 'new_pp_size', 2),
            target_tp_size=getattr(args, 'new_tp_size', None),
            target_dp_size=getattr(args, 'new_dp_size', None),
            debug_mode=getattr(args, 'dynamic_topology_debug', False),
        )

    def should_trigger(self, iteration: int, **context) -> bool:
        """Check if topology transition should trigger at given iteration."""
        if self.trigger_condition is not None:
            return self.trigger_condition(iteration, **context)
        return iteration == self.trigger_iter

    def validate(self) -> List[str]:
        """Validate configuration, return list of error messages."""
        errors = []
        if self.target_pp_size <= 0:
            errors.append(f"target_pp_size must be positive, got {self.target_pp_size}")
        if self.target_tp_size is not None and self.target_tp_size <= 0:
            errors.append(f"target_tp_size must be positive, got {self.target_tp_size}")
        if self.target_dp_size is not None and self.target_dp_size <= 0:
            errors.append(f"target_dp_size must be positive, got {self.target_dp_size}")
        if self.timeout_seconds <= 0:
            errors.append(f"timeout_seconds must be positive, got {self.timeout_seconds}")
        return errors

