# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""Runtime context for dynamic topology transitions.

This module provides the DynamicTopologyContext class, which serves as a
dependency injection container, replacing the global _SCALING_STATE pattern.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, TYPE_CHECKING

import torch.distributed as dist

from .config import DynamicTopologyConfig
from .state import DynamicTopologyState, TransitionPhase

if TYPE_CHECKING:
    from ..control_plane import ControlPlane
    from ..nccl_manager import NcclTopologyManager
    from ..hotswap import NcclHotSwapProtocol
    from megatron.core.state_migration import StateMigrationService, MigrationResult

logger = logging.getLogger(__name__)


@dataclass
class DynamicTopologyContext:
    """Runtime context for dynamic topology transitions.

    This class encapsulates all runtime dependencies needed for topology
    transitions, replacing the global _SCALING_STATE pattern with explicit
    dependency injection. It maintains references to infrastructure components,
    model/optimizer state, and data iterators.

    Attributes:
        config: Configuration for topology transitions.
        state: Current state of topology transition.
        control_plane: Gloo-based control plane for coordination.
        topo_manager: NCCL topology manager for resource lifecycle.
        hotswap_protocol: Three-phase hot-swap protocol.
        model: Current model (may be replaced during transition).
        optimizer: Current optimizer.
        scheduler: LR scheduler.
        model_provider_func: Function to create new model instances.
        train_data_iterator: Training data iterator.
        valid_data_iterator: Validation data iterator.
        test_data_iterator: Test data iterator.
    """

    config: DynamicTopologyConfig
    state: DynamicTopologyState = field(default_factory=DynamicTopologyState)

    # Infrastructure components (set via set_infrastructure)
    control_plane: Optional['ControlPlane'] = field(default=None, repr=False)
    topo_manager: Optional['NcclTopologyManager'] = field(default=None, repr=False)
    hotswap_protocol: Optional['NcclHotSwapProtocol'] = field(default=None, repr=False)
    migration_service: Optional['StateMigrationService'] = field(default=None, repr=False)

    # Model state (set via set_model_state)
    model: Optional[Any] = field(default=None, repr=False)
    optimizer: Optional[Any] = field(default=None, repr=False)
    scheduler: Optional[Any] = field(default=None, repr=False)
    model_provider_func: Optional[Callable] = field(default=None, repr=False)

    # Dataset provider for rebuilding data iterators
    dataset_provider: Optional[Callable] = field(default=None, repr=False)

    # Data iterators (set via set_data_iterators)
    train_data_iterator: Optional[Any] = field(default=None, repr=False)
    valid_data_iterator: Optional[Any] = field(default=None, repr=False)
    test_data_iterator: Optional[Any] = field(default=None, repr=False)
    data_iterators_rebuilt: bool = False

    # Heterogeneous topology artifacts
    hetero_route_plan: Optional[Any] = field(default=None, repr=False)
    hetero_grad_sync_plan: Optional[Any] = field(default=None, repr=False)
    hetero_snapshot: Optional[Any] = field(default=None, repr=False)

    # Rebuild flags
    model_rebuilt: bool = False
    optimizer_rebuilt: bool = False

    # Pending transition request (homogeneous or prebuilt plan)
    pending_request: Optional[Any] = None

    # Internal logging flags
    _logged_flags: Dict[str, bool] = field(default_factory=dict, repr=False)

    def set_infrastructure(
        self,
        control_plane: 'ControlPlane',
        topo_manager: 'NcclTopologyManager',
        hotswap_protocol: 'NcclHotSwapProtocol',
    ) -> None:
        """Set infrastructure components."""
        self.control_plane = control_plane
        self.topo_manager = topo_manager
        self.hotswap_protocol = hotswap_protocol
        self.state.initialized = True

    def set_model_state(
        self,
        model: Any,
        optimizer: Any,
        scheduler: Any,
        model_provider_func: Optional[Callable] = None,
    ) -> None:
        """Set model, optimizer, and scheduler references."""
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        if model_provider_func is not None:
            self.model_provider_func = model_provider_func

    def set_data_iterators(
        self,
        train_iter: Any,
        valid_iter: Optional[Any] = None,
        test_iter: Optional[Any] = None,
    ) -> None:
        """Set data iterator references."""
        self.train_data_iterator = train_iter
        self.valid_data_iterator = valid_iter
        self.test_data_iterator = test_iter

    def update_model_after_rebuild(
        self,
        new_model: Any,
        new_optimizer: Any,
        new_scheduler: Any,
    ) -> None:
        """Update model state after rebuild with proper memory cleanup."""
        import gc
        import torch
        
        # Store old references for cleanup
        old_model = self.model
        old_optimizer = self.optimizer
        old_scheduler = self.scheduler
        
        # Update to new references
        self.model = new_model
        self.optimizer = new_optimizer
        self.scheduler = new_scheduler
        self.model_rebuilt = True
        self.optimizer_rebuilt = True
        
        # Cleanup old model/optimizer to prevent memory leaks
        if old_model is not None:
            try:
                if hasattr(old_model, 'cpu'):
                    old_model.cpu()
                del old_model
            except Exception:
                pass
        if old_optimizer is not None:
            try:
                del old_optimizer
            except Exception:
                pass
        if old_scheduler is not None:
            try:
                del old_scheduler
            except Exception:
                pass
        
        # Force garbage collection and release CUDA memory
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def update_data_iterators_after_rebuild(
        self,
        train_iter: Any,
        valid_iter: Optional[Any] = None,
        test_iter: Optional[Any] = None,
    ) -> None:
        """Update data iterators after rebuild."""
        # Release old iterators
        if self.train_data_iterator is not None:
            try:
                del self.train_data_iterator
            except Exception:
                pass
        self.train_data_iterator = train_iter
        self.valid_data_iterator = valid_iter
        self.test_data_iterator = test_iter
        self.data_iterators_rebuilt = True

    def set_migration_result(self, result: 'MigrationResult') -> None:
        """Store migration result for model rebuild."""
        self.state.migration_result = result

    def get_migration_result(self) -> Optional['MigrationResult']:
        """Get stored migration result."""
        return self.state.migration_result

    def set_heterogeneous_plan(self, route_plan: Any, grad_sync_plan: Any) -> None:
        """Set heterogeneous topology planning artifacts."""
        self.hetero_route_plan = route_plan
        self.hetero_grad_sync_plan = grad_sync_plan

    def set_heterogeneous_snapshot(self, snapshot: Any) -> None:
        """Set heterogeneous topology snapshot."""
        self.hetero_snapshot = snapshot

    def set_pending_request(self, request: Any) -> None:
        """Store a pending transition request."""
        self.pending_request = request

    def pop_pending_request(self) -> Optional[Any]:
        """Consume and clear the pending transition request."""
        request = self.pending_request
        self.pending_request = None
        return request

    def log_once(self, key: str, message: str, level: int = logging.INFO) -> None:
        """Log a message only once per key."""
        if key not in self._logged_flags:
            self._logged_flags[key] = True
            rank = dist.get_rank() if dist.is_initialized() else 0
            if rank == 0:
                logger.log(level, message)

    def is_ready_for_transition(self) -> bool:
        """Check if context is properly configured for transition."""
        return (
            self.state.initialized
            and self.control_plane is not None
            and self.topo_manager is not None
            and self.hotswap_protocol is not None
            and self.model is not None
        )

    def validate(self) -> List[str]:
        """Validate context configuration."""
        errors = []
        errors.extend(self.config.validate())
        if not self.state.initialized:
            errors.append("Infrastructure not initialized")
        if self.control_plane is None:
            errors.append("Control plane not set")
        if self.topo_manager is None:
            errors.append("Topology manager not set")
        if self.hotswap_protocol is None:
            errors.append("HotSwap protocol not set")
        return errors

    def reset_logging_flags(self) -> None:
        """Reset logging flags for a new transition."""
        self._logged_flags.clear()

    def cleanup(self) -> None:
        """Clean up context resources."""
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.train_data_iterator = None
        self.valid_data_iterator = None
        self.test_data_iterator = None
        self.state.migration_result = None
        self.hetero_route_plan = None
        self.hetero_grad_sync_plan = None
        self.hetero_snapshot = None
        self.pending_request = None
        self._logged_flags.clear()


# Global context instance (singleton pattern for backward compatibility)
_global_context: Optional[DynamicTopologyContext] = None

# Fault tolerance: dataset provider for dataloader rebuild on repair ranks (set from training when building iterators)
_ft_dataset_provider: Optional[Any] = None


def get_global_context() -> Optional[DynamicTopologyContext]:
    """Get the global context instance."""
    return _global_context


def set_global_context(ctx: DynamicTopologyContext) -> None:
    """Set the global context instance."""
    global _global_context
    _global_context = ctx


def create_context(config: Optional[DynamicTopologyConfig] = None) -> DynamicTopologyContext:
    """Create a new context with optional configuration."""
    if config is None:
        config = DynamicTopologyConfig()
    return DynamicTopologyContext(config=config)


def get_or_create_global_context(
    config: Optional[DynamicTopologyConfig] = None
) -> DynamicTopologyContext:
    """Get existing global context or create a new one."""
    global _global_context, _ft_dataset_provider
    if _global_context is None:
        _global_context = create_context(config)
    if _ft_dataset_provider is not None and getattr(_global_context, "dataset_provider", None) is None:
        _global_context.dataset_provider = _ft_dataset_provider
    return _global_context
