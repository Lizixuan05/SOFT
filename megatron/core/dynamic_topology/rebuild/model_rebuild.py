"""Model rebuild after topology transitions (zero-copy)."""

from __future__ import annotations

import logging
from typing import Any, Optional, Tuple, TYPE_CHECKING

import torch.distributed as dist

from ..api.context import DynamicTopologyContext
from ..runtime import get_runtime_manager

if TYPE_CHECKING:
    from megatron.core.state_migration import MigrationResult

logger = logging.getLogger(__name__)


class ModelRebuildService:
    """Rebuild model and optimizer after topology transition via zero-copy."""

    def __init__(self, context: DynamicTopologyContext):
        self._ctx = context
        self._rank = dist.get_rank() if dist.is_initialized() else 0

    def rebuild_zero_copy(
        self,
        migration_result: "MigrationResult",
        runtime_override: Optional[Any] = None,
        old_layer_offset: Optional[int] = None,
    ) -> Tuple[Any, Any, Any]:
        """Rebuild model and optimizer using zero-copy; returns (new_model, new_optimizer, new_scheduler)."""
        from megatron.core.state_migration import rebuild_model_and_optimizer_zero_copy
        from megatron.training import get_args

        args = get_args()
        runtime_mgr = get_runtime_manager()
        new_runtime = runtime_override
        if new_runtime is None and runtime_mgr is not None:
            new_runtime = runtime_mgr.active_runtime
        if new_runtime is None:
            raise RuntimeError("No topology runtime available for model rebuild")

        try:
            new_model, new_optimizer, new_scheduler = rebuild_model_and_optimizer_zero_copy(
                old_model=self._ctx.model,
                migration_result=migration_result,
                runtime=new_runtime,
                model_provider_func=self._ctx.model_provider_func,
                old_optimizer=self._ctx.optimizer,
                old_scheduler=self._ctx.scheduler,
                args=args,
                old_layer_offset=old_layer_offset,
            )
            return new_model, new_optimizer, new_scheduler
        except Exception as e:
            logger.error(f"[Rank {self._rank}] Zero-copy rebuild failed: {e}")
            raise

