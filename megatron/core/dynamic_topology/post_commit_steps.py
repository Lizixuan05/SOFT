"""Unified post-commit steps for dynamic topology transitions.

Provides execute_rebuild (used by FT repair Stage-2), run_post_commit_steps_ft_merge
(used by FT merge), and shared steps: dataloader rebuild, DDP update, final sync.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, TYPE_CHECKING

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from .api.context import DynamicTopologyContext
    from megatron.core.state_migration import MigrationResult

logger = logging.getLogger(__name__)

# Pre-created singleton PGs for repair ranks (all participants create together). Used only to
# patch PG into parallel_state during repair rebuild without overwriting layout (see patch_pg_only_for_repair_rebuild).
_repair_singleton_pgs: Dict[int, Any] = {}


def set_repair_singleton_pgs(rank_to_pg: Dict[int, Any]) -> None:
    """Set pre-created singleton PGs for repair ranks (called from repair window with all participants)."""
    global _repair_singleton_pgs
    _repair_singleton_pgs = dict(rank_to_pg)


def patch_pg_only_for_repair_rebuild() -> None:
    """If data_parallel_group is None (layout-only snapshot), set only PG globals from minimal snapshot.
    Does not overwrite layout (pp_size, pp_rank, pipeline_global_ranks). Uses pre-created singleton PGs.
    """
    from megatron.core import parallel_state
    from .snapshot import ParallelTopologySnapshot

    if parallel_state.get_data_parallel_group(check_initialized=False) is not None:
        return
    rank = dist.get_rank()
    singleton_pg = _repair_singleton_pgs.get(rank)
    if singleton_pg is None:
        logger.debug("[Rank %s] Creating singleton PG for repair rebuild (all ranks must participate)", rank)
        singleton_pg = dist.new_group(ranks=[rank])
    minimal = ParallelTopologySnapshot(
        topo_id=0,
        data_parallel_group=singleton_pg,
        model_parallel_group=singleton_pg,
        pipeline_model_parallel_group=singleton_pg,
        tensor_model_parallel_group=singleton_pg,
        tensor_and_data_parallel_group=singleton_pg,
        expert_data_parallel_group=singleton_pg,
        intra_partial_expert_data_parallel_group=singleton_pg,
        inter_partial_expert_data_parallel_group=singleton_pg,
        root_training_group=dist.group.WORLD,
        all_process_groups=(singleton_pg,),
    )
    parallel_state._patch_process_groups_from_snapshot(minimal)


def run_post_commit_steps_ft_merge(
    context: "DynamicTopologyContext",
    *,
    hotswap: Optional[Any] = None,
    merge_sync_group: Optional[Any] = None,
) -> None:
    """Post-commit for fault-tolerance merge: dataloader rebuild + DDP update + final sync."""
    torch.cuda.synchronize()
    execute_dataloader_rebuild(context)
    execute_ddp_update(context)
    if merge_sync_group is not None and dist.is_initialized():
        dist.barrier(group=merge_sync_group)
    execute_final_sync(
        context, control_plane=None, hotswap=hotswap,
        merge_sync_group=merge_sync_group,
    )


def execute_rebuild(
    context: "DynamicTopologyContext",
    *,
    migration_result: Optional["MigrationResult"] = None,
    rebuild_runtime: Optional[Any] = None,
) -> None:
    """Execute model and optimizer rebuild. Single source of truth for rebuild logic."""
    import torch.distributed as dist
    rank = dist.get_rank() if dist.is_initialized() else 0

    from .rebuild.model_rebuild import ModelRebuildService
    from megatron.core.parallel_state import destroy_global_memory_buffer, _set_global_memory_buffer

    if migration_result is None:
        migration_result = context.get_migration_result()

    if migration_result is None:
        logger.warning(f"[Rank {rank}] No migration result available, skipping rebuild")
        return

    _clear_embedding_buffer_if_last_stage(context.model, is_old_model=True, rank=rank)

    # Destroy global memory buffer before model rebuild
    destroy_global_memory_buffer()

    torch.cuda.synchronize()

    old_layer_offset = getattr(context, "repair_old_layer_offset", None)
    rebuild_svc = ModelRebuildService(context)
    new_model, new_optimizer, new_scheduler = rebuild_svc.rebuild_zero_copy(
        migration_result,
        runtime_override=rebuild_runtime,
        old_layer_offset=old_layer_offset,
    )
    context.update_model_after_rebuild(new_model, new_optimizer, new_scheduler)

    # Clear embedding activation buffer from new model after rebuild
    _clear_embedding_buffer_if_last_stage(new_model, is_old_model=False, rank=rank)

    # Re-initialize global memory buffer
    _set_global_memory_buffer()

    torch.cuda.synchronize()


def _clear_embedding_buffer_if_last_stage(
    model: Any,
    is_old_model: bool,
    rank: int,
) -> None:
    """Clear embedding activation buffer if this rank is/was last PP stage."""
    if model is None:
        return

    try:
        from .registry import TopologyRegistry
        from megatron.core.pipeline_parallel.schedules import clear_embedding_activation_buffer
        from megatron.training import get_args

        registry = TopologyRegistry.get_instance()
        snapshot = registry.active() if is_old_model else registry.next()

        if snapshot is None:
            return

        pp_world_size = snapshot.mpu_pipeline_model_parallel_world_size
        stage_rank = snapshot.rank_to_stage.get(rank, -1)
        is_last_stage = (stage_rank == pp_world_size - 1)

        if is_last_stage:
            args = get_args()

            class MockConfig:
                def __init__(self, defer_embedding_wgrad_compute):
                    self.defer_embedding_wgrad_compute = defer_embedding_wgrad_compute

            mock_config = MockConfig(getattr(args, 'defer_embedding_wgrad_compute', False))
            clear_embedding_activation_buffer(mock_config, model, is_last_stage)
    except Exception as e:
        logger.debug(f"[Rank {rank}] Could not clear embedding buffer: {e}")


def execute_dataloader_rebuild(context: "DynamicTopologyContext") -> None:
    """Execute dataloader rebuild. Single source of truth for dataloader rebuild logic."""
    rank = dist.get_rank() if dist.is_initialized() else 0

    config = getattr(context, 'config', None)
    if config is not None and not getattr(config, 'rebuild_data_iterators', True):
        return

    dataset_provider = getattr(context, 'dataset_provider', None)
    if dataset_provider is None:
        logger.debug(f"[Rank {rank}] No dataset_provider, skipping dataloader rebuild")
        return

    try:
        from .data.iterator_manager import DataIteratorManager

        torch.cuda.synchronize()
        manager = DataIteratorManager(context, dataset_provider=dataset_provider)
        train_iter, valid_iter, test_iter = manager.rebuild_iterators()
        context.update_data_iterators_after_rebuild(train_iter, valid_iter, test_iter)
        torch.cuda.synchronize()
    except Exception as e:
        logger.warning(f"[Rank {rank}] Dataloader rebuild failed: {e}")


def execute_ddp_update(context: "DynamicTopologyContext") -> None:
    """Execute DDP process group update, or replace with HeterogeneousDDP when snapshot is heterogeneous.
    After heterogeneous merge, standard DDP (single dp_group) cannot achieve correct gradient updates;
    we must use HeterogeneousDDP (per-bucket sync by owners_tuple).
    """
    rank = dist.get_rank() if dist.is_initialized() else 0

    from .rebuild.ddp_finalize import (
        update_ddp_process_groups,
        update_optimizer_process_groups,
        replace_ddp_with_heterogeneous_ddp,
    )
    from .runtime import RuntimeManager
    from megatron.core.distributed.heterogeneous_ddp import should_use_heterogeneous_ddp

    torch.cuda.synchronize()
    model = context.model
    if model is not None:
        snapshot = None
        try:
            rm = RuntimeManager.get_instance()
            if rm is not None and getattr(rm, "active_runtime", None) is not None:
                snapshot = rm.active_runtime.snapshot
        except Exception:
            snapshot = None
        if snapshot is not None and should_use_heterogeneous_ddp(snapshot) and getattr(snapshot, "het_plan", None):
            replaced = replace_ddp_with_heterogeneous_ddp(model, snapshot, context=context)
            if replaced:
                pass
            else:
                update_ddp_process_groups(model)
        else:
            update_ddp_process_groups(model)
    if context.optimizer is not None:
        update_optimizer_process_groups(context.optimizer)
    if model is not None:
        chunks = model if isinstance(model, list) else [model]
        for m in chunks:
            if getattr(m, "dp_group", None) is not None:
                break
        # Heterogeneous merge: singleton pipeline ranks (pp_size==1) must compute loss;
        # repair-rebuilt model may have been built with wrong post_process. Force first/last
        # on the actual module that runs forward (recursive in case of nested wrappers).
        if snapshot is not None and getattr(snapshot, "is_heterogeneous_pp", False):
            try:
                from megatron.core import parallel_state
                pp_size = parallel_state.get_pipeline_model_parallel_world_size()
                if pp_size == 1:

                    def _set_singleton_pp_flags(module):
                        if hasattr(module, "post_process"):
                            module.post_process = True
                        if hasattr(module, "pre_process"):
                            module.pre_process = True
                        for child in module.children():
                            _set_singleton_pp_flags(child)

                    for m in chunks:
                        _set_singleton_pp_flags(m)
                    # If model was built with post_process=False, it has no output_layer; forward
                    # will return hidden_states and loss_func will see shape mismatch. Rebuild required.
                    for m in chunks:
                        base = getattr(m, "module", m)
                        if getattr(base, "post_process", False) and not hasattr(base, "output_layer"):
                            logger.warning(
                                "[Rank %s] Singleton pipeline (pp_size=1) but model has no output_layer "
                                "(was built with post_process=False). Rebuild this rank with post_process=True "
                                "or forward will return hidden_states and cause loss shape mismatch.",
                                rank,
                            )
                            break
            except Exception as e:
                logger.warning("[Rank %s] Failed to fix singleton post_process: %s", rank, e)
    torch.cuda.synchronize()


def execute_final_sync(
    context: "DynamicTopologyContext",
    *,
    control_plane: Optional[Any] = None,
    hotswap: Optional[Any] = None,
    merge_sync_group: Optional[Any] = None,
) -> None:
    """Execute final synchronization. Single source of truth for final sync logic."""
    torch.cuda.synchronize()

    if control_plane is not None:
        control_plane.monitored_barrier("post_shrink_state_sync")
        control_plane.barrier("post_switch_ready")

    # Wait for all process group operations to complete.
    # Fault-tolerance merge path (merge_sync_group is set): skip here so all ranks reach the barrier.
    # These two steps are run in Stage2 (repair-only) instead; donors do not participate there.
    if hotswap is not None and merge_sync_group is None:
        hotswap.finalize_pending_cleanup()
        topo_mgr = getattr(context, 'topo_manager', None)
        if topo_mgr is not None:
            topo_mgr.wait_for_pending_operations(timeout=5.0)

    if control_plane is not None:
        control_plane.monitored_barrier("post_transition_pg_stabilization")

    if dist.is_initialized():
        barrier_group = merge_sync_group if merge_sync_group is not None else dist.group.WORLD
        dist.barrier(group=barrier_group)


def collect_rebuild_updates(context: "DynamicTopologyContext") -> dict:
    """Collect model/optimizer/scheduler/iterator updates from context.

    This helper is used by pre_train_step_hooks to return rebuilt objects
    to the training loop after a topology transition or fault recovery.

    Args:
        context: DynamicTopologyContext with rebuilt objects.

    Returns:
        Dict with keys 'model', 'optimizer', 'scheduler', 'train_data_iterator'
        for any that were rebuilt, empty dict if no rebuild occurred.
    """
    updates = {}
    if getattr(context, 'model_rebuilt', False):
        if context.model is not None:
            model = context.model
            updates["model"] = [model] if not isinstance(model, list) else model
        if context.optimizer is not None:
            updates["optimizer"] = context.optimizer
        if context.scheduler is not None:
            updates["scheduler"] = context.scheduler
    # Always expose train_data_iterator when set (e.g. after FT MERGE dataloader rebuild on repair ranks)
    if getattr(context, 'train_data_iterator', None) is not None:
        updates["train_data_iterator"] = context.train_data_iterator
    return updates
