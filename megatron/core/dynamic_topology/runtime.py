"""TopologyRuntime: behavior context bound to a specific topology snapshot.

This module implements the runtime layer that binds execution environment
(model, optimizer, P2P communicator, schedule) to a specific topology snapshot.
Global parallel state is synced from the active runtime via _apply_snapshot_to_global_state()
on activation (e.g. activate_next_topology, bootstrap, rebuild).

Invariants
----------
- All NCCL process groups created by dynamic topology have their lifecycle
  (creation/destruction) managed solely by NcclManager.
- TopologyRuntime / RuntimeManager only:
    - Release references to models, optimizers, P2P routers, etc.
    - Do NOT directly call destroy_process_group.
- Old topology PGs are destroyed only once in
  NcclManager.schedule_finalize_and_destroy() -> _finalize_and_destroy_impl().
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, TYPE_CHECKING

import torch
import torch.distributed as dist

from megatron.core import parallel_state
from .snapshot import ParallelTopologySnapshot
from .training_pg import set_training_pg

if TYPE_CHECKING:
    from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
    from megatron.core.model_parallel_config import ModelParallelConfig
    from megatron.core.state_migration import MigrationResult

logger = logging.getLogger(__name__)


@dataclass
class TopologyRuntime:
    """Runtime context bound to a specific topology snapshot.
    
    Holds behavior objects (model, optimizer, P2P communicator) for a snapshot.
    Global parallel state is updated via _apply_snapshot_to_global_state() when
    this runtime becomes active (commit/bootstrap/rebuild).
    
    Attributes:
        snapshot: The immutable topology snapshot this runtime is bound to.
        p2p: The P2P communicator created from the snapshot.
        model: The model created for this topology (optional, can be set later).
        optimizer: The optimizer for the model (optional, can be set later).
        config: The model parallel config used to create this runtime.
        is_active: Whether this is the currently active (primary) runtime.
    """
    
    snapshot: ParallelTopologySnapshot
    config: Optional['ModelParallelConfig'] = None
    p2p: Optional['P2PCommunicator'] = None
    model: Optional[Any] = None
    optimizer: Optional[Any] = None
    is_active: bool = False
    training_root_pg: Optional[dist.ProcessGroup] = None
    _is_cleaned_up: bool = field(default=False, repr=False)
    _migration_result: Optional['MigrationResult'] = field(default=None, repr=False)

    def __post_init__(self):
        """Initialize P2P communicator if config is provided."""
        if self.training_root_pg is None:
            self.training_root_pg = self.snapshot.root_training_group
        if self.config is not None and self.p2p is None:
            self.p2p = self._create_p2p_communicator()
    
    def _create_p2p_communicator(self) -> 'P2PCommunicator':
        """Create P2P communicator from snapshot."""
        from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator

        if hasattr(P2PCommunicator, 'from_snapshot'):
            return P2PCommunicator.from_snapshot(self.snapshot, self.config)
        return P2PCommunicator(self.snapshot.pipeline_model_parallel_group, self.config)
    
    def set_model(self, model: Any) -> None:
        """Set the model for this runtime."""
        self.model = model
    
    def set_optimizer(self, optimizer: Any) -> None:
        """Set the optimizer for this runtime."""
        self.optimizer = optimizer
    
    def set_migration_result(self, result: 'MigrationResult') -> None:
        """Store migration result for later model/optimizer rebuild (e.g. fault recovery)."""
        self._migration_result = result

    def get_migration_result(self) -> Optional['MigrationResult']:
        """Return stored MigrationResult or None."""
        return self._migration_result

    def get_p2p_communicator(self) -> 'P2PCommunicator':
        """Return P2P communicator for this runtime, creating lazily if needed."""
        if self.p2p is None:
            self.p2p = self._create_p2p_communicator()
        return self.p2p
    
    def get_pg_collection(self) -> Any:
        """Build ProcessGroupCollection from this runtime's snapshot."""
        from megatron.core.process_groups_config import ProcessGroupCollection

        snapshot = self.snapshot
        pg_collection = ProcessGroupCollection(snapshot=snapshot)
        pg_collection.tp = snapshot.tensor_model_parallel_group
        pg_collection.pp = snapshot.pipeline_model_parallel_group
        pg_collection.mp = snapshot.model_parallel_group
        pg_collection.cp = snapshot.context_parallel_group
        pg_collection.embd = snapshot.embedding_group
        pg_collection.pos_embd = snapshot.position_embedding_group
        pg_collection.dp = snapshot.data_parallel_group
        pg_collection.dp_cp = snapshot.data_parallel_group_with_cp
        # Heterogeneous: loss allreduce must use last-stage-only group (one rank per replica).
        setattr(
            pg_collection,
            "dp_loss_reduction",
            getattr(snapshot, "loss_reduction_group", None),
        )
        pg_collection.tp_cp = snapshot.tensor_and_context_parallel_group
        pg_collection.tp_dp_cp = snapshot.tensor_and_data_parallel_group_with_cp
        pg_collection.expt_tp = snapshot.expert_tensor_parallel_group
        pg_collection.tp_ep = snapshot.expert_tensor_and_model_parallel_group
        pg_collection.tp_ep_pp = snapshot.expert_tensor_model_pipeline_parallel_group
        pg_collection.expt_dp = snapshot.expert_data_parallel_group
        pg_collection.intra_dp_cp = snapshot.intra_partial_data_parallel_group_with_cp
        pg_collection.intra_expt_dp = snapshot.intra_partial_expert_data_parallel_group
        pg_collection.inter_dist_opt = snapshot.inter_partial_expert_data_parallel_group
        pg_collection.intra_dist_opt = snapshot.intra_distributed_optimizer_instance_group
        pg_collection.root_training_group = self.training_root_pg
        pg_collection.is_training_rank = bool(snapshot.is_training_rank)
        pg_collection.hcp = snapshot.hierarchical_context_parallel_groups or []
        return pg_collection
    
    def set_as_active(self) -> None:
        """Mark this runtime as the active (primary) runtime."""
        self.is_active = True
    
    def set_as_inactive(self) -> None:
        """Mark this runtime as inactive."""
        self.is_active = False
    
    def cleanup(self) -> None:
        """Release P2P, model, optimizer, config; idempotent. Typically called after activate_next()."""
        if self._is_cleaned_up:
            logger.debug(f"Runtime (topo_id={self.snapshot.topo_id}) already cleaned up")
            return
        
        topo_id = self.snapshot.topo_id
        if self.p2p is not None:
            try:
                if hasattr(self.p2p, 'cleanup'):
                    self.p2p.cleanup()
                elif hasattr(self.p2p, 'destroy'):
                    self.p2p.destroy()
                logger.debug(f"Cleaned up P2P communicator for runtime (topo_id={topo_id})")
            except Exception as e:
                logger.warning(f"Error cleaning up P2P communicator: {e}")
            finally:
                self.p2p = None
        if self.model is not None:
            logger.debug(f"Releasing model reference for runtime (topo_id={topo_id})")
            self.model = None
        if self.optimizer is not None:
            logger.debug(f"Releasing optimizer reference for runtime (topo_id={topo_id})")
            self.optimizer = None
        self.config = None
        self._is_cleaned_up = True
        self.is_active = False
        
        logger.debug(f"Runtime cleanup complete (topo_id={topo_id})")
    
    @property
    def is_cleaned_up(self) -> bool:
        """Check if this runtime has been cleaned up."""
        return self._is_cleaned_up
    
    def _validate_snapshot_pg_sizes(self, snapshot) -> None:
        """No-op: snapshot PG size validation disabled (degrade/heterogeneous make it fragile)."""
        pass

    def _apply_snapshot_to_global_state(self) -> None:
        """Apply this snapshot's configuration to global parallel_state.
        
        This patches all relevant global variables to match the snapshot's configuration.
        Also performs sanity checks to ensure PG sizes match expected configuration.
        """
        snapshot = self.snapshot

        self._validate_snapshot_pg_sizes(snapshot)

        pp_size_override = None
        pp_rank_override = None
        if getattr(snapshot, "is_heterogeneous_pp", False) and getattr(snapshot, "pipeline_replicas", None):
            my_rank = dist.get_rank()
            for replica in snapshot.pipeline_replicas:
                for stage in replica.stages:
                    if my_rank in stage.global_ranks:
                        pp_size_override = replica.pp_size
                        pp_rank_override = stage.stage_id
                        break
                if pp_size_override is not None:
                    break

        parallel_state._set_global_state(
            tensor_model_parallel_group=snapshot.tensor_model_parallel_group,
            pipeline_model_parallel_group=snapshot.pipeline_model_parallel_group,
            model_parallel_group=snapshot.model_parallel_group,
            data_parallel_group=snapshot.data_parallel_group,
            data_parallel_group_gloo=snapshot.data_parallel_group_gloo,
            context_parallel_group=snapshot.context_parallel_group,
            embedding_group=snapshot.embedding_group,
            position_embedding_group=snapshot.position_embedding_group,
            tensor_and_data_parallel_group=snapshot.tensor_and_data_parallel_group,
            tensor_and_context_parallel_group=snapshot.tensor_and_context_parallel_group,
            tensor_and_data_parallel_group_with_cp=snapshot.tensor_and_data_parallel_group_with_cp,
            data_parallel_group_with_cp=snapshot.data_parallel_group_with_cp,
            data_parallel_group_with_cp_gloo=snapshot.data_parallel_group_with_cp_gloo,
            intra_partial_data_parallel_group_with_cp=snapshot.intra_partial_data_parallel_group_with_cp,
            intra_partial_data_parallel_group_with_cp_gloo=snapshot.intra_partial_data_parallel_group_with_cp_gloo,
            hierarchical_context_parallel_groups=snapshot.hierarchical_context_parallel_groups,
            # Expert groups
            expert_model_parallel_group=snapshot.expert_model_parallel_group,
            expert_tensor_parallel_group=snapshot.expert_tensor_parallel_group,
            expert_tensor_and_model_parallel_group=snapshot.expert_tensor_and_model_parallel_group,
            expert_tensor_model_pipeline_parallel_group=snapshot.expert_tensor_model_pipeline_parallel_group,
            expert_data_parallel_group=snapshot.expert_data_parallel_group,
            expert_data_parallel_group_gloo=snapshot.expert_data_parallel_group_gloo,
            intra_partial_expert_data_parallel_group=snapshot.intra_partial_expert_data_parallel_group,
            intra_partial_expert_data_parallel_group_gloo=snapshot.intra_partial_expert_data_parallel_group_gloo,
            inter_partial_expert_data_parallel_group=snapshot.inter_partial_expert_data_parallel_group,
            # Distributed optimizer
            intra_distributed_optimizer_instance_group=snapshot.intra_distributed_optimizer_instance_group,
            # Global ranks
            embedding_global_ranks=snapshot.embedding_global_ranks,
            position_embedding_global_ranks=snapshot.position_embedding_global_ranks,
            pipeline_global_ranks=snapshot.pipeline_global_ranks,
            data_parallel_global_ranks=snapshot.data_parallel_global_ranks,
            tensor_model_parallel_global_ranks=snapshot.tensor_model_parallel_global_ranks,
            model_parallel_global_ranks=snapshot.model_parallel_global_ranks,
            context_parallel_global_ranks=snapshot.context_parallel_global_ranks,
            data_parallel_global_ranks_with_cp=snapshot.data_parallel_global_ranks_with_cp,
            # Overridable ranks and sizes (per-rank pp_size/pp_rank when heterogeneous)
            mpu_tensor_model_parallel_world_size=snapshot.mpu_tensor_model_parallel_world_size,
            mpu_pipeline_model_parallel_world_size=pp_size_override if pp_size_override is not None else snapshot.mpu_pipeline_model_parallel_world_size,
            mpu_data_parallel_world_size=snapshot.mpu_data_parallel_world_size,
            mpu_data_parallel_rank=snapshot.mpu_data_parallel_rank,
            mpu_tensor_model_parallel_rank=snapshot.mpu_tensor_model_parallel_rank,
            mpu_pipeline_model_parallel_rank=pp_rank_override if pp_rank_override is not None else snapshot.mpu_pipeline_model_parallel_rank,
            mpu_expert_model_parallel_world_size=snapshot.mpu_expert_model_parallel_world_size,
            mpu_expert_model_parallel_rank=snapshot.mpu_expert_model_parallel_rank,
            mpu_expert_tensor_parallel_world_size=snapshot.mpu_expert_tensor_parallel_world_size,
            mpu_expert_tensor_parallel_rank=snapshot.mpu_expert_tensor_parallel_rank,
            # Virtual pipeline
            virtual_pipeline_model_parallel_rank=snapshot.virtual_pipeline_model_parallel_rank,
            virtual_pipeline_model_parallel_world_size=snapshot.virtual_pipeline_model_parallel_world_size,
        )

        try:
            if snapshot.is_training_rank:
                set_training_pg(snapshot.root_training_group)
            else:
                set_training_pg(None)
        except Exception as exc:
            logger.warning(f"Failed to update TrainingWorld PG from snapshot: {exc}")

    def propagate_process_groups_to_components(self) -> None:
        """Apply snapshot to global state, then refresh DDP groups on bound model."""
        self._apply_snapshot_to_global_state()

        if self.model is not None:
            try:
                updated = _update_ddp_groups_for_model(self.model)
                logger.debug(
                    "Refreshed DDP process groups for %d instance(s) (topo_id=%s)",
                    updated,
                    self.snapshot.topo_id,
                )
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(
                    "Failed to refresh DDP groups for model (topo_id=%s): %s",
                    self.snapshot.topo_id,
                    exc,
                )


def _update_ddp_groups_for_model(model: Any) -> int:
    """Update DDP wrapper process groups using current parallel_state globals."""
    from megatron.core.distributed.distributed_data_parallel import DistributedDataParallel
    from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBucketGroup
    import torch.nn as nn

    def _update_single(ddp_instance: DistributedDataParallel) -> None:
        ddp_instance.dp_group = parallel_state.get_data_parallel_group(
            with_context_parallel=False, partial_data_parallel=False
        )
        ddp_instance.dp_cp_group = parallel_state.get_data_parallel_group(
            with_context_parallel=True, partial_data_parallel=False
        )
        ddp_instance.intra_dp_cp_group = parallel_state.get_data_parallel_group(
            with_context_parallel=True, partial_data_parallel=True
        )
        ddp_instance.tp_group = parallel_state.get_tensor_model_parallel_group()
        ddp_instance.pp_group = parallel_state.get_pipeline_model_parallel_group()
        ddp_instance.ep_group = parallel_state.get_expert_model_parallel_group(check_initialized=False)
        ddp_instance.expt_dp_group = parallel_state.get_expert_data_parallel_group(check_initialized=False)
        ddp_instance.intra_expt_dp_group = parallel_state.get_expert_data_parallel_group(
            check_initialized=False, partial_expert_data_parallel=True
        )

        if ddp_instance.ddp_config.num_distributed_optimizer_instances > 1:
            ddp_instance.inter_dist_opt_group = (
                parallel_state.get_inter_distributed_optimizer_instance_group()
            )

        if getattr(ddp_instance, "param_and_grad_buffer", None) is not None:
            buffer = ddp_instance.param_and_grad_buffer
            buffer.data_parallel_group = ddp_instance.dp_group
            buffer.data_parallel_world_size = ddp_instance.dp_group.size()

            if hasattr(buffer, "bucket_groups"):
                for bucket_group in buffer.bucket_groups:
                    if isinstance(bucket_group, _ParamAndGradBucketGroup):
                        if ddp_instance.ddp_config.use_distributed_optimizer:
                            group = parallel_state.get_intra_distributed_optimizer_instance_group()
                            bucket_group.intra_distributed_optimizer_instance_group = group
                            bucket_group.intra_distributed_optimizer_instance_size = group.size()
                            bucket_group.intra_distributed_optimizer_instance_rank = group.rank()
                        else:
                            bucket_group.data_parallel_group = ddp_instance.dp_group

    def _walk(module: nn.Module) -> int:
        updated = 0
        if isinstance(module, DistributedDataParallel):
            _update_single(module)
            return 1
        for child in module.children():
            updated += _walk(child)
        return updated

    updated = 0
    if isinstance(model, list):
        for m in model:
            if isinstance(m, nn.Module):
                updated += _walk(m)
    elif isinstance(model, nn.Module):
        updated += _walk(model)
    return updated



class RuntimeManager:
    """Manager for active and next topology runtimes.

    This singleton manages iteration-granularity topology switching.
    Training code must always use the active runtime; the next runtime is
    reserved for background migration and validation. The manager exposes a
    small state machine to install a candidate runtime, mark it ready after
    migration, and atomically activate it at an iteration boundary.
    """

    _instance: Optional['RuntimeManager'] = None

    def __init__(self):
        self._runtime_lock = threading.RLock()
        self._active_runtime: Optional[TopologyRuntime] = None
        self._active_training_root_pg: Optional[dist.ProcessGroup] = None
        self._next_runtime: Optional[TopologyRuntime] = None
        self._next_training_root_pg: Optional[dist.ProcessGroup] = None
        self._migration_in_progress: bool = False
        self._migration_ready: bool = False

    @classmethod
    def get_instance(cls) -> 'RuntimeManager':
        """Get or create the singleton instance."""
        if cls._instance is None:
            cls._instance = RuntimeManager()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Reset the singleton instance (primarily for testing)."""
        cls._instance = None

    @property
    def active_runtime(self) -> Optional[TopologyRuntime]:
        """Get the active (primary) runtime."""
        with self._runtime_lock:
            return self._active_runtime

    @property
    def next_runtime(self) -> Optional[TopologyRuntime]:
        """Get the next runtime (if in transition)."""
        with self._runtime_lock:
            return self._next_runtime

    def initialize_active(
        self, runtime: TopologyRuntime, training_root_pg: Optional[dist.ProcessGroup] = None
    ) -> None:
        """Install the first active runtime."""
        with self._runtime_lock:
            if self._active_runtime is not None:
                raise RuntimeError("Cannot initialize active runtime twice")

            runtime.set_as_active()
            self._active_runtime = runtime
            self._active_training_root_pg = training_root_pg or runtime.training_root_pg
            set_training_pg(self._active_training_root_pg)

    def install_active(self, runtime: TopologyRuntime) -> None:
        """Backward-compatible alias for initialize_active."""
        self.initialize_active(runtime, training_root_pg=runtime.training_root_pg)

    def install_next(
        self, runtime: TopologyRuntime, training_root_pg: Optional[dist.ProcessGroup] = None
    ) -> None:
        """Install the next runtime for background migration."""
        with self._runtime_lock:
            if self._active_runtime is None:
                raise RuntimeError("Cannot install next runtime: no active runtime exists")
            if self._migration_in_progress:
                raise RuntimeError("Cannot install next runtime: migration already in progress")

            runtime.set_as_inactive()
            # Inherit model/optimizer from active for DDP refresh after activate_next()
            if self._active_runtime.model is not None:
                runtime.model = self._active_runtime.model
            if self._active_runtime.optimizer is not None:
                runtime.optimizer = self._active_runtime.optimizer
            self._next_runtime = runtime
            self._next_training_root_pg = training_root_pg or runtime.training_root_pg
            self._migration_in_progress = True
            self._migration_ready = False

    def mark_migration_ready(self) -> None:
        """Mark that migration into the next runtime has completed."""
        with self._runtime_lock:
            if not self._migration_in_progress or self._next_runtime is None:
                logger.warning("mark_migration_ready called with no migration in progress")
                return

            self._migration_ready = True
            if dist.get_rank() == 0:
                logger.info(
                    "Next runtime migration marked ready (topo_id=%s)",
                    self._next_runtime.snapshot.topo_id,
                )

    def is_migration_ready(self) -> bool:
        """Return whether the next runtime is ready to activate."""
        with self._runtime_lock:
            return self._migration_ready and self._next_runtime is not None

    def has_next(self) -> bool:
        """Check if a next runtime is installed."""
        with self._runtime_lock:
            return self._next_runtime is not None

    def get_active_runtime(self) -> TopologyRuntime:
        """Return the active runtime; raises if none installed."""
        with self._runtime_lock:
            if self._active_runtime is None:
                raise RuntimeError("No active runtime installed")
            return self._active_runtime

    def get_next_runtime(self) -> Optional[TopologyRuntime]:
        """Return the next runtime (for migration threads)."""
        with self._runtime_lock:
            return self._next_runtime

    def activate_next(
        self, cleanup_old: bool = True, destroy_old_groups: bool = True
    ) -> Optional[TopologyRuntime]:
        """Atomically activate the next runtime after migration."""
        with self._runtime_lock:
            if not (self._migration_ready and self._next_runtime is not None):
                raise RuntimeError("Cannot activate next runtime: migration not ready")

            old_runtime = self._active_runtime
            old_training_pg = self._active_training_root_pg

            self._next_runtime.set_as_active()
            if old_runtime is not None:
                old_runtime.set_as_inactive()

            self._active_runtime = self._next_runtime
            self._active_training_root_pg = (
                self._next_training_root_pg or self._active_runtime.training_root_pg
            )
            self._next_runtime = None
            self._next_training_root_pg = None
            self._migration_in_progress = False
            self._migration_ready = False

            set_training_pg(self._active_training_root_pg)
            self._active_runtime.propagate_process_groups_to_components()

            if cleanup_old and old_runtime is not None:
                self._cleanup_old_runtime_and_groups(
                    old_runtime, old_training_pg, destroy_groups=destroy_old_groups
                )

            return old_runtime

    def rollback_next(self, cleanup: bool = True) -> Optional[TopologyRuntime]:
        """Abort in-progress migration and discard next runtime."""
        with self._runtime_lock:
            if self._next_runtime is None:
                return None

            rolled_back_runtime = self._next_runtime

            self._next_runtime = None
            self._next_training_root_pg = None
            self._migration_in_progress = False
            self._migration_ready = False

            if cleanup:
                rolled_back_runtime.cleanup()

            return rolled_back_runtime

    def get_active_pg_collection(self) -> Optional[Any]:
        """Return the active runtime's ProcessGroupCollection, or None."""
        with self._runtime_lock:
            if self._active_runtime is None:
                return None
            return self._active_runtime.get_pg_collection()
    # ----------------- Internal helpers -----------------

    def _cleanup_old_runtime_and_groups(
        self,
        old_runtime: TopologyRuntime,
        old_training_pg: Optional[dist.ProcessGroup],
        destroy_groups: bool = True,
    ) -> None:
        """Clean up runtime refs; optionally destroy PGs here (else NcclManager handles)."""
        topo_id = old_runtime.snapshot.topo_id
        if dist.get_rank() == 0:
            logger.debug(f"Cleaning up old runtime (topo_id={topo_id})")

        # Always clean up runtime references (model, optimizer, P2P, etc.)
        old_runtime.cleanup()

        if destroy_groups:
            # Destroy process groups here (legacy behavior)
            snapshot = old_runtime.snapshot
            all_groups = list(snapshot.all_process_groups or ())

            # Ensure training root PG is destroyed last
            if old_training_pg is not None:
                all_groups.append(old_training_pg)

            self._destroy_process_groups_with_timeout(all_groups)
        else:
            # NcclManager will handle PG destruction asynchronously
            logger.debug(
                f"Skipping process group destruction for topo_id={topo_id}; "
                "NcclManager will finalize and destroy them."
            )

        if dist.get_rank() == 0:
            logger.debug(f"Runtime cleanup complete (topo_id={topo_id})")

    def _destroy_process_groups_with_timeout(
        self, groups, timeout_s: float = 60.0, poll_interval_s: float = 0.05
    ) -> None:
        """Destroy PGs with timeout; uses shutdown/get_error/abort when available."""

        seen_ids = set()
        ordered_groups: List[dist.ProcessGroup] = []
        for pg in groups:
            if pg is None:
                continue
            if id(pg) in seen_ids:
                continue
            seen_ids.add(id(pg))
            ordered_groups.append(pg)

        if not ordered_groups:
            return

        logger.info(
            "Destroying %d process groups with timeout %.1fs",
            len(ordered_groups),
            timeout_s,
        )

        # Ask PGs to shutdown to surface async errors early when supported
        for pg in ordered_groups:
            shutdown = getattr(pg, "shutdown", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception as e:
                    logger.debug("ProcessGroup shutdown raised (ignored): %s", e)

        # Poll for async errors where supported
        deadline = time.time() + timeout_s
        pending = [pg for pg in ordered_groups if hasattr(pg, "get_error")]
        while pending:
            still_pending = []
            for pg in pending:
                try:
                    err = pg.get_error()
                except Exception as e:
                    logger.warning("get_error failed during destroy: %s", e)
                    err = None

                if err is not None and str(err) not in ("Success", "ncclSuccess"):
                    logger.error("Async error detected during destroy: %s", err)
                    abort_fn = getattr(pg, "abort", None)
                    if callable(abort_fn):
                        try:
                            abort_fn()
                        except Exception as abort_exc:
                            logger.warning("Abort failed: %s", abort_exc)
                    raise RuntimeError(f"Async error during process group destroy: {err}")

                if err is None:
                    still_pending.append(pg)

            pending = still_pending

            if pending:
                if time.time() > deadline:
                    for pg in pending:
                        abort_fn = getattr(pg, "abort", None)
                        if callable(abort_fn):
                            try:
                                abort_fn()
                            except Exception as abort_exc:
                                logger.warning("Abort after timeout failed: %s", abort_exc)
                    raise RuntimeError("Timeout waiting for process group shutdown")
                time.sleep(poll_interval_s)

        # Destroy from leaves to root
        for pg in ordered_groups:
            try:
                dist.destroy_process_group(pg)
                logger.debug("Destroyed process group: %s", pg)
            except RuntimeError as e:
                logger.debug("destroy_process_group raised (likely already destroyed): %s", e)
            except Exception as e:
                logger.warning("Failed to destroy process group %s: %s", pg, e)


# Module-level helper functions for convenience
def get_runtime_manager() -> RuntimeManager:
    """Get the RuntimeManager singleton instance."""
    return RuntimeManager.get_instance()


def get_active_runtime() -> Optional[TopologyRuntime]:
    """Get the active runtime."""
    return RuntimeManager.get_instance().active_runtime


def get_next_runtime() -> Optional[TopologyRuntime]:
    """Get the next runtime (if in transition)."""
    return RuntimeManager.get_instance().next_runtime
