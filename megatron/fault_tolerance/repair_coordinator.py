"""Repair coordinator for seamless failover.

After DEGRADE_ONLY completes, this module orchestrates a two-stage repair
window so that donors and non-participants can resume training as soon as
Stage-1 finishes; only repair group continues into Stage-2.

Two-stage flow:
  Stage-1 (donor transfer): all participants run P2P migration only (donors
      send, repair ranks recv into staging). No apply to model. Caller then
      writes ``donor_migration_done`` and releases donors/non-participants
      so they can resume training immediately.
  Stage-2 (repair rebuild): only repair ranks run execute_rebuild to
      apply staging to model/optimizer, then report repair_ready.

Key design points:
- Repair group = only ranks whose topology/parameter state must change.
- Migration PGs = donors + repair ranks, used for Stage-1 allgather/barrier/P2P.
- Non-participant ranks never enter migration collectives.
- Donor data is read from a frozen snapshot buffer taken at failover trigger time.
"""

import logging
import threading
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


class RepairCoordinator:
    """Orchestrates two-stage repair: Stage-1 transfer only, Stage-2 repair rebuild.

    Lifecycle::

        coord = RepairCoordinator(epoch, donor_ranks, repair_ranks)
        coord.create_repair_groups()       # collective on ALL ranks
        coord.run_stage1(...)               # P2P transfer on participants
        coord.destroy_repair_groups()
        # --- caller writes donor_migration_done; donors/non-participants resume ---
        coord.run_stage2(context=dt_ctx)  # repair group only: apply staging -> model
    """

    def __init__(
        self,
        epoch: int,
        donor_ranks: Optional[List[int]] = None,
        repair_ranks: Optional[List[int]] = None,
        ready_step: int = -1,
    ):
        self.epoch = epoch
        self.donor_ranks: Set[int] = set(donor_ranks or [])
        self.repair_ranks: Set[int] = set(repair_ranks or [])
        self.participant_ranks: Set[int] = self.donor_ranks | self.repair_ranks
        self.ready_step = ready_step
        # Repair group = ranks whose topology/param state must change
        self._repair_control_pg = None
        self._repair_training_pg = None
        # Migration PGs = donors + repair ranks, for Stage-1 allgather/barrier/P2P
        self._migration_control_pg = None
        self._migration_training_pg = None
        self._repair_done = threading.Event()
        self._migration_result: Any = None
        self._migration_service: Any = None
        self._repair_has_full_state: Optional[bool] = None
        self._repair_need_migration: List[Tuple[str, int, int]] = []

    def set_migration_prepared(
        self,
        migration_service: Any,
        repair_has_full_state: bool,
        repair_need_migration: List[Tuple[str, int, int]],
    ) -> None:
        """Set result of prepare-only (Type A: only Stage2; Type B: Stage1 P2P missing + Stage2)."""
        self._migration_service = migration_service
        self._repair_has_full_state = repair_has_full_state
        self._repair_need_migration = repair_need_migration or []

    # ------------------------------------------------------------------
    # Role queries
    # ------------------------------------------------------------------

    @property
    def is_donor(self) -> bool:
        """True if current rank is a send-only donor."""
        if not dist.is_initialized():
            return False
        return dist.get_rank() in self.donor_ranks

    @property
    def is_repair(self) -> bool:
        """True if current rank is in the repair group (needs state rebuild)."""
        if not dist.is_initialized():
            return False
        return dist.get_rank() in self.repair_ranks

    @property
    def repair_control_pg(self):
        """Repair group: Gloo PG over repair ranks only (state-changing ranks)."""
        return self._repair_control_pg

    @property
    def repair_training_pg(self):
        """Repair group: NCCL PG over repair ranks only (state-changing ranks)."""
        return self._repair_training_pg

    @property
    def migration_control_pg(self):
        """Migration PG: Gloo over donors+repair ranks, for Stage-1 collectives."""
        return self._migration_control_pg

    @property
    def migration_training_pg(self):
        """Migration PG: NCCL over donors+repair ranks, for Stage-1 transfer."""
        return self._migration_training_pg

    # ------------------------------------------------------------------
    # PG lifecycle
    # ------------------------------------------------------------------

    def create_repair_groups(self) -> None:
        """Create repair groups (repair ranks only) and migration groups (donors+repair ranks).

        Repair group = ranks whose topology/parameter state must change.
        Must be called on ALL ranks for consistent PG creation order.
        """
        repair_list = sorted(self.repair_ranks)
        participant_list = sorted(self.participant_ranks)

        if repair_list:
            self._repair_control_pg = dist.new_group(
                ranks=repair_list, backend="gloo"
            )
            self._repair_training_pg = dist.new_group(
                ranks=repair_list, backend="nccl"
            )
        if participant_list:
            self._migration_control_pg = dist.new_group(
                ranks=participant_list, backend="gloo"
            )
            self._migration_training_pg = dist.new_group(
                ranks=participant_list, backend="nccl"
            )

    def destroy_repair_groups(self) -> None:
        """Clean up repair and migration process groups."""
        def _destroy_pg(pg: Any, name: str) -> None:
            if pg is not None:
                try:
                    dist.destroy_process_group(pg)
                except Exception as e:
                    logger.warning("Failed to destroy %s: %s", name, e)

        _destroy_pg(self._repair_control_pg, "repair_control_pg")
        _destroy_pg(self._repair_training_pg, "repair_training_pg")
        _destroy_pg(self._migration_control_pg, "migration_control_pg")
        _destroy_pg(self._migration_training_pg, "migration_training_pg")
        self._repair_control_pg = None
        self._repair_training_pg = None
        self._migration_control_pg = None
        self._migration_training_pg = None

    # ------------------------------------------------------------------
    # Stage-1: donor -> repair import
    # ------------------------------------------------------------------

    def run_stage1(self, config: Any = None) -> Optional[Any]:
        """Stage-1: donor -> repair import phase."""
        if self._migration_service is None:
            raise RuntimeError("set_migration_prepared() must be called before run_stage1()")

        try:
            if config is None:
                from megatron.core.state_migration import MigrationConfig
                config = MigrationConfig()
            result = self._migration_service.run_phase1_import(config)
            self._migration_result = result
            return result
        except Exception as e:
            logger.error("[RepairCoordinator] Stage-1 failed: %s", e, exc_info=True)
            raise

    # ------------------------------------------------------------------
    # Stage-2: repair -> repair reshard + apply
    # ------------------------------------------------------------------

    def run_stage2(
        self,
        context: Any = None,
        config: Any = None,
        rebuild_runtime: Any = None,
    ) -> Optional[Any]:
        """Stage-2: run PHASE2_RESHARD then apply staging to model."""
        if not self.is_repair:
            return None
        if self._migration_service is None:
            raise RuntimeError("set_migration_prepared() must be called before run_stage2()")

        try:
            if config is None:
                from megatron.core.state_migration import MigrationConfig
                config = MigrationConfig()
            result = self._migration_service.run_phase2_reshard(config)
            self._migration_result = result
            if context is not None:
                from megatron.core.dynamic_topology.post_commit_steps import execute_rebuild
                context.set_migration_result(result)
                execute_rebuild(
                    context,
                    migration_result=result,
                    rebuild_runtime=rebuild_runtime,
                )
        finally:
            self._repair_done.set()
        return self._migration_result

    # ------------------------------------------------------------------
    # Legacy single-shot API (kept for backward compat)
    # ------------------------------------------------------------------

    def run_repair(self, context: Any = None) -> Optional[Any]:
        """Single-shot repair (stage-1 + stage-2). Requires set_migration_prepared() first."""
        self.run_stage1()
        return self.run_stage2(context=context)

    def wait_repair_done(self, timeout: float = 600.0) -> bool:
        """Block until repair completes or timeout."""
        return self._repair_done.wait(timeout=timeout)
