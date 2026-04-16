"""Hot-swap protocol for dynamic topology changes.

Fault-tolerance path uses _prepare_fault_recovery_only (migration prep) and
finalize_pending_cleanup (deferred topology cleanup). Prepare/Commit are done
by trainer_wrapper (_prepare_* + _commit_degraded_topology).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import torch

from .snapshot import ParallelTopologySnapshot
from .control_plane import ControlPlane
from .nccl_manager import NcclTopologyManager

logger = logging.getLogger(__name__)


class NcclHotSwapProtocol:
    """Hot-swap protocol for FT: fault-recovery migration prep and deferred cleanup."""

    def __init__(self, control: ControlPlane, topo_mgr: NcclTopologyManager):
        self._control = control
        self._topo_mgr = topo_mgr
        self._pending_cleanup_snapshot: Optional[ParallelTopologySnapshot] = None

    def finalize_pending_cleanup(self) -> None:
        """Finalize and destroy the last deactivated topology, if any."""

        if self._pending_cleanup_snapshot is None:
            return

        err = ""
        try:
            self._topo_mgr.schedule_finalize_and_destroy(self._pending_cleanup_snapshot)
        except Exception as e:  # noqa: BLE001 - propagate with collective agreement
            err = repr(e)
            logger.error(f"Deferred finalize failed: {err}")
        finally:
            self._pending_cleanup_snapshot = None

        ok_local = err == ""
        ok_global = self._control.all_reduce_min_bool(ok_local, tag="deferred_cleanup_ok")
        if not ok_global:
            errors = self._control.all_gather_object(err, tag="deferred_cleanup_errors")
            raise RuntimeError(f"Deferred cleanup failed across ranks: {errors}")

    def _prepare_fault_recovery_only(
        self,
        dead_ranks: Tuple[int, ...],
        new_world_size: int,
        old_snapshot_metadata: Dict[str, Any],
        model: Any,
        optimizer: Any,
        num_layers: int,
        next_snapshot: ParallelTopologySnapshot,
        *,
        donor_policy: str = "load_balanced",
        migration_control_pg=None,
        migration_training_pg=None,
        repair_training_pg=None,
        repair_ranks: Optional[Iterable[int]] = None,
        rank_map: Dict[int, int] | None = None,
        current_rank: int | None = None,
    ) -> Tuple[Any, bool, List[Tuple[str, int, int]]]:
        """Prepare migration only (no run_blocking). Returns (migration_service, repair_has_full_state, repair_need_migration)."""
        from megatron.core.state_migration import StateMigrationService
        from megatron.core.state_migration.layer_mapping import iter_layer_params_from_mapping
        from megatron.core.state_migration.topology import (
            build_layer_ownership_from_stage_mapping,
            filter_layer_ownership_to_survivors,
            MinimalTopologySnapshot,
            build_layer_ownership,
        )

        old_stage_to_ranks = old_snapshot_metadata['stage_to_ranks']
        old_world_size = old_snapshot_metadata['old_world_size']
        stage_layer_ranges = old_snapshot_metadata.get('stage_layer_ranges')
        dp_world_size = old_snapshot_metadata.get('dp_world_size')
        dead_set = set(dead_ranks)
        alive_ranks = set(range(old_world_size)) - dead_set
        if not rank_map:
            raise ValueError("rank_map is required for strict single-source mapping")
        old_to_new = {
            int(old_r): int(new_r)
            for old_r, new_r in rank_map.items()
            if int(old_r) in alive_ranks
        }
        missing = alive_ranks - set(old_to_new.keys())
        if missing:
            raise ValueError(
                f"Manager rank_map missing alive ranks for recovery mapping: {sorted(missing)}"
            )

        old_ownership_full = build_layer_ownership_from_stage_mapping(
            stage_to_ranks=old_stage_to_ranks,
            num_layers=num_layers,
            stage_layer_ranges=stage_layer_ranges,
        )
        old_ownership_survivors = filter_layer_ownership_to_survivors(
            ownership=old_ownership_full,
            alive_ranks=alive_ranks,
            old_to_new=old_to_new,
        )
        # Planner V2 handles donor selection internally via deterministic load-balancing.
        # Keep old_ownership_survivors as-is; do not rewrite ownership via donor policy here.

        ctx_old = MinimalTopologySnapshot.from_ownership(
            ownership=old_ownership_survivors,
            dp_world_size=dp_world_size,
        )
        new_ownership = build_layer_ownership(next_snapshot, num_layers)

        # Use topology-based layer offset so each rank iterates only its stage's layers (Type B donor yields stage-1 params).
        if current_rank is None:
            raise ValueError("current_rank is required for strict single-source mapping")
        my_rank = int(current_rank)
        my_stage = old_ownership_survivors.rank_to_stage.get(my_rank, 0)
        layer_offset = 0
        if stage_layer_ranges and my_stage in stage_layer_ranges:
            layer_offset = stage_layer_ranges[my_stage][0]
        layer_param_iter = iter_layer_params_from_mapping(model, layer_offset=layer_offset)

        control_plane_for_service = self._control
        if migration_control_pg is not None:
            class _ControlPgAdapter:
                def __init__(self, pg):
                    self._pg = pg
                def barrier(self, tag=""):
                    import torch.distributed as _dist
                    _dist.barrier(group=self._pg)
            control_plane_for_service = _ControlPgAdapter(migration_control_pg)

        migration_service = StateMigrationService(
            model=model,
            dist_opt=optimizer,
            control_plane=control_plane_for_service,
            logger=logger,
            migration_control_pg=migration_control_pg,
            migration_training_pg=migration_training_pg,
            repair_training_pg=repair_training_pg,
        )
        if repair_ranks is None:
            raise ValueError("_prepare_fault_recovery_only requires repair_ranks")
        donor_ranks = sorted(set(range(new_world_size)) - set(repair_ranks))
        migration_service.prepare_fault_recovery_plan(
            ctx_old=ctx_old,
            ctx_new=next_snapshot,
            num_layers=num_layers,
            donor_ranks=donor_ranks,
            repair_ranks=repair_ranks,
            old_ownership=old_ownership_survivors,
            new_ownership=new_ownership,
            layer_param_iter=layer_param_iter,
            current_rank=my_rank,
        )
        full_state = migration_service.repair_has_full_state
        need_migration = (migration_service._repair_need_migration or []) if full_state is not None else []
        return migration_service, full_state is True, need_migration
