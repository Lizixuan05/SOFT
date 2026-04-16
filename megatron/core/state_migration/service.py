"""High-level service orchestrating planning and execution."""

from __future__ import annotations

import logging
import os
import time
from collections import Counter
from typing import Any, Dict, Iterable, Optional, Set, Tuple, TYPE_CHECKING

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from megatron.core.dynamic_topology import ParallelTopologySnapshot, ControlPlane

from .executor import StateMigrationExecutor
from .planner import StateMigrationPlanner
from .types import (
    MigrationConfig,
    MigrationPhase,
    MigrationResult,
    MigrationStatus,
    ParamMeta,
    parse_global_fqn,
)

logger = logging.getLogger(__name__)


class _GlooControlPlaneAdapter:
    """Adapter for ControlPlane to provide barrier for StateMigrationService."""

    def __init__(self, control_plane: "ControlPlane"):
        self._cp = control_plane

    def barrier(self, tag: str = "") -> None:
        """Synchronize all ranks at a barrier."""
        self._cp.barrier(tag=tag)


class StateMigrationService:
    def __init__(
        self, 
        model, 
        dist_opt=None, 
        control_plane: Optional["ControlPlane"] = None, 
        logger: logging.Logger | None = None,
        migration_control_pg=None,
        migration_training_pg=None,
        repair_training_pg=None,
    ):
        """Initialize fault migration service."""
        self._logger = logger or logging.getLogger(__name__)
        self._planner = StateMigrationPlanner(model, dist_opt, logger=self._logger)
        self._dist_opt = dist_opt
        self._migration_control_pg = migration_control_pg
        self._migration_training_pg = migration_training_pg
        self._repair_training_pg = repair_training_pg

        if control_plane is None:
            try:
                from megatron.core.dynamic_topology import get_control_plane
                control_plane = get_control_plane()
                self._logger.debug("Using default control plane for state migration")
            except RuntimeError:
                self._logger.warning(
                    "No control plane available for state migration. "
                    "Plan consistency checks will be limited."
                )
                control_plane = None

        self._control = _GlooControlPlaneAdapter(control_plane) if control_plane is not None else None
        self._status = MigrationStatus.IDLE
        self._plan = None
        self._executor = None
        self._param_availability: Dict[str, Dict[int, tuple]] = {}
        self._repair_has_full_state: Optional[bool] = None
        self._repair_need_migration: Optional[list] = None
        self._repair_need_migration_units: Optional[list] = None
        self._repair_ranks: Optional[Set[int]] = None
        self._donor_ranks: Optional[Set[int]] = None

    @property
    def status(self) -> MigrationStatus:
        return self._status

    def _gather_param_availability(self) -> Dict[str, Dict[int, tuple]]:
        """Allgather param metadata; returns {fqn: {rank: (numel, shape, dtype_str)}} for planner fallback."""
        from .state_registry import build_state_registry
        from .layer_mapping import unwrap_model_for_migration

        model = self._planner._model
        base = unwrap_model_for_migration(model) if model is not None else None
        registry = build_state_registry(base, self._dist_opt)
        local_meta = registry.all_metadata()  # {fqn: (numel, shape, dtype_str)}

        ctrl_pg = self._migration_control_pg
        if ctrl_pg is None:
            ctrl_pg = getattr(self._control, "_cp", None)
            ctrl_pg = getattr(ctrl_pg, "_pg", None) if ctrl_pg else None
        if ctrl_pg is None or not dist.is_initialized():
            return {}

        ws = dist.get_world_size(group=ctrl_pg)
        gathered: list = [None] * ws
        dist.all_gather_object(gathered, local_meta, group=ctrl_pg)

        # Map PG-local rank back to global rank
        pg_to_global = {}
        for g in range(dist.get_world_size()):
            try:
                pg_to_global[dist.get_group_rank(ctrl_pg, g)] = g
            except RuntimeError:
                pass

        availability: Dict[str, Dict[int, tuple]] = {}
        for pg_rank, meta in enumerate(gathered):
            g_rank = pg_to_global.get(pg_rank, pg_rank)
            if meta:
                for fqn, info in meta.items():
                    availability.setdefault(fqn, {})[g_rank] = info
        return availability

    def prepare_fault_recovery_plan(
        self,
        ctx_old: "ParallelTopologySnapshot",
        ctx_new: "ParallelTopologySnapshot",
        *,
        num_layers: int,
        donor_ranks: Iterable[int],
        repair_ranks: Iterable[int],
        old_ownership=None,
        new_ownership=None,
        layer_param_iter: Iterable[Tuple[int, str, torch.nn.Parameter]] | None = None,
        current_rank: int | None = None,
    ) -> None:
        """Build and sync a fault-only two-phase migration plan."""
        if current_rank is None:
            raise ValueError("current_rank is required for strict single-source mapping")
        self._status = MigrationStatus.PLANNING
        self._repair_has_full_state = None
        self._repair_ranks = set(repair_ranks)
        self._donor_ranks = set(donor_ranks)
        if not self._repair_ranks:
            raise ValueError("prepare_fault_recovery_plan requires non-empty repair_ranks")
        param_availability = self._gather_param_availability()
        self._param_availability = param_availability

        local_plan = self._planner.build_plan(
            ctx_old,
            ctx_new,
            old_ownership=old_ownership,
            new_ownership=new_ownership,
            layer_param_iter=layer_param_iter,
            param_availability=param_availability,
            control_pg=self._migration_control_pg,
            donor_ranks=self._donor_ranks,
            repair_ranks=repair_ranks,
            current_rank=int(current_rank),
        )

        merged_plan = self._allgather_and_merge_plans(local_plan)

        if self._control is not None:
            self._control.barrier("migration_plan_ready")
            self._logger.debug(
                f"Migration plan ready: {len(merged_plan.local_send_tasks)} sends, "
                f"{len(merged_plan.local_recv_tasks)} recvs"
            )
        else:
            self._logger.warning(
                "Control plane not available; skipping plan synchronization"
            )

        self._plan = merged_plan
        phase1_units = []
        seen_units = set()
        for task in merged_plan.global_tasks or []:
            if task.phase != MigrationPhase.PHASE1_IMPORT or task.state_kind.name != "PARAM":
                continue
            parsed = parse_global_fqn(task.dst.param_fqn)
            if parsed is not None:
                _, layer_id, _ = parsed
                unit_id = f"layer:{layer_id}"
            elif task.dst.param_fqn.startswith("embedding."):
                unit_id = "first"
            elif task.dst.param_fqn.startswith("decoder.final_layernorm.") or task.dst.param_fqn.startswith("output_layer."):
                unit_id = "last"
            else:
                unit_id = f"param:{task.dst.param_fqn}"
            unit_key = (unit_id, task.src_rank, task.dst_rank)
            if unit_key in seen_units:
                continue
            seen_units.add(unit_key)
            phase1_units.append(unit_key)
        self._repair_need_migration_units = phase1_units
        # Expose unit-level need list externally as (unit_id, src_rank, dst_rank).
        self._repair_need_migration = phase1_units
        self._repair_has_full_state = len(phase1_units) == 0
        pairs: Dict[Tuple[int, int], int] = {}
        for t in merged_plan.global_tasks or []:
            k = (t.src_rank, t.dst_rank)
            pairs[k] = pairs.get(k, 0) + 1
        self._status = MigrationStatus.IDLE

    @property
    def repair_has_full_state(self) -> Optional[bool]:
        """True if repair has full state (Type A), False if needs donors (Type B). Set after prepare(repair_ranks=...)."""
        return self._repair_has_full_state

    def _allgather_and_merge_plans(self, local_plan):
        """AllGather tasks from all ranks, rebuild local send/recv; dst_meta from merged local_recv."""
        from .types import MigrationPlan

        rank = dist.get_rank()

        # Prefer repair-scoped control PG when available
        ctrl_pg = self._migration_control_pg
        if ctrl_pg is None:
            ctrl_pg = getattr(self._control, "_cp", None)
            ctrl_pg = getattr(ctrl_pg, "_pg", None)
        assert ctrl_pg is not None, "Control plane process group is required"

        world_size = dist.get_world_size(group=ctrl_pg)

        # Serialize to CPU-friendly wire and gather via gloo
        pg_key = self._resolve_pg_key()
        for task in local_plan.global_tasks or []:
            # Preserve fallback tag; only set default for untagged tasks.
            if task.pg_key is None:
                task.pg_key = pg_key
        local_wire = local_plan.to_wire()
        wires = [None for _ in range(world_size)]

        start = time.perf_counter()
        dist.all_gather_object(wires, local_wire, group=ctrl_pg)
        end = time.perf_counter()

        assert all(isinstance(w, dict) and w.get("wire_version") == 1 for w in wires)

        merged_wire = self._merge_wire_plans(wires)
        merged_plan = MigrationPlan.from_wire(merged_wire, rank)

        # CRITICAL: Rebuild dst_meta from merged local_recv
        dst_meta = self._build_dst_meta_from_recv_tasks(merged_plan.local_recv_tasks)
        merged_plan.dst_meta = dst_meta

        # Sanity: ensure global order is identical across ranks
        order_hash = merged_plan.global_order_hash()
        gathered_hash = [0 for _ in range(world_size)]
        dist.all_gather_object(gathered_hash, order_hash, group=ctrl_pg)
        assert all(h == order_hash for h in gathered_hash)

        plan_wire_bytes = merged_plan.wire_size_bytes()
        self._logger.debug(
            f"[Rank {rank}] Plan wire size={plan_wire_bytes} bytes, "
            f"all_gather_object_ms={(end - start) * 1000.0:.3f}, "
            f"global_tasks={len(merged_plan.global_tasks)}"
        )

        return merged_plan

    def _resolve_pg_key(self) -> str:
        """Derive a stable PG key to embed in the plan wire."""
        from megatron.core.dynamic_topology import TopologyRegistry
        registry = TopologyRegistry.get_instance()
        for snapshot in (registry.active(), registry.next()):
            if snapshot is not None and getattr(snapshot, "root_training_group", None) is not None:
                return "root_training_group"
        return "default_pg"

    def _merge_wire_plans(self, wires):
        """Merge multiple wire-format plans into a single deduplicated wire."""

        merged_fqn: Dict[str, int] = {}
        merged_fqn_list = []
        merged_tasks = []
        seen_keys = set()
        old_pp_stage_ranks = next((w.get("old_pp_stage_ranks") for w in wires if w.get("old_pp_stage_ranks") is not None), None)
        new_pp_stage_ranks = next((w.get("new_pp_stage_ranks") for w in wires if w.get("new_pp_stage_ranks") is not None), None)

        for wire in wires:
            fqn_map = {}
            for idx, fqn in enumerate(wire.get("fqn_table", [])):
                if fqn not in merged_fqn:
                    merged_fqn[fqn] = len(merged_fqn)
                    merged_fqn_list.append(fqn)
                fqn_map[idx] = merged_fqn[fqn]

            for task in wire.get("tasks", []):
                src_idx = fqn_map[task["src_view"]["fqn_idx"]]
                dst_idx = fqn_map[task["dst_view"]["fqn_idx"]]

                key = (
                    task.get("phase"),
                    task["kind"],
                    task["src_rank"],
                    task["dst_rank"],
                    task.get("pg_key"),
                    merged_fqn_list[src_idx],
                    task["src_view"]["offset"],
                    task["src_view"]["numel"],
                    merged_fqn_list[dst_idx],
                    task["dst_view"]["offset"],
                    task["dst_view"]["numel"],
                )
                if key in seen_keys:
                    continue
                seen_keys.add(key)

                merged_tasks.append(
                    {
                        **task,
                        "src_view": {**task["src_view"], "fqn_idx": src_idx},
                        "dst_view": {**task["dst_view"], "fqn_idx": dst_idx},
                    }
                )

        return {
            "wire_version": 1,
            "tasks": merged_tasks,
            "fqn_table": merged_fqn_list,
            "old_pp_stage_ranks": old_pp_stage_ranks,
            "new_pp_stage_ranks": new_pp_stage_ranks,
        }
    
    def _build_dst_meta_from_recv_tasks(self, local_recv) -> Dict[str, "ParamMeta"]:
        """Build dst_meta from merged local_recv tasks (staging allocation after allgather merge)."""
        from collections import defaultdict
        from .types import ParamMeta

        key_to_tasks: Dict[str, list] = defaultdict(list)
        for task in local_recv:
            key_to_tasks[task.dst.param_fqn].append(task)

        dst_meta: Dict[str, ParamMeta] = {}
        for key, tasks in key_to_tasks.items():
            first_task = tasks[0]
            
            # Collect slice intervals
            intervals = sorted([(t.dst.offset, t.dst.numel) for t in tasks])
            
            # Find maximum extent
            max_extent = max(t.dst.offset + t.dst.numel for t in tasks)
            
            # Determine staging shape
            original_shape = first_task.dst.shape
            if len(tasks) == 1 and first_task.dst.offset == 0:
                full_shape = first_task.dst.shape
                full_numel = first_task.dst.numel
            else:
                full_shape = (max_extent,)
                full_numel = max_extent
            
            dst_meta[key] = ParamMeta(
                key=key,
                shape=full_shape,
                dtype=first_task.dst.dtype,
                numel=full_numel,
                device="cuda",
                kind=first_task.state_kind,
                original_shape=original_shape,
                is_shape_inferred=True,
                slice_intervals=intervals if len(tasks) > 1 else None,
            )
        
        return dst_meta

    def _run_phase(
        self,
        phase: MigrationPhase,
        config: MigrationConfig,
        *,
        merge_into_result: bool = False,
        with_control_barrier: bool = True,
    ) -> MigrationResult:
        """Execute one migration phase."""
        if self._plan is None:
            raise RuntimeError("prepare_fault_recovery_plan() must be called before running phases")
        root_training_group = (
            self._migration_training_pg
            if phase == MigrationPhase.PHASE1_IMPORT
            else self._repair_training_pg
        )

        if dist.is_initialized() and root_training_group is not None:
            dist.barrier(group=root_training_group)

        if not merge_into_result:
            self._executor = StateMigrationExecutor(
                self._planner._model,
                self._plan,
                config,
                dist_opt=self._dist_opt,
                phase1_training_pg=self._migration_training_pg,
                phase2_training_pg=self._repair_training_pg,
            )
        self._status = MigrationStatus.RUNNING

        if self._control is not None and with_control_barrier:
            self._control.barrier("migration_start")

        migration_result = self._executor.run_phase(phase=phase, merge_into_result=merge_into_result)

        if self._control is not None and with_control_barrier:
            self._control.barrier("migration_done")

        if dist.is_initialized() and root_training_group is not None:
            dist.barrier(group=root_training_group)

        self._status = self._executor.status
        self._migration_result = migration_result
        if self._repair_has_full_state is not None and not merge_into_result:
            migration_result.repair_has_full_state = self._repair_has_full_state
            migration_result.repair_need_migration = self._repair_need_migration
        return migration_result

    def run_phase1_import(self, config: MigrationConfig) -> MigrationResult:
        return self._run_phase(
            MigrationPhase.PHASE1_IMPORT,
            config,
            merge_into_result=False,
            with_control_barrier=True,
        )

    def run_phase2_reshard(self, config: MigrationConfig) -> MigrationResult:
        return self._run_phase(
            MigrationPhase.PHASE2_RESHARD,
            config,
            merge_into_result=True,
            with_control_barrier=False,
        )
    
    def get_migration_result(self) -> Optional[MigrationResult]:
        """Return the migration result after execution."""
        return getattr(self, '_migration_result', None)
