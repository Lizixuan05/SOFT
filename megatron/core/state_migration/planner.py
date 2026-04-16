"""Planner for building rank-local state migration tasks."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from megatron.core.dynamic_topology import ParallelTopologySnapshot

from .layer_mapping import iter_layer_params_from_mapping, unwrap_model_for_migration
from .state_registry import build_state_registry
from .topology import LayerOwnership, OwnerGroup, _derive_stage_to_ranks  # re-export for tests
from .types import (
    MigrationPhase,
    MigrationPlan,
    ParamKey,
    ParamMeta,
    ShardCopyTask,
    StageKey,
    StateKind,
    TensorView,
)

_module_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LayerUnitKey:
    """Stable layer unit key for V2 planning."""

    layer_id: int
    unit_kind: str  # "layer", "first", "last"


@dataclass
class LayerUnit:
    """Capability and routing metadata for one migration unit."""

    key: LayerUnitKey
    param_fqns: Tuple[str, ...]
    required_dst_repair_ranks: Tuple[int, ...]
    available_src_repair_ranks: Tuple[int, ...]
    available_src_donor_ranks: Tuple[int, ...]
    bytes_estimate: int


@dataclass
class FaultPlanManifestV2:
    """Planner V2 internal manifest (used before task materialization)."""

    plan_type: str  # "A" or "B"
    units: List[LayerUnit] = field(default_factory=list)
    phase1_missing_units: List[LayerUnitKey] = field(default_factory=list)
    phase1_pairs: Dict[LayerUnitKey, List[Tuple[int, int]]] = field(default_factory=dict)
    phase2_pairs: Dict[LayerUnitKey, List[Tuple[int, int]]] = field(default_factory=dict)


def iter_layer_params(model) -> Iterator[Tuple[int, str, torch.nn.Parameter]]:
    """Yield (layer_id, param_name, param) from mapping."""
    yield from iter_layer_params_from_mapping(model)


class StateMigrationPlanner:
    """Planner that converts topology diffs into copy tasks."""

    def __init__(self, model, dist_opt=None, logger: logging.Logger | None = None):
        self._model = model
        self._base_model = unwrap_model_for_migration(model) if model is not None else None
        self._dist_opt = dist_opt
        self._logger = logger if logger is not None else _module_logger

    def _convert_to_global_fqn(self, local_param_name: str, global_layer_id: int) -> str:
        """Convert local param FQN (local layer idx) to global FQN (global layer idx)."""
        pattern = r'((?:decoder\.layers|language_model\.encoder\.layers|transformer\.layers|layers)\.)(\d+)(\..*)'
        match = re.match(pattern, local_param_name)
        if match:
            return f"{match.group(1)}{global_layer_id}{match.group(3)}"
        self._logger.warning(
            f"Could not convert local param name to global FQN: {local_param_name}. "
            f"Using original name."
        )
        return local_param_name

    _DTYPE_MAP = {
        str(torch.float32): torch.float32, str(torch.float16): torch.float16,
        str(torch.bfloat16): torch.bfloat16, str(torch.int64): torch.int64,
        str(torch.int32): torch.int32,
    }

    def _find_fallback_src(
        self,
        fqn: str,
        _original_src: int,
        dst_rank: int,
        param_availability: Dict[str, Dict[int, tuple]] | None,
    ) -> tuple | None:
        """(fallback_rank, TensorView) or None."""
        if not param_availability:
            return None
        candidates = param_availability.get(fqn)
        if not candidates:
            return None
        for r in sorted(candidates):
            if r != dst_rank:
                numel, shape, dtype_str = candidates[r]
                view = TensorView(
                    param_fqn=fqn, offset=0, numel=numel,
                    shape=tuple(shape),
                    dtype=self._DTYPE_MAP.get(dtype_str, torch.float32),
                )
                return r, view
        return None

    def _map_pairs_round_robin(
        self,
        src_ranks: Tuple[int, ...],
        dst_ranks: Tuple[int, ...],
    ) -> List[Tuple[int, int]]:
        """Deterministic src->dst mapping with round-robin fanout."""
        if not src_ranks or not dst_ranks:
            return []
        ordered_src = tuple(sorted(src_ranks))
        ordered_dst = tuple(sorted(dst_ranks))
        return [
            (ordered_src[i % len(ordered_src)], dst)
            for i, dst in enumerate(ordered_dst)
            if ordered_src[i % len(ordered_src)] != dst
        ]

    def _assign_donor_by_balancer(
        self,
        candidate_donors: Tuple[int, ...],
        dst_ranks: Tuple[int, ...],
        bytes_estimate: int,
        donor_load_bytes: Dict[int, int],
        donor_task_count: Dict[int, int],
    ) -> List[Tuple[int, int]]:
        """Choose donor per dst by deterministic load balancing."""
        if not candidate_donors or not dst_ranks:
            return []
        pairs: List[Tuple[int, int]] = []
        for dst in sorted(dst_ranks):
            chosen = min(
                candidate_donors,
                key=lambda donor: (
                    donor_load_bytes.get(donor, 0),
                    donor_task_count.get(donor, 0),
                    donor,
                ),
            )
            pairs.append((chosen, dst))
            donor_load_bytes[chosen] = donor_load_bytes.get(chosen, 0) + max(bytes_estimate, 1)
            donor_task_count[chosen] = donor_task_count.get(chosen, 0) + 1
        return pairs

    def build_plan(
        self,
        ctx_old: "ParallelTopologySnapshot",
        ctx_new: "ParallelTopologySnapshot",
        *,
        old_ownership: LayerOwnership,
        new_ownership: LayerOwnership,
        layer_param_iter: Iterable[Tuple[int, str, torch.nn.Parameter]] | None = None,
        param_availability: Dict[str, Dict[int, tuple]] | None = None,
        control_pg=None,
        donor_ranks: Iterable[int],
        repair_ranks: Iterable[int],
        current_rank: int | None = None,
    ) -> MigrationPlan:
        """Build a fault-only two-phase migration plan (Planner V2)."""
        stage_to_ranks_old = old_ownership.stage_to_ranks
        stage_to_ranks_new = new_ownership.stage_to_ranks
        logical_stage_to_ranks_old = old_ownership.logical_stage_to_ranks
        logical_stage_to_ranks_new = new_ownership.logical_stage_to_ranks
        rank_to_stage_old = old_ownership.rank_to_stage
        rank_to_stage_new = new_ownership.rank_to_stage

        donor_set: Set[int] = set(donor_ranks)
        repair_set: Set[int] = set(repair_ranks)
        if not repair_set:
            raise ValueError("fault-only planner requires non-empty repair_ranks")
        if current_rank is None:
            raise ValueError("current_rank is required for strict single-source mapping")
        rank = int(current_rank)

        model_for_params = self._base_model or self._model
        iterator = layer_param_iter if layer_param_iter is not None else iter_layer_params(model_for_params)
        state_registry = build_state_registry(model_for_params, self._dist_opt)
        param_lookup = state_registry.param_lookup

        # Build canonical layer units (layer params + first/last groups).
        layer_param_rows: List[Tuple[int, str, torch.nn.Parameter]] = list(iterator)
        non_layer_groups = [
            ("first", ("embedding.word_embeddings.weight", "embedding.position_embeddings.weight")),
            ("last", ("decoder.final_layernorm.weight", "decoder.final_layernorm.bias", "output_layer.weight")),
        ]

        all_candidate_fqns = [f for _, params in non_layer_groups for f in params]
        globally_existing_fqns: set[str] = set()
        if torch.distributed.is_initialized():
            pg = control_pg or torch.distributed.group.WORLD
            local_ex = {fqn: fqn in param_lookup for fqn in all_candidate_fqns}
            gathered = [None] * torch.distributed.get_world_size(group=pg)
            torch.distributed.all_gather_object(gathered, local_ex, group=pg)
            for fqn in all_candidate_fqns:
                if any(d.get(fqn, False) for d in gathered):
                    globally_existing_fqns.add(fqn)
        else:
            globally_existing_fqns = {f for f in all_candidate_fqns if f in param_lookup}

        units: List[LayerUnit] = []
        layer_unit_acc: Dict[int, Dict[str, object]] = {}
        global_to_local_param_name: Dict[str, str] = {}
        for layer_id, param_name, _ in layer_param_rows:
            old_logical_stage = old_ownership.layer_to_logical_stage.get(layer_id)
            new_logical_stage = new_ownership.layer_to_logical_stage.get(layer_id)
            if old_logical_stage is None or new_logical_stage is None:
                continue
            src_ranks = logical_stage_to_ranks_old.get(old_logical_stage, ())
            dst_ranks = logical_stage_to_ranks_new.get(new_logical_stage, ())
            # Only new joiners need import/reshard; ranks that already owned this logical stage in old topology are excluded.
            required_dst = tuple(sorted(r for r in dst_ranks if r in repair_set and r not in set(src_ranks)))
            src_repair = tuple(sorted(r for r in src_ranks if r in repair_set))
            src_donor = tuple(sorted(r for r in src_ranks if r in donor_set))
            if not required_dst:
                continue
            global_fqn = self._convert_to_global_fqn(param_name, layer_id)
            global_to_local_param_name[global_fqn] = param_name
            tensor = param_lookup.get(global_fqn)
            if tensor is None:
                tensor = param_lookup.get(param_name)
            bytes_estimate = int(tensor.numel() * tensor.dtype.itemsize) if tensor is not None else 1
            if layer_id not in layer_unit_acc:
                layer_unit_acc[layer_id] = {
                    "param_fqns": [],
                    "required_dst": required_dst,
                    "src_repair": src_repair,
                    "src_donor": src_donor,
                    "bytes_estimate": 0,
                }
            layer_unit_acc[layer_id]["param_fqns"].append(global_fqn)
            layer_unit_acc[layer_id]["bytes_estimate"] += bytes_estimate

        for layer_id, data in sorted(layer_unit_acc.items()):
            units.append(
                LayerUnit(
                    key=LayerUnitKey(layer_id=layer_id, unit_kind="layer"),
                    param_fqns=tuple(data["param_fqns"]),
                    required_dst_repair_ranks=tuple(data["required_dst"]),
                    available_src_repair_ranks=tuple(data["src_repair"]),
                    available_src_donor_ranks=tuple(data["src_donor"]),
                    bytes_estimate=max(int(data["bytes_estimate"]), 1),
                )
            )

        old_first_logical, old_last_logical = old_ownership.first_logical_stage, old_ownership.last_logical_stage
        new_first_logical, new_last_logical = new_ownership.first_logical_stage, new_ownership.last_logical_stage
        for loc, params in non_layer_groups:
            selected = tuple(f for f in params if f in globally_existing_fqns)
            if not selected:
                continue
            old_logical_stage = old_first_logical if loc == "first" else old_last_logical
            new_logical_stage = new_first_logical if loc == "first" else new_last_logical
            src_ranks = logical_stage_to_ranks_old.get(old_logical_stage, ())
            dst_ranks = logical_stage_to_ranks_new.get(new_logical_stage, ())
            # Same rule as layer units: only target repair ranks that were not old owners.
            required_dst = tuple(sorted(r for r in dst_ranks if r in repair_set and r not in set(src_ranks)))
            src_repair = tuple(sorted(r for r in src_ranks if r in repair_set))
            src_donor = tuple(sorted(r for r in src_ranks if r in donor_set))
            if not required_dst:
                continue
            bytes_estimate = 0
            for fqn in selected:
                tensor = param_lookup.get(fqn)
                if tensor is not None:
                    bytes_estimate += int(tensor.numel() * tensor.dtype.itemsize)
            units.append(
                LayerUnit(
                    key=LayerUnitKey(layer_id=-1 if loc == "first" else -2, unit_kind=loc),
                    param_fqns=selected,
                    required_dst_repair_ranks=required_dst,
                    available_src_repair_ranks=src_repair,
                    available_src_donor_ranks=src_donor,
                    bytes_estimate=max(bytes_estimate, 1),
                )
            )

        donor_load_bytes: Dict[int, int] = {r: 0 for r in donor_set}
        donor_task_count: Dict[int, int] = {r: 0 for r in donor_set}
        manifest = FaultPlanManifestV2(plan_type="A", units=units)
        for unit in units:
            missing_repair_src = bool(unit.required_dst_repair_ranks) and not unit.available_src_repair_ranks
            if missing_repair_src:
                manifest.plan_type = "B"
                manifest.phase1_missing_units.append(unit.key)
                manifest.phase1_pairs[unit.key] = self._assign_donor_by_balancer(
                    unit.available_src_donor_ranks,
                    unit.required_dst_repair_ranks,
                    unit.bytes_estimate,
                    donor_load_bytes,
                    donor_task_count,
                )
                phase2_src = unit.required_dst_repair_ranks
            else:
                manifest.phase1_pairs[unit.key] = []
                phase2_src = unit.available_src_repair_ranks
            manifest.phase2_pairs[unit.key] = self._map_pairs_round_robin(phase2_src, unit.required_dst_repair_ranks)

        global_tasks: list[ShardCopyTask] = []
        missing_sources: set[ParamKey] = set()
        units_by_key = {unit.key: unit for unit in units}

        def _append_tasks_for_tensor(
            *,
            fqn: str,
            local_fqn: Optional[str],
            kind: StateKind,
            phase1_pairs: List[Tuple[int, int]],
            phase2_pairs: List[Tuple[int, int]],
            layer_id: int,
        ) -> None:
            nonlocal missing_sources
            state_key = ParamKey(fqn, kind)
            tensor = state_registry.get(state_key)
            if tensor is None and local_fqn is not None:
                tensor = state_registry.get(ParamKey(local_fqn, kind))
            if tensor is None and kind == StateKind.STEP:
                return
            tensor_view = None
            if tensor is not None:
                tensor_view = TensorView(
                    param_fqn=fqn,
                    offset=0,
                    numel=tensor.numel(),
                    shape=tuple(tensor.shape),
                    dtype=tensor.dtype,
                )

            for src_rank, dst_rank in phase1_pairs:
                if src_rank == dst_rank:
                    continue
                if src_rank != rank:
                    continue
                if tensor_view is None:
                    fb = self._find_fallback_src(fqn, src_rank, dst_rank, param_availability)
                    if fb is not None:
                        fb_rank, fb_view = fb
                        global_tasks.append(
                            ShardCopyTask(
                                state_kind=kind,
                                src_rank=fb_rank,
                                dst_rank=dst_rank,
                                src=fb_view,
                                dst=fb_view,
                                src_stage=rank_to_stage_old.get(fb_rank),
                                dst_stage=rank_to_stage_new.get(dst_rank),
                                pg_key="fallback",
                                phase=MigrationPhase.PHASE1_IMPORT,
                            )
                        )
                    else:
                        missing_sources.add(state_key)
                    continue
                global_tasks.append(
                    ShardCopyTask(
                        state_kind=kind,
                        src_rank=src_rank,
                        dst_rank=dst_rank,
                        src=tensor_view,
                        dst=tensor_view,
                        src_stage=rank_to_stage_old.get(src_rank),
                        dst_stage=rank_to_stage_new.get(dst_rank),
                        phase=MigrationPhase.PHASE1_IMPORT,
                    )
                )

            for src_rank, dst_rank in phase2_pairs:
                if src_rank == dst_rank:
                    continue
                if src_rank != rank or tensor_view is None:
                    continue
                global_tasks.append(
                    ShardCopyTask(
                        state_kind=kind,
                        src_rank=src_rank,
                        dst_rank=dst_rank,
                        src=tensor_view,
                        dst=tensor_view,
                        src_stage=rank_to_stage_old.get(src_rank),
                        dst_stage=rank_to_stage_new.get(dst_rank),
                        phase=MigrationPhase.PHASE2_RESHARD,
                    )
                )

        for unit_key, unit in units_by_key.items():
            phase1_pairs = manifest.phase1_pairs.get(unit_key, [])
            phase2_pairs = manifest.phase2_pairs.get(unit_key, [])
            for fqn in unit.param_fqns:
                local_param_name = global_to_local_param_name.get(fqn) if unit_key.unit_kind == "layer" else None
                _append_tasks_for_tensor(
                    fqn=fqn,
                    local_fqn=local_param_name,
                    kind=StateKind.PARAM,
                    phase1_pairs=phase1_pairs,
                    phase2_pairs=phase2_pairs,
                    layer_id=unit_key.layer_id,
                )
                for suffix, kind in (
                    (".__fp32_master_weight", StateKind.FP32_MASTER),
                    (".step", StateKind.STEP),
                    (".exp_avg", StateKind.MOMENTUM_1),
                    (".exp_avg_sq", StateKind.MOMENTUM_2),
                ):
                    _append_tasks_for_tensor(
                        fqn=f"{fqn}{suffix}",
                        local_fqn=f"{local_param_name}{suffix}" if local_param_name is not None else None,
                        kind=kind,
                        phase1_pairs=phase1_pairs,
                        phase2_pairs=phase2_pairs,
                        layer_id=unit_key.layer_id,
                    )

        local_send = [t for t in global_tasks if t.src_rank == rank]
        local_recv = [t for t in global_tasks if t.dst_rank == rank]
        total_bytes = sum(t.src.numel * t.src.dtype.itemsize for t in global_tasks)

        # Build dst_meta: full tensor spec per key (staging covers max(offset+numel) for TP/shard).
        dst_meta: Dict[str, ParamMeta] = {}
        key_to_tasks: Dict[str, List[ShardCopyTask]] = defaultdict(list)
        for task in local_recv:
            key_to_tasks[task.dst.param_fqn].append(task)

        for key, tasks in key_to_tasks.items():
            first_task = tasks[0]
            for t in tasks[1:]:
                if t.dst.dtype != first_task.dst.dtype:
                    self._logger.error(f"dtype mismatch for key {key}: {first_task.dst.dtype} vs {t.dst.dtype}")
                if t.state_kind != first_task.state_kind:
                    self._logger.error(f"state_kind mismatch for key {key}: {first_task.state_kind} vs {t.state_kind}")

            intervals = sorted([(t.dst.offset, t.dst.numel) for t in tasks])
            max_extent = max(t.dst.offset + t.dst.numel for t in tasks)
            if len(tasks) > 1:
                expected_start = 0
                for offset, numel in intervals:
                    if offset > expected_start:
                        self._logger.warning(
                            f"Coverage gap for {key}: [{expected_start}, {offset}) not covered. Staging will use zeros."
                        )
                    elif offset < expected_start:
                        self._logger.warning(f"Overlap detected for {key} at offset {offset}")
                    expected_start = max(expected_start, offset + numel)

            original_shape = first_task.dst.shape
            if len(tasks) == 1 and first_task.dst.offset == 0:
                full_shape, full_numel = first_task.dst.shape, first_task.dst.numel
            else:
                full_shape, full_numel = (max_extent,), max_extent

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

        plan = MigrationPlan(
            global_tasks=global_tasks,
            local_send_tasks=local_send,
            local_recv_tasks=local_recv,
            total_bytes=total_bytes,
            old_pp_stage_ranks=stage_to_ranks_old,
            new_pp_stage_ranks=stage_to_ranks_new,
            dst_meta=dst_meta,
        )

        if missing_sources:
            missing_list = ", ".join(sorted({m.fqn for m in missing_sources}))
            self._logger.debug(
                "[Rank %s] Skipped migration tasks due to missing local source tensors: %s",
                rank,
                missing_list,
            )
            opt_state_missing = [m.fqn for m in missing_sources if m.kind in (StateKind.MOMENTUM_1, StateKind.MOMENTUM_2)]
            if opt_state_missing:
                self._logger.debug(
                    "[Rank %s] Missing optimizer state keys (not in StateRegistry -> no plan tasks -> missing in migration_result): %s",
                    rank,
                    opt_state_missing[:15],
                )
        return plan
