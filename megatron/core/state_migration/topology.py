"""Topology normalization utilities for state migration.

This module converts topology snapshots into deterministic, queryable
representations that are identical on every rank. It provides a unified
view for both homogeneous and heterogeneous pipeline topologies and
ensures that layer ownership and stage→ranks mappings are derived from
global snapshot data rather than per-rank heuristics.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, Iterable, List, Optional, Set, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from megatron.core.dynamic_topology import ParallelTopologySnapshot

from megatron.core.dynamic_topology.planning.layer_mapping import (
    StageKey,
    compute_stage_layer_ranges,
    _infer_pp_size,
)


@dataclasses.dataclass(frozen=True)
class OwnerGroup:
    """Replica/stage group that owns a contiguous range of layers."""

    replica_id: int
    stage_id: int
    layer_range: Tuple[int, int]
    ranks: Tuple[int, ...]

    @property
    def stage_key(self) -> StageKey:
        return (self.replica_id, self.stage_id)


@dataclasses.dataclass
class LayerOwnership:
    """Global, deterministic view of layer ownership for a topology."""

    owners_by_layer: Dict[int, List[OwnerGroup]]
    stage_to_ranks: Dict[StageKey, Tuple[int, ...]]
    logical_stage_to_ranks: Dict[int, Tuple[int, ...]]
    logical_stage_to_stage_keys: Dict[int, Tuple[StageKey, ...]]
    layer_to_logical_stage: Dict[int, int]
    rank_to_stage: Dict[int, StageKey]
    first_stage_key: StageKey
    last_stage_key: StageKey
    first_logical_stage: int
    last_logical_stage: int


def _sort_stage_key(stage: StageKey) -> tuple[int, int, int]:
    """Stable sort key for heterogeneous stage identifiers."""
    if isinstance(stage, tuple):
        replica, stage_id = stage
        return (1, int(stage_id), int(replica))
    return (0, int(stage), -1)


def _derive_stage_to_ranks(ctx: "ParallelTopologySnapshot | None") -> Dict[StageKey, Tuple[int, ...]]:
    """Derive stage→ranks mapping from snapshot with replica awareness."""
    if ctx is None:
        return {}
    stage_to_ranks: Dict[StageKey, List[int]] = {}

    if getattr(ctx, "is_heterogeneous_pp", False) and getattr(ctx, "pipeline_replicas", None):
        for replica in ctx.pipeline_replicas:
            for stage in replica.stages:
                key: StageKey = (replica.replica_id, stage.stage_id)
                stage_to_ranks.setdefault(key, []).extend(stage.global_ranks)
    elif getattr(ctx, "rank_to_stage", None):
        for rank, stage in ctx.rank_to_stage.items():
            stage_to_ranks.setdefault(stage, []).append(rank)
    else:
        ranks = list(getattr(ctx, "pipeline_global_ranks", []) or [])
        if not ranks:
            return {}
        dp_world_size = ctx.mpu_data_parallel_world_size or 1
        pp_world_size = _infer_pp_size(ctx)
        for stage in range(pp_world_size):
            start = stage * dp_world_size
            end = start + dp_world_size
            stage_to_ranks[stage] = list(ranks[start:end])
    return {k: tuple(sorted(v)) for k, v in stage_to_ranks.items()}


def _first_last_stage_keys(stage_to_ranks: Dict[StageKey, Tuple[int, ...]]) -> tuple[StageKey, StageKey]:
    """Return deterministic first/last stage keys."""
    if not stage_to_ranks:
        raise RuntimeError("stage_to_ranks is empty")
    keys = list(stage_to_ranks.keys())
    if all(not isinstance(k, tuple) for k in keys):
        return min(keys), max(keys)
    tuple_keys = sorted((k for k in keys if isinstance(k, tuple)), key=lambda k: (int(k[1]), int(k[0])))
    return tuple_keys[0], tuple_keys[-1]


def _build_logical_stage_maps(
    owners_by_layer: Dict[int, List[OwnerGroup]],
    owner_groups: List[OwnerGroup],
    num_layers: int,
) -> Tuple[
    Dict[int, Tuple[int, ...]],
    Dict[int, Tuple[StageKey, ...]],
    Dict[int, int],
    int,
    int,
]:
    """Build logical_stage_to_ranks, logical_stage_to_stage_keys, layer_to_logical_stage, first/last logical stage."""
    boundaries = {0, num_layers}
    for owner in owner_groups:
        start, end = owner.layer_range
        boundaries.add(start)
        boundaries.add(min(num_layers, end))
    sorted_boundaries = sorted(boundaries)
    logical_stage_to_ranks: Dict[int, Tuple[int, ...]] = {}
    logical_stage_to_stage_keys: Dict[int, Tuple[StageKey, ...]] = {}
    layer_to_logical_stage: Dict[int, int] = {}
    for logical_stage, (start, end) in enumerate(zip(sorted_boundaries[:-1], sorted_boundaries[1:])):
        if start >= num_layers or start >= end:
            continue
        stage_keys_set: Set[StageKey] = set()
        ranks_set: Set[int] = set()
        for layer in range(start, min(end, num_layers)):
            layer_to_logical_stage[layer] = logical_stage
            for owner in owners_by_layer[layer]:
                stage_keys_set.add(owner.stage_key)
                ranks_set.update(owner.ranks)
        if ranks_set:
            logical_stage_to_ranks[logical_stage] = tuple(sorted(ranks_set))
        if stage_keys_set:
            logical_stage_to_stage_keys[logical_stage] = tuple(sorted(stage_keys_set, key=_sort_stage_key))
    ids = sorted(logical_stage_to_ranks) or [0]
    return logical_stage_to_ranks, logical_stage_to_stage_keys, layer_to_logical_stage, ids[0], ids[-1]


def build_layer_ownership(
    snapshot: "ParallelTopologySnapshot", num_layers: int
) -> LayerOwnership:
    """Normalize snapshot into deterministic layer ownership.

    Args:
        snapshot: Topology snapshot (old or new).
        num_layers: Total transformer layers.

    Returns:
        LayerOwnership describing owners for every layer and stage→ranks map.
    """
    stage_to_ranks = _derive_stage_to_ranks(snapshot)
    rank_to_stage: Dict[int, StageKey] = {}
    owners_by_layer: Dict[int, List[OwnerGroup]] = {i: [] for i in range(num_layers)}
    owner_groups: List[OwnerGroup] = []

    if getattr(snapshot, "is_heterogeneous_pp", False) and getattr(snapshot, "pipeline_replicas", None):
        # Use same formula as homogeneous (compute_stage_layer_ranges) so layer boundaries
        # are a single source of truth and not dependent on snapshot builder.
        for replica in snapshot.pipeline_replicas:
            pp_size = len(replica.stages)
            stage_ranges = compute_stage_layer_ranges(num_layers, pp_size)
            for stage in replica.stages:
                layer_range = stage_ranges.get(stage.stage_id)
                if layer_range is None:
                    continue
                start, end = layer_range
                if start >= num_layers:
                    continue
                start = max(0, start)
                end = min(num_layers, end)
                key = (replica.replica_id, stage.stage_id)
                ranks = tuple(sorted(stage.global_ranks))
                stage_to_ranks[key] = ranks
                if not ranks or start >= end:
                    continue
                owner = OwnerGroup(
                    replica_id=replica.replica_id,
                    stage_id=stage.stage_id,
                    layer_range=(start, end),
                    ranks=ranks,
                )
                owner_groups.append(owner)
                for layer in range(start, end):
                    owners_by_layer[layer].append(owner)
    else:
        pp_size = _infer_pp_size(snapshot)
        stage_ranges = compute_stage_layer_ranges(num_layers, pp_size)

        for stage_id, layer_range in stage_ranges.items():
            ranks = stage_to_ranks.get(stage_id, ())
            owner = OwnerGroup(
                replica_id=0,
                stage_id=stage_id,
                layer_range=layer_range,
                ranks=ranks,
            )
            owner_groups.append(owner)
            for layer in range(layer_range[0], layer_range[1]):
                owners_by_layer[layer].append(owner)

    for stage_key, ranks in stage_to_ranks.items():
        for rank in ranks:
            rank_to_stage[rank] = stage_key

    (
        logical_stage_to_ranks,
        logical_stage_to_stage_keys,
        layer_to_logical_stage,
        first_logical_stage,
        last_logical_stage,
    ) = _build_logical_stage_maps(owners_by_layer, owner_groups, num_layers)
    first_stage, last_stage = _first_last_stage_keys(stage_to_ranks)
    return LayerOwnership(
        owners_by_layer=owners_by_layer,
        stage_to_ranks=stage_to_ranks,
        logical_stage_to_ranks=logical_stage_to_ranks,
        logical_stage_to_stage_keys=logical_stage_to_stage_keys,
        layer_to_logical_stage=layer_to_logical_stage,
        rank_to_stage=rank_to_stage,
        first_stage_key=first_stage,
        last_stage_key=last_stage,
        first_logical_stage=first_logical_stage,
        last_logical_stage=last_logical_stage,
    )


def build_layer_ownership_from_stage_mapping(
    stage_to_ranks: Dict[StageKey, Tuple[int, ...]],
    num_layers: int,
    *,
    stage_layer_ranges: Optional[Dict[StageKey, Tuple[int, int]]] = None,
) -> LayerOwnership:
    """Build LayerOwnership from stage→ranks mapping (no full snapshot). Used for fault recovery from persisted metadata.
    stage_to_ranks: stage key → ranks (int for homogeneous, (replica_id, stage_id) for heterogeneous).
    stage_layer_ranges: optional (start, end) per stage; else layers distributed evenly.
    """
    if not stage_to_ranks:
        raise ValueError("stage_to_ranks cannot be empty")
    
    # Determine if this is heterogeneous (tuple keys) or homogeneous (int keys)
    keys = list(stage_to_ranks.keys())
    is_heterogeneous = any(isinstance(k, tuple) for k in keys)
    
    # Build rank_to_stage
    rank_to_stage: Dict[int, StageKey] = {}
    for stage_key, ranks in stage_to_ranks.items():
        for rank in ranks:
            rank_to_stage[rank] = stage_key
    
    # Compute stage layer ranges if not provided
    if stage_layer_ranges is None:
        if is_heterogeneous:
            # For heterogeneous, we need explicit ranges or assume single replica
            # Fall back to even distribution based on unique stage_ids
            unique_stage_ids = sorted(set(
                k[1] if isinstance(k, tuple) else k for k in keys
            ))
            pp_size = len(unique_stage_ids)
            base_ranges = compute_stage_layer_ranges(num_layers, pp_size)
            
            # Map back to original keys
            stage_layer_ranges = {}
            for key in keys:
                stage_id = key[1] if isinstance(key, tuple) else key
                if stage_id in base_ranges:
                    stage_layer_ranges[key] = base_ranges[stage_id]
        else:
            # Homogeneous: use compute_stage_layer_ranges directly
            pp_size = len(keys)
            stage_layer_ranges = compute_stage_layer_ranges(num_layers, pp_size)
    
    # Build owner groups and owners_by_layer
    owners_by_layer: Dict[int, List[OwnerGroup]] = {i: [] for i in range(num_layers)}
    owner_groups: List[OwnerGroup] = []
    
    for stage_key, layer_range in stage_layer_ranges.items():
        start, end = layer_range
        if start >= num_layers:
            continue
        start = max(0, start)
        end = min(num_layers, end)
        
        ranks = stage_to_ranks.get(stage_key, ())
        if not ranks or start >= end:
            continue
        
        # Extract replica_id and stage_id
        if isinstance(stage_key, tuple):
            replica_id, stage_id = stage_key
        else:
            replica_id, stage_id = 0, stage_key
        
        owner = OwnerGroup(
            replica_id=replica_id,
            stage_id=stage_id,
            layer_range=(start, end),
            ranks=tuple(sorted(ranks)),
        )
        owner_groups.append(owner)
        for layer in range(start, end):
            owners_by_layer[layer].append(owner)

    (
        logical_stage_to_ranks,
        logical_stage_to_stage_keys,
        layer_to_logical_stage,
        first_logical_stage,
        last_logical_stage,
    ) = _build_logical_stage_maps(owners_by_layer, owner_groups, num_layers)
    first_stage, last_stage = _first_last_stage_keys(stage_to_ranks)
    return LayerOwnership(
        owners_by_layer=owners_by_layer,
        stage_to_ranks=stage_to_ranks,
        logical_stage_to_ranks=logical_stage_to_ranks,
        logical_stage_to_stage_keys=logical_stage_to_stage_keys,
        layer_to_logical_stage=layer_to_logical_stage,
        rank_to_stage=rank_to_stage,
        first_stage_key=first_stage,
        last_stage_key=last_stage,
        first_logical_stage=first_logical_stage,
        last_logical_stage=last_logical_stage,
    )


def filter_layer_ownership_to_survivors(
    ownership: LayerOwnership,
    alive_ranks: Set[int],
    old_to_new: Dict[int, int],
) -> LayerOwnership:
    """Filter LayerOwnership to surviving ranks and remap to new rank numbers (0..len(alive_ranks)-1).
    ownership: pre-failure LayerOwnership. alive_ranks: old rank ids that survived. old_to_new: old→new rank map.
    Raises ValueError if alive_ranks empty or old_to_new incomplete.
    """
    if not alive_ranks:
        raise ValueError("alive_ranks cannot be empty")
    
    # Validate old_to_new covers all alive_ranks
    missing = alive_ranks - set(old_to_new.keys())
    if missing:
        raise ValueError(f"old_to_new missing mappings for alive ranks: {missing}")
    
    # Helper to remap a tuple of ranks, filtering out dead ranks
    def remap_ranks(ranks: Tuple[int, ...]) -> Tuple[int, ...]:
        return tuple(sorted(old_to_new[r] for r in ranks if r in alive_ranks))
    
    # Remap stage_to_ranks
    new_stage_to_ranks: Dict[StageKey, Tuple[int, ...]] = {}
    for stage_key, ranks in ownership.stage_to_ranks.items():
        remapped = remap_ranks(ranks)
        if remapped:  # Only keep stages that have surviving ranks
            new_stage_to_ranks[stage_key] = remapped
    
    if not new_stage_to_ranks:
        raise ValueError("No stages have surviving ranks after filtering")
    
    # Remap rank_to_stage
    new_rank_to_stage: Dict[int, StageKey] = {}
    for old_rank, stage_key in ownership.rank_to_stage.items():
        if old_rank in alive_ranks:
            new_rank = old_to_new[old_rank]
            new_rank_to_stage[new_rank] = stage_key
    
    # Remap logical_stage_to_ranks
    new_logical_stage_to_ranks: Dict[int, Tuple[int, ...]] = {}
    for logical_stage, ranks in ownership.logical_stage_to_ranks.items():
        remapped = remap_ranks(ranks)
        if remapped:
            new_logical_stage_to_ranks[logical_stage] = remapped
    
    # Rebuild owners_by_layer with remapped ranks
    new_owners_by_layer: Dict[int, List[OwnerGroup]] = {}
    seen_owners: Dict[Tuple[int, int, Tuple[int, int]], OwnerGroup] = {}
    
    for layer_id, owner_list in ownership.owners_by_layer.items():
        new_owner_list: List[OwnerGroup] = []
        for owner in owner_list:
            remapped_ranks = remap_ranks(owner.ranks)
            if not remapped_ranks:
                continue  # This owner has no surviving ranks
            
            # Create a unique key for deduplication
            owner_key = (owner.replica_id, owner.stage_id, owner.layer_range)
            if owner_key in seen_owners:
                # Reuse existing OwnerGroup instance
                new_owner = seen_owners[owner_key]
            else:
                new_owner = OwnerGroup(
                    replica_id=owner.replica_id,
                    stage_id=owner.stage_id,
                    layer_range=owner.layer_range,
                    ranks=remapped_ranks,
                )
                seen_owners[owner_key] = new_owner
            new_owner_list.append(new_owner)
        new_owners_by_layer[layer_id] = new_owner_list
    
    # Copy logical_stage_to_stage_keys (stage keys don't change, just ranks)
    # But filter to only include logical stages that still have ranks
    new_logical_stage_to_stage_keys: Dict[int, Tuple[StageKey, ...]] = {}
    for logical_stage, stage_keys in ownership.logical_stage_to_stage_keys.items():
        # Filter stage keys to those that still exist in new_stage_to_ranks
        filtered_keys = tuple(
            sk for sk in stage_keys if sk in new_stage_to_ranks
        )
        if filtered_keys:
            new_logical_stage_to_stage_keys[logical_stage] = filtered_keys
    
    # Compute first/last stage keys from filtered mapping
    first_stage, last_stage = _first_last_stage_keys(new_stage_to_ranks)
    
    # Compute first/last logical stages from filtered mapping
    logical_stage_ids = sorted(new_logical_stage_to_ranks) or [0]
    first_logical_stage = logical_stage_ids[0]
    last_logical_stage = logical_stage_ids[-1]
    
    return LayerOwnership(
        owners_by_layer=new_owners_by_layer,
        stage_to_ranks=new_stage_to_ranks,
        logical_stage_to_ranks=new_logical_stage_to_ranks,
        logical_stage_to_stage_keys=new_logical_stage_to_stage_keys,
        layer_to_logical_stage=ownership.layer_to_logical_stage,  # Layer mapping doesn't change
        rank_to_stage=new_rank_to_stage,
        first_stage_key=first_stage,
        last_stage_key=last_stage,
        first_logical_stage=first_logical_stage,
        last_logical_stage=last_logical_stage,
    )


def _infer_hetero_pp_size(keys: Iterable[StageKey]) -> Tuple[bool, int]:
    """Return (is_heterogeneous, pp_size) from stage keys."""
    keys_list = list(keys)
    is_hetero = any(isinstance(k, tuple) for k in keys_list)
    unique = set(k[1] if isinstance(k, tuple) else k for k in keys_list) if is_hetero else set(keys_list)
    return is_hetero, len(unique) if unique else 1


@dataclasses.dataclass
class MinimalTopologySnapshot:
    """Lightweight snapshot for fault recovery; enough for StateMigrationService.prepare()."""
    
    stage_to_ranks: Dict[StageKey, Tuple[int, ...]]
    rank_to_stage: Dict[int, StageKey]
    is_heterogeneous_pp: bool = False
    pipeline_replicas: None = None
    mpu_data_parallel_world_size: Optional[int] = None
    mpu_pipeline_model_parallel_world_size: Optional[int] = None
    
    @classmethod
    def from_ownership(
        cls,
        ownership: LayerOwnership,
        dp_world_size: Optional[int] = None,
    ) -> "MinimalTopologySnapshot":
        """Build MinimalTopologySnapshot from LayerOwnership."""
        is_hetero, pp_size = _infer_hetero_pp_size(ownership.stage_to_ranks.keys())
        return cls(
            stage_to_ranks=dict(ownership.stage_to_ranks),
            rank_to_stage=dict(ownership.rank_to_stage),
            is_heterogeneous_pp=is_hetero,
            pipeline_replicas=None,
            mpu_data_parallel_world_size=dp_world_size,
            mpu_pipeline_model_parallel_world_size=pp_size,
        )
