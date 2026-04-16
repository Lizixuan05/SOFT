"""Heterogeneous pipeline: different PP depths per DP replica (e.g. PP=8 and PP=7).

Provides PipelineReplicaSpec, HeterogeneousRoutePlan, GradSyncPlan, SyncBucket,
compute_layer_distribution, create_heterogeneous_route_plan, pg_build_guard, _ordered_pg_creation_barrier.
"""

import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.distributed as dist


@dataclass
class StageSpec:
    """Single pipeline stage: stage_id, global_ranks, layer_range [start,end), prev_rank, next_rank."""
    stage_id: int
    global_ranks: List[int]
    layer_range: Tuple[int, int]  # [start, end) - exclusive end
    prev_rank: Optional[int] = None
    next_rank: Optional[int] = None
    
    @property
    def num_layers(self) -> int:
        return self.layer_range[1] - self.layer_range[0]


@dataclass
class PipelineReplicaSpec:
    """Single pipeline replica (one DP instance): replica_id, pp_size, stages, scheduler_type."""
    replica_id: int
    pp_size: int
    stages: List[StageSpec]
    scheduler_type: str = '1f1b'
    num_microbatches: Optional[int] = None
    micro_batch_size: Optional[int] = None
    
    def __post_init__(self):
        """Validate replica specification."""
        if len(self.stages) != self.pp_size:
            raise ValueError(
                f"Number of stages ({len(self.stages)}) must equal pp_size ({self.pp_size})"
            )
        # Verify stages are properly ordered
        for i, stage in enumerate(self.stages):
            if stage.stage_id != i:
                raise ValueError(f"Stage {i} has incorrect stage_id {stage.stage_id}")
    
    @property
    def all_ranks(self) -> Set[int]:
        return {r for s in self.stages for r in s.global_ranks}
    
    def get_stage_for_rank(self, rank: int) -> Optional[StageSpec]:
        """Get the stage specification for a given global rank."""
        for stage in self.stages:
            if rank in stage.global_ranks:
                return stage
        return None
    
    def get_stage_for_layer(self, layer_idx: int) -> Optional[StageSpec]:
        """Get the stage that owns a given layer index."""
        for stage in self.stages:
            if stage.layer_range[0] <= layer_idx < stage.layer_range[1]:
                return stage
        return None
    
    def get_owner_rank_for_layer(self, layer_idx: int) -> Optional[int]:
        """Primary owner rank for this layer (first rank of owning stage; used for sync)."""
        stage = self.get_stage_for_layer(layer_idx)
        if stage and stage.global_ranks:
            return stage.global_ranks[0]
        return None


@dataclass
class SyncBucket:
    """Gradient sync bucket: layer_range, owners_tuple, process_group (set by builder), params."""
    bucket_id: int
    layer_range: Tuple[int, int]  # [start, end) - exclusive end
    owners_tuple: Tuple[int, ...]  # Sorted by replica_id
    process_group: Optional[dist.ProcessGroup] = None
    params: List[torch.nn.Parameter] = field(default_factory=list)
    
    @property
    def num_layers(self) -> int:
        return self.layer_range[1] - self.layer_range[0]


@dataclass
class GradSyncPlan:
    """Gradient sync plan: buckets, bucket_id_to_owners, owners_tuple_to_pg (filled by builder), rank_to_buckets."""
    buckets: List[SyncBucket]
    bucket_id_to_owners: Dict[int, Tuple[int, ...]]
    owners_tuple_to_pg: Dict[Tuple[int, ...], dist.ProcessGroup]
    rank_to_buckets: Dict[int, List[int]]
    total_layers: int
    
    @classmethod
    def from_replicas(
        cls,
        replicas: List[PipelineReplicaSpec],
        total_layers: int,
        build_pg: bool = False,
    ) -> 'GradSyncPlan':
        """Build GradSyncPlan from replicas: collect layer boundaries, bucket per interval, owner tuple per bucket. PG creation is done by heterogeneous_builder."""
        boundaries: Set[int] = {0, total_layers}
        for replica in replicas:
            for stage in replica.stages:
                boundaries.add(stage.layer_range[0])
                boundaries.add(stage.layer_range[1])
        sorted_boundaries = sorted(boundaries)
        buckets: List[SyncBucket] = []
        bucket_id_to_owners: Dict[int, Tuple[int, ...]] = {}
        owners_tuple_to_pg: Dict[Tuple[int, ...], dist.ProcessGroup] = {}
        rank_to_buckets: Dict[int, List[int]] = {}
        
        bucket_id = 0
        for i in range(len(sorted_boundaries) - 1):
            start_layer = sorted_boundaries[i]
            end_layer = sorted_boundaries[i + 1]
            
            if start_layer >= end_layer:
                continue
            owners: List[int] = []
            for replica in replicas:
                # Find the stage that owns the start of this range
                owner_rank = replica.get_owner_rank_for_layer(start_layer)
                if owner_rank is not None:
                    owners.append(owner_rank)
            
            if not owners:
                continue
            owners_tuple = tuple(sorted(set(owners)))
            bucket = SyncBucket(
                bucket_id=bucket_id,
                layer_range=(start_layer, end_layer),
                owners_tuple=owners_tuple,
            )
            buckets.append(bucket)
            bucket_id_to_owners[bucket_id] = owners_tuple
            for rank in owners_tuple:
                if rank not in rank_to_buckets:
                    rank_to_buckets[rank] = []
                rank_to_buckets[rank].append(bucket_id)
            
            bucket_id += 1
        
        return cls(
            buckets=buckets,
            bucket_id_to_owners=bucket_id_to_owners,
            owners_tuple_to_pg=owners_tuple_to_pg,
            rank_to_buckets=rank_to_buckets,
            total_layers=total_layers,
        )
    
    def get_buckets_for_rank(self, rank: int) -> List[SyncBucket]:
        if rank not in self.rank_to_buckets:
            return []
        bucket_ids = self.rank_to_buckets[rank]
        return [self.buckets[bid] for bid in bucket_ids]


@dataclass
class HeterogeneousRoutePlan:
    """Route plan for heterogeneous PP: topo_id, replicas, total_layers, grad_sync_plan (lazy), meta."""
    topo_id: str
    replicas: List[PipelineReplicaSpec]
    total_layers: int
    grad_sync_plan: Optional[GradSyncPlan] = None
    meta: Dict[str, object] = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate the plan."""
        if not self.replicas:
            raise ValueError("At least one replica must be specified")
        
        # Verify replicas don't have overlapping ranks
        all_ranks: Set[int] = set()
        for replica in self.replicas:
            replica_ranks = replica.all_ranks
            overlap = all_ranks.intersection(replica_ranks)
            if overlap:
                raise ValueError(
                    f"Ranks {overlap} appear in multiple replicas"
                )
            all_ranks.update(replica_ranks)
    
    @property
    def num_replicas(self) -> int:
        return len(self.replicas)

    @property
    def pp_sizes(self) -> List[int]:
        return [r.pp_size for r in self.replicas]

    @property
    def is_heterogeneous(self) -> bool:
        return len(set(self.pp_sizes)) > 1

    @property
    def all_ranks(self) -> Set[int]:
        return {r for replica in self.replicas for r in replica.all_ranks}
    
    def get_replica_for_rank(self, rank: int) -> Optional[PipelineReplicaSpec]:
        """Get the replica specification for a given rank."""
        for replica in self.replicas:
            if rank in replica.all_ranks:
                return replica
        return None
    
    def get_stage_for_rank(self, rank: int) -> Optional[StageSpec]:
        """Get the stage specification for a given rank."""
        replica = self.get_replica_for_rank(rank)
        if replica:
            return replica.get_stage_for_rank(rank)
        return None
    
    def build_grad_sync_plan(self, build_pg: bool = False) -> GradSyncPlan:
        """Build GradSyncPlan (metadata only; PGs are built by heterogeneous_builder)."""
        if build_pg:
            raise RuntimeError(
                "GradSyncPlan PG construction must be orchestrated by the topology builder. "
                "Request metadata-only planning here."
            )
        if self.grad_sync_plan is None:
            self.grad_sync_plan = GradSyncPlan.from_replicas(
                self.replicas, self.total_layers, build_pg
            )
        return self.grad_sync_plan
    
    def validate(self) -> None:
        """Validate layer coverage per replica. Raises ValueError if invalid."""
        for replica in self.replicas:
            covered_layers = set()
            for stage in replica.stages:
                for layer in range(stage.layer_range[0], stage.layer_range[1]):
                    if layer in covered_layers:
                        raise ValueError(
                            f"Layer {layer} covered by multiple stages in replica {replica.replica_id}"
                        )
                    covered_layers.add(layer)
            
            expected_layers = set(range(self.total_layers))
            if covered_layers != expected_layers:
                missing = expected_layers - covered_layers
                extra = covered_layers - expected_layers
                raise ValueError(
                    f"Replica {replica.replica_id} layer coverage mismatch. "
                    f"Missing: {missing}, Extra: {extra}"
                )


def compute_layer_distribution(total_layers: int, pp_size: int) -> List[Tuple[int, int]]:
    """Distribute layers across pp_size stages. First (pp_size-1) stages get
    total_layers // pp_size each; last stage gets the remainder (align with Megatron).
    Returns list of (start, end) per stage."""
    base_layers = total_layers // pp_size
    remainder = total_layers % pp_size

    layer_ranges = []
    start = 0
    for stage in range(pp_size):
        count = base_layers + (remainder if stage == pp_size - 1 else 0)
        end = start + count
        layer_ranges.append((start, end))
        start = end

    return layer_ranges


def create_heterogeneous_route_plan(
    rank_groups: List[List[int]],
    pp_sizes: List[int],
    total_layers: int,
    topo_id: str = "heterogeneous",
    scheduler_type: str = '1f1b',
) -> HeterogeneousRoutePlan:
    """Build HeterogeneousRoutePlan from rank_groups and pp_sizes (one entry per replica)."""
    if len(rank_groups) != len(pp_sizes):
        raise ValueError("rank_groups and pp_sizes must have the same length")
    
    replicas = []
    for replica_id, (ranks, pp_size) in enumerate(zip(rank_groups, pp_sizes)):
        if len(ranks) % pp_size != 0:
            raise ValueError(
                f"Replica {replica_id}: num_ranks ({len(ranks)}) must be divisible by pp_size ({pp_size})"
            )
        
        layer_ranges = compute_layer_distribution(total_layers, pp_size)
        ranks_per_stage = len(ranks) // pp_size
        stages = []
        for stage_id in range(pp_size):
            stage_ranks = ranks[stage_id * ranks_per_stage:(stage_id + 1) * ranks_per_stage]
            prev_rank = ranks[(stage_id - 1) * ranks_per_stage] if stage_id > 0 else None
            next_rank = ranks[(stage_id + 1) * ranks_per_stage] if stage_id < pp_size - 1 else None
            stage = StageSpec(
                stage_id=stage_id,
                global_ranks=stage_ranks,
                layer_range=layer_ranges[stage_id],
                prev_rank=prev_rank,
                next_rank=next_rank,
            )
            stages.append(stage)
        
        replica = PipelineReplicaSpec(
            replica_id=replica_id,
            pp_size=pp_size,
            stages=stages,
            scheduler_type=scheduler_type,
        )
        replicas.append(replica)
    
    plan = HeterogeneousRoutePlan(
        topo_id=topo_id,
        replicas=replicas,
        total_layers=total_layers,
    )
    plan.validate()
    return plan


_PG_BUILD_GUARD_DEPTH = 0


@contextmanager
def pg_build_guard(reason: str):
    """Mark section as sanctioned PG build window (e.g. orchestrator Phase A)."""
    global _PG_BUILD_GUARD_DEPTH
    _PG_BUILD_GUARD_DEPTH += 1
    try:
        yield
    finally:
        _PG_BUILD_GUARD_DEPTH -= 1


def _ordered_pg_creation_barrier(tag: str, pg: dist.ProcessGroup) -> None:
    """Barrier for ordered PG creation when TORCH_DISTRIBUTED_DEBUG=DETAIL."""
    if os.environ.get("TORCH_DISTRIBUTED_DEBUG", "").lower() != "detail":
        return
    if not dist.is_available() or not dist.is_initialized():
        return
    if pg is None:
        raise RuntimeError(f"Ordered PG creation barrier '{tag}' requires explicit process group")
    try:
        import datetime
        backend = dist.get_backend(pg)
        if hasattr(dist, "monitored_barrier") and backend == "gloo":
            dist.monitored_barrier(
                group=pg, timeout=datetime.timedelta(seconds=120), wait_all_ranks=True
            )
        else:
            dist.barrier(group=pg)
    except Exception as exc:
        raise RuntimeError(f"Ordered PG creation barrier '{tag}' failed: {exc}") from exc
