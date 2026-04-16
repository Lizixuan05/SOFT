"""Builder for heterogeneous pipeline topology snapshots.

Builds ParallelTopologySnapshot from HeterogeneousRoutePlan (different PP depths per DP replica).
"""

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import torch.distributed as dist

from .snapshot import ParallelTopologySnapshot
from .heterogeneous_pipeline import (
    GradSyncPlan,
    HeterogeneousRoutePlan,
    _ordered_pg_creation_barrier,
)
from .builder import _split_or_new_group, _collect_all_process_groups

logger = logging.getLogger(__name__)


def build_heterogeneous_topology_snapshot(
    het_plan: HeterogeneousRoutePlan,
    *,
    parent_pg: dist.ProcessGroup,
    training_ranks: Optional[Sequence[int]] = None,
    build_pg: bool = True,
    use_split_group: Optional[bool] = False,  # Disable split_group for heterogeneous topologies
    strict_mode: bool = True,
) -> ParallelTopologySnapshot:
    """Build a topology snapshot from a heterogeneous route plan.
    
    This function creates a ParallelTopologySnapshot that supports different
    PP depths across DP replicas. The key differences from standard snapshot:
    
    1. Each replica has its own pipeline groups and P2P communicators
    2. Gradient sync uses bucket-specific process groups based on parameter ownership
    3. The snapshot tracks per-replica metadata
    
    Args:
        het_plan: The heterogeneous route plan
        parent_pg: Parent process group (TrainingWorld)
        training_ranks: Optional training ranks list (not used; hetero plans
            carry explicit global ranks)
        build_pg: Whether to build process groups
        use_split_group: Whether to use split_group API when available
        strict_mode: If True, raise errors on failures
        
    Returns:
        ParallelTopologySnapshot configured for heterogeneous PP
    """
    use_split_group = use_split_group if use_split_group is not None else False
    if not build_pg:
        raise NotImplementedError("build_pg=False not supported for heterogeneous builder")

    world_size = dist.get_world_size(parent_pg)
    my_rank = dist.get_rank(parent_pg)
    het_plan.validate()
    my_replica = het_plan.get_replica_for_rank(my_rank)
    my_replica_id = my_replica.replica_id if my_replica else None
    my_stage = my_replica.get_stage_for_rank(my_rank) if my_replica else None

    rank_to_stage: Dict[int, int] = {}
    for replica in het_plan.replicas:
        for stage in replica.stages:
            for rank in stage.global_ranks:
                rank_to_stage[rank] = stage.stage_id
    world_to_local = {rank: rank for rank in range(world_size)}
    sorted_replicas = sorted(het_plan.replicas, key=lambda r: r.replica_id)

    replica_pipeline_groups: Dict[int, dist.ProcessGroup] = {}
    replica_pp_groups: Dict[int, Dict[Tuple[int, int], dist.ProcessGroup]] = {}
    my_pp_group: Optional[dist.ProcessGroup] = None
    my_pp_rank: Optional[int] = my_stage.stage_id if my_stage else None

    for replica in sorted_replicas:
        all_replica_ranks = sorted(replica.all_ranks)
        if all_replica_ranks:
            _ordered_pg_creation_barrier(
                f"hetero_pg_pipeline_replica_{replica.replica_id}", parent_pg,
            )
            pg = _split_or_new_group(
                parent_pg,
                [world_to_local[r] for r in all_replica_ranks],
                use_split_group=use_split_group,
                strict_mode=strict_mode,
                global_ranks=all_replica_ranks,
            )
            if pg is not None:
                replica_pipeline_groups[replica.replica_id] = pg
                if my_rank in all_replica_ranks:
                    my_pp_group = pg
        pp_groups_for_replica: Dict[Tuple[int, int], dist.ProcessGroup] = {}
        for stage_id in range(len(replica.stages) - 1):
            src_stage, dst_stage = replica.stages[stage_id], replica.stages[stage_id + 1]
            edge_ranks = sorted(set(src_stage.global_ranks + dst_stage.global_ranks))
            _ordered_pg_creation_barrier(
                f"hetero_pg_edge_{replica.replica_id}_{stage_id}_{stage_id + 1}",
                parent_pg,
            )
            pg = _split_or_new_group(
                parent_pg,
                [world_to_local[r] for r in edge_ranks],
                use_split_group=use_split_group,
                strict_mode=strict_mode,
                global_ranks=edge_ranks,
            )
            if pg is not None:
                pp_groups_for_replica[(stage_id, stage_id + 1)] = pg
        replica_pp_groups[replica.replica_id] = pp_groups_for_replica

    grad_sync_plan = het_plan.build_grad_sync_plan(build_pg=False)
    bucket_sync_groups: Dict[Tuple[int, ...], dist.ProcessGroup] = {}
    layer_to_owner: Dict[Tuple[int, int], int] = {}
    for replica in het_plan.replicas:
        for stage in replica.stages:
            for layer_idx in range(stage.layer_range[0], stage.layer_range[1]):
                owner_rank = stage.global_ranks[0] if stage.global_ranks else None
                if owner_rank is not None:
                    layer_to_owner[(replica.replica_id, layer_idx)] = owner_rank

    dp_global_ranks: Optional[List[int]] = None
    my_dp_group: Optional[dist.ProcessGroup] = None
    if grad_sync_plan:
        sorted_owners_tuples = sorted(
            {b.owners_tuple for b in grad_sync_plan.buckets if len(b.owners_tuple) > 1},
            key=lambda x: x,
        )
        logger.debug(
            "[HeteroBuilder] Rank %s creating %s DP groups: %s",
            my_rank, len(sorted_owners_tuples), sorted_owners_tuples,
        )
        for owners_tuple in sorted_owners_tuples:
            dp_group_ranks = sorted(owners_tuple)
            _ordered_pg_creation_barrier(
                f"hetero_pg_dp_{'_'.join(map(str, owners_tuple))}", parent_pg,
            )
            pg = _split_or_new_group(
                parent_pg,
                [world_to_local[r] for r in dp_group_ranks],
                use_split_group=use_split_group,
                strict_mode=strict_mode,
                global_ranks=dp_group_ranks,
            )
            bucket_sync_groups[owners_tuple] = pg
            grad_sync_plan.owners_tuple_to_pg[owners_tuple] = pg
            for bucket in grad_sync_plan.buckets:
                if bucket.owners_tuple == owners_tuple:
                    bucket.process_group = pg
            if pg is not None and my_rank in dp_group_ranks:
                my_dp_group = pg
                dp_global_ranks = dp_group_ranks
        if my_dp_group is None:
            my_sync_ranks = {
                r for b in grad_sync_plan.buckets if my_rank in b.owners_tuple
                for r in b.owners_tuple
            }
            if my_sync_ranks:
                dp_global_ranks = sorted(my_sync_ranks)

    my_tp_group: Optional[dist.ProcessGroup] = None
    tp_global_ranks: Optional[List[int]] = None
    for replica in sorted_replicas:
        for stage in replica.stages:
            tp_ranks = sorted(stage.global_ranks)
            if not tp_ranks:
                continue
            _ordered_pg_creation_barrier(
                f"hetero_pg_tp_replica_{replica.replica_id}_stage_{stage.stage_id}",
                parent_pg,
            )
            pg = _split_or_new_group(
                parent_pg,
                [world_to_local[r] for r in tp_ranks],
                use_split_group=use_split_group,
                strict_mode=strict_mode,
                global_ranks=tp_ranks,
            )
            if pg is not None and my_rank in tp_ranks:
                my_tp_group = pg
                tp_global_ranks = tp_ranks

    my_mp_group: Optional[dist.ProcessGroup] = None
    model_parallel_global_ranks: Optional[List[int]] = None
    for replica in sorted_replicas:
        mp_ranks = sorted(replica.all_ranks)
        if not mp_ranks:
            continue
        replica_pg = replica_pipeline_groups.get(replica.replica_id)
        if replica_pg is None:
            _ordered_pg_creation_barrier(
                f"hetero_pg_mp_replica_{replica.replica_id}", parent_pg,
            )
            replica_pg = _split_or_new_group(
                parent_pg,
                [world_to_local[r] for r in mp_ranks],
                use_split_group=use_split_group,
                strict_mode=strict_mode,
                global_ranks=mp_ranks,
            )
            if replica_pg is not None:
                replica_pipeline_groups[replica.replica_id] = replica_pg
        if my_rank in mp_ranks and replica_pg is not None:
            my_mp_group = replica_pg
            model_parallel_global_ranks = mp_ranks

    pp_size = my_replica.pp_size if my_replica else 1
    tp_size = len(my_stage.global_ranks) if my_stage else 1
    dp_size = len(dp_global_ranks) if dp_global_ranks else 1
    dp_rank = dp_global_ranks.index(my_rank) if dp_global_ranks and my_rank in dp_global_ranks else 0
    tp_rank = tp_global_ranks.index(my_rank) if tp_global_ranks and my_rank in tp_global_ranks else 0

    embedding_ranks: List[int] = []
    position_embedding_ranks: List[int] = []
    for replica in het_plan.replicas:
        if replica.stages:
            if replica.stages[0].global_ranks:
                embedding_ranks.append(replica.stages[0].global_ranks[0])
            if replica.stages[-1].global_ranks:
                position_embedding_ranks.append(replica.stages[-1].global_ranks[-1])
    embedding_group: Optional[dist.ProcessGroup] = None
    position_embedding_group: Optional[dist.ProcessGroup] = None
    if embedding_ranks:
        emb_ranks = sorted(set(embedding_ranks))
        embedding_group = _split_or_new_group(
            parent_pg,
            [world_to_local[r] for r in emb_ranks],
            use_split_group=use_split_group,
            strict_mode=strict_mode,
            global_ranks=emb_ranks,
        )
    if position_embedding_ranks:
        pos_ranks = sorted(set(position_embedding_ranks))
        position_embedding_group = _split_or_new_group(
            parent_pg,
            [world_to_local[r] for r in pos_ranks],
            use_split_group=use_split_group,
            strict_mode=strict_mode,
            global_ranks=pos_ranks,
        )

    # Loss reduction: all-reduce loss across last-stage ranks only (one per replica). Required for
    # heterogeneous so that only ranks that compute loss participate (e.g. 2+1 -> ranks 1 and 2).
    # All ranks must participate in new_group (c10d requirement); ranks not in the group still call it.
    loss_reduction_group: Optional[dist.ProcessGroup] = None
    last_stage_ranks = sorted(
        replica.stages[-1].global_ranks[0]
        for replica in sorted_replicas
        if replica.stages and replica.stages[-1].global_ranks
    )
    if last_stage_ranks:
        _ordered_pg_creation_barrier("hetero_pg_loss_reduction", parent_pg)
        loss_reduction_group = _split_or_new_group(
            parent_pg,
            [world_to_local[r] for r in last_stage_ranks],
            use_split_group=use_split_group,
            strict_mode=strict_mode,
            global_ranks=last_stage_ranks,
        )

    all_pgs = _collect_all_process_groups(
        replica_pipeline_groups.values(),
        [pg for groups in replica_pp_groups.values() for pg in groups.values()],
        bucket_sync_groups.values(),
        my_pp_group,
        my_dp_group,
        my_tp_group,
        my_mp_group,
        embedding_group,
        position_embedding_group,
        loss_reduction_group,
    )
    context_parallel_group = None
    data_parallel_group_with_cp = None
    intra_partial_data_parallel_group_with_cp = None
    data_parallel_group_with_cp_gloo = None
    intra_partial_data_parallel_group_with_cp_gloo = None
    hierarchical_context_parallel_groups: List[dist.ProcessGroup] = []
    context_parallel_global_ranks: Optional[List[int]] = None
    data_parallel_global_ranks_with_cp: Optional[List[int]] = None

    pipeline_global_ranks: List[int] = []
    if my_replica:
        for stage in my_replica.stages:
            pipeline_global_ranks.extend(sorted(stage.global_ranks))
    training_ranks = tuple(sorted(het_plan.all_ranks))
    my_pp_groups = replica_pp_groups.get(my_replica_id, {}) if my_replica_id is not None else {}

    snapshot = ParallelTopologySnapshot(
        topo_id=het_plan.topo_id,
        tensor_model_parallel_group=my_tp_group,
        pipeline_model_parallel_group=my_pp_group,
        model_parallel_group=my_mp_group,
        data_parallel_group=my_dp_group,
        context_parallel_group=context_parallel_group,
        data_parallel_group_with_cp=data_parallel_group_with_cp,
        intra_partial_data_parallel_group_with_cp=intra_partial_data_parallel_group_with_cp,
        data_parallel_group_with_cp_gloo=data_parallel_group_with_cp_gloo,
        intra_partial_data_parallel_group_with_cp_gloo=intra_partial_data_parallel_group_with_cp_gloo,
        hierarchical_context_parallel_groups=hierarchical_context_parallel_groups,
        embedding_group=embedding_group,
        position_embedding_group=position_embedding_group,
        pipeline_global_ranks=pipeline_global_ranks,
        data_parallel_global_ranks=dp_global_ranks,
        tensor_model_parallel_global_ranks=tp_global_ranks,
        model_parallel_global_ranks=model_parallel_global_ranks,
        context_parallel_global_ranks=context_parallel_global_ranks,
        data_parallel_global_ranks_with_cp=data_parallel_global_ranks_with_cp,
        embedding_global_ranks=sorted(set(embedding_ranks)) if embedding_ranks else None,
        position_embedding_global_ranks=sorted(set(position_embedding_ranks)) if position_embedding_ranks else None,
        mpu_pipeline_model_parallel_world_size=pp_size,
        mpu_pipeline_model_parallel_rank=my_pp_rank,
        mpu_tensor_model_parallel_world_size=tp_size,
        mpu_tensor_model_parallel_rank=tp_rank,
        mpu_data_parallel_world_size=dp_size,
        mpu_data_parallel_rank=dp_rank,
        expert_model_parallel_group=None,
        expert_tensor_parallel_group=None,
        expert_tensor_and_model_parallel_group=None,
        expert_tensor_model_pipeline_parallel_group=None,
        expert_data_parallel_group=None,
        expert_data_parallel_group_gloo=None,
        intra_partial_expert_data_parallel_group=None,
        intra_partial_expert_data_parallel_group_gloo=None,
        inter_partial_expert_data_parallel_group=None,
        mpu_expert_model_parallel_world_size=1,
        mpu_expert_model_parallel_rank=0,
        mpu_expert_tensor_parallel_world_size=None,
        mpu_expert_tensor_parallel_rank=None,
        pp_groups=my_pp_groups,
        pp_state_groups=my_pp_groups,
        pp_stage_pairs=my_pp_groups,
        pp_state_stage_pairs=my_pp_groups,
        rank_to_stage=rank_to_stage,
        world_size=world_size,
        all_process_groups=tuple(all_pgs),
        root_training_group=parent_pg,
        root_training_group_ranks=training_ranks,
        is_training_rank=my_rank in training_ranks,
        is_heterogeneous_pp=het_plan.is_heterogeneous,
        pipeline_replicas=tuple(het_plan.replicas),
        grad_sync_plan=grad_sync_plan,
        replica_pp_groups=replica_pp_groups,
        my_replica_id=my_replica_id,
        replica_pipeline_groups=replica_pipeline_groups,
        layer_to_owner=layer_to_owner,
        bucket_sync_groups=bucket_sync_groups,
        het_plan=het_plan,
        loss_reduction_group=loss_reduction_group,
    )
    return snapshot

