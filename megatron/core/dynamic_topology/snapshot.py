"""Immutable topology snapshot: process groups, rank mappings, heterogeneous PP support."""

from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Tuple, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .heterogeneous_pipeline import (
        GradSyncPlan,
        HeterogeneousRoutePlan,
        PipelineReplicaSpec,
    )


@dataclass(frozen=True, slots=True)
class ParallelTopologySnapshot:
    """Immutable snapshot of process groups and rank mappings for one topology."""

    topo_id: int
    tensor_model_parallel_group: Optional[torch.distributed.ProcessGroup] = None
    pipeline_model_parallel_group: Optional[torch.distributed.ProcessGroup] = None
    model_parallel_group: Optional[torch.distributed.ProcessGroup] = None
    data_parallel_group: Optional[torch.distributed.ProcessGroup] = None
    context_parallel_group: Optional[torch.distributed.ProcessGroup] = None
    data_parallel_group_gloo: Optional[torch.distributed.ProcessGroup] = None
    data_parallel_group_with_cp_gloo: Optional[torch.distributed.ProcessGroup] = None
    embedding_group: Optional[torch.distributed.ProcessGroup] = None
    position_embedding_group: Optional[torch.distributed.ProcessGroup] = None
    tensor_and_data_parallel_group: Optional[torch.distributed.ProcessGroup] = None
    tensor_and_context_parallel_group: Optional[torch.distributed.ProcessGroup] = None
    tensor_and_data_parallel_group_with_cp: Optional[torch.distributed.ProcessGroup] = None
    data_parallel_group_with_cp: Optional[torch.distributed.ProcessGroup] = None
    intra_partial_data_parallel_group_with_cp: Optional[torch.distributed.ProcessGroup] = None
    intra_partial_data_parallel_group_with_cp_gloo: Optional[torch.distributed.ProcessGroup] = None
    expert_model_parallel_group: Optional[torch.distributed.ProcessGroup] = None
    expert_tensor_parallel_group: Optional[torch.distributed.ProcessGroup] = None
    expert_tensor_and_model_parallel_group: Optional[torch.distributed.ProcessGroup] = None
    expert_tensor_model_pipeline_parallel_group: Optional[torch.distributed.ProcessGroup] = None
    expert_data_parallel_group: Optional[torch.distributed.ProcessGroup] = None
    expert_data_parallel_group_gloo: Optional[torch.distributed.ProcessGroup] = None
    intra_partial_expert_data_parallel_group: Optional[torch.distributed.ProcessGroup] = None
    intra_partial_expert_data_parallel_group_gloo: Optional[torch.distributed.ProcessGroup] = None
    inter_partial_expert_data_parallel_group: Optional[torch.distributed.ProcessGroup] = None
    hierarchical_context_parallel_groups: Optional[List[torch.distributed.ProcessGroup]] = None
    intra_distributed_optimizer_instance_group: Optional[torch.distributed.ProcessGroup] = None
    embedding_global_ranks: Optional[List[int]] = None
    position_embedding_global_ranks: Optional[List[int]] = None
    pipeline_global_ranks: Optional[List[int]] = None
    data_parallel_global_ranks: Optional[List[int]] = None
    tensor_model_parallel_global_ranks: Optional[List[int]] = None
    model_parallel_global_ranks: Optional[List[int]] = None
    context_parallel_global_ranks: Optional[List[int]] = None
    data_parallel_global_ranks_with_cp: Optional[List[int]] = None
    mpu_tensor_model_parallel_world_size: Optional[int] = None
    mpu_pipeline_model_parallel_world_size: Optional[int] = None
    mpu_data_parallel_world_size: Optional[int] = None
    mpu_data_parallel_rank: Optional[int] = None
    mpu_tensor_model_parallel_rank: Optional[int] = None
    mpu_pipeline_model_parallel_rank: Optional[int] = None
    mpu_expert_model_parallel_world_size: Optional[int] = None
    mpu_expert_model_parallel_rank: Optional[int] = None
    mpu_expert_tensor_parallel_world_size: Optional[int] = None
    mpu_expert_tensor_parallel_rank: Optional[int] = None
    virtual_pipeline_model_parallel_rank: Optional[int] = None
    virtual_pipeline_model_parallel_world_size: Optional[int] = None
    pp_stage_pairs: Mapping[Tuple[int, int], torch.distributed.ProcessGroup] = None
    pp_state_stage_pairs: Mapping[Tuple[int, int], torch.distributed.ProcessGroup] = None
    pp_groups: Mapping[Tuple[int, int], torch.distributed.ProcessGroup] = None
    pp_state_groups: Mapping[Tuple[int, int], torch.distributed.ProcessGroup] = None
    rank_to_stage: Mapping[int, int] = None
    world_size: int = 0
    all_process_groups: Tuple[torch.distributed.ProcessGroup, ...] = None
    root_training_group: Optional[torch.distributed.ProcessGroup] = None
    root_training_group_ranks: Optional[Tuple[int, ...]] = None
    is_training_rank: bool = True
    is_heterogeneous_pp: bool = False
    pipeline_replicas: Optional[Tuple[Any, ...]] = None
    grad_sync_plan: Optional[Any] = None
    replica_pp_groups: Optional[Mapping[int, Mapping[Tuple[int, int], torch.distributed.ProcessGroup]]] = None
    my_replica_id: Optional[int] = None
    replica_pipeline_groups: Optional[Mapping[int, torch.distributed.ProcessGroup]] = None
    layer_to_owner: Optional[Mapping[Tuple[int, int], int]] = None
    bucket_sync_groups: Optional[Mapping[Tuple[int, ...], torch.distributed.ProcessGroup]] = None
    het_plan: Optional[Any] = None
    # For heterogeneous PP: PG of last-stage ranks only (one per replica); used for loss allreduce.
    loss_reduction_group: Optional[torch.distributed.ProcessGroup] = None

    def __post_init__(self):
        """Set None mappings/tuples to empty defaults (frozen dataclass uses object.__setattr__)."""
        defaults = [
            ('all_process_groups', ()), ('pp_stage_pairs', {}), ('pp_state_stage_pairs', {}),
            ('pp_groups', {}), ('pp_state_groups', {}), ('rank_to_stage', {}),
            ('replica_pp_groups', {}), ('replica_pipeline_groups', {}), ('layer_to_owner', {}),
            ('bucket_sync_groups', {}),
        ]
        for name, default in defaults:
            if getattr(self, name) is None:
                object.__setattr__(self, name, default)

