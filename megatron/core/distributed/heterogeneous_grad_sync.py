"""Heterogeneous Pipeline Gradient Synchronization.

This module implements parameter-wise (or bucket-wise) gradient synchronization
for heterogeneous pipeline parallelism, where different DP replicas have
different PP depths.

Key insight: When PP depths differ across replicas (e.g., PP=8 vs PP=7),
stage-aligned DP all-reduce breaks down. Instead, we sync gradients based on
parameter ownership: for each layer/bucket, we identify which ranks own it
across all replicas and create a process group for those specific ranks.
"""

import logging
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.distributed as dist

from ..dynamic_topology.heterogeneous_pipeline import (
    GradSyncPlan,
    HeterogeneousRoutePlan,
    PipelineReplicaSpec,
    SyncBucket,
)

logger = logging.getLogger(__name__)


class HeterogeneousGradSynchronizer:
    """Manages gradient synchronization for heterogeneous pipeline parallelism.
    
    This class handles the complexity of gradient all-reduce when different
    DP replicas have different PP depths. Instead of the traditional
    "stage-aligned DP group" approach, it uses "parameter owner groups".
    
    For each parameter bucket:
    1. Identify which ranks own this bucket across all replicas
    2. Create/use a process group containing exactly those ranks
    3. All-reduce gradients within that group
    
    Attributes:
        grad_sync_plan: The GradSyncPlan defining bucket ownership
        my_rank: Current process's global rank
        my_buckets: List of bucket IDs this rank is responsible for
        bucket_to_pg: Mapping from bucket_id to process group
    """
    
    def __init__(
        self,
        grad_sync_plan: GradSyncPlan,
        my_rank: int,
    ):
        """Initialize the heterogeneous gradient synchronizer.
        
        Args:
            grad_sync_plan: Plan defining bucket ownership and process groups
            my_rank: Current process's global rank
        """
        self.grad_sync_plan = grad_sync_plan
        self.my_rank = my_rank
        self.my_buckets = grad_sync_plan.get_buckets_for_rank(my_rank)
        
        # Build bucket_id -> pg mapping for quick lookup
        self.bucket_to_pg: Dict[int, Optional[dist.ProcessGroup]] = {}
        for bucket in self.my_buckets:
            self.bucket_to_pg[bucket.bucket_id] = bucket.process_group
        
        # Tracking for async operations
        self._pending_handles: Dict[int, dist.Work] = {}
        
        logger.debug(
            f"[HeteroGradSync] Rank {my_rank} initialized with "
            f"{len(self.my_buckets)} buckets"
        )
    
    def get_pg_for_bucket(self, bucket_id: int) -> Optional[dist.ProcessGroup]:
        """Get the process group for a given bucket.
        
        Args:
            bucket_id: The bucket identifier
            
        Returns:
            ProcessGroup for this bucket's gradient sync, or None if this
            rank doesn't own the bucket
        """
        return self.bucket_to_pg.get(bucket_id)
    
    def sync_bucket_gradients(
        self,
        bucket_id: int,
        grad_tensor: torch.Tensor,
        async_op: bool = False,
    ) -> Optional[dist.Work]:
        """Synchronize gradients for a specific bucket.
        
        Args:
            bucket_id: The bucket to synchronize
            grad_tensor: The gradient tensor for this bucket
            async_op: If True, return immediately with a Work handle
            
        Returns:
            Work handle if async_op=True, None otherwise
        """
        pg = self.get_pg_for_bucket(bucket_id)
        
        if pg is None:
            # This rank doesn't own this bucket, nothing to do
            logger.debug(f"[HeteroGradSync] Rank {self.my_rank} skipping bucket {bucket_id}")
            return None
        
        # Get bucket info for averaging
        bucket = self.grad_sync_plan.buckets[bucket_id]
        num_owners = len(bucket.owners_tuple)
        
        if num_owners == 1:
            # Single owner, no sync needed
            logger.debug(f"[HeteroGradSync] Bucket {bucket_id} has single owner, skipping sync")
            return None
        
        # Perform all-reduce with averaging
        handle = dist.all_reduce(
            grad_tensor,
            op=dist.ReduceOp.SUM,
            group=pg,
            async_op=async_op,
        )
        
        if async_op:
            self._pending_handles[bucket_id] = handle
            return handle
        
        # Synchronous: divide by number of owners for averaging
        grad_tensor.div_(num_owners)
        return None
    
    def sync_all_gradients(
        self,
        bucket_gradients: Dict[int, torch.Tensor],
        async_op: bool = False,
    ) -> List[Optional[dist.Work]]:
        """Synchronize gradients for all buckets this rank owns.
        
        Args:
            bucket_gradients: Mapping from bucket_id to gradient tensor
            async_op: If True, operations are asynchronous
            
        Returns:
            List of Work handles if async_op=True
        """
        handles = []
        for bucket_id, grad_tensor in bucket_gradients.items():
            if bucket_id in self.bucket_to_pg:
                handle = self.sync_bucket_gradients(bucket_id, grad_tensor, async_op)
                handles.append(handle)
        return handles
    
    def wait_all(self) -> None:
        """Wait for all pending async gradient sync operations."""
        for bucket_id, handle in self._pending_handles.items():
            if handle is not None:
                handle.wait()
                # Apply averaging after sync completes
                bucket = self.grad_sync_plan.buckets[bucket_id]
                # Note: The actual gradient tensor division would need to be
                # tracked separately in practice
        self._pending_handles.clear()


def build_heterogeneous_grad_sync_plan(
    het_plan: HeterogeneousRoutePlan,
    param_to_layer: Dict[torch.nn.Parameter, int],
    build_pg: bool = False,
    my_rank: Optional[int] = None,
) -> Tuple[GradSyncPlan, Dict[torch.nn.Parameter, int]]:
    """Build gradient sync plan from a heterogeneous route plan.
    
    This function analyzes the heterogeneous pipeline topology and creates
    a GradSyncPlan that specifies how gradients should be synchronized.
    
    Args:
        het_plan: The heterogeneous route plan
        param_to_layer: Mapping from parameters to their layer indices
        build_pg: Whether to create process groups
        my_rank: Current rank (optional, will be inferred if not provided)

    Returns:
        Tuple of (GradSyncPlan, param_to_bucket mapping)
    """
    # Get current rank if not provided
    if my_rank is None:
        import torch.distributed as dist
        my_rank = dist.get_rank()

    if build_pg:
        raise RuntimeError(
            "Process-group construction for heterogeneous GradSyncPlan must occur during "
            "orchestrator snapshot build. Do not request build_pg=True here."
        )

    # Build the sync plan from replica specs
    grad_sync_plan = het_plan.grad_sync_plan
    if grad_sync_plan is None:
        grad_sync_plan = het_plan.build_grad_sync_plan(build_pg)
    
    if not grad_sync_plan:
        raise RuntimeError(
            "GradSyncPlan is missing process groups. Ensure heterogeneous PGs are built "
            "during orchestrator Phase A before instantiating heterogeneous DDP."
        )
    # Check that multi-owner buckets have process groups where expected
    # For multi-owner buckets, process_group should be None only if current rank is not in owners_tuple
    missing_multi_pg = any(
        len(bucket.owners_tuple) > 1 and bucket.process_group is None and my_rank in bucket.owners_tuple
        for bucket in grad_sync_plan.buckets
    )
    if missing_multi_pg:
        raise RuntimeError(
            f"GradSyncPlan is missing multi-owner process groups for rank {my_rank}. "
            "Ensure heterogeneous PGs are built during orchestrator Phase A before instantiating heterogeneous DDP."
        )
    
    # Map parameters to buckets based on their layer indices
    param_to_bucket: Dict[torch.nn.Parameter, int] = {}
    for param, layer_idx in param_to_layer.items():
        # Find which bucket this layer belongs to
        for bucket in grad_sync_plan.buckets:
            if bucket.layer_range[0] <= layer_idx < bucket.layer_range[1]:
                param_to_bucket[param] = bucket.bucket_id
                bucket.params.append(param)
                break
    
    return grad_sync_plan, param_to_bucket


class HeterogeneousBucketManager:
    """Manages gradient buckets for heterogeneous PP gradient synchronization.
    
    This class extends the standard DDP bucket concept to support heterogeneous
    pipelines. Instead of using a single DP group for all buckets, each bucket
    has its own process group based on parameter ownership.
    
    The key constraint: A bucket must be entirely owned by a single rank within
    each replica. If a layer spans multiple stages, buckets must be split.
    """
    
    def __init__(
        self,
        grad_sync_plan: GradSyncPlan,
        my_rank: int,
        bucket_size: int = 40_000_000,
    ):
        """Initialize the bucket manager.
        
        Args:
            grad_sync_plan: Plan defining bucket ownership
            my_rank: Current process's global rank  
            bucket_size: Target bucket size in elements
        """
        self.grad_sync_plan = grad_sync_plan
        self.my_rank = my_rank
        self.bucket_size = bucket_size
        
        # Mapping from sync bucket to DDP-style grad bucket
        self.sync_bucket_to_grad_buckets: Dict[int, List[int]] = {}
        
        # Grad bucket info
        self.grad_buckets: List[_HeterogeneousGradBucket] = []
        self.param_to_grad_bucket: Dict[torch.nn.Parameter, int] = {}
        
        # Synchronizer for performing actual gradient sync
        self.synchronizer = HeterogeneousGradSynchronizer(grad_sync_plan, my_rank)
    
    def register_params(
        self,
        params: List[torch.nn.Parameter],
        param_to_sync_bucket: Dict[torch.nn.Parameter, int],
    ) -> None:
        """Register parameters and create gradient buckets.
        
        Args:
            params: List of parameters to register
            param_to_sync_bucket: Mapping from param to sync bucket ID
        """
        # Group parameters by their sync bucket
        bucket_to_params: Dict[int, List[torch.nn.Parameter]] = {}
        for param in params:
            bucket_id = param_to_sync_bucket.get(param)
            if bucket_id is not None:
                if bucket_id not in bucket_to_params:
                    bucket_to_params[bucket_id] = []
                bucket_to_params[bucket_id].append(param)
        
        # Create grad buckets for each sync bucket
        grad_bucket_id = 0
        for sync_bucket_id, bucket_params in bucket_to_params.items():
            sync_bucket = self.grad_sync_plan.buckets[sync_bucket_id]
            
            # Check if this rank owns this sync bucket
            if self.my_rank not in sync_bucket.owners_tuple:
                continue
            
            # Split into smaller grad buckets if needed
            current_bucket_params = []
            current_bucket_numel = 0
            
            for param in bucket_params:
                param_numel = param.numel()
                
                if current_bucket_numel + param_numel > self.bucket_size and current_bucket_params:
                    # Create a new grad bucket
                    grad_bucket = _HeterogeneousGradBucket(
                        bucket_id=grad_bucket_id,
                        sync_bucket_id=sync_bucket_id,
                        params=current_bucket_params,
                        process_group=sync_bucket.process_group,
                        owners_tuple=sync_bucket.owners_tuple,
                    )
                    self.grad_buckets.append(grad_bucket)
                    
                    for p in current_bucket_params:
                        self.param_to_grad_bucket[p] = grad_bucket_id
                    
                    if sync_bucket_id not in self.sync_bucket_to_grad_buckets:
                        self.sync_bucket_to_grad_buckets[sync_bucket_id] = []
                    self.sync_bucket_to_grad_buckets[sync_bucket_id].append(grad_bucket_id)
                    
                    grad_bucket_id += 1
                    current_bucket_params = []
                    current_bucket_numel = 0
                
                current_bucket_params.append(param)
                current_bucket_numel += param_numel
            
            # Create final bucket for remaining params
            if current_bucket_params:
                grad_bucket = _HeterogeneousGradBucket(
                    bucket_id=grad_bucket_id,
                    sync_bucket_id=sync_bucket_id,
                    params=current_bucket_params,
                    process_group=sync_bucket.process_group,
                    owners_tuple=sync_bucket.owners_tuple,
                )
                self.grad_buckets.append(grad_bucket)
                
                for p in current_bucket_params:
                    self.param_to_grad_bucket[p] = grad_bucket_id
                
                if sync_bucket_id not in self.sync_bucket_to_grad_buckets:
                    self.sync_bucket_to_grad_buckets[sync_bucket_id] = []
                self.sync_bucket_to_grad_buckets[sync_bucket_id].append(grad_bucket_id)
                
                grad_bucket_id += 1
    
    def get_pg_for_param(self, param: torch.nn.Parameter) -> Optional[dist.ProcessGroup]:
        """Get the process group for a parameter's gradient sync.
        
        Args:
            param: The parameter
            
        Returns:
            ProcessGroup for this parameter's bucket
        """
        bucket_id = self.param_to_grad_bucket.get(param)
        if bucket_id is None:
            return None
        return self.grad_buckets[bucket_id].process_group


class _HeterogeneousGradBucket:
    """A gradient bucket for heterogeneous PP.
    
    Similar to standard DDP buckets but includes the process group
    for gradient synchronization.
    """
    
    def __init__(
        self,
        bucket_id: int,
        sync_bucket_id: int,
        params: List[torch.nn.Parameter],
        process_group: Optional[dist.ProcessGroup],
        owners_tuple: Tuple[int, ...],
    ):
        self.bucket_id = bucket_id
        self.sync_bucket_id = sync_bucket_id
        self.params = params
        self.process_group = process_group
        self.owners_tuple = owners_tuple
        
        # Compute total numel
        self.numel = sum(p.numel() for p in params)
        
        # Tracking for gradient accumulation
        self.params_with_grad: Set[torch.nn.Parameter] = set()
        self.grad_data: Optional[torch.Tensor] = None
        
    @property
    def num_owners(self) -> int:
        return len(self.owners_tuple)
    
    def is_ready(self) -> bool:
        """Check if all params in this bucket have gradients ready."""
        return len(self.params_with_grad) == len(self.params)
    
    def reset(self) -> None:
        """Reset bucket state for next iteration."""
        self.params_with_grad.clear()
