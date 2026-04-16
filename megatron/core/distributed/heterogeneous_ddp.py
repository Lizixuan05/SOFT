"""Heterogeneous Pipeline Distributed Data Parallel.

This module extends DistributedDataParallel to support heterogeneous pipeline
parallelism where different DP replicas have different PP depths.

The key change from standard DDP:
- Standard DDP: All ranks in the same stage do all-reduce on same DP group
- Heterogeneous DDP: Each bucket has its own process group based on parameter ownership

This enables training with PP=8 and PP=7 replicas simultaneously.
"""

import logging
from contextlib import contextmanager
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.distributed as dist

from .. import parallel_state
from ..transformer.transformer_config import TransformerConfig
from .data_parallel_base import _BaseDataParallel
from .distributed_data_parallel_config import DistributedDataParallelConfig
from .heterogeneous_grad_sync import (
    HeterogeneousBucketManager,
    HeterogeneousGradSynchronizer,
    build_heterogeneous_grad_sync_plan,
)
from ..dynamic_topology.heterogeneous_pipeline import (
    GradSyncPlan,
    HeterogeneousRoutePlan,
    PipelineReplicaSpec,
)

logger = logging.getLogger(__name__)


class HeterogeneousDistributedDataParallel(_BaseDataParallel):
    """DDP wrapper supporting heterogeneous pipeline parallelism.
    
    This class extends the standard Megatron DDP to handle cases where
    different DP replicas have different PP depths. The key insight is that
    gradient synchronization must be done per-bucket with bucket-specific
    process groups, rather than using a single DP group.
    
    When PP depths differ:
    - Layer L might be on stage 2 in PP=8 replica (rank 10)
    - Layer L might be on stage 2 in PP=7 replica (rank 18)
    - Gradients for L should be all-reduced between ranks 10 and 18
    
    This class creates the appropriate process groups and routes gradients.
    
    Args:
        config: Transformer config object
        ddp_config: DDP config object
        module: The model module
        het_plan: Heterogeneous route plan defining replica topologies
        param_to_layer: Mapping from parameters to layer indices
    """
    
    def __init__(
        self,
        config: TransformerConfig,
        ddp_config: DistributedDataParallelConfig,
        module: torch.nn.Module,
        het_plan: HeterogeneousRoutePlan,
        param_to_layer: Optional[Dict[torch.nn.Parameter, int]] = None,
    ):
        super().__init__(config=config, module=module)
        
        self.ddp_config = ddp_config
        self.het_plan = het_plan
        self.my_rank = dist.get_rank()
        
        # Find which replica this rank belongs to
        my_replica = het_plan.get_replica_for_rank(self.my_rank)
        if my_replica is None:
            raise RuntimeError(
                f"Rank {self.my_rank} not found in any replica of the heterogeneous plan"
            )
        self.my_replica_id = my_replica.replica_id
        self.my_pp_size = my_replica.pp_size
        
        # Find my stage within the replica
        my_stage = my_replica.get_stage_for_rank(self.my_rank)
        if my_stage is None:
            raise RuntimeError(
                f"Rank {self.my_rank} not found in any stage of replica {self.my_replica_id}"
            )
        self.my_stage_id = my_stage.stage_id
        self.my_layer_range = my_stage.layer_range
        
        # Build parameter to layer mapping if not provided
        if param_to_layer is None:
            param_to_layer = self._infer_param_to_layer()
        self.param_to_layer = param_to_layer
        
        # Build gradient sync plan
        self.grad_sync_plan, self.param_to_bucket = build_heterogeneous_grad_sync_plan(
            het_plan, param_to_layer, build_pg=False, my_rank=self.my_rank
        )
        
        # Create bucket manager
        self.bucket_manager = HeterogeneousBucketManager(
            self.grad_sync_plan,
            self.my_rank,
            bucket_size=ddp_config.bucket_size or 40_000_000,
        )
        
        # Register parameters with the bucket manager
        trainable_params = [p for p in module.parameters() if p.requires_grad]
        self.bucket_manager.register_params(trainable_params, self.param_to_bucket)
        
        # Initialize main_grad buffers for all parameters
        # This is required for compatibility with Megatron's optimizer and tensor parallel layers
        for param in trainable_params:
            if not hasattr(param, 'main_grad') or param.main_grad is None:
                # Create main_grad buffer with same shape and dtype as param
                # Use float32 if grad_reduce_in_fp32, otherwise use param dtype
                grad_dtype = torch.float32 if ddp_config.grad_reduce_in_fp32 else param.dtype
                param.main_grad = torch.zeros_like(param, dtype=grad_dtype)
                param.grad_added_to_main_grad = False
        
        # Track parameters for gradient hooks
        self.param_to_bucket_group: Dict[torch.nn.Parameter, int] = {}
        for param in trainable_params:
            if param in self.param_to_bucket:
                bucket_id = self.param_to_bucket[param]
                grad_bucket_id = self.bucket_manager.param_to_grad_bucket.get(param)
                if grad_bucket_id is not None:
                    self.param_to_bucket_group[param] = grad_bucket_id
        
        # Register backward hooks for gradient synchronization
        self.grad_accs = []
        self._register_grad_hooks()
        
        # State for gradient sync
        self._pending_grad_syncs: Set[int] = set()
    
    def _infer_param_to_layer(self) -> Dict[torch.nn.Parameter, int]:
        """Infer parameter to layer mapping from module structure.
        
        This assumes a standard transformer structure where layers are
        organized in a sequential manner.
        
        Returns:
            Mapping from parameters to layer indices
        """
        param_to_layer: Dict[torch.nn.Parameter, int] = {}
        
        # Try to find layers in common transformer structures
        layer_modules = []
        
        # Look for common layer container names
        for name in ['layers', 'decoder', 'encoder']:
            if hasattr(self.module, name):
                container = getattr(self.module, name)
                if hasattr(container, 'layers'):
                    layer_modules = list(container.layers)
                elif isinstance(container, (list, torch.nn.ModuleList)):
                    layer_modules = list(container)
                break
        
        # If found layers, map parameters
        if layer_modules:
            for layer_idx, layer in enumerate(layer_modules):
                for param in layer.parameters():
                    if param.requires_grad:
                        param_to_layer[param] = layer_idx
        
        # For params not in layers, assign to layer 0 (e.g., embeddings)
        for param in self.module.parameters():
            if param.requires_grad and param not in param_to_layer:
                param_to_layer[param] = 0
        
        return param_to_layer
    
    def _register_grad_hooks(self) -> None:
        """Register backward hooks for gradient synchronization."""
        for param in self.module.parameters():
            if param.requires_grad and param in self.param_to_bucket_group:
                param_tmp = param.expand_as(param)
                grad_acc = param_tmp.grad_fn.next_functions[0][0]
                grad_acc.register_hook(self._make_backward_post_hook(param))
                self.grad_accs.append(grad_acc)
    
    def _make_backward_post_hook(self, param: torch.nn.Parameter):
        """Create a backward hook for gradient bucket tracking."""
        def hook(*unused):
            if param in self.param_to_bucket_group:
                grad_bucket_id = self.param_to_bucket_group[param]
                grad_bucket = self.bucket_manager.grad_buckets[grad_bucket_id]
                
                # Accumulate gradient to main_grad
                # Only add if not already added (for multi-microbatch scenarios)
                if hasattr(param, 'main_grad') and param.grad is not None:
                    if not getattr(param, 'grad_added_to_main_grad', False) or getattr(param, 'zero_out_wgrad', False):
                        param.main_grad.add_(param.grad.data)
                        param.grad_added_to_main_grad = True
                    param.grad = None
                
                # Mark this param as having gradient ready
                grad_bucket.params_with_grad.add(param)
                
                # For overlap_grad_reduce, we don't sync immediately in backward hook
                # Instead, we wait until start_grad_sync() is called
                # This matches the standard DDP behavior where gradients are collected
                # from main_grad to grad_data only when starting sync
        
        return hook
    
    def _sync_grad_bucket(self, grad_bucket_id: int) -> None:
        """Synchronize gradients for a specific bucket.
        
        Args:
            grad_bucket_id: The gradient bucket ID to synchronize
        """
        grad_bucket = self.bucket_manager.grad_buckets[grad_bucket_id]
        pg = grad_bucket.process_group
        
        if pg is None or len(grad_bucket.owners_tuple) == 1:
            # No sync needed for single owner
            return
        
        # Collect gradients for this bucket into a contiguous buffer
        # This should only be called when all params in the bucket have gradients ready
        # Collect from main_grad (which accumulates gradients from all microbatches)
        if grad_bucket.grad_data is None:
            grad_list = []
            for p in grad_bucket.params:
                # main_grad should always be present and initialized
                if hasattr(p, 'main_grad') and p.main_grad is not None:
                    grad_list.append(p.main_grad.view(-1))
                else:
                    # Fallback: if main_grad is missing, use zeros (shouldn't happen)
                    grad_list.append(torch.zeros_like(p.data.view(-1)))
            grad_bucket.grad_data = torch.cat(grad_list)
        
        # Sample-weighted gradient: g = (1/M_total)*sum_i sum_k g_i,k. Local loss is already
        # scaled by 1/m_i, so main_grad = (1/m_i)*sum_k g_i,k. Scale by m_i before allreduce
        # so we sum sum_k g_i,k; then divide by M_total.
        local_mb = getattr(self.config, 'heterogeneous_local_microbatches', None)
        total_mb = getattr(self.config, 'heterogeneous_total_microbatches', None)
        if local_mb is not None and total_mb is not None and total_mb > 0:
            grad_bucket.grad_data.mul_(local_mb)
            scale_denom = total_mb
        else:
            scale_denom = grad_bucket.num_owners
        grad_bucket._scale_denom = scale_denom

        if self.ddp_config.overlap_grad_reduce:
            handle = dist.all_reduce(
                grad_bucket.grad_data,
                op=dist.ReduceOp.SUM,
                group=pg,
                async_op=True,
            )
            grad_bucket._allreduce_handle = handle
        else:
            dist.all_reduce(
                grad_bucket.grad_data,
                op=dist.ReduceOp.SUM,
                group=pg,
                async_op=False,
            )
            grad_bucket.grad_data.div_(scale_denom)

        self._pending_grad_syncs.add(grad_bucket_id)
    
    @contextmanager
    def no_sync(self):
        """Context manager that turns off gradient synchronization."""
        old_overlap = self.ddp_config.overlap_grad_reduce
        self.ddp_config.overlap_grad_reduce = False
        try:
            yield
        finally:
            self.ddp_config.overlap_grad_reduce = old_overlap
    
    def start_grad_sync(self, *unused) -> None:
        """Initiate gradient synchronization for all buckets."""
        for grad_bucket_id, grad_bucket in enumerate(self.bucket_manager.grad_buckets):
            # Only sync buckets that are ready (all params have gradients)
            if grad_bucket.is_ready() and grad_bucket_id not in self._pending_grad_syncs:
                self._sync_grad_bucket(grad_bucket_id)
    
    def finish_grad_sync(self) -> None:
        """Wait for all gradient synchronization to complete."""
        # Wait for all pending async operations to complete
        for grad_bucket_id in list(self._pending_grad_syncs):
            grad_bucket = self.bucket_manager.grad_buckets[grad_bucket_id]
            if hasattr(grad_bucket, '_allreduce_handle') and grad_bucket._allreduce_handle is not None:
                grad_bucket._allreduce_handle.wait()
                grad_bucket.grad_data.div_(getattr(grad_bucket, '_scale_denom', grad_bucket.num_owners))
                grad_bucket._allreduce_handle = None
        
        self._pending_grad_syncs.clear()
        
        # Reset buckets for next iteration
        for grad_bucket in self.bucket_manager.grad_buckets:
            grad_bucket.reset()
    
    def zero_grad_buffer(self) -> None:
        """Zero out all gradient buffers."""
        for grad_bucket in self.bucket_manager.grad_buckets:
            if grad_bucket.grad_data is not None:
                grad_bucket.grad_data.zero_()
            grad_bucket.reset()
        
        # Also zero main_grad if present and reset grad_added_to_main_grad flag
        for param in self.module.parameters():
            if hasattr(param, 'main_grad'):
                param.main_grad.zero_()
            # Reset grad_added_to_main_grad flag for next iteration
            if hasattr(param, 'grad_added_to_main_grad'):
                param.grad_added_to_main_grad = False
    
    def broadcast_params(self) -> None:
        """Broadcast parameters from rank 0 of each bucket's owner group."""
        for sync_bucket in self.grad_sync_plan.buckets:
            if sync_bucket.process_group is None:
                continue
            
            src_rank = sync_bucket.owners_tuple[0]
            
            for param in sync_bucket.params:
                if self.my_rank in sync_bucket.owners_tuple:
                    dist.broadcast(
                        param.data,
                        src=src_rank,
                        group=sync_bucket.process_group,
                    )


def create_heterogeneous_ddp(
    config: TransformerConfig,
    ddp_config: DistributedDataParallelConfig,
    module: torch.nn.Module,
    het_plan: HeterogeneousRoutePlan,
    param_to_layer: Optional[Dict[torch.nn.Parameter, int]] = None,
) -> HeterogeneousDistributedDataParallel:
    """Factory function to create HeterogeneousDistributedDataParallel.
    
    Args:
        config: Transformer config
        ddp_config: DDP config
        module: Model module
        het_plan: Heterogeneous route plan
        param_to_layer: Optional parameter to layer mapping
        
    Returns:
        HeterogeneousDistributedDataParallel instance
    """
    return HeterogeneousDistributedDataParallel(
        config=config,
        ddp_config=ddp_config,
        module=module,
        het_plan=het_plan,
        param_to_layer=param_to_layer,
    )


def should_use_heterogeneous_ddp(snapshot) -> bool:
    """Check if heterogeneous DDP should be used based on topology snapshot.
    
    Args:
        snapshot: ParallelTopologySnapshot instance
        
    Returns:
        True if heterogeneous DDP is needed
    """
    return getattr(snapshot, 'is_heterogeneous_pp', False)
