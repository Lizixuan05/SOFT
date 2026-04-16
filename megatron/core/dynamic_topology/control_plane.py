"""Control plane for topology coordination: Gloo PG, barrier, broadcast RoutePlan, all_reduce/min_bool, all_gather."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from typing import Any, List, Optional

import torch
import torch.distributed as dist

from .control_ops import (
    control_all_reduce as _control_all_reduce,
    control_barrier as _control_barrier,
    control_broadcast_object as _control_broadcast_object,
    get_control_pg,
)
from .route_plan import RoutePlan

logger = logging.getLogger(__name__)


class ControlPlane:
    """Gloo-backed control plane: barrier, broadcast_route_plan, all_reduce_min_bool, gather_boolean_status, all_gather_object. Requires Gloo PG."""

    def __init__(self, pg: dist.ProcessGroup, barrier_timeout: float = 300.0):
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed is not initialized")
        
        # Validate that the process group is using Gloo backend
        try:
            backend = dist.get_backend(pg)
        except TypeError:
            # Older PyTorch versions don't support get_backend with pg parameter
            backend = dist.get_backend()
            logger.warning(
                "Cannot verify control plane backend on this PyTorch version. "
                "Ensure you're passing a Gloo process group."
            )
        
        if backend != "gloo":
            raise ValueError(
                f"Control plane requires Gloo backend for CPU operations, got {backend!r}. "
                "Use init_control_plane_group() to create a proper Gloo group."
            )
        
        self._pg = get_control_pg(pg)
        self._barrier_timeout = barrier_timeout
    
    # ---------- Synchronization primitives ----------

    def barrier(self, tag: str = "", timeout: Optional[float] = None) -> None:
        """Synchronize all ranks at a barrier with timeout protection.
        
        Args:
            tag: Optional tag for debugging/logging (not used in communication)
            timeout: Timeout in seconds (None uses default from __init__)
            
        Raises:
            TimeoutError: If barrier doesn't complete within timeout
        """
        if not dist.is_available() or not dist.is_initialized():
            return
        
        timeout_val = timeout if timeout is not None else self._barrier_timeout
        rank = dist.get_rank(self._pg)
        world_size = dist.get_world_size(self._pg)
        
        if tag:
            logger.debug(f"[Rank {rank}] Entering barrier '{tag}' with timeout {timeout_val}s")
        
        start_time = time.time()
        
        # PyTorch barrier doesn't directly support timeout, we need to use async operations
        try:
            # Use monitored_barrier in PyTorch 2.0+ if available
            if hasattr(dist, 'monitored_barrier'):
                dist.monitored_barrier(
                    group=self._pg,
                    timeout=timeout_val,
                    wait_all_ranks=True
                )
            else:
                # Fallback: Use async barrier with manual timeout detection
                work = _control_barrier(tag=tag, group=self._pg, async_op=True)

                # Poll for completion with timeout
                while not work.is_completed():
                    elapsed = time.time() - start_time
                    if elapsed > timeout_val:
                        raise TimeoutError(
                            f"[Rank {rank}] Barrier '{tag}' timeout after {elapsed:.2f}s. "
                            f"This usually means some ranks crashed or hung. "
                            f"World size: {world_size}, Current rank: {rank}"
                        )
                    time.sleep(0.1)
                
                work.wait()

        except Exception as e:
            elapsed = time.time() - start_time
            logger.error(
                f"[Rank {rank}] Barrier '{tag}' failed after {elapsed:.2f}s: {e}",
                exc_info=True
            )
            raise

        elapsed = time.time() - start_time
        if tag:
            logger.debug(f"[Rank {rank}] Exited barrier '{tag}' after {elapsed:.2f}s")

    def monitored_barrier(self, tag: str = "", timeout: Optional[float] = None) -> None:
        """Explicit monitored barrier wrapper on the control-plane PG.

        This leverages PyTorch's monitored_barrier (Gloo-only) to surface which
        ranks failed to enter, aiding hot-swap debugging. Falls back to a normal
        barrier if the API is unavailable.
        """

        if not hasattr(dist, "monitored_barrier"):
            return self.barrier(tag=tag, timeout=timeout)

        if not dist.is_available() or not dist.is_initialized():
            return

        timeout_val = timeout if timeout is not None else self._barrier_timeout
        rank = dist.get_rank(self._pg)

        if tag:
            logger.debug(
                f"[Rank {rank}] Entering monitored barrier '{tag}' with timeout {timeout_val}s"
            )

        start_time = time.time()
        try:
            dist.monitored_barrier(
                group=self._pg,
                timeout=timeout_val,
                wait_all_ranks=True,
            )
        except Exception as e:
            elapsed = time.time() - start_time
            logger.error(
                f"[Rank {rank}] Monitored barrier '{tag}' failed after {elapsed:.2f}s: {e}",
                exc_info=True,
            )
            raise

        elapsed = time.time() - start_time
        if tag:
            logger.debug(
                f"[Rank {rank}] Exited monitored barrier '{tag}' after {elapsed:.2f}s"
            )
    
    # ---------- RoutePlan broadcast ----------
    
    def broadcast_route_plan(self, plan: Optional[RoutePlan]) -> RoutePlan:
        """Broadcast a route plan from rank 0 to all ranks.
        
        Supports both RoutePlan and HeterogeneousRoutePlan.
        Uses broadcast_object_list with JSON serialization to handle dataclass.
        
        Args:
            plan: The RoutePlan or HeterogeneousRoutePlan to broadcast (only rank 0 needs to provide this,
                  other ranks can pass None)
        
        Returns:
            The broadcasted plan (same on all ranks)
        """
        rank = dist.get_rank(self._pg)
        
        obj_list: List[Any]
        if rank == 0:
            if plan is None:
                raise ValueError("Rank 0 must provide a non-None plan")
            # Detect plan type
            is_heterogeneous = hasattr(plan, 'replicas')
            # Serialize to JSON to avoid dataclass version issues
            plan_dict = asdict(plan)
            plan_dict['_plan_type'] = 'HeterogeneousRoutePlan' if is_heterogeneous else 'RoutePlan'
            payload = json.dumps(plan_dict)
            obj_list = [payload]
        else:
            obj_list = [None]
        
        _control_broadcast_object(obj_list, src=0, group=self._pg)
        
        payload = obj_list[0]
        if isinstance(payload, str):
            data = json.loads(payload)
            plan_type = data.pop('_plan_type', 'RoutePlan')
            
            # Fix JSON serialization issues:
            # 1. Dict keys are strings after json.loads, but pp_stage_ranks expects int keys
            if 'pp_stage_ranks' in data and data['pp_stage_ranks']:
                data['pp_stage_ranks'] = {
                    int(k): v for k, v in data['pp_stage_ranks'].items()
                }
            # 2. Tuples are converted to lists by JSON, need to convert back
            if 'pp_edges' in data and data['pp_edges']:
                data['pp_edges'] = [
                    tuple(edge) if isinstance(edge, list) else edge
                    for edge in data['pp_edges']
                ]
            
            # Reconstruct plan based on type
            if plan_type == 'HeterogeneousRoutePlan':
                # Import here to avoid circular dependency
                from .heterogeneous_pipeline import (
                    HeterogeneousRoutePlan,
                    PipelineReplicaSpec,
                    StageSpec,
                )
                
                # Reconstruct nested dataclasses
                replicas_data = data.pop('replicas', [])
                replicas = []
                for rep_data in replicas_data:
                    stages_data = rep_data.pop('stages', [])
                    stages = []
                    for stage_data in stages_data:
                        # Convert layer_range tuple from list back to tuple
                        if 'layer_range' in stage_data and isinstance(stage_data['layer_range'], list):
                            stage_data['layer_range'] = tuple(stage_data['layer_range'])
                        stages.append(StageSpec(**stage_data))
                    replicas.append(PipelineReplicaSpec(stages=stages, **rep_data))
                
                # Remove grad_sync_plan (will be rebuilt later)
                data.pop('grad_sync_plan', None)
                plan = HeterogeneousRoutePlan(replicas=replicas, **data)
            else:
                # Standard RoutePlan
                plan = RoutePlan(**data)
        
        logger.debug(f"Broadcasted route plan: topo_id={plan.topo_id}, type={type(plan).__name__}")
        return plan

    def all_reduce_min_bool(self, local_ok: bool, tag: str = "") -> bool:
        """Consensus check using MIN all-reduce on boolean flags.

        Args:
            local_ok: Local boolean status.
            tag: Optional tag for debug logging.

        Returns:
            True if all ranks reported True, False otherwise.
        """
        t = torch.tensor([1 if local_ok else 0], dtype=torch.int32, device="cpu")
        _control_all_reduce(t, op=dist.ReduceOp.MIN, group=self._pg)
        result = bool(t.item() == 1)
        if tag:
            logger.debug(f"[Rank {dist.get_rank(self._pg)}] all_reduce_min_bool('{tag}') -> {result}")
        return result

    def gather_boolean_status(self, local_ok: bool, tag: str = "") -> list[bool]:
        """Collect boolean statuses from all ranks for debugging purposes.

        This should only be used on failure paths to avoid redundant collectives
        in the steady state.
        """
        world_size = dist.get_world_size(self._pg)
        tensor = torch.tensor([1 if local_ok else 0], dtype=torch.int32, device="cpu")
        gathered = [torch.zeros_like(tensor) for _ in range(world_size)]
        dist.all_gather(gathered, tensor, group=self._pg)
        result = [bool(t.item() == 1) for t in gathered]
        if tag:
            logger.debug(f"gather_boolean_status('{tag}') -> {result}")
        return result

    def all_gather_object(self, obj: Any, tag: str = "") -> list[Any]:
        """Gather arbitrary Python objects across the control-plane group."""

        gathered: list[Any] = [None for _ in range(dist.get_world_size(self._pg))]
        dist.all_gather_object(gathered, obj, group=self._pg)
        if tag:
            logger.debug(f"all_gather_object('{tag}') -> {gathered}")
        return gathered

    def get_rank(self) -> int:
        """Get the rank in the control plane process group."""
        return dist.get_rank(self._pg)
    
    def get_world_size(self) -> int:
        """Get the world size of the control plane process group."""
        return dist.get_world_size(self._pg)


# ---------- Global singleton and convenience functions ----------

_CONTROL_PLANE: ControlPlane | None = None


def init_default_control_plane() -> ControlPlane:
    """Create and set the default global ControlPlane from get_control_plane_group()."""
    global _CONTROL_PLANE
    if _CONTROL_PLANE is not None:
        return _CONTROL_PLANE
    from .control_plane_init import get_control_plane_group
    gloo_pg = get_control_plane_group()
    _CONTROL_PLANE = ControlPlane(pg=gloo_pg)
    return _CONTROL_PLANE


def get_control_plane() -> ControlPlane:
    if _CONTROL_PLANE is None:
        raise RuntimeError("Control plane not initialized. Call init_default_control_plane() first.")
    return _CONTROL_PLANE


def is_control_plane_initialized() -> bool:
    return _CONTROL_PLANE is not None


def reset_control_plane() -> None:
    global _CONTROL_PLANE
    _CONTROL_PLANE = None


# Backward compatibility: Keep NcclControlPlane as an alias
NcclControlPlane = ControlPlane

