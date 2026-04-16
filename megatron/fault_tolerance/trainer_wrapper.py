"""Trainer wrapper for fault-tolerant distributed training.

This module provides utilities to wrap the Megatron pretrain() function with
fault tolerance capabilities:
1. Signal handling (SIGUSR1) for reconfiguration notifications
2. Process group destruction and reinitialization
3. Integration with HotSwap for state migration
"""

import logging
import os
import signal
import sys
import threading
import time
from datetime import timedelta
from dataclasses import dataclass
from enum import Enum
from functools import wraps
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

from .ipc import FT_AGENT_ENDPOINT_ENV, connect_unix_jsonl
logger = logging.getLogger(__name__)


def _model_pp_flags(model: Any) -> Tuple[Optional[bool], Optional[bool]]:
    """Best-effort extract (pre_process, post_process) from wrapped/list model."""
    if model is None:
        return None, None
    m = model[0] if isinstance(model, (list, tuple)) and model else model
    # Unwrap common wrappers (DDP, Float16Module, etc.).
    for _ in range(8):
        if hasattr(m, "pre_process") or hasattr(m, "post_process"):
            break
        nxt = getattr(m, "module", None)
        if nxt is None:
            break
        m = nxt
    return getattr(m, "pre_process", None), getattr(m, "post_process", None)


class ReconfigState(str, Enum):
    """Internal reconfig phase (trainer-only; agent uses status file strings)."""
    NORMAL = "NORMAL"                     # Full topology, or merge done
    ERROR = "ERROR"                       # Reconfig/repair failed
    DEGRADED_RUNNING = "DEGRADED_RUNNING" # Survivors in degraded world, repair in progress


@dataclass
class ReconfigContext:
    """Context for reconfiguration (built from agent reconfig message)."""
    state: ReconfigState = ReconfigState.NORMAL
    epoch: int = 0
    dead_ranks: list = None
    new_world_size: int = 0
    rank_map: Dict[str, int] = None
    new_rank: int = -1
    master_addr: str = ""
    master_port: int = 29500
    pp_size: int = 1
    dp_size: int = 1
    old_pp_size: int = 1
    old_dp_size: int = 1
    old_pipeline_stages: Optional[List[int]] = None
    pipeline_stages: Optional[List[int]] = None
    microbatch_allocation: Optional[List[int]] = None  # per-pipeline microbatches from manager; not yet used by schedule
    error: str = ""
    mode: str = ""
    repair_participants: Optional[List[int]] = None
    route_plan: Optional[Dict[str, Any]] = None
    repair_old_snapshot_metadata: Optional[Dict[str, Any]] = None
    repair_next_snapshot: Any = None

    def __post_init__(self):
        if self.dead_ranks is None:
            self.dead_ranks = []
        if self.rank_map is None:
            self.rank_map = {}

    def get_repair_participants(self) -> List[int]:
        """Ranks that need state rebuild (from reconfig message)."""
        return self.repair_participants if self.repair_participants is not None else []


# Global reconfiguration context
_reconfig_context = ReconfigContext()
_reconfig_lock = threading.Lock()
_reconfig_pending = threading.Event()
_sigusr1_count = 0
_last_sigusr1_ts = 0.0
_last_merge_done_epoch = -1

# IPC connection back to Agent (trainer -> agent status, agent -> trainer commands)
_ipc_conn = None
_ipc_lock = threading.Lock()
_last_agent_cmd: Optional[Dict[str, Any]] = None


def _on_agent_ipc_message(msg: Dict[str, Any]) -> None:
    """Handle Agent->Trainer IPC messages (commands)."""
    global _last_agent_cmd
    msg_type = str(msg.get("type", "") or "")
    if msg_type != "AGENT_COMMAND":
        return
    with _ipc_lock:
        _last_agent_cmd = dict(msg)
    # Also publish a parsed context snapshot so debug/microbatch helpers can see it.
    try:
        cmd = str(msg.get("command", "") or "")
        reconfig = msg.get("reconfig")
        epoch = int(msg.get("epoch", 0) or 0)
        if cmd not in ("degrade_only", "merge_commit") or not isinstance(reconfig, dict):
            return
        local_rank = dist.get_rank() if dist.is_initialized() else int(os.environ.get("RANK", 0))
        ctx = _parse_reconfig_dict(reconfig, epoch)
        ctx.mode = "DEGRADE_ONLY" if cmd == "degrade_only" else "MERGE_COMMIT"
        if local_rank in (ctx.dead_ranks or []):
            ctx.new_rank = -1
        else:
            ctx.new_rank = ctx.rank_map.get(str(local_rank), local_rank)
        if dist.is_initialized() and ctx.mode == "MERGE_COMMIT":
            ctx.new_rank = dist.get_rank()
        if ctx.mode == "MERGE_COMMIT" and int(ctx.epoch) <= int(_last_merge_done_epoch):
            return
        with _reconfig_lock:
            global _reconfig_context
            _reconfig_context = ctx
        _reconfig_pending.set()
    except Exception:
        logger.debug("IPC: failed to handle AGENT_COMMAND", exc_info=True)
        _reconfig_pending.set()

# FT restart timing: 段1=重配置到stage2前, 段2=stage2到merge前, 段3=merge到结束
_ft_t0 = 0.0
_ft_t1 = 0.0
_ft_t2 = 0.0
_ft_t3 = 0.0

# Model provider captured from pretrain() at entry (for HotSwap rebuild)
_ft_model_provider = None

def _write_reconfig_status(
    local_rank: int,
    ctx: ReconfigContext,
    state: str,
    error: str = "",
    ready_step: int = -1,
) -> None:
    """Send trainer status to agent over IPC (no files)."""
    payload = {
        "type": "TRAINER_STATUS",
        "rank": int(local_rank),
        "state": str(state),
        "epoch": int(getattr(ctx, "epoch", 0) or 0),
        "error": str(error or ""),
        "ready_step": int(ready_step),
        "timestamp": time.time(),
    }
    with _ipc_lock:
        conn = _ipc_conn
    if conn is None:
        return
    try:
        conn.send(payload)
    except Exception:
        logger.debug("IPC: failed to send TRAINER_STATUS", exc_info=True)


def _log_ft_restart_timing(rank: int) -> None:
    """Log FT restart segment durations. Only repair rank has full data (T1>0). 段1=重配置到stage2前 段2=stage2到merge前 段3=merge到结束."""
    global _ft_t0, _ft_t1, _ft_t2, _ft_t3
    if _ft_t1 <= 0:
        return
    s1 = _ft_t1 - _ft_t0 if _ft_t1 > 0 else 0.0
    s2 = _ft_t2 - _ft_t1 if _ft_t2 > 0 else 0.0
    s3 = _ft_t3 - _ft_t2 if _ft_t3 > 0 else 0.0
    total = _ft_t3 - _ft_t0 if _ft_t3 > 0 else 0.0
    logger.info(
        "[FT Restart Timing] rank=%s 段1(重配置->stage2前)=%.2fs 段2(stage2->merge前)=%.2fs 段3(merge->结束)=%.2fs total=%.2fs",
        rank, s1, s2, s3, total,
    )


def _get_published_topology(ctx: ReconfigContext) -> Tuple[List[List[int]], List[int]]:
    """Derive pipeline layout from ctx.pipeline_stages (heterogeneous pipelines supported).
    Uses stage-major layout when heterogeneous so dp_groups [[0,2],[1]] (rank0+rank2 pipe, rank1 alone).
    Returns (pipeline_ranks, all_ranks)."""
    new_ws = ctx.new_world_size
    all_ranks = list(range(new_ws))
    stages = ctx.pipeline_stages
    if not stages or sum(stages) != new_ws:
        raise ValueError(
            f"Published topology invalid: pipeline_stages={stages} must exist and sum to new_world_size={new_ws}"
        )
    num_pipelines = len(stages)
    # Unified layout rule (single source of truth): always stage-major.
    pipeline_ranks = [
        [i + j * num_pipelines for j in range(n)] for i, n in enumerate(stages)
    ]
    return pipeline_ranks, all_ranks


def _prepare_degraded_topology(
    ctx: ReconfigContext,
    pipeline_ranks: List[List[int]],
    all_ranks: List[int],
) -> Tuple[Any, Any, int]:
    """Prepare: build PGs + topology snapshot and apply to mpu global state.
    Returns (snapshot, runtime, num_pipelines).
    """
    from megatron.core.dynamic_topology.snapshot import ParallelTopologySnapshot
    from megatron.core.dynamic_topology.runtime import TopologyRuntime
    from megatron.core.dynamic_topology.training_pg import set_training_pg

    old_pp = max(1, ctx.old_pp_size)
    num_pipelines = len(pipeline_ranks)
    my_rank = ctx.new_rank
    all_set = set(all_ranks)
    is_training = my_rank in all_set

    if not all_ranks:
        set_training_pg(None)
        logger.warning("[Degraded Training Groups] No ranks — all idle")
        raise ValueError("all_ranks is empty")

    training_pg = dist.new_group(ranks=all_ranks, backend="nccl")

    my_pp_group = None
    my_pp_ranks: Optional[List[int]] = None
    my_stage = 0
    for pipeline in pipeline_ranks:
        pg = dist.new_group(ranks=pipeline, backend="nccl")
        if my_rank in pipeline:
            my_pp_group = pg
            my_pp_ranks = list(pipeline)
            my_stage = pipeline.index(my_rank)

    max_stage = max((len(p) for p in pipeline_ranks), default=0) or old_pp
    my_dp_group = None
    my_dp_group_gloo = None
    my_dp_ranks: Optional[List[int]] = None
    my_dp_rank = 0
    for stage in range(max_stage):
        dp_ranks = [p[stage] for p in pipeline_ranks if len(p) > stage]
        if not dp_ranks:
            continue
        pg_nccl = dist.new_group(ranks=dp_ranks, backend="nccl")
        pg_gloo = dist.new_group(ranks=dp_ranks, backend="gloo")
        if my_rank in dp_ranks:
            my_dp_group = pg_nccl
            my_dp_group_gloo = pg_gloo
            my_dp_ranks = dp_ranks
            my_dp_rank = dp_ranks.index(my_rank)

    my_tp_group = None
    for r in all_ranks:
        pg = dist.new_group(ranks=[r], backend="nccl")
        if r == my_rank:
            my_tp_group = pg

    first_stage = [p[0] for p in pipeline_ranks]
    last_stage = [p[-1] for p in pipeline_ranks]
    emb_ranks = sorted(set(first_stage + last_stage))
    embedding_pg = dist.new_group(ranks=emb_ranks, backend="nccl") if emb_ranks else None
    my_in_emb = is_training and my_rank in emb_ranks

    rank_to_stage = {}
    for pipeline in pipeline_ranks:
        for s, r in enumerate(pipeline):
            rank_to_stage[r] = s

    is_heterogeneous_pp = len(set(len(p) for p in pipeline_ranks)) > 1
    pipeline_replicas_arg: Optional[Tuple[Any, ...]] = None
    my_replica_id_val: Optional[int] = None
    if is_heterogeneous_pp:
        # So first/last stage uses per-replica stages (pp=3 vs pp=4) instead of global max(stages).
        from megatron.core.dynamic_topology.heterogeneous_pipeline import (
            PipelineReplicaSpec,
            StageSpec,
        )
        replicas = []
        for replica_id, pipeline in enumerate(pipeline_ranks):
            pp_size = len(pipeline)
            stages = []
            for stage_id in range(pp_size):
                stages.append(StageSpec(
                    stage_id=stage_id,
                    global_ranks=[pipeline[stage_id]],
                    layer_range=(0, 1),  # dummy; only stage_id used for first/last detection
                    prev_rank=None,
                    next_rank=None,
                ))
            replicas.append(PipelineReplicaSpec(replica_id=replica_id, pp_size=pp_size, stages=stages))
        pipeline_replicas_arg = tuple(replicas)
        for replica_id, pipeline in enumerate(pipeline_ranks):
            if my_rank in pipeline:
                my_replica_id_val = replica_id
                break

    my_pp_size = len(my_pp_ranks) if my_pp_ranks else old_pp
    set_training_pg(training_pg if is_training else None)

    expert_dp_group = my_dp_group
    expert_dp_group_gloo = my_dp_group_gloo

    # DistOpt uses intra_ and get_inter_distributed_optimizer_instance_group() (-> inter_partial_expert) for grad sync.
    intra_dist_opt_group = my_dp_group
    inter_partial_expert_group = my_dp_group  # same as intra for degraded healthy-only; avoids stale destroyed PG.

    snapshot = ParallelTopologySnapshot(
        topo_id=ctx.epoch * 1000,
        tensor_model_parallel_group=my_tp_group,
        pipeline_model_parallel_group=my_pp_group,
        model_parallel_group=my_pp_group,
        data_parallel_group=my_dp_group,
        data_parallel_group_gloo=my_dp_group_gloo,
        data_parallel_group_with_cp=my_dp_group,
        data_parallel_group_with_cp_gloo=my_dp_group_gloo,
        embedding_group=embedding_pg if my_in_emb else None,
        position_embedding_group=embedding_pg if my_in_emb else None,
        tensor_and_data_parallel_group=my_dp_group,
        tensor_and_context_parallel_group=my_tp_group,
        tensor_and_data_parallel_group_with_cp=my_dp_group,
        expert_data_parallel_group=expert_dp_group,
        expert_data_parallel_group_gloo=expert_dp_group_gloo,
        intra_partial_expert_data_parallel_group=expert_dp_group,
        intra_partial_expert_data_parallel_group_gloo=expert_dp_group_gloo,
    inter_partial_expert_data_parallel_group=inter_partial_expert_group,
    intra_distributed_optimizer_instance_group=intra_dist_opt_group,
    embedding_global_ranks=emb_ranks if is_training else None,
    position_embedding_global_ranks=emb_ranks if is_training else None,
    pipeline_global_ranks=my_pp_ranks,
    data_parallel_global_ranks=my_dp_ranks,
    tensor_model_parallel_global_ranks=[my_rank] if is_training else None,
    model_parallel_global_ranks=my_pp_ranks,
    mpu_tensor_model_parallel_world_size=1,
    mpu_pipeline_model_parallel_world_size=my_pp_size,
    mpu_data_parallel_world_size=num_pipelines,
    mpu_data_parallel_rank=my_dp_rank if is_training else 0,
    mpu_tensor_model_parallel_rank=0,
    mpu_pipeline_model_parallel_rank=my_stage if is_training else 0,
    world_size=len(all_ranks),
    root_training_group=training_pg if is_training else None,
    root_training_group_ranks=tuple(all_ranks),
    is_training_rank=is_training,
    rank_to_stage=rank_to_stage,
    is_heterogeneous_pp=is_heterogeneous_pp,
    pipeline_replicas=pipeline_replicas_arg,
    my_replica_id=my_replica_id_val,
)

    runtime = TopologyRuntime(
        snapshot=snapshot,
        training_root_pg=training_pg if is_training else None,
    )
    runtime._apply_snapshot_to_global_state()

    if is_training:
        try:
            from megatron.core.parallel_state import _set_global_memory_buffer
            _set_global_memory_buffer()
        except Exception as e:
            logger.warning("Failed to set global memory buffer after degraded rebuild: %s", e)

    return snapshot, runtime, num_pipelines


def _commit_degraded_topology(snapshot: Any, runtime: Any) -> None:
    """Commit: install snapshot/runtime as active in Registry and RuntimeManager."""
    from megatron.core.dynamic_topology.runtime import RuntimeManager
    from megatron.core.dynamic_topology.registry import TopologyRegistry

    try:
        RuntimeManager.reset_instance()
        rm = RuntimeManager.get_instance()
        rm.initialize_active(
            runtime,
            training_root_pg=getattr(runtime, "training_root_pg", None),
        )
    except Exception as e:
        logger.warning(f"Failed to install degraded runtime in RuntimeManager: {e}")

    try:
        registry = TopologyRegistry.get_instance()
        if not registry.is_initialized():
            registry.install_initial(snapshot)
        else:
            registry.install_next(snapshot)
            registry.activate_next()
    except Exception as e:
        logger.warning(f"Failed to install degraded snapshot in TopologyRegistry: {e}")


def _prepare_and_commit_degraded_topology(
    ctx: ReconfigContext,
    pipeline_ranks: List[List[int]],
    all_ranks: List[int],
) -> int:
    """Prepare + commit degraded topology. Returns num_pipelines."""
    snapshot, runtime, num_pipelines = _prepare_degraded_topology(ctx, pipeline_ranks, all_ranks)
    _commit_degraded_topology(snapshot, runtime)
    return num_pipelines


def _get_healthy_prep_topology(ctx: ReconfigContext) -> Tuple[List[int], List[List[int]]]:
    """(prep_ranks, prep_pipelines): healthy pipelines only, or full if none healthy."""
    pipeline_ranks, all_ranks = _get_published_topology(ctx)
    repair_participants = set(ctx.get_repair_participants())
    healthy_pipelines = [p for p in pipeline_ranks if not (set(p) & repair_participants)]
    all_healthy = sorted({r for p in healthy_pipelines for r in p})
    if all_healthy:
        return all_healthy, healthy_pipelines
    return all_ranks, pipeline_ranks


def _ensure_training_pg_for_merge() -> None:
    """Ensure training_pg is WORLD before merge commit so _prepare_and_commit_from_route_plan can use it as parent_pg.
    Skip _apply_snapshot_to_global_state: the following _prepare_and_commit_from_route_plan does destroy + build + apply.
    """
    from megatron.core.dynamic_topology.training_pg import try_get_training_pg, set_training_pg
    if try_get_training_pg() is None:
        set_training_pg(dist.group.WORLD)


def _route_plan_dict_to_plan(d: Dict[str, Any]) -> Any:
    """Deserialize manager-sent route_plan dict to RoutePlan (int keys, tuple edges)."""
    from megatron.core.dynamic_topology.route_plan import RoutePlan
    pp = d.get("pp_stage_ranks") or {}
    pp_stage_ranks = {int(k): list(v) for k, v in pp.items()}
    edges = d.get("pp_edges") or []
    pp_edges = [tuple(e) if isinstance(e, list) else e for e in edges]
    return RoutePlan(
        topo_id=str(d.get("topo_id", "reconfig")),
        pp_stage_ranks=pp_stage_ranks,
        pp_edges=pp_edges,
        dp_groups=d.get("dp_groups"),
        tp_groups=d.get("tp_groups"),
        meta=d.get("meta") or {},
    )


def _is_heterogeneous_route_plan(plan: Any) -> bool:
    """True if plan has heterogeneous pipelines (different pp sizes, e.g. 2+1)."""
    if not getattr(plan, "dp_groups", None) or len(plan.dp_groups) < 2:
        return False
    pp_sizes = [len(p) for p in plan.dp_groups]
    return len(set(pp_sizes)) > 1


def _prepare_and_commit_from_route_plan(ctx: ReconfigContext, plan: Any, total_layers: Optional[int] = None) -> int:
    """Build snapshot from RoutePlan via core builder and commit. Returns num_pipelines.
    For heterogeneous merge (e.g. 2+1), uses HeterogeneousRoutePlan + GradSyncPlan and
    build_heterogeneous_topology_snapshot so that HeterogeneousDDP is used for correct
    per-bucket gradient sync. total_layers must be set (e.g. from args) when heterogeneous.
    """
    from megatron.core.dynamic_topology.builder import build_topology_snapshot_from_plan
    from megatron.core.dynamic_topology.runtime import TopologyRuntime
    from megatron.core.dynamic_topology.training_pg import get_training_pg
    from megatron.core import parallel_state as mpu

    rank = dist.get_rank() if dist.is_initialized() else 0
    mpu.destroy_model_parallel()
    plan.validate()
    world_size = ctx.new_world_size
    training_ranks = tuple(range(world_size))
    if dist.is_initialized() and dist.get_world_size() == world_size:
        parent_pg = dist.group.WORLD
    else:
        parent_pg = get_training_pg()
    if parent_pg is None:
        raise RuntimeError("training_pg not set; cannot build from RoutePlan")

    if _is_heterogeneous_route_plan(plan):
        # Heterogeneous merge: must use HeterogeneousDDP + GradSyncPlan (per-bucket sync by owners_tuple).
        # Stage-index dp_groups would mix different layer gradients and cannot achieve correct updates.
        total = total_layers if total_layers is not None else plan.meta.get("total_layers")
        if not total or total <= 0:
            raise RuntimeError(
                "Heterogeneous merge requires total_layers (e.g. args.num_layers) for GradSyncPlan. "
                "Pass total_layers to _prepare_and_commit_from_route_plan or set plan.meta['total_layers']."
            )
        from megatron.core.dynamic_topology.heterogeneous_pipeline import create_heterogeneous_route_plan
        from megatron.core.dynamic_topology.heterogeneous_builder import build_heterogeneous_topology_snapshot

        rank_groups = plan.dp_groups
        pp_sizes = [len(p) for p in rank_groups]
        het_plan = create_heterogeneous_route_plan(
            rank_groups=rank_groups,
            pp_sizes=pp_sizes,
            total_layers=total,
            topo_id=str(plan.topo_id),
        )
        snapshot = build_heterogeneous_topology_snapshot(
            het_plan,
            parent_pg=parent_pg,
            training_ranks=training_ranks,
            build_pg=True,
        )
        num_pipelines = len(plan.dp_groups)
    else:
        snapshot = build_topology_snapshot_from_plan(
            plan,
            parent_pg=parent_pg,
            training_ranks=training_ranks,
            build_pg=True,
        )
        num_pipelines = getattr(snapshot, "mpu_data_parallel_world_size", len(plan.dp_groups) if plan.dp_groups else 0)

    runtime = TopologyRuntime(
        snapshot=snapshot,
        training_root_pg=parent_pg,
    )
    runtime._apply_snapshot_to_global_state()
    _commit_degraded_topology(snapshot, runtime)
    return num_pipelines


def is_reconfig_pending() -> bool:
    """Check if reconfiguration is pending."""
    return _reconfig_pending.is_set()


def get_reconfig_debug_snapshot() -> Dict[str, Any]:
    """Best-effort snapshot for FT diagnostics from training loop."""
    with _reconfig_lock:
        ctx = _reconfig_context
        return {
            "pending": _reconfig_pending.is_set(),
            "ctx_epoch": int(getattr(ctx, "epoch", -1) if ctx is not None else -1),
            "ctx_mode": str(getattr(ctx, "mode", "") if ctx is not None else ""),
            "ctx_state": str(getattr(ctx, "state", "") if ctx is not None else ""),
            "sigusr1_count": int(_sigusr1_count),
            "last_sigusr1_age_s": (
                round(time.time() - _last_sigusr1_ts, 3) if _last_sigusr1_ts > 0 else None
            ),
            "last_merge_done_epoch": int(_last_merge_done_epoch),
        }


def get_rank_microbatch_allocation(default_num_microbatches: int) -> Tuple[int, Optional[int]]:
    """Resolve per-rank microbatch count from current FT context.

    Returns:
        (local_num_microbatches, total_num_microbatches_across_pipelines_or_None)
    """
    with _reconfig_lock:
        ctx = _reconfig_context

    allocation = getattr(ctx, "microbatch_allocation", None) or []
    stages = getattr(ctx, "pipeline_stages", None) or []
    if not allocation or not stages or len(allocation) != len(stages):
        return int(default_num_microbatches), None

    total_num_microbatches = int(sum(allocation))
    if total_num_microbatches <= 0:
        return int(default_num_microbatches), None

    try:
        pipeline_ranks, _ = _get_published_topology(ctx)
    except Exception:
        return int(default_num_microbatches), total_num_microbatches

    try:
        my_rank = dist.get_rank() if dist.is_initialized() else int(getattr(ctx, "new_rank", -1))
    except Exception:
        my_rank = int(getattr(ctx, "new_rank", -1))

    pipeline_idx = None
    for idx, ranks in enumerate(pipeline_ranks):
        if my_rank in ranks:
            pipeline_idx = idx
            break

    if pipeline_idx is None:
        return int(default_num_microbatches), total_num_microbatches

    local_num_microbatches = int(allocation[pipeline_idx])
    if local_num_microbatches <= 0:
        local_num_microbatches = int(default_num_microbatches)

    return local_num_microbatches, total_num_microbatches


def _sigusr1_handler(signum, frame):
    """Signal handler for SIGUSR1 (reconfiguration notification)."""
    global _sigusr1_count, _last_sigusr1_ts
    try:
        _sigusr1_count += 1
        _last_sigusr1_ts = time.time()
        _reconfig_pending.set()
    except Exception as e:
        logger.error(f"SIGUSR1 handler error: {e}")
        _reconfig_pending.set()  # ensure reconfig is still detected


def install_signal_handlers() -> None:
    """Install signal handlers for fault tolerance.
    
    This installs:
    - SIGUSR1: Reconfiguration notification from agent
    """
    signal.signal(signal.SIGUSR1, _sigusr1_handler)
    logger.info("Installed fault tolerance signal handlers")


def uninstall_signal_handlers() -> None:
    """Uninstall signal handlers."""
    signal.signal(signal.SIGUSR1, signal.SIG_DFL)


def _parse_reconfig_dict(reconfig: Dict[str, Any], epoch: int) -> ReconfigContext:
    """Build ReconfigContext from agent reconfig dict."""
    return ReconfigContext(
        epoch=epoch,
        dead_ranks=reconfig.get("dead_ranks", []),
        new_world_size=reconfig.get("new_world_size", 0),
        rank_map=reconfig.get("rank_map", {}),
        master_addr=reconfig.get("master_addr", ""),
        master_port=reconfig.get("master_port", 29500),
        pp_size=reconfig.get("pp_size", 1),
        dp_size=reconfig.get("dp_size", 1),
        old_pp_size=reconfig.get("old_pp_size", 1),
        old_dp_size=reconfig.get("old_dp_size", 1),
        old_pipeline_stages=reconfig.get("old_pipeline_stages"),
        pipeline_stages=reconfig.get("pipeline_stages"),
        microbatch_allocation=reconfig.get("microbatch_allocation"),
        mode=reconfig.get("mode", ""),
        repair_participants=reconfig.get("repair_participants"),
        route_plan=reconfig.get("route_plan"),
    )


def check_reconfig_from_file(rank: int) -> Optional[ReconfigContext]:
    """Check for reconfiguration command from agent via IPC (legacy name retained).

    Returns ReconfigContext if reconfig is pending, None otherwise.
    """
    with _ipc_lock:
        cmd = dict(_last_agent_cmd or {}) if _last_agent_cmd else None
    if not cmd:
        return None
    if str(cmd.get("type", "")) != "AGENT_COMMAND":
        return None
    command = str(cmd.get("command", "") or "")
    reconfig = cmd.get("reconfig")
    epoch = int(cmd.get("epoch", 0) or 0)
    if command not in ("degrade_only", "merge_commit") or not isinstance(reconfig, dict):
        return None
    ctx = _parse_reconfig_dict(reconfig, epoch)
    ctx.mode = "DEGRADE_ONLY" if command == "degrade_only" else "MERGE_COMMIT"
    # rank_map is old_rank -> new_rank. Use it for reinit so dist.get_rank() matches new topology.
    if rank in (ctx.dead_ranks or []):
        ctx.new_rank = -1
    else:
        ctx.new_rank = ctx.rank_map.get(str(rank), dist.get_rank() if dist.is_initialized() else rank)
    if dist.is_initialized() and ctx.mode == "MERGE_COMMIT":
        ctx.new_rank = dist.get_rank()
    if ctx.mode == "MERGE_COMMIT" and int(ctx.epoch) <= int(_last_merge_done_epoch):
        logger.warning(
            "Stale MERGE_COMMIT command observed: rank=%s cmd_epoch=%s last_merge_done_epoch=%s",
            rank, ctx.epoch, _last_merge_done_epoch,
        )
        return None
    return ctx


def destroy_all_process_groups() -> None:
    """Destroy all process groups safely.
    
    This attempts to cleanly destroy all process groups to prepare
    for reinitialization with new topology. Must reset cached PG references
    before destroy, else get_training_pg()/get_topology_manager() would
    return stale (destroyed) groups after reinit.
    """
    logger.info("Destroying all process groups...")
    
    # Reset singletons that hold references to the current (about-to-destroy) PG.
    # Otherwise after reinit, init_training_pg sees _TRAINING_PG is not None and
    # returns the destroyed PG, causing "value was None when it should not be".
    # Control plane uses Gloo PG which is also invalidated when default PG is destroyed.
    try:
        from megatron.core.dynamic_topology import reset_topology_manager
        from megatron.core.dynamic_topology.control_plane import reset_control_plane
        from megatron.core.dynamic_topology.control_plane_init import reset_control_plane_group
        from megatron.core.dynamic_topology.registry import TopologyRegistry
        from megatron.core.dynamic_topology.runtime import RuntimeManager
        from megatron.core.dynamic_topology.training_pg import set_training_pg
        from megatron.core.parallel_state import reset_hotswap_protocol, destroy_model_parallel

        destroy_model_parallel()
        set_training_pg(None)
        reset_topology_manager()
        reset_hotswap_protocol()
        reset_control_plane()
        reset_control_plane_group()
        TopologyRegistry.reset_instance()
        RuntimeManager.reset_instance()
    except Exception as e:
        logger.warning(f"Failed to reset topology/training singletons: {e}")
    
    # First, try to abort any pending operations
    try:
        torch.cuda.synchronize()
    except Exception as e:
        logger.warning(f"CUDA sync failed: {e}")
    
    # Destroy the default process group last
    try:
        if dist.is_initialized():
            dist.destroy_process_group()
    except Exception as e:
        logger.warning(f"Failed to destroy process group: {e}")
    
    # Force CUDA cleanup
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass


def reinitialize_distributed(
    new_rank: int,
    new_world_size: int,
    master_addr: str,
    master_port: int,
    timeout_minutes: float = 1.0,
    reinit_control_plane: bool = True,
) -> bool:
    """Reinitialize distributed process group with new topology.
    
    This also initializes the control plane (Gloo) needed for HotSwap protocol.
    
    Args:
        new_rank: New rank in the topology
        new_world_size: New world size
        master_addr: New master address
        master_port: New master port
        timeout_minutes: Timeout for initialization
        reinit_control_plane: Whether to reinitialize Gloo control plane for HotSwap
    
    Returns:
        True if successful, False otherwise
    """
    # Update environment variables
    os.environ["RANK"] = str(new_rank)
    os.environ["WORLD_SIZE"] = str(new_world_size)
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    
    try:
        dist.init_process_group(
            backend="nccl",
            rank=new_rank,
            world_size=new_world_size,
            timeout=timedelta(minutes=timeout_minutes),
        )

        # Initialize control plane for HotSwap protocol
        if reinit_control_plane:
            try:
                from megatron.core.dynamic_topology import (
                    control_plane_init,
                    init_default_control_plane,
                )
                from megatron.core.dynamic_topology.training_pg import init_training_pg
                
                # Create Gloo control group
                control_pg = dist.new_group(
                    ranks=list(range(new_world_size)), backend="gloo"
                )
                control_plane_init.init_control_plane_group(parent_pg=control_pg)
                init_default_control_plane()
                
                # Initialize training PG (needed for later hotswap/repair)
                init_training_pg(dist.group.WORLD)
            except Exception as e:
                logger.warning(f"Failed to reinit control plane: {e} (HotSwap may not work)")
                # Non-fatal - continue without control plane
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to reinitialize process group: {e}")
        return False


def _init_hotswap_and_context_for_repair(repair_training_pg=None) -> None:
    """Init hotswap protocol and global context for repair window."""
    try:
        from megatron.core.dynamic_topology import (
            get_control_plane,
            get_topology_manager,
            try_get_training_pg,
        )
        from megatron.core.dynamic_topology.api.context import get_or_create_global_context
        from megatron.core.dynamic_topology.hotswap import NcclHotSwapProtocol
        from megatron.core.parallel_state import get_hotswap_protocol

        control = get_control_plane()
        training_pg = try_get_training_pg()

        # Non-training repair participants have no training_pg in degraded mode.
        # Build a repair-scoped protocol from repair_training_pg in that case.
        if training_pg is None:
            if repair_training_pg is None:
                raise RuntimeError(
                    "training_pg is None and repair_training_pg is unavailable for repair init"
                )
            topo_mgr = get_topology_manager(repair_training_pg)
            hotswap = NcclHotSwapProtocol(control, topo_mgr)
        else:
            topo_mgr = get_topology_manager(training_pg)
            hotswap = get_hotswap_protocol()

        dt_ctx = get_or_create_global_context()
        dt_ctx.set_infrastructure(control, topo_mgr, hotswap)
    except Exception as e:
        logger.warning("HotSwap/context init skipped (repair window may fail): %s", e)


def _adjust_gas_for_dp_change(args: Any, new_dp_size: int, old_dp_size: int) -> None:
    """Adjust gradient-accumulation steps to preserve global batch size.
    
    GBS = micro_batch_size * dp_size * gas
    When dp changes: gas_new = gas_old * old_dp / new_dp (round up, min 1).
    """
    if args is None or new_dp_size == old_dp_size or new_dp_size == 0:
        return
    old_gas = getattr(args, "global_batch_size", None)
    if old_gas is None:
        return
    mbs = getattr(args, "micro_batch_size", 1)
    current_gas = getattr(args, "gradient_accumulation_steps", None)
    if current_gas is None:
        # Derive from GBS
        current_gas = old_gas // (mbs * old_dp_size) if old_dp_size else 1
    new_gas = max(1, (current_gas * old_dp_size + new_dp_size - 1) // new_dp_size)
    args.gradient_accumulation_steps = new_gas


def _barrier_before_destroy() -> None:
    """Align ranks before PG teardown to avoid lagging ranks hanging on reinit.

    Uses monitored_barrier (GLOO-only; supports timeout) when available; otherwise
    falls back to dist.barrier() for NCCL. Skipping the barrier causes a race:
    fast ranks destroy PGs while slow ranks are in forward_backward collectives,
    leading to hang or AttributeError (None from recv).
    """
    if not dist.is_initialized():
        return
    timeout_sec = float(os.environ.get("FT_PRE_DESTROY_BARRIER_SEC", "30"))
    use_monitored = False
    if hasattr(dist, "monitored_barrier") and hasattr(dist, "get_backend"):
        try:
            if dist.get_backend(dist.group.WORLD) == "gloo":
                use_monitored = True
        except Exception:
            pass
    if use_monitored:
        try:
            dist.monitored_barrier(
                group=dist.group.WORLD,
                timeout=timedelta(seconds=timeout_sec),
            )
            logger.info("[Degraded Switch] pre-destroy barrier complete (monitored, timeout=%.1fs)", timeout_sec)
            return
        except Exception as e:
            logger.warning("[Degraded Switch] monitored_barrier failed, falling back: %s", e)
    dist.barrier(group=dist.group.WORLD)


def _exit_dead_rank(rank: int, ctx: ReconfigContext) -> None:
    """Write status and exit after delay so survivors can finish destroy."""
    _write_reconfig_status(rank, ctx, "prepared")
    delay_sec = float(os.environ.get("FT_DEAD_RANK_EXIT_DELAY_SEC", "60"))
    time.sleep(delay_sec)
    sys.exit(0)


def _save_repair_topology_before_commit(ctx: ReconfigContext, args: Any) -> None:
    """Save old/next topology for repair before healthy snapshot is committed."""
    num_layers = _get_num_layers(args)
    if num_layers <= 0:
        return
    ctx.repair_old_snapshot_metadata = _build_old_snapshot_metadata(ctx, num_layers)
    ctx.repair_next_snapshot = _build_full_topology_snapshot_for_migration(ctx, num_layers=num_layers)


def _update_args_after_degraded(ctx: ReconfigContext, args: Any, num_healthy_pipelines: int) -> None:
    """Update training args and GAS after degraded topology commit.
    Also re-initializes the num_microbatches calculator with the new DP size so
    get_num_microbatches() and pipeline schedules stay in sync (avoids hang after merge).
    """
    if args is None:
        return
    old_dp = getattr(args, "data_parallel_size", ctx.old_dp_size)
    args.rank = ctx.new_rank
    args.world_size = ctx.new_world_size
    effective_dp = num_healthy_pipelines if num_healthy_pipelines > 0 else ctx.dp_size
    args.data_parallel_size = effective_dp
    if hasattr(args, "pipeline_model_parallel_size"):
        args.pipeline_model_parallel_size = ctx.pp_size
    if hasattr(args, "transformer_pipeline_model_parallel_size"):
        args.transformer_pipeline_model_parallel_size = ctx.pp_size
    _adjust_gas_for_dp_change(args, effective_dp, old_dp)

    if effective_dp != old_dp:
        try:
            from megatron.core.num_microbatches_calculator import (
                destroy_num_microbatches_calculator,
                init_num_microbatches_calculator,
            )
            destroy_num_microbatches_calculator()
            init_num_microbatches_calculator(
                args.rank,
                getattr(args, "rampup_batch_size", None),
                getattr(args, "global_batch_size", 1),
                getattr(args, "micro_batch_size", 1),
                effective_dp,
                True,
            )
            setattr(args, "decrease_batch_size_if_needed", True)
        except Exception as e:
            logger.warning("[FT] Failed to re-init num_microbatches calculator: %s", e)


def execute_degraded_switch(
    rank: int,
    ctx: ReconfigContext,
    args: Any = None,
    model: Any = None,
    optimizer: Any = None,
    scheduler: Any = None,
) -> bool:
    """Execute degraded-mode switch (Phase-A). Survivors reinit and rebuild PGs; dead ranks exit.
    Returns True on success.
    """
    global _reconfig_context, _ft_t0, _ft_t1, _ft_t2, _ft_t3
    _ft_t0 = time.time()
    _ft_t1 = _ft_t2 = _ft_t3 = 0.0  # reset so this run's timings don't mix with previous restart
    with _reconfig_lock:
        _reconfig_context = ctx

    _barrier_before_destroy()

    try:
        destroy_all_process_groups()
    except Exception as e:
        logger.error("Failed to destroy PGs during degraded switch: %s", e)
        return _set_error_and_return(rank, ctx, str(e))

    if rank in ctx.dead_ranks:
        _exit_dead_rank(rank, ctx)

    try:
        ok = reinitialize_distributed(
            new_rank=ctx.new_rank,
            new_world_size=ctx.new_world_size,
            master_addr=ctx.master_addr,
            master_port=ctx.master_port,
        )
    except Exception as e:
        logger.error("Degraded reinit failed: %s", e, exc_info=True)
        return _set_error_and_return(rank, ctx, str(e))
    if not ok:
        return _set_error_and_return(rank, ctx, "reinitialize_distributed failed")

    repair_participants = set(ctx.get_repair_participants())
    if repair_participants and args is not None:
        _save_repair_topology_before_commit(ctx, args)

    prep_ranks, prep_pipelines = _get_healthy_prep_topology(ctx)
    num_healthy_pipelines = _prepare_and_commit_degraded_topology(ctx, prep_pipelines, prep_ranks)

    _update_args_after_degraded(ctx, args, num_healthy_pipelines)

    ctx.state = ReconfigState.DEGRADED_RUNNING
    _reconfig_pending.clear()
    _write_reconfig_status(rank, ctx, "degraded_ready")

    return _run_repair_window(
        rank=rank, ctx=ctx, model=model, optimizer=optimizer, scheduler=scheduler, args=args,
        participant_ranks=sorted(repair_participants),
    )


def _build_old_snapshot_metadata(ctx: ReconfigContext, num_layers: int) -> Dict[str, Any]:
    """Build minimal pre-failure topology metadata for repair migration."""
    from megatron.core.dynamic_topology.planning.layer_mapping import compute_stage_layer_ranges

    old_world_size = ctx.new_world_size + len(ctx.dead_ranks)
    old_stages = list(ctx.old_pipeline_stages or [])
    old_dp = len(old_stages) if old_stages else max(1, ctx.old_dp_size)
    if not old_stages:
        old_pp = max(1, ctx.old_pp_size)
        old_stages = [old_pp] * old_dp
    else:
        old_pp = max(old_stages) if old_stages else 1

    # Single-source old layout from old_pipeline_stages: old rank space is stage-first
    # rank=stage*old_dp+pipe with sparse last stage in heterogeneous cases.
    stage_to_ranks: Dict[Tuple[int, int], List[int]] = {}
    for old_rank in range(old_world_size):
        pipe = old_rank % old_dp
        stage = old_rank // old_dp
        if pipe >= len(old_stages) or stage >= old_stages[pipe]:
            continue
        key = (pipe, stage)
        stage_to_ranks.setdefault(key, []).append(old_rank)

    # Per-replica layer ranges: use same formula as planning/layer_mapping.compute_stage_layer_ranges
    # so old_ownership and new_ownership (build_layer_ownership) have consistent layer boundaries.
    stage_layer_ranges: Dict[Tuple[int, int], tuple] = {}
    for pipe, depth in enumerate(old_stages):
        if depth <= 0:
            continue
        ranges = compute_stage_layer_ranges(num_layers, depth)
        for stage_id, (start, end) in ranges.items():
            stage_layer_ranges[(pipe, stage_id)] = (start, end)

    _rank = dist.get_rank() if dist.is_initialized() else 0
    logger.debug(
        "[Rank %s] repair old_snapshot_metadata: num_layers=%s old_stages=%s stage_layer_ranges=%s",
        _rank, num_layers, old_stages, stage_layer_ranges,
    )

    return {
        "stage_to_ranks": {k: tuple(sorted(v)) for k, v in stage_to_ranks.items()},
        "old_world_size": old_world_size,
        "stage_layer_ranges": stage_layer_ranges,
        "dp_world_size": old_dp,
    }


def _build_full_topology_snapshot_for_migration(
    ctx: ReconfigContext,
    *,
    num_layers: Optional[int] = None,
) -> Any:
    """Build a canonical ParallelTopologySnapshot for full survivor topology (migration target).

    Planner V2 derives donor->repair tasks from this snapshot; the snapshot itself is never
    mutated for role swapping. When topology is heterogeneous (pipelines with different
    pp sizes) and num_layers is provided, sets is_heterogeneous_pp and pipeline_replicas
    so build_layer_ownership uses per-replica layer ranges.
    """
    from megatron.core.dynamic_topology.snapshot import ParallelTopologySnapshot

    pipeline_ranks, all_ranks = _get_published_topology(ctx)
    num_pipelines = len(pipeline_ranks)
    my_rank = int(ctx.new_rank) if int(getattr(ctx, "new_rank", -1)) >= 0 else dist.get_rank()
    rank_to_stage = {}
    for pipeline in pipeline_ranks:
        for stage, r in enumerate(pipeline):
            rank_to_stage[r] = stage

    my_pp_ranks = None
    my_dp_ranks = None
    my_stage = 0
    my_dp_rank = 0
    for pipeline in pipeline_ranks:
        if my_rank in pipeline:
            my_pp_ranks = list(pipeline)
            my_stage = pipeline.index(my_rank)
            break
    if my_pp_ranks is None:
        my_pp_ranks = []
    max_stage = max((len(p) for p in pipeline_ranks), default=0)
    for stage in range(max_stage):
        dp_ranks = [p[stage] for p in pipeline_ranks if len(p) > stage]
        if my_rank in dp_ranks:
            my_dp_ranks = dp_ranks
            my_dp_rank = dp_ranks.index(my_rank)
            break
    if my_dp_ranks is None:
        my_dp_ranks = []

    # Heterogeneous: pipelines have different lengths → per-replica layer ranges for build_layer_ownership
    is_heterogeneous_pp = len(set(len(p) for p in pipeline_ranks)) > 1
    pipeline_replicas_arg: Optional[Tuple[Any, ...]] = None
    if is_heterogeneous_pp and num_layers is not None and num_layers > 0:
        from megatron.core.dynamic_topology.heterogeneous_pipeline import (
            PipelineReplicaSpec,
            StageSpec,
            compute_layer_distribution,
        )
        replicas = []
        for replica_id, pipeline in enumerate(pipeline_ranks):
            pp_size = len(pipeline)
            layer_ranges = compute_layer_distribution(num_layers, pp_size)
            stages = []
            for stage_id in range(pp_size):
                rank_at_stage = pipeline[stage_id]
                stage_spec = StageSpec(
                    stage_id=stage_id,
                    global_ranks=[rank_at_stage],
                    layer_range=layer_ranges[stage_id],
                    prev_rank=None,
                    next_rank=None,
                )
                stages.append(stage_spec)
            replicas.append(PipelineReplicaSpec(replica_id=replica_id, pp_size=pp_size, stages=stages))
        pipeline_replicas_arg = tuple(replicas)

    pp_size_from_topology = max(rank_to_stage.values()) + 1 if rank_to_stage else 1
    return ParallelTopologySnapshot(
        topo_id=ctx.epoch * 1000,
        rank_to_stage=rank_to_stage,
        pipeline_global_ranks=my_pp_ranks,
        data_parallel_global_ranks=my_dp_ranks,
        mpu_pipeline_model_parallel_world_size=pp_size_from_topology,
        mpu_data_parallel_world_size=num_pipelines,
        mpu_data_parallel_rank=my_dp_rank,
        mpu_pipeline_model_parallel_rank=my_stage,
        world_size=len(all_ranks),
        root_training_group_ranks=tuple(all_ranks),
        is_training_rank=my_rank in set(all_ranks),
        is_heterogeneous_pp=is_heterogeneous_pp,
        pipeline_replicas=pipeline_replicas_arg,
    )


class _MergeSyncCoord:
    """Coordinator for merge-sync path: all ranks skip model rebuild (donors unchanged, repair already rebuilt in Stage2)."""
    skip_rebuild_for_merge = True

    def __init__(self, rank: int, ctx: ReconfigContext):
        self._rank = rank
        self._ctx = ctx

    @property
    def is_repair(self) -> bool:
        return self._rank in set(self._ctx.get_repair_participants())


def _run_repair_migration(
    coord: Any,
    ctx: ReconfigContext,
    model: Any,
    optimizer: Any,
    args: Any,
) -> None:
    """Repair path: all ranks in this path are participants (donors + repair ranks); run Stage1 P2P migration."""
    from megatron.core.dynamic_topology.api.context import get_global_context

    _init_hotswap_and_context_for_repair(repair_training_pg=coord.migration_training_pg)
    dt_ctx = get_global_context()
    hotswap = getattr(dt_ctx, "hotswap_protocol", None) if dt_ctx is not None else None
    if hotswap is None:
        raise RuntimeError("hotswap_protocol not initialized, cannot run repair window")

    num_layers = _get_num_layers(args)
    if num_layers <= 0:
        raise RuntimeError("Cannot determine num_layers for repair migration")
    if ctx.repair_old_snapshot_metadata is not None and ctx.repair_next_snapshot is not None:
        old_snapshot_metadata = ctx.repair_old_snapshot_metadata
        next_snapshot = ctx.repair_next_snapshot
    else:
        old_snapshot_metadata = _build_old_snapshot_metadata(ctx, num_layers)
        next_snapshot = _build_full_topology_snapshot_for_migration(ctx, num_layers=num_layers)
    migration_service, type_a, need_migration = hotswap._prepare_fault_recovery_only(
        dead_ranks=tuple(ctx.dead_ranks),
        new_world_size=ctx.new_world_size,
        old_snapshot_metadata=old_snapshot_metadata,
        model=model,
        optimizer=optimizer,
        num_layers=num_layers,
        next_snapshot=next_snapshot,
        migration_control_pg=coord.migration_control_pg,
        migration_training_pg=coord.migration_training_pg,
        repair_training_pg=coord.repair_training_pg,
        repair_ranks=sorted(coord.repair_ranks),
        rank_map={int(k): int(v) for k, v in (ctx.rank_map or {}).items()},
        current_rank=int(ctx.new_rank) if int(getattr(ctx, "new_rank", -1)) >= 0 else None,
    )
    coord.set_migration_prepared(migration_service, type_a, need_migration)
    if not type_a:
        actual_donors = sorted({src for (_, src, _) in need_migration})
        logger.debug(
            "[Repair Window] Type B: need_migration %s entries, actual senders(planner)=%s",
            len(need_migration), actual_donors,
        )
    coord.run_stage1()


def _run_repair_stage2(
    coord: Any,
    ctx: ReconfigContext,
    model: Any,
    optimizer: Any,
    scheduler: Any = None,
) -> None:
    """Repair-group-only path: apply staging to model/optimizer (Stage2)."""
    from megatron.core.dynamic_topology.api.context import get_global_context
    from megatron.core.dynamic_topology.runtime import TopologyRuntime
    from megatron.core.dynamic_topology.registry import TopologyRegistry

    if not coord.is_repair:
        return
    num_layers = _get_num_layers(getattr(coord, "args", None)) if getattr(coord, "args", None) is not None else 0
    dt_ctx = get_global_context()
    rebuild_runtime = None
    # Stage2 model rebuild uses canonical post-degrade topology. Pass num_layers so
    # heterogeneous topology gets pipeline_replicas (per-pipeline layer ranges).
    rebuild_snapshot = _build_full_topology_snapshot_for_migration(
        ctx,
        num_layers=num_layers if num_layers > 0 else None,
    )
    if rebuild_snapshot is not None:
        rebuild_runtime = TopologyRuntime(
            snapshot=rebuild_snapshot,
            training_root_pg=getattr(coord, "migration_training_pg", None),
        )
    rank = dist.get_rank() if dist.is_initialized() else -1
    active_snapshot = TopologyRegistry.get_instance().active()
    active_stage = None if active_snapshot is None else active_snapshot.rank_to_stage.get(rank)
    migration_stage = None
    if ctx.repair_next_snapshot is not None:
        migration_stage = getattr(ctx.repair_next_snapshot, "rank_to_stage", {}).get(rank)
    rebuild_stage = getattr(rebuild_snapshot, "rank_to_stage", {}).get(rank) if rebuild_snapshot is not None else None
    pre_before, post_before = _model_pp_flags(model)
    if dt_ctx is not None:
        dt_ctx.model = model
        dt_ctx.optimizer = optimizer
        dt_ctx.scheduler = scheduler
        if _ft_model_provider is not None:
            dt_ctx.model_provider_func = _ft_model_provider
        # So rebuild uses correct old_mapping: set old layer offset from pre-fault topology.
        # stage_to_ranks is keyed by (pipe, stage) in OLD topology with OLD ranks; use old_rank to look up.
        old_meta = getattr(ctx, "repair_old_snapshot_metadata", None)
        if old_meta is not None and isinstance(old_meta, dict):
            stage_to_ranks = old_meta.get("stage_to_ranks") or {}
            stage_layer_ranges = old_meta.get("stage_layer_ranges") or {}
            # rank_map: old_rank -> new_rank; invert to get old_rank for current (new) rank
            new_to_old = {}
            for k, v in (ctx.rank_map or {}).items():
                new_to_old[int(v)] = int(k)
            old_rank = new_to_old.get(rank)
            if old_rank is None:
                old_rank = rank
            for (pipe, stage), ranks in stage_to_ranks.items():
                if old_rank in ranks:
                    layer_range = stage_layer_ranges.get((pipe, stage))
                    if isinstance(layer_range, (list, tuple)) and len(layer_range) >= 1:
                        dt_ctx.repair_old_layer_offset = int(layer_range[0])
                        logger.debug(
                            "[Rank %s] repair_old_layer_offset: new_rank=%s -> old_rank=%s (pipe,stage)=(%s,%s) layer_range=%s -> old_offset=%s",
                            rank, rank, old_rank, pipe, stage, layer_range, dt_ctx.repair_old_layer_offset,
                        )
                    else:
                        logger.warning("[Rank %s] (pipe,stage)=(%s,%s) has no layer_range", rank, pipe, stage)
                    break
            else:
                dt_ctx.repair_old_layer_offset = None
                logger.debug("[Rank %s] repair_old_layer_offset: old_rank=%s not in stage_to_ranks -> None", rank, old_rank)
        else:
            dt_ctx.repair_old_layer_offset = None
    coord.run_stage2(context=dt_ctx, rebuild_runtime=rebuild_runtime)
    if dt_ctx is not None:
        pre_after, post_after = _model_pp_flags(dt_ctx.model)
        expected_pre = (rebuild_stage == 0) if rebuild_stage is not None else None
        expected_post = None
        if rebuild_stage is not None and rebuild_snapshot is not None:
            pp_world = getattr(rebuild_snapshot, "mpu_pipeline_model_parallel_world_size", None)
            if pp_world is not None and pp_world > 0:
                my_pp_size = pp_world
                if getattr(rebuild_snapshot, "is_heterogeneous_pp", False) and getattr(
                    rebuild_snapshot, "pipeline_replicas", None
                ):
                    for repl in rebuild_snapshot.pipeline_replicas:
                        if repl is not None and hasattr(repl, "get_stage_for_rank") and repl.get_stage_for_rank(rank) is not None:
                            my_pp_size = getattr(repl, "pp_size", pp_world)
                            break
                expected_post = rebuild_stage == (my_pp_size - 1)
    # Skip dataloader rebuild in repair-only Stage2. The regular training loader
    # path uses WORLD/default_pg collectives, so rebuild must wait until merge
    # when all survivor ranks participate again.
    # Run finalize_pending_cleanup + wait_for_pending_operations in Stage2 (repair-only);
    # control plane is repair-scoped so collective does not hang. Merge path then skips these in execute_final_sync.
    if dt_ctx is not None:
        hotswap = getattr(dt_ctx, "hotswap_protocol", None)
        if hotswap is not None:
            hotswap.finalize_pending_cleanup()
        topo_mgr = getattr(dt_ctx, "topo_manager", None)
        if topo_mgr is not None:
            topo_mgr.wait_for_pending_operations(timeout=5.0)


def _run_post_commit_for_fault(
    rank: int,
    ctx: ReconfigContext,
    coord: Any,
    model: Any,
    optimizer: Any,
    scheduler: Any = None,
    merge_sync_group: Any = None,
) -> None:
    """FT merge path: update state + DDP update + final sync only (no rebuild, no dataloader)."""
    from megatron.core.dynamic_topology.api.context import get_global_context, get_or_create_global_context
    from megatron.core.dynamic_topology.registry import TopologyRegistry
    from megatron.core.dynamic_topology.transition import update_post_commit_state
    from megatron.core.dynamic_topology.post_commit_steps import run_post_commit_steps_ft_merge

    # No barrier here: caller _run_repair_merge_sync already did barrier(merge_sync_group) after new_group;
    # prepare+commit is collective, so ranks are in sync when entering.
    dt_ctx = get_global_context()
    if dt_ctx is None:
        dt_ctx = get_or_create_global_context()
        _init_hotswap_and_context_for_repair()
    if dt_ctx is not None and not getattr(coord, "is_repair", False):
        if model is not None:
            dt_ctx.model = model
        if optimizer is not None:
            dt_ctx.optimizer = optimizer
        if scheduler is not None:
            dt_ctx.scheduler = scheduler
    if dt_ctx is not None:
        update_post_commit_state(dt_ctx)
        run_post_commit_steps_ft_merge(
            dt_ctx,
            hotswap=getattr(dt_ctx, "hotswap_protocol", None),
            merge_sync_group=merge_sync_group,
        )
        if merge_sync_group is not None:
            dt_ctx.model_rebuilt = False
            dt_ctx.optimizer_rebuilt = False
            # Clear dynamic-topology transition state so the next pre_train_step hook does not
            # run execute_transition() (merge was done by FT path, not orchestrator); otherwise
            # all ranks may run transition again and hang or desync.
            if getattr(dt_ctx, "state", None) is not None:
                dt_ctx.state.pending_transition = False
                dt_ctx.state.executing_transition = False
            dt_ctx.pending_request = None
        try:
            from megatron.core.parallel_state import _set_global_memory_buffer
            _set_global_memory_buffer()
        except Exception as e:
            logger.warning("Post-commit set global memory buffer failed: %s", e)
        _ensure_num_microbatches_calculator_ready()


def _ensure_num_microbatches_calculator_ready() -> None:
    """Ensure global num_microbatches calculator is valid after FT topology commit."""
    try:
        from megatron.training import get_args
        from megatron.core import mpu
        from megatron.core.num_microbatches_calculator import (
            get_num_microbatches,
            destroy_num_microbatches_calculator,
            init_num_microbatches_calculator,
        )
    except Exception as e:
        logger.warning("[FT] Unable to import num_microbatches modules: %s", e)
        return
    try:
        args = get_args()
    except Exception as e:
        logger.warning("[FT] get_args unavailable, skip num_microbatches recovery: %s", e)
        return
    if args is None:
        return
    try:
        get_num_microbatches()
        return
    except Exception:
        pass
    try:
        dp_size = mpu.get_data_parallel_world_size(check_initialized=False)
    except Exception:
        dp_size = None
    dp_size = dp_size if (dp_size and dp_size >= 1) else max(1, int(getattr(args, "data_parallel_size", 1) or 1))
    try:
        destroy_num_microbatches_calculator()
        init_num_microbatches_calculator(
            dist.get_rank() if dist.is_initialized() else int(getattr(args, "rank", 0) or 0),
            getattr(args, "rampup_batch_size", None),
            int(getattr(args, "global_batch_size", 1) or 1),
            int(getattr(args, "micro_batch_size", 1) or 1),
            int(dp_size),
            decrease_batch_size_if_needed=True,
        )
        setattr(args, "decrease_batch_size_if_needed", True)
    except Exception as e:
        logger.warning("[FT] Failed to recover num_microbatches calculator: %s", e)


def _run_repair_merge_sync(
    rank: int,
    ctx: ReconfigContext,
    model: Any,
    optimizer: Any,
    scheduler: Any = None,
    total_layers: Optional[int] = None,
) -> None:
    """Rendezvous: barrier(WORLD) then full topology commit + post-commit (all ranks).
    Donors call when receiving MERGE_COMMIT; repair calls after Stage2.
    total_layers: required for heterogeneous merge (e.g. from args.num_layers).
    """
    global _ft_t2
    _ft_t2 = time.time()
    if dist.is_initialized():
        dist.barrier(group=dist.group.WORLD)
    merge_sync_group = None
    if dist.is_initialized() and ctx.new_world_size == dist.get_world_size(group=dist.group.WORLD):
        merge_sync_group = dist.new_group(ranks=list(range(ctx.new_world_size)))
    if merge_sync_group is not None and dist.is_initialized():
        dist.barrier(group=merge_sync_group)
    if ctx.route_plan:
        try:
            _ensure_training_pg_for_merge()
        except Exception as e:
            logger.warning("Pre-merge sync restore parallel_state failed: %s", e)
        plan = _route_plan_dict_to_plan(ctx.route_plan)
        if total_layers is not None:
            plan.meta["total_layers"] = total_layers
        _prepare_and_commit_from_route_plan(ctx, plan, total_layers=total_layers)
    else:
        pipeline_ranks, all_ranks = _get_published_topology(ctx)
        from megatron.core import parallel_state as mpu
        mpu.destroy_model_parallel()
        _prepare_and_commit_degraded_topology(ctx, pipeline_ranks, all_ranks)
    _run_post_commit_for_fault(
        rank, ctx, _MergeSyncCoord(rank, ctx), model, optimizer, scheduler,
        merge_sync_group=merge_sync_group,
    )


def _run_repair_window(
    rank: int,
    ctx: ReconfigContext,
    model: Any,
    optimizer: Any,
    args: Any,
    participant_ranks: Optional[List[int]] = None,
    scheduler: Any = None,
) -> bool:
    """Run repair window. Donors return after Stage1 and resume training; repair runs Stage2 then waits at merge sync.

    When manager sends MERGE_COMMIT (after repair_ready), donors join _run_repair_merge_sync; all ranks then do full topology commit.
    """
    global _ft_t1, _ft_t2
    try:
        from .repair_coordinator import RepairCoordinator

        repair_ranks = sorted(set(int(r) for r in (participant_ranks or [])))
        donor_ranks = sorted(set(range(ctx.new_world_size)) - set(repair_ranks))

        coord = RepairCoordinator(
            epoch=ctx.epoch,
            donor_ranks=donor_ranks,
            repair_ranks=repair_ranks,
            ready_step=-1,
        )
        # Stage2 needs args->num_layers to build heterogeneous pipeline_replicas.
        # Without this, rebuild_snapshot falls back to global max pp_size and may
        # build wrong local layer counts for pp=2 replicas.
        coord.args = args
        coord.create_repair_groups()
        try:
            # --- Stage1: P2P migration (all participants). Skip when no repair ranks (shrink-only). ---
            if repair_ranks:
                _run_repair_migration(coord, ctx, model, optimizer, args)

            if dist.is_initialized():
                dist.barrier(group=dist.group.WORLD)
            _write_reconfig_status(rank, ctx, "donor_migration_done")

            # Pre-create singleton PGs for repair ranks so patch_pg_only_for_repair_rebuild can set PG without overwriting layout.
            repair_rank_list = sorted(coord.repair_ranks)
            if repair_rank_list:
                rank_to_pg = {}
                for r in repair_rank_list:
                    rank_to_pg[r] = dist.new_group(ranks=[r])
                from megatron.core.dynamic_topology.post_commit_steps import set_repair_singleton_pgs
                set_repair_singleton_pgs(rank_to_pg)

            # --- Donors: refresh DDP process groups from parallel_state (degraded topology
            # already has correct per-stage DP groups without repair). Do NOT override with
            # a single donors-only group — DDP must use DP groups (same stage across pipelines).
            if not coord.is_repair:
                if model is not None:
                    try:
                        from megatron.core.dynamic_topology.rebuild.ddp_finalize import (
                            update_ddp_process_groups,
                        )
                        update_ddp_process_groups(model)
                        logger.debug(
                            "[Repair Window] Donor DDP updated (donors-only PG, new_rank=%s); resume training",
                            ctx.new_rank,
                        )
                    except Exception as e:
                        logger.warning("[Repair Window] Donor DDP update failed: %s", e)
                # No-repair path: set timing so _log_ft_restart_timing logs when execute_merge_commit runs _finalize_merge_done
                if not repair_ranks:
                    _ft_t1 = time.time()
                    _ft_t2 = _ft_t1
                return True

            # --- Repair only: Stage2 then wait for donors at merge sync ---
            _ft_t1 = time.time()
            _run_repair_stage2(coord, ctx, model, optimizer, scheduler)
            _write_reconfig_status(rank, ctx, "repair_ready", ready_step=-1)

            # Pass rebuilt model from context into merge sync so post-commit sees correct pre/post (dt_ctx may be replaced or overwritten during commit).
            model_for_merge = model
            if coord.is_repair:
                from megatron.core.dynamic_topology.api.context import get_global_context
                _dt = get_global_context()
                if _dt is not None and getattr(_dt, "model", None) is not None:
                    model_for_merge = _dt.model
            _run_repair_merge_sync(
                rank, ctx, model_for_merge, optimizer, scheduler,
                total_layers=_get_num_layers(args) or None,
            )
            _finalize_merge_done(rank, ctx)
            return True
        finally:
            coord.destroy_repair_groups()

    except Exception as e:
        logger.error("[Repair Window] failed: %s", e, exc_info=True)
        return _set_error_and_return(rank, ctx, f"repair window failed: {e}")


def _finalize_merge_done(rank: int, ctx: ReconfigContext) -> None:
    """Unified post-merge sync: state=NORMAL, write merge_done, WORLD barrier, log. Used by both repair and donor paths."""
    global _last_merge_done_epoch, _ft_t3
    _ft_t3 = time.time()
    ctx.state = ReconfigState.NORMAL
    _last_merge_done_epoch = int(ctx.epoch)
    _reconfig_pending.clear()
    _write_reconfig_status(rank, ctx, "merge_done")
    if dist.is_initialized():
        dist.barrier(group=dist.group.WORLD)
    _log_ft_restart_timing(rank)


def execute_merge_commit(
    rank: int,
    ctx: ReconfigContext,
    args: Any = None,
    model: Any = None,
    optimizer: Any = None,
    scheduler: Any = None,
    train_data_iterator: Any = None,
) -> bool:
    """Execute merge commit (Phase-B). Donors join repair at barrier; all ranks do full topology commit then NORMAL.

    1. Phase-A: execute_degraded_switch — donors return after Stage1 and resume training; repair does Stage2 and waits.
    2. Manager sends MERGE_COMMIT after repair_ready.
    3. This function: barrier (donors meet repair), full topology commit + post_commit, then _finalize_merge_done.
    """
    global _reconfig_context
    with _reconfig_lock:
        _reconfig_context = ctx
    try:
        _run_repair_merge_sync(
            rank, ctx, model, optimizer, scheduler,
            total_layers=_get_num_layers(args) or None,
        )
        _finalize_merge_done(rank, ctx)
        return True
    except Exception as e:
        logger.error("Merge commit failed: %s", e, exc_info=True)
        return _set_error_and_return(rank, ctx, str(e))


def _write_error_status(rank: int, ctx: ReconfigContext) -> None:
    """Helper to write error status back to agent."""
    _write_reconfig_status(rank, ctx, "error", error=ctx.error)


def _set_error_and_return(rank: int, ctx: ReconfigContext, error_msg: str) -> bool:
    """Set ERROR state, write status, and return False for early exit."""
    ctx.state = ReconfigState.ERROR
    ctx.error = error_msg
    _write_error_status(rank, ctx)
    return False


def _get_num_layers(args: Any) -> int:
    """Resolve num_layers from args (encoder_num_layers for encoder-only)."""
    if args is None:
        return 0
    return int(getattr(args, "num_layers", None) or getattr(args, "encoder_num_layers", None) or 0)


def execute_reconfiguration(
    rank: int,
    ctx: ReconfigContext,
    args: Any = None,
    model: Any = None,
    optimizer: Any = None,
    scheduler: Any = None,
    train_data_iterator: Any = None,
) -> bool:
    """Execute seamless reconfiguration by ``ctx.mode``."""
    if ctx.mode == "DEGRADE_ONLY":
        return execute_degraded_switch(rank, ctx, args, model, optimizer, scheduler)
    if ctx.mode == "MERGE_COMMIT":
        return execute_merge_commit(rank, ctx, args, model, optimizer, scheduler, train_data_iterator)
    logger.error("Unsupported reconfig mode: %s", ctx.mode)
    return _set_error_and_return(rank, ctx, f"Unsupported reconfig mode: {ctx.mode}")


def wrap_pretrain_for_fault_tolerance(pretrain_func: Callable) -> Callable:
    """Wrap the pretrain function with fault tolerance setup.
    
    This wrapper:
    1. Installs signal handlers
    2. Sets up initial status file for agent
    3. Registers pre_train_step_hook to return rebuilt model/optimizer/scheduler
    
    Args:
        pretrain_func: Original pretrain function
    
    Returns:
        Wrapped pretrain function
    """
    @wraps(pretrain_func)
    def wrapped(*args, **kwargs):
        global _ft_model_provider
        rank = int(os.environ.get("RANK", 0))
        _ft_model_provider = kwargs.get("model_provider") or (args[1] if len(args) > 1 else None)

        # Install signal handlers
        install_signal_handlers()

        # Connect back to local Agent IPC
        endpoint = os.environ.get(FT_AGENT_ENDPOINT_ENV, "")
        if endpoint:
            global _ipc_conn
            try:
                conn = connect_unix_jsonl(endpoint, on_message=_on_agent_ipc_message, connect_timeout_s=120.0)
                with _ipc_lock:
                    _ipc_conn = conn
            except Exception as e:
                logger.error("Failed to connect to agent IPC endpoint=%r: %s", endpoint, e)
        else:
            logger.warning("%s not set; trainer cannot communicate with agent", FT_AGENT_ENDPOINT_ENV)

        # Send initial status
        try:
            _write_reconfig_status(rank, ReconfigContext(epoch=0), "running")
        except Exception:
            pass
        
        # Register hook to return rebuilt objects after fault recovery
        _register_fault_tolerance_hook()
        
        try:
            return pretrain_func(*args, **kwargs)
        finally:
            # Cleanup
            uninstall_signal_handlers()
            with _ipc_lock:
                c = _ipc_conn
                _ipc_conn = None
            if c is not None:
                try:
                    c.close()
                except Exception:
                    pass
    
    return wrapped


def _register_fault_tolerance_hook() -> None:
    """Register pre_train_step_hook to return rebuilt model/optimizer/scheduler.
    
    After fault recovery, the global DynamicTopologyContext holds the rebuilt
    model/optimizer/scheduler. This hook returns them to the training loop
    via hook_updates so the loop uses the new objects instead of the old ones.
    """
    from megatron.training.training import register_pre_train_step_hook
    from megatron.core.dynamic_topology.api.context import get_global_context
    from megatron.core.dynamic_topology.post_commit_steps import collect_rebuild_updates
    
    def _fault_tolerance_pre_train_step_hook(**kwargs):
        """Return rebuilt objects from fault recovery context."""
        ctx = get_global_context()
        if ctx is None:
            return {}
        return collect_rebuild_updates(ctx)
    
    register_pre_train_step_hook(_fault_tolerance_pre_train_step_hook)
