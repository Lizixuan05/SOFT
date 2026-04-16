"""Topology calculator for fault-tolerant reconfiguration after rank failures."""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Set, Tuple

logger = logging.getLogger(__name__)
# 3b
# DEFAULT_PIPELINE_LENGTH_WEIGHTS: Optional[Dict[int, float]] = {
#     1: 0.0,
#     2: 0.080715,
#     3: 0.104731,
#     4: 0.14661,
#     5: 0.148432,
#     6: 0.162017,
#     7: 0.144892,
#     8: 0.212603,
# }
# # Default weights for microbatch allocation by pipeline length (num_stages -> weight).1b
# # Set to non-None to override 1/pp_size; e.g. {2: 0.6, 4: 0.4}. None = use 1/stages.
# DEFAULT_PIPELINE_LENGTH_WEIGHTS: Optional[Dict[int, float]] = {
#     1: 0.04011768226214579,
#     2: 0.07561389981084823,
#     3: 0.10785818516389414,
#     4: 0.13299807079520048,
#     5: 0.10739472039500132,
#     6: 0.18627666907360463,
#     7: 0.134633038961407,
#     8: 0.21510773353789853,
# }

# Default weights for microbatch allocation by pipeline length (num_stages -> weight).
# Set to non-None to override 1/pp_size; e.g. {2: 0.6, 4: 0.4}. None = use 1/stages.
# The following values are computed from profile_pipeline_results/profile_pp{7,8}.json
# using 1/avg_iter_time (sec) and normalized so the sum over pp={7,8} is 1.
# Pipelines with other lengths get default weight 0 here.
DEFAULT_PIPELINE_LENGTH_WEIGHTS: Optional[Dict[int, float]] = {
    1: 0.0,
    2: 0.0,
    3: 0.0,
    4: 0.0,
    5: 0.0,
    6: 0.0,
    7: 0.38268379988462464,
    8: 0.6173162001153754,
}


def compute_weights_from_timings(
    pp_to_avg_time_sec: Dict[int, float],
    min_pp: int = 1,
    max_pp: int = 8,
) -> Dict[int, float]:
    """Compute microbatch allocation weights from per-pipeline-length iteration times.

    Weight is proportional to throughput (1/time) so faster pipelines get more
    microbatches. Result is normalized so weights sum to 1.0. Missing pp keys
    get weight 0 (or 1/pp fallback if no timings at all).

    Args:
        pp_to_avg_time_sec: Map pipeline_length (num_stages) -> avg iteration time in seconds.
        min_pp: Minimum pipeline length to include (default 1).
        max_pp: Maximum pipeline length to include (default 8).

    Returns:
        Dict[pp_length, weight] suitable for TopologyCalculator pipeline_length_weights.
    """
    if not pp_to_avg_time_sec:
        w = {p: 1.0 / p for p in range(min_pp, max_pp + 1)}
        total = sum(w.values())
        return {p: x / total for p, x in w.items()}
    weights = {}
    for p in range(min_pp, max_pp + 1):
        t = pp_to_avg_time_sec.get(p)
        if t is not None and t > 0:
            weights[p] = 1.0 / t
        else:
            weights[p] = 1.0 / p  # fallback
    total = sum(weights.values())
    if total <= 0:
        return {p: 1.0 / p for p in range(min_pp, max_pp + 1)}
    return {p: w / total for p, w in weights.items()}


@dataclass
class TopologyConfig:
    """Distributed training topology. pipeline_stages is source of truth (heterogeneous)."""
    world_size: int = 1
    dp_size: int = 1
    pipeline_stages: List[int] = field(default_factory=list)
    microbatch_allocation: List[int] = field(default_factory=list)
    pp_size: int = 1  # For backward compatibility, but should match max(pipeline_stages) if provided

    def __post_init__(self):
        if self.pipeline_stages:
            if sum(self.pipeline_stages) != self.world_size:
                raise ValueError(
                    f"Invalid topology: pipeline_stages sum {sum(self.pipeline_stages)} "
                    f"!= world_size {self.world_size}"
                )
            if len(self.pipeline_stages) != self.dp_size:
                raise ValueError(
                    f"Invalid topology: pipeline_stages count {len(self.pipeline_stages)} "
                    f"!= dp_size {self.dp_size}"
                )
            self.pp_size = max(self.pipeline_stages)
        else:
            dp = max(1, self.dp_size)
            effective_pp = (
                self.pp_size
                if self.pp_size * dp == self.world_size
                else max(1, self.world_size // dp)
            )
            self.pipeline_stages = [effective_pp] * dp
            self.pp_size = effective_pp


@dataclass
class ReconfigPlan:
    """Reconfiguration plan after rank failures (new_topology.pipeline_stages is source of truth)."""
    old_world_size: int = 0
    dead_ranks: Set[int] = field(default_factory=set)
    survivor_ranks: List[int] = field(default_factory=list)
    rank_map: Dict[int, int] = field(default_factory=dict)
    new_topology: TopologyConfig = field(default_factory=TopologyConfig)
    master_addr: str = ""
    master_port: int = 29500
    old_pp_size: int = 1  # Old topology PP size (for building old_snapshot_metadata)
    old_dp_size: int = 1  # Old topology DP size (for building old_snapshot_metadata)
    old_pipeline_stages: Optional[List[int]] = None  # Old topology pipeline_stages (heterogeneous)
    repair_participants: List[int] = field(default_factory=list)  # Ranks that need state rebuild (from topology)
    repair_type: Literal["A", "B"] = "B"  # Default; set by trainer after prepare()


def _rank_info_stage_major(pipeline_stages: List[int]) -> Dict[int, Tuple[int, int]]:
    """rank -> (stage_idx, pipeline_length), stage-major (Megatron): rank = pipe + stage*num_pipelines."""
    info, np = {}, len(pipeline_stages)
    for i, n in enumerate(pipeline_stages):
        for j in range(n):
            info[i + j * np] = (j, n)
    return info


def _old_rank_info_stage_first(old_pipeline_stages: List[int], old_world_size: int) -> Dict[int, Tuple[int, int]]:
    """Old rank -> (stage_idx, pipeline_length), Megatron order: rank = stage*dp_size + pipe."""
    old_dp = len(old_pipeline_stages)
    if old_dp <= 0:
        return {r: (0, 1) for r in range(old_world_size)}
    return {r: (r // old_dp, old_pipeline_stages[r % old_dp]) for r in range(old_world_size)}


def compute_repair_participants(
    rank_map: Dict[int, int],
    new_pipeline_stages: List[int],
    dead_ranks: List[int],
    old_pipeline_stages: List[int],
) -> List[int]:
    """Ranks that need state rebuild (stage_idx or pipeline_length changed). Uses stage-major (Megatron) layout."""
    if not new_pipeline_stages:
        raise ValueError("new_pipeline_stages required")
    new_rank_info = _rank_info_stage_major(new_pipeline_stages)
    old_to_new = {int(k): int(v) for k, v in (rank_map or {}).items()}
    old_world_size = sum(old_pipeline_stages)
    old_rank_info = _old_rank_info_stage_first(old_pipeline_stages, old_world_size)
    dead_set = set(dead_ranks)
    changed = [
        old_to_new[old_rank]
        for old_rank in range(old_world_size)
        if old_rank not in dead_set
        and (old_rank_info[old_rank] != new_rank_info[old_to_new[old_rank]])
    ]
    return sorted(set(changed))


class TopologyCalculator:
    """Reconfig topology after failures with unified shape+mapping recovery."""

    def __init__(
        self,
        current_topology: TopologyConfig,
        master_addr: str = "localhost",
        base_port: int = 29500,
        pipeline_length_weights: Optional[Dict[int, float]] = None,
    ):
        self.current_topology = current_topology
        self.master_addr = master_addr
        self.base_port = base_port
        self._reconfig_epoch = 0
        # Custom weights per pipeline length; key=num_stages, value=weight. None => use DEFAULT_PIPELINE_LENGTH_WEIGHTS or 1/stages.
        self._pipeline_length_weights = pipeline_length_weights if pipeline_length_weights is not None else DEFAULT_PIPELINE_LENGTH_WEIGHTS
    
    def calculate_new_topology(
        self,
        dead_ranks: Set[int],
        old_pipeline_stages: Optional[List[int]] = None,
        total_microbatches: int = 1,
        min_stages_per_pipeline: int = 7,
    ) -> ReconfigPlan:
        """Compute ReconfigPlan after failures with unified two-step policy."""
        old_world_size = self.current_topology.world_size
        survivor_ranks = sorted(r for r in range(old_world_size) if r not in dead_ranks)
        new_world_size = len(survivor_ranks)
        if new_world_size == 0:
            raise ValueError("All ranks are dead, cannot reconfigure")
        old_pp_size = self.current_topology.pp_size
        old_dp_size = self.current_topology.dp_size
        old_stages_list = (
            old_pipeline_stages
            if old_pipeline_stages is not None
            else self.current_topology.pipeline_stages
        )
        plan_old_stages = old_stages_list or [old_pp_size] * max(1, old_dp_size)

        num_pipelines, pipeline_stages, microbatch_allocation = self._adaptive_hybrid_scheduling(
            new_world_size=new_world_size,
            min_stages_per_pipeline=min_stages_per_pipeline,
            total_microbatches=total_microbatches,
        )
        rank_map = self._build_rank_map_preserve_roles(
            survivor_ranks=survivor_ranks,
            old_pipeline_stages=plan_old_stages,
            new_pipeline_stages=pipeline_stages,
        )

        new_topology = self._derive_topology_from_pipelines(
            new_world_size=new_world_size,
            pipeline_stages=pipeline_stages,
            num_pipelines=num_pipelines,
            microbatch_allocation=microbatch_allocation,
        )
        self._reconfig_epoch += 1
        new_port = self.base_port + self._reconfig_epoch
        new_stages = new_topology.pipeline_stages or [new_topology.pp_size] * new_topology.dp_size
        repair_participants = compute_repair_participants(
            rank_map, new_stages, list(dead_ranks), plan_old_stages
        )
        plan = ReconfigPlan(
            old_world_size=old_world_size,
            dead_ranks=dead_ranks,
            survivor_ranks=survivor_ranks,
            rank_map=rank_map,
            new_topology=new_topology,
            master_addr=self.master_addr,
            master_port=new_port,
            old_pp_size=old_pp_size,
            old_dp_size=old_dp_size,
            old_pipeline_stages=plan_old_stages,
            repair_participants=repair_participants,
        )
        logger.info(
            f"Calculated reconfig plan: {old_world_size} -> {new_topology.world_size} ranks, "
            f"dead={dead_ranks}, pipelines={new_topology.dp_size}, "
            f"stages={new_topology.pipeline_stages}, microbatches={new_topology.microbatch_allocation}"
        )
        return plan
    
    def _build_rank_map_preserve_roles(
        self,
        survivor_ranks: List[int],
        old_pipeline_stages: List[int],
        new_pipeline_stages: List[int],
    ) -> Dict[int, int]:
        """Build old->new rank map maximizing preserved (stage_idx, pipeline_length)."""
        old_world_size = sum(old_pipeline_stages)
        new_world_size = sum(new_pipeline_stages)
        if len(survivor_ranks) != new_world_size:
            raise ValueError(
                f"survivor count {len(survivor_ranks)} != new world size {new_world_size}"
            )

        old_rank_info = _old_rank_info_stage_first(old_pipeline_stages, old_world_size)
        new_rank_info = _rank_info_stage_major(new_pipeline_stages)

        old_by_role: Dict[Tuple[int, int], List[int]] = {}
        for old_rank in sorted(survivor_ranks):
            role = old_rank_info[old_rank]
            old_by_role.setdefault(role, []).append(old_rank)

        new_by_role: Dict[Tuple[int, int], List[int]] = {}
        for new_rank, role in sorted(new_rank_info.items()):
            new_by_role.setdefault(role, []).append(new_rank)

        rank_map: Dict[int, int] = {}
        assigned_old: Set[int] = set()
        assigned_new: Set[int] = set()
        for role in sorted(set(old_by_role.keys()) & set(new_by_role.keys())):
            old_candidates = old_by_role[role]
            new_candidates = new_by_role[role]
            take = min(len(old_candidates), len(new_candidates))
            for idx in range(take):
                old_rank = old_candidates[idx]
                new_rank = new_candidates[idx]
                rank_map[old_rank] = new_rank
                assigned_old.add(old_rank)
                assigned_new.add(new_rank)

        remaining_old = [r for r in sorted(survivor_ranks) if r not in assigned_old]
        remaining_new = [r for r in sorted(new_rank_info.keys()) if r not in assigned_new]
        for old_rank, new_rank in zip(remaining_old, remaining_new):
            rank_map[old_rank] = new_rank

        return rank_map

    def _adaptive_hybrid_scheduling(
        self,
        new_world_size: int,
        min_stages_per_pipeline: int,
        total_microbatches: int,
    ) -> Tuple[int, List[int], List[int]]:
        """(num_pipelines, pipeline_stages, microbatch_allocation) with uniform stages + weight-based microbatches."""
        num_pipelines = new_world_size // min_stages_per_pipeline
        if num_pipelines < 1:
            raise ValueError(f"Insufficient resources: {new_world_size} GPUs < {min_stages_per_pipeline} stages/pipeline")
        pipeline_stages = self._generate_uniform_pipeline_stages(new_world_size, num_pipelines)
        # When caller did not pass total (default 1) and we have multiple pipelines, use 1 per pipeline
        if total_microbatches == 1 and num_pipelines > 1:
            total_microbatches = num_pipelines
        microbatch_allocation = self._allocate_microbatches_heterogeneous(pipeline_stages, total_microbatches)
        return num_pipelines, pipeline_stages, microbatch_allocation
    
    def _generate_uniform_pipeline_stages(self, total_gpus: int, num_pipelines: int) -> List[int]:
        """Uniform stages: sum == total_gpus, max - min <= 1."""
        base, rem = total_gpus // num_pipelines, total_gpus % num_pipelines
        return [base + 1] * rem + [base] * (num_pipelines - rem)

    def _allocate_microbatches_heterogeneous(self, pipeline_stages: List[int], total_microbatches: int) -> List[int]:
        """Allocate by weights; same weight -> same count. Use floor only, no remainder (sum may < total_microbatches)."""
        if self._pipeline_length_weights is not None:
            weights = [
                self._pipeline_length_weights.get(p, 1.0 / p) for p in pipeline_stages
            ]
        else:
            weights = [1.0 / p for p in pipeline_stages]
        total_w = sum(weights)
        if total_w <= 0:
            weights = [1.0 / p for p in pipeline_stages]
            total_w = sum(weights)
        # Floor per pipeline so same weight gets same count; do not distribute remainder (avoids straggler).
        allocation = [int(total_microbatches * w / total_w) for w in weights]
        return allocation

    def _derive_topology_from_pipelines(
        self,
        new_world_size: int,
        pipeline_stages: List[int],
        num_pipelines: int,
        microbatch_allocation: List[int],
    ) -> TopologyConfig:
        max_pp = max(pipeline_stages) if pipeline_stages else 1
        return TopologyConfig(
            world_size=new_world_size,
            pp_size=max_pp,
            dp_size=num_pipelines,
            pipeline_stages=pipeline_stages,
            microbatch_allocation=microbatch_allocation,
        )


def reconfig_plan_to_route_plan_dict(plan: ReconfigPlan, topo_id: str = "reconfig") -> Dict:
    """RoutePlan dict from ReconfigPlan with stage-major rank layout.

    For homogeneous pipeline topologies, dp_groups follow Megatron DP semantics
    (grouped by pipeline stage, each group size == dp degree). For heterogeneous
    topologies, dp_groups are encoded as per-pipeline rank lists and consumed by
    the heterogeneous merge path.
    """
    topo = plan.new_topology
    stages = topo.pipeline_stages or ([topo.pp_size] * max(1, topo.dp_size))
    if sum(stages) != topo.world_size:
        raise ValueError(f"pipeline_stages sum {sum(stages)} != world_size {topo.world_size}")
    num_pipelines = len(stages)
    # Stage-major: pipeline i has ranks [i + j*num_pipelines for j in range(stages[i])]
    pipeline_ranks: List[List[int]] = [
        [i + j * num_pipelines for j in range(n)] for i, n in enumerate(stages)
    ]
    max_stage = max(stages) if stages else 1
    pp_stage_ranks: Dict[int, List[int]] = {}
    for s in range(max_stage):
        pp_stage_ranks[s] = [p[s] for p in pipeline_ranks if len(p) > s]
    pp_edges = [(s, s + 1) for s in range(max_stage - 1)]
    if len(set(stages)) > 1:
        # Heterogeneous pipelines: downstream merge treats dp_groups as pipeline groups.
        dp_groups = [list(p) for p in pipeline_ranks]
    else:
        # Homogeneous pipelines: DP groups are stage replicas across all pipelines.
        dp_groups = [list(pp_stage_ranks[s]) for s in range(max_stage)]
    tp_groups = [[r] for r in range(topo.world_size)]
    return {
        "topo_id": topo_id,
        "pp_stage_ranks": pp_stage_ranks,
        "pp_edges": pp_edges,
        "dp_groups": dp_groups,
        "tp_groups": tp_groups,
        "meta": {},
    }

