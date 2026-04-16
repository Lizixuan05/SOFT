"""Builder for constructing topology snapshots from plans.

This module provides functions to build ParallelTopologySnapshot instances
from high-level topology plans or route plans.
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING, Union

import torch
import torch.distributed as dist

from .snapshot import ParallelTopologySnapshot
from .route_plan import RoutePlan

if TYPE_CHECKING:
    from .heterogeneous_pipeline import HeterogeneousRoutePlan

# Unified plan type covering homogeneous and heterogeneous pipeline definitions.
TopologyPlan = Union[RoutePlan, "HeterogeneousRoutePlan"]

logger = logging.getLogger(__name__)


def build_initial_route_plan_from_args(
    args,
    training_ranks: Sequence[int],
    get_embedding_ranks: Optional[Callable[[List[int], Optional[int]], List[int]]] = None,
    get_position_embedding_ranks: Optional[
        Callable[[List[int], Optional[int]], List[int]]
    ] = None,
) -> RoutePlan:
    """Construct the initial RoutePlan from Megatron arguments.

    This mirrors the legacy initialize_model_parallel rank layout while
    producing a pure metadata plan (no process groups).
    """

    world_size = len(training_ranks)
    tp_size = args.tensor_model_parallel_size
    pp_size = args.pipeline_model_parallel_size
    cp_size = getattr(args, "context_parallel_size", 1)

    if world_size % (tp_size * pp_size * cp_size) != 0:
        raise RuntimeError(
            f"world_size ({world_size}) must be divisible by tp*pp*cp ({tp_size * pp_size * cp_size})"
        )

    dp_size = world_size // (tp_size * pp_size * cp_size)
    order = 'tp-cp-ep-dp-pp' if not getattr(args, "use_tp_pp_dp_mapping", False) else 'tp-cp-ep-pp-dp'

    # Lazy import to avoid circular dependency
    from megatron.core.parallel_state import (
        RankGenerator,
        default_embedding_ranks,
        default_position_embedding_ranks,
    )

    rank_generator = RankGenerator(
        tp=tp_size,
        ep=1,
        dp=dp_size,
        pp=pp_size,
        cp=cp_size,
        order=order,
        rank_offset=0,
    )

    def _map_ranks(local_group: List[int]) -> List[int]:
        return [training_ranks[r] for r in local_group]

    # For pipeline parallel, we need to group ranks by their pipeline stage index
    # rank_generator.get_ranks("pp") returns pipeline parallel groups (all ranks in same PP group),
    # but we need ranks grouped by pipeline stage
    # For order 'tp-cp-ep-dp-pp', a rank's pipeline stage is: (rank // (tp*cp*ep*dp)) % pp
    order_tokens = order.split("-")
    pp_index = order_tokens.index("pp")
    stride_before_pp = 1
    for i in range(pp_index):
        dim_name = order_tokens[i]
        stride_before_pp *= rank_generator.name_to_size[dim_name]
    
    # Group ranks by pipeline stage
    pp_stage_ranks: Dict[int, List[int]] = {stage: [] for stage in range(pp_size)}
    for rank in range(rank_generator.world_size):
        pp_stage = (rank // stride_before_pp) % pp_size
        pp_stage_ranks[pp_stage].append(training_ranks[rank])
    
    # Verify all stages have ranks
    for stage in range(pp_size):
        if len(pp_stage_ranks[stage]) == 0:
            raise ValueError(
                f"Pipeline stage {stage} has no ranks assigned. "
                f"World size: {world_size}, TP: {tp_size}, DP: {dp_size}, PP: {pp_size}, CP: {cp_size}, "
                f"Order: {order}, Stride before PP: {stride_before_pp}"
            )

    dp_groups = [_map_ranks(ranks) for ranks in rank_generator.get_ranks("dp")]
    tp_groups = [_map_ranks(ranks) for ranks in rank_generator.get_ranks("tp")]

    pp_edges = [(i, i + 1) for i in range(pp_size - 1)]

    embedding_cb = get_embedding_ranks or default_embedding_ranks
    pos_embedding_cb = get_position_embedding_ranks or default_position_embedding_ranks

    embedding_ranks_meta: Dict[int, List[int]] = {}
    position_embedding_ranks_meta: Dict[int, List[int]] = {}

    for stage, stage_ranks in pp_stage_ranks.items():
        try:
            embedding_ranks_meta[stage] = list(embedding_cb(stage_ranks, stage))
        except TypeError:
            embedding_ranks_meta[stage] = list(embedding_cb(stage_ranks))

        try:
            position_embedding_ranks_meta[stage] = list(pos_embedding_cb(stage_ranks, stage))
        except TypeError:
            position_embedding_ranks_meta[stage] = list(pos_embedding_cb(stage_ranks))

    plan = RoutePlan(
        topo_id="initial",
        pp_stage_ranks=pp_stage_ranks,
        pp_edges=pp_edges,
        dp_groups=dp_groups,
        tp_groups=tp_groups,
        meta={
            "embedding_ranks": embedding_ranks_meta,
            "position_embedding_ranks": position_embedding_ranks_meta,
        },
    )

    plan.validate()
    return plan


def _is_nccl_process_group(pg: dist.ProcessGroup) -> bool:
    """Check if a process group uses NCCL backend.
    
    split_group only works on NCCL process groups. Calling it on Gloo PGs
    will fail with "No device associated with the default pg".
    """
    if pg is None:
        return False
    try:
        backend = dist.get_backend(pg)
        return backend.lower() == "nccl"
    except Exception:
        return False


def _split_or_new_group(
    parent_pg: dist.ProcessGroup,
    ranks: List[int],
    *,
    use_split_group: bool,
    strict_mode: bool = True,
    global_ranks: Optional[List[int]] = None,
) -> Optional[dist.ProcessGroup]:
    """Create a child process group using split_group or new_group.
    
    This function creates child groups (DP/TP/PP) from a parent TrainingWorld PG.
    
    split_group is used as a performance optimization when:
    - use_split_group is True
    - The API is available in this PyTorch build
    - parent_pg is confirmed to be an NCCL process group
    
    If any of these conditions are not met, falls back to new_group.
    
    Args:
        parent_pg: Parent process group (TrainingWorld NCCL PG)
        ranks: List of local ranks (relative to parent_pg) for split_group
        use_split_group: Whether to attempt split_group optimization
        strict_mode: If True, raise error when split_group fails for non-environmental reasons
        global_ranks: Global ranks for new_group fallback (required if ranks are local)
    
    Returns:
        The created process group, or None if ranks is empty or current rank not in group
    """
    if not ranks:
        return None
    
    # Determine if we can use split_group:
    # 1. Caller requested it
    # 2. API is available
    # 3. parent_pg is NCCL (split_group doesn't work on Gloo)
    can_use_split = (
        use_split_group
        and hasattr(dist.distributed_c10d, "split_group")
        and _is_nccl_process_group(parent_pg)
    )
    
    if not can_use_split and use_split_group:
        # Log why we're skipping split_group
        if not hasattr(dist.distributed_c10d, "split_group"):
            logger.debug("split_group API not available, using new_group")
        elif not _is_nccl_process_group(parent_pg):
            logger.debug(
                "parent_pg is not NCCL (split_group only works on NCCL), using new_group"
            )
    
    # Try split_group if conditions are met
    if can_use_split:
        try:
            return dist.distributed_c10d.split_group(parent_pg, list(ranks))
        except Exception as e:
            error_msg = str(e).lower()
            # "No device associated" is EXPECTED when the parent NCCL PG hasn't
            # performed any collective yet (lazy NCCLComm creation). This is not
            # a warning-worthy event - just fall back to new_group silently.
            is_device_not_bound = (
                "no device associated" in error_msg
                or ("device" in error_msg and "not" in error_msg)
            )
            
            if is_device_not_bound:
                # Expected: NCCL PG exists but hasn't bound to device yet
                logger.debug(
                    "split_group skipped (device not yet bound), using new_group"
                )
            elif strict_mode:
                raise RuntimeError(
                    f"split_group failed for parent_pg={parent_pg}, ranks={ranks}. "
                    f"Original error: {e}"
                ) from e
            else:
                # Unexpected error, but use debug instead of warning to reduce noise
                logger.debug("split_group failed, falling back to new_group: %s", e)
    
    # Fallback: use new_group with global ranks
    if global_ranks is not None:
        new_group_ranks = global_ranks
    else:
        # Convert local ranks to global ranks
        try:
            if hasattr(dist, "get_global_rank"):
                new_group_ranks = [
                    dist.get_global_rank(parent_pg, local_rank) for local_rank in ranks
                ]
            else:
                new_group_ranks = ranks
        except Exception:
            new_group_ranks = ranks
    
    # Use NCCL backend for child groups (matching TrainingWorld)
    backend = "nccl"
    
    # DEBUG: Log before creating group
    my_rank_in_parent = dist.get_rank(parent_pg)
    parent_world_size = dist.get_world_size(parent_pg)
    
    pg = dist.new_group(ranks=new_group_ranks, backend=backend)

    if isinstance(pg, dist.ProcessGroup):
        return pg
    elif isinstance(pg, int) and pg < 0:
        # Current rank not in group - normal behavior
        return None
    else:
        raise TypeError(f"dist.new_group returned unexpected type: {type(pg)}")


def _build_rank_to_stage(pp_stage_ranks: Dict[int, List[int]]) -> Dict[int, int]:
    """Build a mapping from rank to pipeline stage.
    
    Args:
        pp_stage_ranks: Mapping from stage to list of ranks
    
    Returns:
        Mapping from rank to stage
    
    Raises:
        ValueError: If a rank appears in multiple stages
    """
    mapping: Dict[int, int] = {}
    for stage, ranks in pp_stage_ranks.items():
        for r in ranks:
            if r in mapping:
                raise ValueError(
                    f"Rank {r} appears in multiple stages: {mapping[r]} and {stage}"
                )
            mapping[r] = stage
    return mapping


def _find_my_group(
    groups: List[Optional[dist.ProcessGroup]]
) -> Optional[dist.ProcessGroup]:
    """Find which group the current rank belongs to.
    
    Args:
        groups: List of process groups to check
    
    Returns:
        The group that contains the current rank, or None
    """
    for g in groups:
        if g is None:
            continue
        # Ensure g is a ProcessGroup, not an integer or other type
        if not isinstance(g, dist.ProcessGroup):
            logger.warning(
                f"_find_my_group: skipping non-ProcessGroup value (type={type(g)}, value={g})"
            )
            continue
        try:
            _ = dist.get_rank(g)
        except RuntimeError:
            # Not in this group
            continue
        else:
            return g
    return None


def _collect_all_process_groups(*containers: Any) -> Tuple[dist.ProcessGroup, ...]:
    """Collect and deduplicate non-None process groups from arbitrary containers."""

    def _walk(value: Any):
        if value is None:
            return
        # Handle dict - iterate over values
        if isinstance(value, dict):
            for v in value.values():
                yield from _walk(v)
            return
        # Handle standard iterable containers
        if isinstance(value, (list, tuple, set)):
            for v in value:
                yield from _walk(v)
            return
        # Handle dict views (dict_values, dict_keys, dict_items)
        # These are iterable but not recognized by isinstance as list/tuple/set
        type_name = type(value).__name__
        if type_name in ('dict_values', 'dict_keys', 'dict_items'):
            for v in value:
                yield from _walk(v)
            return
        # Treat as a single process group (or other non-iterable value)
        yield value

    seen: set[int] = set()
    ordered: List[dist.ProcessGroup] = []
    for container in containers:
        for pg in _walk(container):
            if pg is None:
                continue
            if id(pg) in seen:
                continue
            seen.add(id(pg))
            ordered.append(pg)

    return tuple(ordered)


def build_topology_snapshot_from_plan(
    plan: TopologyPlan,
    *,
    parent_pg: dist.ProcessGroup,
    training_ranks: Optional[Sequence[int]] = None,
    build_pg: bool = True,
    use_split_group: Optional[bool] = None,
    strict_mode: bool = True,
) -> ParallelTopologySnapshot:
    """Build ParallelTopologySnapshot from a RoutePlan or HeterogeneousRoutePlan; creates child PGs from parent_pg (TrainingWorld)."""
    try:
        from .heterogeneous_pipeline import HeterogeneousRoutePlan
        from .heterogeneous_builder import build_heterogeneous_topology_snapshot
    except Exception:
        HeterogeneousRoutePlan = None
        build_heterogeneous_topology_snapshot = None

    if (
        build_heterogeneous_topology_snapshot is not None
        and HeterogeneousRoutePlan is not None
        and isinstance(plan, HeterogeneousRoutePlan)
    ):
        effective_use_split_group = False if use_split_group is None else use_split_group
        return build_heterogeneous_topology_snapshot(
            plan,
            parent_pg=parent_pg,
            build_pg=build_pg,
            use_split_group=effective_use_split_group,
            strict_mode=strict_mode,
        )

    # Default to split_group for homogeneous plans when not explicitly set.
    use_split_group = True if use_split_group is None else use_split_group

    # Warn if parent_pg is not NCCL (split_group optimization won't work)
    if use_split_group and not _is_nccl_process_group(parent_pg):
        logger.warning(
            "parent_pg is not NCCL backend; split_group optimization disabled. "
            "Ensure parent_pg is the NCCL TrainingWorld PG (WORLD)."
        )

    # TrainingWorld == WORLD; use explicit training_ranks or derive from parent_pg size
    if training_ranks is None:
        world_size = dist.get_world_size(parent_pg)
        training_ranks = tuple(range(world_size))
    else:
        training_ranks = tuple(training_ranks)
    world_size = dist.get_world_size(parent_pg)
    if len(training_ranks) != world_size:
        raise ValueError(
            f"training_ranks size {len(training_ranks)} must equal parent_pg world_size {world_size}"
        )

    # Metadata-only branch for control-plane introspection (no TrainingWorld PGs built).
    if not build_pg:
        plan.validate()
        rank_to_stage = _build_rank_to_stage(plan.pp_stage_ranks)

        pipeline_global_ranks: List[int] = []
        for stage in range(len(plan.pp_stage_ranks)):
            if stage in plan.pp_stage_ranks:
                pipeline_global_ranks.extend(plan.pp_stage_ranks[stage])

        return ParallelTopologySnapshot(
            topo_id=plan.topo_id,
            pp_groups={},
            pp_state_groups={},
            rank_to_stage=rank_to_stage,
            world_size=len(training_ranks),
            all_process_groups=tuple(),
            root_training_group=None,
            root_training_group_ranks=training_ranks,
            is_training_rank=False,
            mpu_pipeline_model_parallel_world_size=len(plan.pp_stage_ranks),
            pipeline_global_ranks=pipeline_global_ranks,
        )

    # Build world→local mapping inside parent_pg
    world_to_local = {rank: rank for rank in range(world_size)}
    my_local_rank = dist.get_rank(parent_pg)
    my_global_rank = dist.get_global_rank(parent_pg, my_local_rank)
    
    # Validate the plan
    plan.validate()
    
    # ---------- 1. Build rank -> stage mapping ----------
    rank_to_stage = _build_rank_to_stage(plan.pp_stage_ranks)
    
    # Check that all assigned ranks are present in the parent mapping
    for r in rank_to_stage.keys():
        if r not in world_to_local:
            raise ValueError(
                f"Rank {r} in RoutePlan is not a member of the provided parent_pg"
            )
    
    # ---------- 2. Create DP/TP process groups ----------
    dp_groups_pgs: List[Optional[dist.ProcessGroup]] = []
    if plan.dp_groups is not None:
        for ranks in plan.dp_groups:
            # Sort to ensure consistent ordering across all ranks
            try:
                local_ranks = [world_to_local[r] for r in sorted(ranks)]
            except KeyError as e:
                raise ValueError(f"DP group references rank outside parent_pg: {e}")
            dp_groups_pgs.append(
                _split_or_new_group(
                    parent_pg,
                    local_ranks,
                    use_split_group=use_split_group,
                    strict_mode=strict_mode,
                    global_ranks=sorted(ranks),
                )
            )
    
    tp_groups_pgs: List[Optional[dist.ProcessGroup]] = []
    if plan.tp_groups is not None:
        for ranks in plan.tp_groups:
            try:
                local_ranks = [world_to_local[r] for r in sorted(ranks)]
            except KeyError as e:
                raise ValueError(f"TP group references rank outside parent_pg: {e}")
            tp_groups_pgs.append(
                _split_or_new_group(
                    parent_pg,
                    local_ranks,
                    use_split_group=use_split_group,
                    strict_mode=strict_mode,
                    global_ranks=sorted(ranks),
                )
            )
    
    # ---------- 3. Create PP adjacency PGs (training flow) ----------
    pp_groups: Dict[Tuple[int, int], dist.ProcessGroup] = {}
    for (src, dst) in sorted(plan.pp_edges):
        try:
            src_ranks = plan.pp_stage_ranks[src]
            dst_ranks = plan.pp_stage_ranks[dst]
        except KeyError as e:
            raise ValueError(f"pp_edges references unknown stage: {e}")

        try:
            edge_ranks_local = [world_to_local[r] for r in sorted(set(src_ranks + dst_ranks))]
        except KeyError as e:
            raise ValueError(f"PP edge references rank outside parent_pg: {e}")
        edge_ranks_global = sorted(set(src_ranks + dst_ranks))
        pg_edge = _split_or_new_group(
            parent_pg,
            edge_ranks_local,
            use_split_group=use_split_group,
            strict_mode=strict_mode,
            global_ranks=edge_ranks_global,
        )
        if pg_edge is not None:
            pp_groups[(src, dst)] = pg_edge

    # ---------- 4. State migration PGs ----------
    pp_state_groups: Dict[Tuple[int, int], dist.ProcessGroup] = dict(pp_groups)

    # ---------- 5. Find current rank's TP / DP group ----------
    my_tp_group = _find_my_group(tp_groups_pgs)
    my_dp_group = _find_my_group(dp_groups_pgs)

    dp_world_size: Optional[int] = None
    dp_rank: Optional[int] = None
    dp_global_ranks: Optional[List[int]] = None

    if my_dp_group is not None:
        dp_world_size = dist.get_world_size(my_dp_group)
        dp_rank = dist.get_rank(my_dp_group)
        for ranks in plan.dp_groups or []:
            if my_global_rank in ranks:
                dp_global_ranks = sorted(ranks)
                break

    # ---------- 6. Build pipeline aggregates ----------
    pp_size = len(plan.pp_stage_ranks)
    stage_to_ranks: Dict[int, List[int]] = {
        stage: sorted(ranks) for stage, ranks in plan.pp_stage_ranks.items()
    }
    stage_member_counts = {len(ranks) for ranks in stage_to_ranks.values()}
    heterogeneous = len(stage_member_counts) > 1
    ranks_per_stage = next(iter(stage_member_counts)) if stage_member_counts else 0

    pipeline_global_ranks: List[int] = []
    for stage in range(pp_size):
        if stage in stage_to_ranks:
            pipeline_global_ranks.extend(stage_to_ranks[stage])

    my_pp_group: Optional[dist.ProcessGroup] = None
    my_pp_rank: Optional[int] = rank_to_stage.get(my_global_rank, None)
    pipeline_groups_pgs: List[Optional[dist.ProcessGroup]] = []
    my_pipeline_group_ranks: Optional[List[int]] = None
    all_pgs: List[dist.ProcessGroup] = []

    if heterogeneous:
        if plan.dp_groups:
            my_pp_group = my_dp_group
            pipeline_groups_pgs = list(dp_groups_pgs)
            if dp_global_ranks is not None:
                my_pipeline_group_ranks = [
                    r
                    for stage in sorted(plan.pp_stage_ranks.keys())
                    for r in plan.pp_stage_ranks[stage]
                    if r in set(dp_global_ranks)
                ]
            for pg in pipeline_groups_pgs:
                if pg is not None:
                    all_pgs.append(pg)
    elif build_pg and ranks_per_stage > 0:
        for idx in range(ranks_per_stage):
            try:
                group_ranks = [stage_to_ranks[stage][idx] for stage in sorted(stage_to_ranks.keys())]
            except (KeyError, IndexError):
                raise ValueError(
                    "Pipeline stage ranks must align across stages to form pipeline groups."
                )
            if my_pipeline_group_ranks is None and my_global_rank in group_ranks:
                my_pipeline_group_ranks = list(group_ranks)
            try:
                local_ranks = [world_to_local[r] for r in group_ranks]
            except KeyError as e:
                raise ValueError(f"Pipeline group references rank outside parent_pg: {e}")

            pg = _split_or_new_group(
                parent_pg,
                local_ranks,
                use_split_group=use_split_group,
                strict_mode=strict_mode,
                global_ranks=group_ranks,
            )
            pipeline_groups_pgs.append(pg)
            if pg is not None:
                all_pgs.append(pg)
                if my_global_rank in group_ranks:
                    my_pp_group = pg

    tensor_model_parallel_global_ranks: Optional[List[int]] = None
    if plan.tp_groups is not None:
        for tp_ranks in plan.tp_groups:
            if my_global_rank in tp_ranks:
                tensor_model_parallel_global_ranks = sorted(tp_ranks)
                break

    tp_world_size: Optional[int] = None
    tp_rank: Optional[int] = None
    if my_tp_group is not None:
        tp_world_size = dist.get_world_size(my_tp_group)
        tp_rank = dist.get_rank(my_tp_group)

    # ---------- Compute model_parallel_global_ranks ----------
    # This is the union of TP and PP ranks that this rank participates in
    model_parallel_global_ranks: Optional[List[int]] = None
    if my_tp_group is not None and my_pp_group is not None and plan.tp_groups is not None:
        aggregated: List[int] = []
        for stage in sorted(plan.pp_stage_ranks.keys()):
            stage_ranks = sorted(plan.pp_stage_ranks[stage])
            for rank in stage_ranks:
                for tp_ranks in plan.tp_groups:
                    if my_global_rank in tp_ranks and rank in tp_ranks:
                        aggregated.append(rank)
                        break
        model_parallel_global_ranks = sorted(set(aggregated))
    elif my_pp_group is not None:
        model_parallel_global_ranks = list(my_pipeline_group_ranks or pipeline_global_ranks)
    elif my_tp_group is not None:
        model_parallel_global_ranks = tensor_model_parallel_global_ranks
    else:
        # Fallback: use training_ranks as model_parallel_global_ranks for simple topologies
        # This handles DP=1, TP=1, PP=N case where all training ranks form the model parallel group
        model_parallel_global_ranks = list(training_ranks)

    # ---------- Create a DEDICATED model_parallel_group ----------
    # CRITICAL FIX: Do NOT reuse my_pp_group or my_tp_group!
    # Each new topology must have its own PG to avoid "destroyed PG" errors after hotswap.
    my_mp_group: Optional[dist.ProcessGroup] = None
    if model_parallel_global_ranks and my_global_rank in model_parallel_global_ranks:
        try:
            mp_local_ranks = [world_to_local[r] for r in model_parallel_global_ranks]
            my_mp_group = _split_or_new_group(
                parent_pg,
                mp_local_ranks,
                use_split_group=use_split_group,
                strict_mode=strict_mode,
                global_ranks=model_parallel_global_ranks,
            )
            if my_mp_group is not None:
                all_pgs.append(my_mp_group)
                logger.debug(
                    f"[Builder] Created dedicated model_parallel_group: "
                    f"ranks={model_parallel_global_ranks}, topo_id={plan.topo_id}"
                )
        except KeyError as e:
            logger.warning(f"[Builder] Could not create model_parallel_group: {e}")
            my_mp_group = None

    # ---------- 7. Embedding process groups ----------
    embedding_ranks: List[int] = []
    position_embedding_ranks: List[int] = []
    meta = getattr(plan, "meta", {}) or {}

    if "embedding_ranks" in meta:
        emb_data = meta["embedding_ranks"]
        if isinstance(emb_data, dict):
            for ranks in emb_data.values():
                embedding_ranks.extend(ranks)
        else:
            embedding_ranks = list(emb_data)
    else:
        for stage in sorted(plan.pp_stage_ranks.keys()):
            stage_ranks = sorted(plan.pp_stage_ranks[stage])
            if stage_ranks:
                embedding_ranks.append(stage_ranks[0])

    if "position_embedding_ranks" in meta:
        pos_emb_data = meta["position_embedding_ranks"]
        if isinstance(pos_emb_data, dict):
            for ranks in pos_emb_data.values():
                position_embedding_ranks.extend(ranks)
        else:
            position_embedding_ranks = list(pos_emb_data)
    else:
        for stage in sorted(plan.pp_stage_ranks.keys()):
            stage_ranks = sorted(plan.pp_stage_ranks[stage])
            if stage_ranks:
                position_embedding_ranks.append(stage_ranks[-1])

    embedding_group = None
    position_embedding_group = None
    if build_pg and embedding_ranks:
        try:
            embedding_local_ranks = [world_to_local[r] for r in sorted(set(embedding_ranks))]
            embedding_global_ranks = sorted(set(embedding_ranks))
            embedding_group = _split_or_new_group(
                parent_pg,
                embedding_local_ranks,
                use_split_group=use_split_group,
                strict_mode=strict_mode,
                global_ranks=embedding_global_ranks,
            )
            if embedding_group is not None:
                all_pgs.append(embedding_group)
        except KeyError as e:
            logger.warning(f"[Builder] Could not create embedding_group: {e}")

    if build_pg and position_embedding_ranks:
        try:
            position_embedding_local_ranks = [
                world_to_local[r] for r in sorted(set(position_embedding_ranks))
            ]
            position_embedding_global_ranks = sorted(set(position_embedding_ranks))
            position_embedding_group = _split_or_new_group(
                parent_pg,
                position_embedding_local_ranks,
                use_split_group=use_split_group,
                strict_mode=strict_mode,
                global_ranks=position_embedding_global_ranks,
            )
            if position_embedding_group is not None:
                all_pgs.append(position_embedding_group)
        except KeyError as e:
            logger.warning(f"[Builder] Could not create position_embedding_group: {e}")

    # ---------- 8. Collect all PGs (excluding root_training_group) ----------
    all_pgs = _collect_all_process_groups(
        dp_groups_pgs,
        tp_groups_pgs,
        pipeline_groups_pgs,
        pp_groups,
        pp_state_groups,
        my_pp_group,
        my_tp_group,
        my_mp_group,
        embedding_group,
        position_embedding_group,
    )

    # ---------- 9. Set context parallel related groups ----------
    # Disable context parallelism for this snapshot; cp_size effectively becomes 1.
    context_parallel_group = None
    data_parallel_group_with_cp = None
    intra_partial_data_parallel_group_with_cp = None
    data_parallel_group_with_cp_gloo = None
    intra_partial_data_parallel_group_with_cp_gloo = None
    hierarchical_context_parallel_groups: List[dist.ProcessGroup] = []

    my_pipeline_global_ranks = my_pipeline_group_ranks or (pipeline_global_ranks or None)

    snapshot = ParallelTopologySnapshot(
        topo_id=plan.topo_id,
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
        pp_groups=pp_groups,
        pp_state_groups=pp_state_groups,
        pp_stage_pairs=pp_groups,
        pp_state_stage_pairs=pp_state_groups,
        rank_to_stage=rank_to_stage,
        world_size=world_size,
        all_process_groups=tuple(all_pgs),
        mpu_pipeline_model_parallel_world_size=pp_size,
        mpu_pipeline_model_parallel_rank=my_pp_rank,
        pipeline_global_ranks=my_pipeline_global_ranks,
        mpu_tensor_model_parallel_world_size=tp_world_size,
        mpu_tensor_model_parallel_rank=tp_rank,
        tensor_model_parallel_global_ranks=tensor_model_parallel_global_ranks,
        mpu_data_parallel_world_size=dp_world_size,
        mpu_data_parallel_rank=dp_rank,
        data_parallel_global_ranks=dp_global_ranks,
        model_parallel_global_ranks=model_parallel_global_ranks,
        embedding_global_ranks=embedding_ranks or None,
        position_embedding_global_ranks=position_embedding_ranks or None,
        # Expert parallel groups (default to size=1 when not using MoE)
        expert_model_parallel_group=None,
        expert_tensor_parallel_group=None,
        expert_tensor_and_model_parallel_group=None,
        expert_tensor_model_pipeline_parallel_group=None,
        expert_data_parallel_group=None,
        expert_data_parallel_group_gloo=None,
        intra_partial_expert_data_parallel_group=None,
        intra_partial_expert_data_parallel_group_gloo=None,
        inter_partial_expert_data_parallel_group=None,
        mpu_expert_model_parallel_world_size=1,  # Default to 1 (no expert parallelism)
        mpu_expert_model_parallel_rank=0,  # Default to 0 when size=1
        mpu_expert_tensor_parallel_world_size=None,
        mpu_expert_tensor_parallel_rank=None,
        root_training_group=parent_pg,
        root_training_group_ranks=training_ranks,
        is_training_rank=my_global_rank in training_ranks,
        is_heterogeneous_pp=heterogeneous,
    )

    return snapshot


def build_topology_snapshot_from_existing(
    topo_id: int,
    existing_groups: Dict[str, Any],
    existing_rank_mappings: Dict[str, Any],
    existing_overrides: Dict[str, Any],
    *,
    parent_pg: Optional[dist.ProcessGroup] = None,
) -> ParallelTopologySnapshot:
    """Build a topology snapshot from existing parallel state.
    
    This is a helper function to convert the current global parallel state
    into a snapshot. It's used during the migration to snapshot-based topology.
    
    Args:
        topo_id: Unique identifier for this topology
        existing_groups: Dictionary of existing process groups
        existing_rank_mappings: Dictionary of existing rank mappings
        existing_overrides: Dictionary of override values (world sizes, ranks)
        parent_pg: Optional parent training group to record in the snapshot
    
    Returns:
        A new ParallelTopologySnapshot capturing the existing state.
    """
    # Collect all non-None process groups
    all_groups = list(
        _collect_all_process_groups(
            existing_groups.values(),
            existing_groups.get("pp_groups"),
            existing_groups.get("pp_state_groups"),
        )
    )
    
    training_group = existing_groups.get('root_training_group', parent_pg)
    training_ranks = existing_rank_mappings.get('root_training_group_ranks')
    if training_ranks is None:
        raise RuntimeError(
            "existing snapshot missing root_training_group_ranks; "
            "this variant requires explicit training rank mapping."
        )
    training_ranks = tuple(training_ranks)

    if training_group is not None and training_group not in all_groups:
        all_groups.append(training_group)

    world_rank = dist.get_rank() if dist.is_initialized() else 0
    is_training_rank = world_rank in training_ranks

    snapshot = ParallelTopologySnapshot(
        topo_id=topo_id,
        # Basic parallel groups
        tensor_model_parallel_group=existing_groups.get('tensor_model_parallel_group'),
        pipeline_model_parallel_group=existing_groups.get('pipeline_model_parallel_group'),
        model_parallel_group=existing_groups.get('model_parallel_group'),
        data_parallel_group=existing_groups.get('data_parallel_group'),
        context_parallel_group=existing_groups.get('context_parallel_group'),
        # Gloo variants
        data_parallel_group_gloo=existing_groups.get('data_parallel_group_gloo'),
        data_parallel_group_with_cp_gloo=existing_groups.get('data_parallel_group_with_cp_gloo'),
        # Embedding groups
        embedding_group=existing_groups.get('embedding_group'),
        position_embedding_group=existing_groups.get('position_embedding_group'),
        # Combined groups
        tensor_and_data_parallel_group=existing_groups.get('tensor_and_data_parallel_group'),
        tensor_and_context_parallel_group=existing_groups.get('tensor_and_context_parallel_group'),
        tensor_and_data_parallel_group_with_cp=existing_groups.get('tensor_and_data_parallel_group_with_cp'),
        # Data parallel with CP
        data_parallel_group_with_cp=existing_groups.get('data_parallel_group_with_cp'),
        intra_partial_data_parallel_group_with_cp=existing_groups.get('intra_partial_data_parallel_group_with_cp'),
        intra_partial_data_parallel_group_with_cp_gloo=existing_groups.get('intra_partial_data_parallel_group_with_cp_gloo'),
        # Expert groups
        expert_model_parallel_group=existing_groups.get('expert_model_parallel_group'),
        expert_tensor_parallel_group=existing_groups.get('expert_tensor_parallel_group'),
        expert_tensor_and_model_parallel_group=existing_groups.get('expert_tensor_and_model_parallel_group'),
        expert_tensor_model_pipeline_parallel_group=existing_groups.get('expert_tensor_model_pipeline_parallel_group'),
        expert_data_parallel_group=existing_groups.get('expert_data_parallel_group'),
        expert_data_parallel_group_gloo=existing_groups.get('expert_data_parallel_group_gloo'),
        intra_partial_expert_data_parallel_group=existing_groups.get('intra_partial_expert_data_parallel_group'),
        intra_partial_expert_data_parallel_group_gloo=existing_groups.get('intra_partial_expert_data_parallel_group_gloo'),
        inter_partial_expert_data_parallel_group=existing_groups.get('inter_partial_expert_data_parallel_group'),
        # Hierarchical groups
        hierarchical_context_parallel_groups=existing_groups.get('hierarchical_context_parallel_groups'),
        # Distributed optimizer
        intra_distributed_optimizer_instance_group=existing_groups.get('intra_distributed_optimizer_instance_group'),
        # Rank mappings
        embedding_global_ranks=existing_rank_mappings.get('embedding_global_ranks'),
        position_embedding_global_ranks=existing_rank_mappings.get('position_embedding_global_ranks'),
        pipeline_global_ranks=existing_rank_mappings.get('pipeline_global_ranks'),
        data_parallel_global_ranks=existing_rank_mappings.get('data_parallel_global_ranks'),
        tensor_model_parallel_global_ranks=existing_rank_mappings.get('tensor_model_parallel_global_ranks'),
        model_parallel_global_ranks=existing_rank_mappings.get('model_parallel_global_ranks'),
        context_parallel_global_ranks=existing_rank_mappings.get('context_parallel_global_ranks'),
        data_parallel_global_ranks_with_cp=existing_rank_mappings.get('data_parallel_global_ranks_with_cp'),
        # Overrides
        mpu_tensor_model_parallel_world_size=existing_overrides.get('mpu_tensor_model_parallel_world_size'),
        mpu_pipeline_model_parallel_world_size=existing_overrides.get('mpu_pipeline_model_parallel_world_size'),
        mpu_data_parallel_world_size=existing_overrides.get('mpu_data_parallel_world_size'),
        mpu_data_parallel_rank=existing_overrides.get('mpu_data_parallel_rank'),
        mpu_tensor_model_parallel_rank=existing_overrides.get('mpu_tensor_model_parallel_rank'),
        mpu_pipeline_model_parallel_rank=existing_overrides.get('mpu_pipeline_model_parallel_rank'),
        # Expert overrides
        mpu_expert_model_parallel_world_size=existing_overrides.get('mpu_expert_model_parallel_world_size'),
        mpu_expert_model_parallel_rank=existing_overrides.get('mpu_expert_model_parallel_rank'),
        mpu_expert_tensor_parallel_world_size=existing_overrides.get('mpu_expert_tensor_parallel_world_size'),
        mpu_expert_tensor_parallel_rank=existing_overrides.get('mpu_expert_tensor_parallel_rank'),
        # Virtual pipeline
        virtual_pipeline_model_parallel_rank=existing_overrides.get('virtual_pipeline_model_parallel_rank'),
        virtual_pipeline_model_parallel_world_size=existing_overrides.get('virtual_pipeline_model_parallel_world_size'),
        # All groups
        all_process_groups=tuple(all_groups),
        root_training_group=training_group,
        root_training_group_ranks=training_ranks,
        is_training_rank=is_training_rank,
    )
    
    return snapshot
