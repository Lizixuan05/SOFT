import os

import torch
from torch import nn

from megatron.core.state_migration.layer_mapping import iter_layer_params_from_mapping
from megatron.core.state_migration.planner import StateMigrationPlanner
from megatron.core.state_migration.topology import (
    build_layer_ownership_from_stage_mapping,
    filter_layer_ownership_to_survivors,
)
from megatron.core.state_migration.types import MigrationPhase, StateKind, MigrationPlan
from megatron.fault_tolerance.topology_calculator import TopologyCalculator, TopologyConfig


def test_assign_donor_by_balancer_is_deterministic():
    planner = StateMigrationPlanner(model=None, dist_opt=None)
    donor_load_bytes = {10: 0, 11: 0}
    donor_task_count = {10: 0, 11: 0}

    pairs = planner._assign_donor_by_balancer(
        candidate_donors=(10, 11),
        dst_ranks=(2, 3, 4, 5),
        bytes_estimate=8,
        donor_load_bytes=donor_load_bytes,
        donor_task_count=donor_task_count,
    )

    assert pairs == [(10, 2), (11, 3), (10, 4), (11, 5)]
    assert donor_load_bytes == {10: 16, 11: 16}
    assert donor_task_count == {10: 2, 11: 2}


def test_round_robin_phase2_mapping():
    planner = StateMigrationPlanner(model=None, dist_opt=None)
    pairs = planner._map_pairs_round_robin(src_ranks=(7,), dst_ranks=(1, 2, 3))
    assert pairs == [(7, 1), (7, 2), (7, 3)]


class _ToyModel(nn.Module):
    def __init__(self, num_layers: int = 12, hidden: int = 1024):
        super().__init__()
        self.embedding = nn.Module()
        self.embedding.word_embeddings = nn.Embedding(16, hidden)
        self.embedding.position_embeddings = nn.Embedding(16, hidden)
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(num_layers)])
        self.decoder.final_layernorm = nn.LayerNorm(hidden)
        self.output_layer = nn.Linear(hidden, hidden, bias=False)


def _old_stage_to_ranks_from_dp_pp(dp_size: int, pp_size: int) -> dict:
    # old layout is stage-first: rank = stage * dp + pipe
    return {
        stage: tuple(stage * dp_size + pipe for pipe in range(dp_size))
        for stage in range(pp_size)
    }


def _new_stage_to_ranks_from_pipeline_stages(pipeline_stages: list[int]) -> dict:
    # new layout is stage-major: rank = pipe + stage * num_pipelines
    num_pipelines = len(pipeline_stages)
    stage_to_ranks: dict = {}
    for replica_id, depth in enumerate(pipeline_stages):
        for stage_id in range(depth):
            rank = replica_id + stage_id * num_pipelines
            stage_to_ranks[(replica_id, stage_id)] = (rank,)
    return stage_to_ranks


def _uniform_layer_ranges(pp_size: int, num_layers: int) -> dict:
    each = max(1, (num_layers + pp_size - 1) // pp_size)
    ranges = {}
    start = 0
    for stage in range(pp_size):
        end = min(num_layers, start + each)
        ranges[stage] = (start, end)
        start = end
    return ranges


def _layer_ranges_for_pipeline_stages(pipeline_stages: list[int], num_layers: int) -> dict:
    out = {}
    for replica_id, depth in enumerate(pipeline_stages):
        each = max(1, (num_layers + depth - 1) // depth)
        start = 0
        for stage_id in range(depth):
            end = min(num_layers, start + each)
            out[(replica_id, stage_id)] = (start, end)
            start = end
    return out


def _make_optimizer_with_state(model: nn.Module):
    """Build a plain Adam so StateRegistry sees optimizer state (exp_avg, exp_avg_sq, step)."""
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for group in opt.param_groups:
        for p in group["params"]:
            opt.state[p] = {
                "step": torch.tensor(0.0, device=p.device),
                "exp_avg": torch.zeros_like(p),
                "exp_avg_sq": torch.zeros_like(p),
            }
    return opt


def _print_migration_plan(plan, repair_set: set[int], donor_set: set[int], rank_map: dict | None = None) -> None:
    tasks = plan.global_tasks or []
    phase1_param = [t for t in tasks if t.phase == MigrationPhase.PHASE1_IMPORT and t.state_kind == StateKind.PARAM]
    phase2_param = [t for t in tasks if t.phase == MigrationPhase.PHASE2_RESHARD and t.state_kind == StateKind.PARAM]
    phase2_opt = [t for t in tasks if t.phase == MigrationPhase.PHASE2_RESHARD and t.state_kind != StateKind.PARAM]
    phase1_opt = [t for t in tasks if t.phase == MigrationPhase.PHASE1_IMPORT and t.state_kind != StateKind.PARAM]
    print("\n=== migration_plan (full, all ranks merged) ===")
    print("NOTE: All src_rank/dst_rank in the plan are in NEW rank space (after rank_map).")
    if rank_map is not None:
        new_to_old = {v: k for k, v in sorted(rank_map.items())}
        print(f"rank_map (old->new) full: {sorted(rank_map.items())}")
        print(f"  new_to_old sample: new_rank 23 = old_rank {new_to_old.get(23, '?')}, new_rank 21 = old_rank {new_to_old.get(21, '?')}")
    print(f"total_tasks={len(tasks)}")
    print(f"phase1_param_tasks={len(phase1_param)} phase1_opt_tasks={len(phase1_opt)}")
    print(f"phase2_param_tasks={len(phase2_param)} phase2_opt_state_tasks={len(phase2_opt)}")
    print(f"repair_ranks={sorted(repair_set)}")
    print(f"donor_ranks={sorted(donor_set)}")

    full = os.getenv("FT_TEST_PRINT_FULL_PLAN", "0") == "1"
    cap = len(phase1_param) if full else min(12, len(phase1_param))
    print("phase1_param_sample(src->dst,fqn):")
    for t in phase1_param[:cap]:
        print(f"  {t.src_rank}->{t.dst_rank} {t.src.param_fqn}")
    cap = len(phase2_param) if full else min(12, len(phase2_param))
    print("phase2_param_sample(src->dst,fqn):")
    for t in phase2_param[:cap]:
        print(f"  {t.src_rank}->{t.dst_rank} {t.src.param_fqn}")
    if phase2_opt:
        cap = len(phase2_opt) if full else min(8, len(phase2_opt))
        print("phase2_opt_state_sample(src->dst,fqn):")
        for t in phase2_opt[:cap]:
            print(f"  {t.src_rank}->{t.dst_rank} {t.src.param_fqn}")


def test_planner_v2_with_topology_calculator_generated_new_topology(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    num_layers = 24
    old_dp, old_pp = 4, 4
    old_world = old_dp * old_pp
    old_pipeline_stages = [old_pp] * old_dp
    calculator = TopologyCalculator(
        current_topology=TopologyConfig(
            world_size=old_world,
            dp_size=old_dp,
            pp_size=old_pp,
            pipeline_stages=old_pipeline_stages,
        )
    )
    reconfig = calculator.calculate_new_topology(dead_ranks={15}, old_pipeline_stages=old_pipeline_stages)

    old_stage_to_ranks = _old_stage_to_ranks_from_dp_pp(old_dp, old_pp)
    old_ownership_full = build_layer_ownership_from_stage_mapping(
        stage_to_ranks=old_stage_to_ranks,
        num_layers=num_layers,
        stage_layer_ranges=_uniform_layer_ranges(old_pp, num_layers),
    )
    # Remap old_ownership to new rank space (same as real path: planner sees only new ranks).
    # This makes the test consider topology remapping (e.g. old rank 8 -> new rank 10).
    alive_ranks = set(range(old_world)) - set(reconfig.dead_ranks)
    old_to_new = reconfig.rank_map
    old_ownership = filter_layer_ownership_to_survivors(
        old_ownership_full, alive_ranks=alive_ranks, old_to_new=old_to_new
    )

    new_stage_to_ranks = _new_stage_to_ranks_from_pipeline_stages(reconfig.new_topology.pipeline_stages)
    new_ownership = build_layer_ownership_from_stage_mapping(
        stage_to_ranks=new_stage_to_ranks,
        num_layers=num_layers,
        stage_layer_ranges=_layer_ranges_for_pipeline_stages(reconfig.new_topology.pipeline_stages, num_layers),
    )

    model = _ToyModel(num_layers=num_layers)
    optimizer = _make_optimizer_with_state(model)
    planner = StateMigrationPlanner(model=model, dist_opt=optimizer)

    donor_ranks = sorted(set(range(reconfig.new_topology.world_size)) - set(reconfig.repair_participants))
    repair_ranks = sorted(reconfig.repair_participants)
    world_size = reconfig.new_topology.world_size

    # Build plan from each rank and merge global_tasks to get full migration plan
    all_tasks = []
    last_plan = None
    for r in range(world_size):
        monkeypatch.setattr(torch.distributed, "get_rank", lambda rank=r: rank)
        plan = planner.build_plan(
            None,
            None,
            old_ownership=old_ownership,
            new_ownership=new_ownership,
            layer_param_iter=iter_layer_params_from_mapping(model),
            param_availability=None,
            control_pg=None,
            donor_ranks=donor_ranks,
            repair_ranks=repair_ranks,
            current_rank=r,
        )
        all_tasks.extend(plan.global_tasks or [])
        last_plan = plan

    merged_plan = MigrationPlan(
        global_tasks=all_tasks,
        local_send_tasks=[],
        local_recv_tasks=[],
        total_bytes=sum(t.src.numel * t.src.dtype.itemsize for t in all_tasks),
        old_pp_stage_ranks=last_plan.old_pp_stage_ranks if last_plan else None,
        new_pp_stage_ranks=last_plan.new_pp_stage_ranks if last_plan else None,
        dst_meta=last_plan.dst_meta if last_plan else None,
    )
    repair_set = set(reconfig.repair_participants)
    donor_set = set(range(world_size)) - repair_set
    _print_migration_plan(merged_plan, repair_set, donor_set, rank_map=reconfig.rank_map)

    phase1_tasks = [t for t in all_tasks if t.phase == MigrationPhase.PHASE1_IMPORT and t.state_kind == StateKind.PARAM]
    phase2_tasks = [t for t in all_tasks if t.phase == MigrationPhase.PHASE2_RESHARD and t.state_kind == StateKind.PARAM]
    phase2_opt_tasks = [t for t in all_tasks if t.phase == MigrationPhase.PHASE2_RESHARD and t.state_kind != StateKind.PARAM]
    assert len(phase2_tasks) > 0
    assert all(t.src_rank != t.dst_rank for t in phase1_tasks)
    assert all(t.src_rank != t.dst_rank for t in phase2_tasks)
    assert all(t.src_rank in repair_set for t in phase2_tasks)
    assert all(t.dst_rank in repair_set for t in phase2_tasks)
    if phase1_tasks:
        assert all(t.src_rank in donor_set for t in phase1_tasks)
        assert all(t.dst_rank in repair_set for t in phase1_tasks)
    # With dist_opt provided, we expect optimizer state tasks in the merged plan
    assert len(phase2_opt_tasks) > 0, "expected phase2 optimizer state tasks when dist_opt has state"

    # --- Second fault injection: use first reconfig's new topology as current, kill one more rank ---
    world_after_first = reconfig.new_topology.world_size
    dead_rank_2 = world_after_first - 1  # e.g. 30 when world_after_first=31
    calculator2 = TopologyCalculator(current_topology=reconfig.new_topology)
    reconfig2 = calculator2.calculate_new_topology(
        dead_ranks={dead_rank_2},
        old_pipeline_stages=reconfig.new_topology.pipeline_stages,
    )

    # Old ownership for second migration = first reconfig's new topology (stage-major)
    old_stage_to_ranks_2 = _new_stage_to_ranks_from_pipeline_stages(reconfig.new_topology.pipeline_stages)
    old_ownership_full_2 = build_layer_ownership_from_stage_mapping(
        stage_to_ranks=old_stage_to_ranks_2,
        num_layers=num_layers,
        stage_layer_ranges=_layer_ranges_for_pipeline_stages(reconfig.new_topology.pipeline_stages, num_layers),
    )
    alive_ranks_2 = set(range(world_after_first)) - set(reconfig2.dead_ranks)
    old_ownership_2 = filter_layer_ownership_to_survivors(
        old_ownership_full_2,
        alive_ranks=alive_ranks_2,
        old_to_new=reconfig2.rank_map,
    )
    new_stage_to_ranks_2 = _new_stage_to_ranks_from_pipeline_stages(reconfig2.new_topology.pipeline_stages)
    new_ownership_2 = build_layer_ownership_from_stage_mapping(
        stage_to_ranks=new_stage_to_ranks_2,
        num_layers=num_layers,
        stage_layer_ranges=_layer_ranges_for_pipeline_stages(reconfig2.new_topology.pipeline_stages, num_layers),
    )

    donor_ranks_2 = sorted(set(range(reconfig2.new_topology.world_size)) - set(reconfig2.repair_participants))
    repair_ranks_2 = sorted(reconfig2.repair_participants)
    world_size_2 = reconfig2.new_topology.world_size

    all_tasks_2 = []
    last_plan_2 = None
    for r in range(world_size_2):
        monkeypatch.setattr(torch.distributed, "get_rank", lambda rank=r: rank)
        plan_2 = planner.build_plan(
            None,
            None,
            old_ownership=old_ownership_2,
            new_ownership=new_ownership_2,
            layer_param_iter=iter_layer_params_from_mapping(model),
            param_availability=None,
            control_pg=None,
            donor_ranks=donor_ranks_2,
            repair_ranks=repair_ranks_2,
            current_rank=r,
        )
        all_tasks_2.extend(plan_2.global_tasks or [])
        last_plan_2 = plan_2

    merged_plan_2 = MigrationPlan(
        global_tasks=all_tasks_2,
        local_send_tasks=[],
        local_recv_tasks=[],
        total_bytes=sum(t.src.numel * t.src.dtype.itemsize for t in all_tasks_2),
        old_pp_stage_ranks=last_plan_2.old_pp_stage_ranks if last_plan_2 else None,
        new_pp_stage_ranks=last_plan_2.new_pp_stage_ranks if last_plan_2 else None,
        dst_meta=last_plan_2.dst_meta if last_plan_2 else None,
    )
    repair_set_2 = set(reconfig2.repair_participants)
    donor_set_2 = set(range(world_size_2)) - repair_set_2
    _print_migration_plan(merged_plan_2, repair_set_2, donor_set_2, rank_map=reconfig2.rank_map)

    phase1_2 = [t for t in all_tasks_2 if t.phase == MigrationPhase.PHASE1_IMPORT and t.state_kind == StateKind.PARAM]
    phase2_2 = [t for t in all_tasks_2 if t.phase == MigrationPhase.PHASE2_RESHARD and t.state_kind == StateKind.PARAM]
    phase2_opt_2 = [t for t in all_tasks_2 if t.phase == MigrationPhase.PHASE2_RESHARD and t.state_kind != StateKind.PARAM]
    assert reconfig2.new_topology.world_size == world_after_first - 1
    assert len(phase2_2) > 0
    assert all(t.src_rank in repair_set_2 for t in phase2_2)
    assert all(t.dst_rank in repair_set_2 for t in phase2_2)
    if phase1_2:
        assert all(t.src_rank in donor_set_2 for t in phase1_2)
        assert all(t.dst_rank in repair_set_2 for t in phase1_2)
    assert len(phase2_opt_2) > 0, "expected phase2 opt tasks after second fault (donor layers may have no source -> OPT missing in rebuild)"

    # --- Third fault injection: use second reconfig's new topology as current, kill one more rank ---
    world_after_second = reconfig2.new_topology.world_size
    dead_rank_3 = world_after_second - 1
    calculator3 = TopologyCalculator(current_topology=reconfig2.new_topology)
    reconfig3 = calculator3.calculate_new_topology(
        dead_ranks={dead_rank_3},
        old_pipeline_stages=reconfig2.new_topology.pipeline_stages,
    )

    old_stage_to_ranks_3 = _new_stage_to_ranks_from_pipeline_stages(reconfig2.new_topology.pipeline_stages)
    old_ownership_full_3 = build_layer_ownership_from_stage_mapping(
        stage_to_ranks=old_stage_to_ranks_3,
        num_layers=num_layers,
        stage_layer_ranges=_layer_ranges_for_pipeline_stages(reconfig2.new_topology.pipeline_stages, num_layers),
    )
    alive_ranks_3 = set(range(world_after_second)) - set(reconfig3.dead_ranks)
    old_ownership_3 = filter_layer_ownership_to_survivors(
        old_ownership_full_3,
        alive_ranks=alive_ranks_3,
        old_to_new=reconfig3.rank_map,
    )
    new_stage_to_ranks_3 = _new_stage_to_ranks_from_pipeline_stages(reconfig3.new_topology.pipeline_stages)
    new_ownership_3 = build_layer_ownership_from_stage_mapping(
        stage_to_ranks=new_stage_to_ranks_3,
        num_layers=num_layers,
        stage_layer_ranges=_layer_ranges_for_pipeline_stages(reconfig3.new_topology.pipeline_stages, num_layers),
    )

    donor_ranks_3 = sorted(set(range(reconfig3.new_topology.world_size)) - set(reconfig3.repair_participants))
    repair_ranks_3 = sorted(reconfig3.repair_participants)
    world_size_3 = reconfig3.new_topology.world_size

    all_tasks_3 = []
    last_plan_3 = None
    for r in range(world_size_3):
        monkeypatch.setattr(torch.distributed, "get_rank", lambda rank=r: rank)
        plan_3 = planner.build_plan(
            None,
            None,
            old_ownership=old_ownership_3,
            new_ownership=new_ownership_3,
            layer_param_iter=iter_layer_params_from_mapping(model),
            param_availability=None,
            control_pg=None,
            donor_ranks=donor_ranks_3,
            repair_ranks=repair_ranks_3,
            current_rank=r,
        )
        all_tasks_3.extend(plan_3.global_tasks or [])
        last_plan_3 = plan_3

    merged_plan_3 = MigrationPlan(
        global_tasks=all_tasks_3,
        local_send_tasks=[],
        local_recv_tasks=[],
        total_bytes=sum(t.src.numel * t.src.dtype.itemsize for t in all_tasks_3),
        old_pp_stage_ranks=last_plan_3.old_pp_stage_ranks if last_plan_3 else None,
        new_pp_stage_ranks=last_plan_3.new_pp_stage_ranks if last_plan_3 else None,
        dst_meta=last_plan_3.dst_meta if last_plan_3 else None,
    )
    repair_set_3 = set(reconfig3.repair_participants)
    donor_set_3 = set(range(world_size_3)) - repair_set_3
    _print_migration_plan(merged_plan_3, repair_set_3, donor_set_3, rank_map=reconfig3.rank_map)

    phase1_3 = [t for t in all_tasks_3 if t.phase == MigrationPhase.PHASE1_IMPORT and t.state_kind == StateKind.PARAM]
    phase2_3 = [t for t in all_tasks_3 if t.phase == MigrationPhase.PHASE2_RESHARD and t.state_kind == StateKind.PARAM]
    phase2_opt_3 = [t for t in all_tasks_3 if t.phase == MigrationPhase.PHASE2_RESHARD and t.state_kind != StateKind.PARAM]
    assert reconfig3.new_topology.world_size == world_after_second - 1
    assert len(phase2_3) > 0
    assert all(t.src_rank in repair_set_3 for t in phase2_3)
    assert all(t.dst_rank in repair_set_3 for t in phase2_3)
    if phase1_3:
        assert all(t.src_rank in donor_set_3 for t in phase1_3)
        assert all(t.dst_rank in repair_set_3 for t in phase1_3)
    assert len(phase2_opt_3) > 0, "expected phase2 opt tasks after third fault"
