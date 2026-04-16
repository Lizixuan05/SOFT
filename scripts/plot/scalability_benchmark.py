#!/usr/bin/env python3
"""Scalability Benchmark: TopologyCalculator & StateMigrationPlanner
====================================================================

Simulates fault-tolerant reconfiguration at various model scales and GPU counts.
Each experiment config is a realistic (model, gpu_count, pp_size) triple that
mirrors real-world distributed training setups.

Measures wall-clock time for:
  (1) TopologyCalculator.calculate_new_topology()  — compute new topology after failures
  (2) StateMigrationPlanner.build_plan()            — plan state migration tasks (per-rank)

Usage:
  python scalability_benchmark.py [--repeats N] [--output results.json] [--plot]
  python scalability_benchmark.py --models 1B,7B --repeats 20
"""

import argparse
import json
import logging
import os
import re
import statistics
import sys
import time
from typing import Dict, List, Optional, Set, Tuple
from unittest.mock import patch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MEGATRON_ROOT = os.path.join(SCRIPT_DIR, "Megatron-LM")
if MEGATRON_ROOT not in sys.path:
    sys.path.insert(0, MEGATRON_ROOT)

import torch
from torch import nn

from megatron.fault_tolerance.topology_calculator import (
    TopologyCalculator,
    TopologyConfig,
    ReconfigPlan,
)
from megatron.core.state_migration.planner import StateMigrationPlanner
from megatron.core.state_migration.topology import (
    LayerOwnership,
    MinimalTopologySnapshot,
    build_layer_ownership_from_stage_mapping,
)
from megatron.core.state_migration.types import StateKind, ParamKey
from megatron.core.state_migration.state_registry import StateRegistry
from megatron.core.dynamic_topology.planning.layer_mapping import compute_stage_layer_ranges

logging.basicConfig(level=logging.WARNING)
logging.getLogger("megatron.fault_tolerance.topology_calculator").setLevel(logging.WARNING)

# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------
MODEL_DEFS = {
    "1B":   {"num_layers": 24,  "hidden_size": 2048},
    "7B":   {"num_layers": 32,  "hidden_size": 4096},
    "13B":  {"num_layers": 40,  "hidden_size": 5120},
    "30B":  {"num_layers": 60,  "hidden_size": 6656},
    "65B":  {"num_layers": 80,  "hidden_size": 8192},
    "175B": {"num_layers": 96,  "hidden_size": 12288},
}

# Realistic experiment configs: (model_name, gpu_count, pp_size)
# PP is FIXED per model so that only DP scales with GPU count.
# This isolates the effect of cluster size on planning overhead.
EXPERIMENT_CONFIGS = [
    # 1B:  PP=2,  local_layers=12
    ("1B",   8,    2),
    ("1B",   16,   2),
    ("1B",   32,   2),
    ("1B",   64,   2),
    # 7B:  PP=4,  local_layers=8
    ("7B",   16,   4),
    ("7B",   32,   4),
    ("7B",   64,   4),
    ("7B",   128,  4),
    # 13B: PP=4,  local_layers=10
    ("13B",  32,   4),
    ("13B",  64,   4),
    ("13B",  128,  4),
    ("13B",  256,  4),
    # 30B: PP=8,  local_layers=7~8
    ("30B",  64,   8),
    ("30B",  128,  8),
    ("30B",  256,  8),
    ("30B",  512,  8),
    # 65B: PP=8,  local_layers=10
    ("65B",  64,   8),
    ("65B",  128,  8),
    ("65B",  256,  8),
    ("65B",  512,  8),
    # 175B: PP=16, local_layers=6
    ("175B", 128,  16),
    ("175B", 256,  16),
    ("175B", 512,  16),
    ("175B", 1024, 16),
]

DEFAULT_REPEATS = 30
DEAD_RATIO = 1.0 / 32       # kill 1 GPU per 32
WARMUP_RUNS = 2              # discarded warm-up iterations


# ---------------------------------------------------------------------------
# Mock transformer model (meta-device, zero memory)
# ---------------------------------------------------------------------------
class _TransformerLayer(nn.Module):
    def __init__(self, h: int):
        super().__init__()
        self.self_attention = nn.ModuleDict({
            "query_key_value": nn.Linear(h, 3 * h, bias=False),
            "dense": nn.Linear(h, h, bias=False),
        })
        self.mlp = nn.ModuleDict({
            "dense_h_to_4h": nn.Linear(h, 4 * h, bias=False),
            "dense_4h_to_h": nn.Linear(4 * h, h, bias=False),
        })
        self.input_layernorm = nn.LayerNorm(h)
        self.post_attention_layernorm = nn.LayerNorm(h)


class _Decoder(nn.Module):
    def __init__(self, num_layers: int, h: int):
        super().__init__()
        self.layers = nn.ModuleList([_TransformerLayer(h) for _ in range(num_layers)])
        self.final_layernorm = nn.LayerNorm(h)


class _MockModel(nn.Module):
    """Minimal transformer skeleton compatible with Megatron migration planner."""

    def __init__(self, num_layers: int, hidden_size: int):
        super().__init__()
        self.embedding = nn.ModuleDict({
            "word_embeddings": nn.Embedding(50000, hidden_size),
        })
        self.decoder = _Decoder(num_layers, hidden_size)
        self.output_layer = nn.Linear(hidden_size, 50000, bias=False)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _pipeline_stages_to_stage_ranks(
    pipeline_stages: List[int],
) -> Dict[int, Tuple[int, ...]]:
    """Stage-major layout: rank = pipe_idx + stage_idx * num_pipelines."""
    np_ = len(pipeline_stages)
    s2r: Dict[int, List[int]] = {}
    for pipe_idx, n_stages in enumerate(pipeline_stages):
        for stage_idx in range(n_stages):
            rank = pipe_idx + stage_idx * np_
            s2r.setdefault(stage_idx, []).append(rank)
    return {s: tuple(sorted(r)) for s, r in s2r.items()}


def _build_mock_registry(model: nn.Module) -> StateRegistry:
    """Build StateRegistry from a meta-device model, including optimizer state mocks."""
    param_lookup: Dict[str, nn.Parameter] = {}
    tensors: Dict[ParamKey, torch.Tensor] = {}

    for name, p in model.named_parameters():
        param_lookup[name] = p
        tensors[ParamKey(name, StateKind.PARAM)] = p
        tensors[ParamKey(f"{name}.__fp32_master_weight", StateKind.FP32_MASTER)] = (
            torch.empty(p.shape, device="meta", dtype=torch.float32)
        )
        tensors[ParamKey(f"{name}.exp_avg", StateKind.MOMENTUM_1)] = (
            torch.empty(p.shape, device="meta")
        )
        tensors[ParamKey(f"{name}.exp_avg_sq", StateKind.MOMENTUM_2)] = (
            torch.empty(p.shape, device="meta")
        )

    return StateRegistry(tensors=tensors, param_lookup=param_lookup)


def _timing_stats(times: List[float]) -> Dict[str, float]:
    s = sorted(times)
    n = len(s)
    q25 = s[n // 4] if n >= 4 else s[0]
    q75 = s[3 * n // 4] if n >= 4 else s[-1]
    return {
        "mean_ms": statistics.mean(times),
        "std_ms": statistics.stdev(times) if len(times) > 1 else 0.0,
        "min_ms": min(times),
        "max_ms": max(times),
        "median_ms": statistics.median(times),
        "q25_ms": q25,
        "q75_ms": q75,
    }


# ---------------------------------------------------------------------------
# Benchmark: TopologyCalculator.calculate_new_topology()
# ---------------------------------------------------------------------------
def bench_topology_calculator(
    gpu_count: int,
    pp: int,
    dead_ranks: Set[int],
    repeats: int,
) -> Dict:
    dp = gpu_count // pp
    topo = TopologyConfig(
        world_size=gpu_count,
        dp_size=dp,
        pipeline_stages=[pp] * dp,
    )
    calc = TopologyCalculator(topo, "localhost", 29500)

    for _ in range(WARMUP_RUNS):
        calc._reconfig_epoch = 0
        calc.calculate_new_topology(
            dead_ranks=dead_ranks,
            total_microbatches=dp,
            min_stages_per_pipeline=pp,
        )

    times: List[float] = []
    plan = None
    for _ in range(repeats):
        calc._reconfig_epoch = 0
        t0 = time.perf_counter()
        plan = calc.calculate_new_topology(
            dead_ranks=dead_ranks,
            total_microbatches=dp,
            min_stages_per_pipeline=pp,
        )
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    return {
        **_timing_stats(times),
        "times": times,
        "pp": pp,
        "dp": dp,
        "new_world_size": plan.new_topology.world_size,
        "new_dp_size": plan.new_topology.dp_size,
        "new_pipeline_stages": plan.new_topology.pipeline_stages,
        "repair_count": len(plan.repair_participants),
        "plan": plan,
    }


# ---------------------------------------------------------------------------
# Benchmark: StateMigrationPlanner.build_plan()
# ---------------------------------------------------------------------------
def _determine_local_layers_for_rank(
    rank: int,
    old_ownership: LayerOwnership,
    num_layers: int,
) -> Tuple[int, int]:
    """Determine which layers this rank owns in the OLD topology (start, end exclusive)."""
    stage_key = old_ownership.rank_to_stage.get(rank)
    if stage_key is None:
        return (0, 0)
    stage_id = stage_key[1] if isinstance(stage_key, tuple) else stage_key
    all_stage_ids = set()
    for k in old_ownership.stage_to_ranks:
        sid = k[1] if isinstance(k, tuple) else k
        all_stage_ids.add(sid)
    pp_size = len(all_stage_ids)
    ranges = compute_stage_layer_ranges(num_layers, pp_size)
    return ranges.get(stage_id, (0, 0))


def bench_planner(
    model_cfg: Dict,
    old_topo: TopologyConfig,
    reconfig_plan: ReconfigPlan,
    repeats: int,
) -> Optional[Dict]:
    num_layers = model_cfg["num_layers"]
    hidden_size = model_cfg["hidden_size"]

    old_stages = old_topo.pipeline_stages
    new_stages = reconfig_plan.new_topology.pipeline_stages
    rank_map = reconfig_plan.rank_map
    dead_set = reconfig_plan.dead_ranks

    old_s2r_orig = _pipeline_stages_to_stage_ranks(old_stages)
    old_s2r_remapped: Dict[int, Tuple[int, ...]] = {}
    for stage, ranks in old_s2r_orig.items():
        remapped = tuple(sorted(
            rank_map[r] for r in ranks if r not in dead_set and r in rank_map
        ))
        if remapped:
            old_s2r_remapped[stage] = remapped

    if not old_s2r_remapped:
        return None

    new_s2r = _pipeline_stages_to_stage_ranks(new_stages)

    old_ownership = build_layer_ownership_from_stage_mapping(old_s2r_remapped, num_layers)
    new_ownership = build_layer_ownership_from_stage_mapping(new_s2r, num_layers)

    old_snap = MinimalTopologySnapshot.from_ownership(old_ownership, old_topo.dp_size)
    new_snap = MinimalTopologySnapshot.from_ownership(
        new_ownership, reconfig_plan.new_topology.dp_size
    )

    repair_set = set(reconfig_plan.repair_participants)
    new_ranks = set(rank_map.values())
    donor_set = new_ranks - repair_set

    if not repair_set:
        return None

    cur_rank = min(donor_set) if donor_set else min(repair_set)

    local_start, local_end = _determine_local_layers_for_rank(
        cur_rank, old_ownership, num_layers,
    )
    local_num_layers = local_end - local_start

    with torch.device("meta"):
        local_model = _MockModel(local_num_layers, hidden_size)

    local_layer_params = []
    for name, p in local_model.named_parameters():
        m = re.match(r"decoder\.layers\.(\d+)\.(.*)", name)
        if m:
            local_idx = int(m.group(1))
            global_layer_id = local_idx + local_start
            local_layer_params.append((global_layer_id, name, p))

    local_registry = _build_mock_registry(local_model)

    planner = StateMigrationPlanner(model=local_model, dist_opt=None)

    def _run_plan():
        with patch(
            "megatron.core.state_migration.planner.build_state_registry",
            return_value=local_registry,
        ):
            return planner.build_plan(
                ctx_old=old_snap,
                ctx_new=new_snap,
                old_ownership=old_ownership,
                new_ownership=new_ownership,
                layer_param_iter=iter(local_layer_params),
                donor_ranks=donor_set,
                repair_ranks=repair_set,
                current_rank=cur_rank,
            )

    for _ in range(WARMUP_RUNS):
        _run_plan()

    times: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _run_plan()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    return {
        **_timing_stats(times),
        "times": times,
        "local_layers": f"{local_start}-{local_end}",
        "num_local_layers": local_num_layers,
        "num_layer_params": len(local_layer_params),
        "num_repair_ranks": len(repair_set),
        "num_donor_ranks": len(donor_set),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def generate_plots(
    topo_results: Dict,
    planner_results: Dict,
    experiment_configs: List[Tuple],
    output_prefix: str = "scalability",
):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib not available — skipping plots")
        return

    colors = plt.cm.tab10.colors
    model_order = ["1B", "7B", "13B", "30B", "65B", "175B"]
    model_color = {m: colors[i] for i, m in enumerate(model_order)}
    model_marker = {
        "1B": "o", "7B": "s", "13B": "^", "30B": "D", "65B": "v", "175B": "p",
    }

    # Group experiment configs by model
    model_cfgs: Dict[str, List] = {}
    for cfg in experiment_configs:
        model_cfgs.setdefault(cfg[0], []).append(cfg)

    # Build per-model series using median + IQR
    topo_series: Dict[str, Dict] = {}
    plan_series: Dict[str, Dict] = {}

    for mname in model_order:
        if mname not in model_cfgs:
            continue
        cfgs = sorted(model_cfgs[mname], key=lambda c: c[1])

        t_gpus, t_meds, t_lo, t_hi = [], [], [], []
        p_gpus, p_meds, p_lo, p_hi = [], [], [], []

        for _, gc, pp in cfgs:
            tr = topo_results.get((gc, pp))
            if tr:
                med = tr["median_ms"]
                t_gpus.append(gc)
                t_meds.append(med)
                t_lo.append(med - tr["q25_ms"])
                t_hi.append(tr["q75_ms"] - med)

            pr = planner_results.get((mname, gc, pp))
            if pr:
                med = pr["median_ms"]
                p_gpus.append(gc)
                p_meds.append(med)
                p_lo.append(med - pr["q25_ms"])
                p_hi.append(pr["q75_ms"] - med)

        if t_gpus:
            topo_series[mname] = dict(gpus=t_gpus, meds=t_meds, lo=t_lo, hi=t_hi)
        if p_gpus:
            plan_series[mname] = dict(gpus=p_gpus, meds=p_meds, lo=p_lo, hi=p_hi)

    # ---- Figure: 1x2 layout ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.2))

    # -- Left: Topology calculator (median, per model color) --
    for mname in model_order:
        s = topo_series.get(mname)
        if s is None:
            continue
        ax1.errorbar(
            s["gpus"], s["meds"], yerr=[s["lo"], s["hi"]],
            marker=model_marker.get(mname, "o"), capsize=5, linewidth=2.2,
            markersize=9, color=model_color[mname], label=mname,
        )
    ax1.set_xlabel("GPU Count", fontsize=14)
    ax1.set_ylabel("Time (ms)", fontsize=14)
    ax1.set_title("Topology Calculate", fontsize=18, fontweight="bold")
    ax1.set_xscale("log", base=2)
    ax1.set_ylim(0, 4)
    ax1.set_yticks([0, 1, 2, 3, 4])
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(labelsize=12)

    # -- Right: Planner per-rank (median, per model color) --
    for mname in model_order:
        s = plan_series.get(mname)
        if s is None:
            continue
        ax2.errorbar(
            s["gpus"], s["meds"], yerr=[s["lo"], s["hi"]],
            marker=model_marker.get(mname, "o"), capsize=5, linewidth=2.2,
            markersize=9, color=model_color[mname], label=mname,
        )
    ax2.set_xlabel("GPU Count", fontsize=14)
    ax2.set_ylabel("Per-rank Time (ms)", fontsize=14)
    ax2.set_title("Migration Planner", fontsize=18, fontweight="bold")
    ax2.set_xscale("log", base=2)
    ax2.set_ylim(0, 4)
    ax2.set_yticks([0, 1, 2, 3, 4])
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(labelsize=12)

    # -- Shared legend on top of both subplots --
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=len(model_order),
        fontsize=12, title="Model", title_fontsize=13,
        bbox_to_anchor=(0.5, 1.02),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fname = f"{output_prefix}_benchmark.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    print(f"\n[PLOT] Saved to {fname}")
    plt.close()


# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------
def _print_topo_table(topo_results: Dict):
    print()
    print("=" * 96)
    print("  TopologyCalculator.calculate_new_topology()  —  Time vs (GPU Count, PP)")
    print("=" * 96)
    hdr = (
        f"{'GPUs':>6s}  {'PP':>4s}  {'DP':>5s}  {'Dead':>5s}  {'NewGPUs':>7s}  "
        f"{'NewDP':>5s}  {'Repair':>6s}  {'Mean(ms)':>10s}  {'Std(ms)':>9s}  "
        f"{'Min(ms)':>9s}  {'Max(ms)':>9s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for (gc, pp) in sorted(topo_results.keys()):
        r = topo_results[(gc, pp)]
        nd = max(1, int(gc * DEAD_RATIO))
        print(
            f"{gc:>6d}  {pp:>4d}  {r['dp']:>5d}  {nd:>5d}  {r['new_world_size']:>7d}  "
            f"{r['new_dp_size']:>5d}  {r['repair_count']:>6d}  {r['mean_ms']:>10.4f}  "
            f"{r['std_ms']:>9.4f}  {r['min_ms']:>9.4f}  {r['max_ms']:>9.4f}"
        )


def _print_planner_table(
    planner_results: Dict,
    experiment_configs: List[Tuple],
):
    print()
    print("=" * 106)
    print("  StateMigrationPlanner.build_plan()  —  Per-rank Planning Time")
    print("=" * 106)
    hdr = (
        f"{'Model':>6s}  {'GPUs':>5s}  {'PP':>4s}  {'DP':>5s}  {'Layers':>6s}  "
        f"{'LocalL':>6s}  {'Hidden':>6s}  {'Repair':>6s}  {'Donor':>6s}  "
        f"{'Mean(ms)':>10s}  {'Std':>8s}  {'Min':>8s}  {'Max':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for mname, gc, pp in experiment_configs:
        r = planner_results.get((mname, gc, pp))
        if r is None:
            continue
        mdef = MODEL_DEFS[mname]
        dp = gc // pp
        print(
            f"{mname:>6s}  {gc:>5d}  {pp:>4d}  {dp:>5d}  {mdef['num_layers']:>6d}  "
            f"{r['num_local_layers']:>6d}  {mdef['hidden_size']:>6d}  "
            f"{r['num_repair_ranks']:>6d}  {r['num_donor_ranks']:>6d}  "
            f"{r['mean_ms']:>10.3f}  {r['std_ms']:>8.3f}  "
            f"{r['min_ms']:>8.3f}  {r['max_ms']:>8.3f}"
        )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main():
    global DEAD_RATIO

    parser = argparse.ArgumentParser(
        description="Scalability benchmark for TopologyCalculator & StateMigrationPlanner",
    )
    parser.add_argument(
        "--repeats", type=int, default=DEFAULT_REPEATS,
        help=f"Number of timed repetitions (default: {DEFAULT_REPEATS})",
    )
    parser.add_argument("--output", type=str, default=None, help="Save JSON results")
    parser.add_argument("--plot", action="store_true", help="Generate matplotlib plots")
    parser.add_argument(
        "--models", type=str, default=None,
        help="Comma-separated model names to filter, e.g. 1B,7B (default: all)",
    )
    parser.add_argument(
        "--gpu-counts", type=str, default=None,
        help="Comma-separated GPU counts to filter, e.g. 64,128,256 (default: all)",
    )
    parser.add_argument(
        "--dead-ratio", type=float, default=DEAD_RATIO,
        help=f"Fraction of GPUs to kill (default: {DEAD_RATIO})",
    )
    args = parser.parse_args()

    DEAD_RATIO = args.dead_ratio

    experiment_configs = list(EXPERIMENT_CONFIGS)
    if args.models:
        selected_models = set(args.models.split(","))
        experiment_configs = [c for c in experiment_configs if c[0] in selected_models]
    if args.gpu_counts:
        selected_gpus = set(int(x) for x in args.gpu_counts.split(","))
        experiment_configs = [c for c in experiment_configs if c[1] in selected_gpus]

    if not experiment_configs:
        print("[ERROR] No matching experiment configs after filtering.")
        print(f"  Available models: {sorted(MODEL_DEFS.keys())}")
        print(f"  Available GPU counts: {sorted(set(c[1] for c in EXPERIMENT_CONFIGS))}")
        sys.exit(1)

    print("=" * 80)
    print("  Scalability Benchmark: TopologyCalculator & StateMigrationPlanner")
    print("=" * 80)
    print(f"  Repeats        : {args.repeats}  (+{WARMUP_RUNS} warmup)")
    print(f"  Configs        : {len(experiment_configs)} experiment points")
    print(f"  Dead ratio     : 1/{int(1 / DEAD_RATIO)} (min 1)")
    print(f"  PyTorch        : {torch.__version__}")
    print()
    print("  Experiment configs:")
    for mname, gc, pp in experiment_configs:
        mdef = MODEL_DEFS[mname]
        dp = gc // pp
        local_l = mdef["num_layers"] // pp
        print(
            f"    {mname:>5s} | GPUs={gc:>5d} | PP={pp:>2d} DP={dp:>4d} | "
            f"LocalLayers≈{local_l}"
        )
    print()

    # ==== Phase 1: TopologyCalculator ====
    topo_keys = sorted(set((gc, pp) for _, gc, pp in experiment_configs))

    print("[Phase 1] Benchmarking TopologyCalculator.calculate_new_topology() ...")
    topo_results: Dict = {}
    for gc, pp in topo_keys:
        nd = max(1, int(gc * DEAD_RATIO))
        dead = set(range(gc - nd, gc))
        res = bench_topology_calculator(gc, pp, dead, args.repeats)
        topo_results[(gc, pp)] = res
        p = res["plan"]
        stages_str = str(p.new_topology.pipeline_stages[:5])
        if len(p.new_topology.pipeline_stages) > 5:
            stages_str = stages_str[:-1] + ", ...]"
        print(
            f"  GPUs={gc:>5d} PP={pp:>2d} | Dead={nd:>3d} | "
            f"New={p.new_topology.world_size:>5d} DP={p.new_topology.dp_size:>4d} | "
            f"Repair={len(p.repair_participants):>5d} | Stages={stages_str} | "
            f"Time={res['mean_ms']:.4f} ± {res['std_ms']:.4f} ms"
        )

    # ==== Phase 2: Planner ====
    print()
    print("[Phase 2] Benchmarking StateMigrationPlanner.build_plan() ...")
    planner_results: Dict = {}
    for mname, gc, pp in experiment_configs:
        if (gc, pp) not in topo_results:
            continue
        rplan = topo_results[(gc, pp)]["plan"]
        dp = gc // pp
        old_topo = TopologyConfig(
            world_size=gc, dp_size=dp, pipeline_stages=[pp] * dp,
        )
        mcfg = {**MODEL_DEFS[mname], "name": mname}

        res = bench_planner(mcfg, old_topo, rplan, args.repeats)
        planner_results[(mname, gc, pp)] = res

        if res is not None:
            print(
                f"  {mname:>5s} | GPUs={gc:>5d} PP={pp:>2d} | "
                f"L={mcfg['num_layers']:>3d} H={mcfg['hidden_size']:>5d} | "
                f"LocalL={res['num_local_layers']:>3d} ({res['local_layers']}) | "
                f"Repair={res['num_repair_ranks']:>4d} Donor={res['num_donor_ranks']:>4d} | "
                f"Time={res['mean_ms']:.3f} ± {res['std_ms']:.3f} ms"
            )
        else:
            print(
                f"  {mname:>5s} | GPUs={gc:>5d} PP={pp:>2d} | SKIPPED (no repair participants)"
            )

    # ==== Summary tables ====
    _print_topo_table(topo_results)
    _print_planner_table(planner_results, experiment_configs)

    # ==== JSON output ====
    if args.output:
        serializable_topo = {}
        for (gc, pp), r in topo_results.items():
            serializable_topo[f"{gc}_pp{pp}"] = {
                k: v for k, v in r.items() if k != "plan"
            }
        serializable_planner = {}
        for (mname, gc, pp), r in planner_results.items():
            key = f"{mname}_{gc}_pp{pp}"
            serializable_planner[key] = (
                {k: v for k, v in r.items()} if r is not None else None
            )

        output_data = {
            "config": {
                "repeats": args.repeats,
                "warmup": WARMUP_RUNS,
                "experiment_configs": [
                    {"model": m, "gpu_count": g, "pp": p}
                    for m, g, p in experiment_configs
                ],
                "dead_ratio": DEAD_RATIO,
            },
            "topology_calculator": serializable_topo,
            "planner": serializable_planner,
        }
        with open(args.output, "w") as f:
            json.dump(output_data, f, indent=2, default=str)
        print(f"\n[JSON] Results saved to {args.output}")

    # ==== Plots ====
    if args.plot:
        generate_plots(
            topo_results, planner_results, experiment_configs,
            output_prefix=os.path.join(SCRIPT_DIR, "scalability"),
        )

    print("\nBenchmark complete.")


if __name__ == "__main__":
    main()
