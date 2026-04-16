# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
"""Offline profiling: derive pipeline length weights from iteration timings.

Usage:
  # 1) Run benchmarks for each PP (e.g. via profile_pipeline_weights.sh), producing
  #    profile_pp{N}.json in --results-dir with {"pp_size": N, "avg_iter_time_ms": float}.
  # 2) Aggregate and print weights:
  python -m megatron.fault_tolerance.profile_pipeline_weights \
    --results-dir /path/to/profile_results [--min-pp 1] [--max-pp 8]

  # Or from a single JSON of timings: {"1": 0.5, "2": 0.6, ...} (sec)
  python -m megatron.fault_tolerance.profile_pipeline_weights \
    --timings-json /path/to/timings.json
"""

import argparse
import json
import logging
import os

from .topology_calculator import TopologyCalculator, TopologyConfig, compute_weights_from_timings

logger = logging.getLogger(__name__)


def load_timings_from_results_dir(results_dir: str, min_pp: int = 1, max_pp: int = 8) -> dict:
    """Load pp_size -> avg_time_sec from profile_pp{N}.json files in results_dir."""
    pp_to_sec = {}
    for p in range(min_pp, max_pp + 1):
        path = os.path.join(results_dir, f"profile_pp{p}.json")
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            data = json.load(f)
        ms = data.get("avg_iter_time_ms") or data.get("avg_iter_time_sec", 0) * 1000
        pp_to_sec[p] = ms / 1000.0
    return pp_to_sec


def main():
    parser = argparse.ArgumentParser(description="Compute pipeline length weights from profiling.")
    parser.add_argument("--results-dir", type=str, help="Directory containing profile_pp{N}.json")
    parser.add_argument("--timings-json", type=str, help="Single JSON: {\"1\": sec, \"2\": sec, ...}")
    parser.add_argument("--min-pp", type=int, default=1)
    parser.add_argument("--max-pp", type=int, default=8)
    parser.add_argument("--output", type=str, help="Write weights JSON here")
    parser.add_argument("--print-default", action="store_true", help="Print DEFAULT_PIPELINE_LENGTH_WEIGHTS snippet")
    args = parser.parse_args()

    if args.results_dir:
        pp_to_sec = load_timings_from_results_dir(args.results_dir, args.min_pp, args.max_pp)
    elif args.timings_json:
        with open(args.timings_json) as f:
            raw = json.load(f)
        pp_to_sec = {int(k): float(v) for k, v in raw.items()}
    else:
        parser.error("Provide --results-dir or --timings-json")

    if not pp_to_sec:
        logger.warning("No timings found; using uniform 1/pp weights.")
    weights = compute_weights_from_timings(pp_to_sec, args.min_pp, args.max_pp)
    out = {str(k): v for k, v in sorted(weights.items())}
    print(json.dumps(out, indent=2))

    if args.output:
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Wrote {args.output}")

    if args.print_default:
        py_dict = ", ".join(f"{k}: {v}" for k, v in sorted(weights.items()))
        print("\n# DEFAULT_PIPELINE_LENGTH_WEIGHTS (paste into topology_calculator.py):")
        print(f"DEFAULT_PIPELINE_LENGTH_WEIGHTS: Optional[Dict[int, float]] = {{{py_dict}}}")

    # Sanity: allocation with these weights
    dummy = TopologyConfig(world_size=8, dp_size=2, pipeline_stages=[4, 4])
    calc = TopologyCalculator(dummy, pipeline_length_weights=weights)
    alloc = calc._allocate_microbatches_heterogeneous([4, 4], 64)
    print(f"\nExample allocation for 2xPP4, 64 microbatches: {alloc}")


if __name__ == "__main__":
    main()
