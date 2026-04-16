#!/usr/bin/env python3
"""从 profile_pipeline_results 目录计算 pipeline 权重（不依赖 torch）。"""
import json
import os
import sys

def load_timings(results_dir: str, min_pp: int = 1, max_pp: int = 8) -> dict:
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

def compute_weights(pp_to_sec: dict, min_pp: int, max_pp: int) -> dict:
    """权重 ∝ 1/时间，归一化后和为 1。"""
    if not pp_to_sec:
        w = {p: 1.0 / p for p in range(min_pp, max_pp + 1)}
        total = sum(w.values())
        return {p: x / total for p, x in w.items()}
    weights = {}
    for p in range(min_pp, max_pp + 1):
        t = pp_to_sec.get(p)
        if t is not None and t > 0:
            weights[p] = 1.0 / t
        else:
            weights[p] = 1.0 / p
    total = sum(weights.values())
    return {p: w / total for p, w in weights.items()}

def main():
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "profile_pipeline_results/1_3_b"
    min_pp = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    max_pp = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    pp_to_sec = load_timings(results_dir, min_pp, max_pp)
    if not pp_to_sec:
        print("未找到 profile_pp{N}.json", file=sys.stderr)
        sys.exit(1)
    weights = compute_weights(pp_to_sec, min_pp, max_pp)
    print("pp_size -> avg_time_sec:", pp_to_sec)
    print("weights (sum=1):", weights)
    print("\nJSON:", json.dumps({str(k): round(v, 6) for k, v in sorted(weights.items())}, indent=2))

if __name__ == "__main__":
    main()
