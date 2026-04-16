# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
"""Tests for pipeline length weight computation from offline profiling."""

import pytest

from megatron.fault_tolerance.topology_calculator import (
    TopologyCalculator,
    TopologyConfig,
    compute_weights_from_timings,
)


def test_compute_weights_from_timings_empty():
    w = compute_weights_from_timings({}, min_pp=1, max_pp=4)
    assert abs(sum(w.values()) - 1.0) < 1e-9
    assert w[1] > w[2] > w[3] > w[4]


def test_compute_weights_from_timings_proportional_to_throughput():
    # PP=1 takes 1s, PP=2 takes 0.6s -> PP=2 is faster -> should get higher weight
    timings = {1: 1.0, 2: 0.6}
    w = compute_weights_from_timings(timings, min_pp=1, max_pp=2)
    total = sum(w.values())
    assert abs(total - 1.0) < 1e-9
    assert w[2] > w[1]


def test_compute_weights_from_timings_normalized():
    timings = {1: 0.5, 2: 0.5, 3: 0.5, 4: 0.5}
    w = compute_weights_from_timings(timings, min_pp=1, max_pp=4)
    assert abs(sum(w.values()) - 1.0) < 1e-9
    for p in (1, 2, 3, 4):
        assert w[p] == pytest.approx(0.25)


def test_allocate_microbatches_with_profiled_weights():
    # Simulated profiling: PP4 faster (0.4s) than PP8 (0.8s) -> PP4 gets more microbatches
    timings = {4: 0.4, 8: 0.8}
    weights = compute_weights_from_timings(timings, min_pp=4, max_pp=8)
    assert 4 in weights and 8 in weights
    assert weights[4] > weights[8]

    topo = TopologyConfig(world_size=12, dp_size=2, pipeline_stages=[4, 8])
    calc = TopologyCalculator(topo, pipeline_length_weights=weights)
    alloc = calc._allocate_microbatches_heterogeneous([4, 8], 64)
    assert len(alloc) == 2
    assert sum(alloc) <= 64
    assert alloc[0] >= alloc[1]


def test_allocate_microbatches_uniform_without_weights():
    topo = TopologyConfig(world_size=8, dp_size=2, pipeline_stages=[4, 4])
    calc = TopologyCalculator(topo, pipeline_length_weights=None)
    alloc = calc._allocate_microbatches_heterogeneous([4, 4], 64)
    assert alloc == [32, 32]
