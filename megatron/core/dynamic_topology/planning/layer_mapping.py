"""Layer to stage mapping utilities.

This module provides pure functions for computing layer→stage mappings
used during state migration and model rebuild.
"""

from __future__ import annotations

from typing import Dict

# Stage identifiers are plain stage IDs for homogeneous PP, or (replica_id, stage_id)
# for heterogeneous snapshots where replicas have different PP depths.
StageKey = int | tuple[int, int]

from ..snapshot import ParallelTopologySnapshot


def _infer_pp_size(snapshot: ParallelTopologySnapshot) -> int:
    """Infer pipeline parallel size from a snapshot.

    Args:
        snapshot: Topology snapshot.

    Returns:
        Pipeline parallel size (minimum 1).
    """
    pp_size = snapshot.mpu_pipeline_model_parallel_world_size

    if pp_size is None or pp_size <= 0:
        if snapshot.pipeline_global_ranks is not None:
            dp_size = snapshot.mpu_data_parallel_world_size or 1
            if isinstance(snapshot.pipeline_global_ranks, dict):
                pp_size = len(snapshot.pipeline_global_ranks)
            else:
                pp_size = len(snapshot.pipeline_global_ranks) // max(1, dp_size)
        else:
            pp_size = 1

    return max(1, pp_size)


def compute_stage_layer_ranges(
    num_layers: int,
    pp_size: int,
) -> Dict[int, tuple[int, int]]:
    """Compute layer index ranges for each pipeline stage.

    Aligned with Megatron default: first (pp_size - 1) stages get num_layers // pp_size
    each, last stage gets the remainder (same as model/rebuild offset formula).

    Args:
        num_layers: Total number of layers.
        pp_size: Pipeline parallel size.

    Returns:
        Dictionary mapping stage index to (start_layer, end_layer) tuple.
        end_layer is exclusive.
    """
    if pp_size <= 0 or num_layers <= 0:
        return {}

    ranges: Dict[int, tuple[int, int]] = {}
    layers_per_stage = num_layers // pp_size
    remainder = num_layers % pp_size

    start = 0
    for stage in range(pp_size):
        # Remainder to last stage (align with Megatron model/rebuild)
        count = layers_per_stage + (remainder if stage == pp_size - 1 else 0)
        end = start + count
        ranges[stage] = (start, end)
        start = end

    return ranges
