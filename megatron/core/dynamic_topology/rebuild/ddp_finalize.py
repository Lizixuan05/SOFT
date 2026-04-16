"""Update DDP process groups after topology transitions."""

from __future__ import annotations

from typing import Any, Optional

import torch.nn as nn

from megatron.core import parallel_state


def replace_ddp_with_heterogeneous_ddp(
    model: Any,
    snapshot: Any,
    context: Any = None,
) -> bool:
    """Replace standard DDP wrappers with HeterogeneousDDP when snapshot is heterogeneous.
    Required after heterogeneous merge: standard DDP uses one dp_group for all buckets and
    cannot achieve correct gradient updates; HeterogeneousDDP syncs per-bucket by owners_tuple.
    Returns True if any replacement was done.
    """
    from megatron.core.distributed.distributed_data_parallel import DistributedDataParallel
    from megatron.core.distributed.heterogeneous_ddp import create_heterogeneous_ddp
    from megatron.core.utils import get_model_config

    het_plan = getattr(snapshot, "het_plan", None)
    if het_plan is None:
        return False

    chunks = model if isinstance(model, list) else [model]
    replaced = False
    for i in range(len(chunks)):
        ddp = chunks[i]
        if not isinstance(ddp, DistributedDataParallel):
            continue
        inner = ddp.module
        config = get_model_config(inner)
        if config is None:
            continue
        new_ddp = create_heterogeneous_ddp(
            config=config,
            ddp_config=ddp.ddp_config,
            module=inner,
            het_plan=het_plan,
            param_to_layer=None,
        )
        if isinstance(model, list):
            model[i] = new_ddp
        else:
            if context is not None:
                context.model = new_ddp
        replaced = True
    return replaced


def update_ddp_process_groups(
    model: Any,
    dp_group_override: Optional[Any] = None,
) -> int:
    """Update process groups in all DDP instances after topology change.

    This function recursively finds all DistributedDataParallel instances
    in the model and updates their process groups to match the current
    global parallel state.

    Args:
        model: A single Module or a list of Modules (for pipeline parallel).
        dp_group_override: If set (e.g. donors-only group in degraded mode), use
            this for all DP-related groups so grad sync does not include repair rank.

    Returns:
        Number of DDP instances updated.
    """
    from megatron.core.distributed.distributed_data_parallel import DistributedDataParallel
    from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBucketGroup

    def _get_dp_group(cp: bool = False, partial: bool = False) -> Any:
        if dp_group_override is not None:
            return dp_group_override
        return parallel_state.get_data_parallel_group(
            with_context_parallel=cp, partial_data_parallel=partial
        )

    def _update_ddp_instance(ddp_instance: DistributedDataParallel) -> None:
        """Update process groups for a single DDP instance."""
        # Update core process groups
        ddp_instance.dp_group = _get_dp_group(False, False)
        ddp_instance.dp_cp_group = _get_dp_group(True, False)
        ddp_instance.intra_dp_cp_group = _get_dp_group(True, True)
        ddp_instance.tp_group = parallel_state.get_tensor_model_parallel_group()
        ddp_instance.pp_group = parallel_state.get_pipeline_model_parallel_group()
        ddp_instance.ep_group = parallel_state.get_expert_model_parallel_group(
            check_initialized=False
        )
        ddp_instance.expt_dp_group = parallel_state.get_expert_data_parallel_group(
            check_initialized=False
        )
        ddp_instance.intra_expt_dp_group = parallel_state.get_expert_data_parallel_group(
            check_initialized=False, partial_expert_data_parallel=True
        )

        # Update distributed optimizer group if applicable
        if ddp_instance.ddp_config.num_distributed_optimizer_instances > 1:
            ddp_instance.inter_dist_opt_group = (
                dp_group_override
                if dp_group_override is not None
                else parallel_state.get_inter_distributed_optimizer_instance_group()
            )

        # Update buffers and bucket_groups (Megatron DDP uses .buffers / .bucket_groups, not .param_and_grad_buffer)
        all_buffers = list(getattr(ddp_instance, 'buffers', [])) + list(
            getattr(ddp_instance, 'expert_parallel_buffers', [])
        )
        for buffer in all_buffers:
            if buffer is None:
                continue
            buffer.data_parallel_group = ddp_instance.dp_group
            buffer.data_parallel_world_size = ddp_instance.dp_group.size()

        all_bucket_groups = list(getattr(ddp_instance, 'bucket_groups', [])) + list(
            getattr(ddp_instance, 'expert_parallel_bucket_groups', [])
        )
        dp_group = ddp_instance.dp_group
        for bucket_group in all_bucket_groups:
            if getattr(bucket_group, 'data_parallel_group', None) is not None:
                bucket_group.data_parallel_group = dp_group
            if getattr(bucket_group, 'intra_distributed_optimizer_instance_group', None) is not None or (
                isinstance(bucket_group, _ParamAndGradBucketGroup)
                and ddp_instance.ddp_config.use_distributed_optimizer
            ):
                if dp_group_override is not None:
                    bucket_group.intra_distributed_optimizer_instance_group = dp_group_override
                    bucket_group.intra_distributed_optimizer_instance_size = dp_group_override.size()
                    bucket_group.intra_distributed_optimizer_instance_rank = dp_group_override.rank()
                    if ddp_instance.ddp_config.num_distributed_optimizer_instances > 1:
                        bucket_group.inter_distributed_optimizer_instance_group = dp_group_override
                else:
                    intra_group = parallel_state.get_intra_distributed_optimizer_instance_group(
                        check_initialized=False
                    )
                    if intra_group is None:
                        intra_group = parallel_state.get_data_parallel_group(
                            with_context_parallel=False, partial_data_parallel=False
                        )
                    bucket_group.intra_distributed_optimizer_instance_group = intra_group
                    bucket_group.intra_distributed_optimizer_instance_size = intra_group.size()
                    bucket_group.intra_distributed_optimizer_instance_rank = intra_group.rank()
                    if ddp_instance.ddp_config.num_distributed_optimizer_instances > 1:
                        inter_group = parallel_state.get_inter_distributed_optimizer_instance_group(
                            check_initialized=False
                        )
                        bucket_group.inter_distributed_optimizer_instance_group = (
                            inter_group if inter_group is not None else intra_group
                        )
            elif isinstance(bucket_group, _ParamAndGradBucketGroup) and not ddp_instance.ddp_config.use_distributed_optimizer:
                bucket_group.data_parallel_group = dp_group

    def _update_ddp_recursive(module: nn.Module) -> int:
        updated_count = 0
        if isinstance(module, DistributedDataParallel):
            _update_ddp_instance(module)
            updated_count += 1
        elif isinstance(module, nn.Module):
            for name, child in module.named_children():
                if isinstance(child, DistributedDataParallel):
                    _update_ddp_instance(child)
                    updated_count += 1
                else:
                    updated_count += _update_ddp_recursive(child)
        return updated_count

    # Handle list of model chunks (pipeline parallel)
    if isinstance(model, list):
        updated = 0
        for model_chunk in model:
            updated += _update_ddp_recursive(model_chunk)
    else:
        updated = _update_ddp_recursive(model)

    return updated


def _get_dp_groups_from_parallel_state():
    """Single source of truth: current DP groups from parallel_state (after topology commit)."""
    from megatron.core import parallel_state as ps
    dp_group = ps.get_data_parallel_group(
        with_context_parallel=True, partial_data_parallel=False
    )
    dp_gloo = None
    try:
        dp_gloo = ps.get_data_parallel_group_gloo(
            with_context_parallel=True, partial_data_parallel=False
        )
    except Exception:
        pass
    return dp_group, dp_gloo


def update_optimizer_process_groups(optimizer: Any) -> int:
    """Refresh all process group refs in optimizer from parallel_state (e.g. after FT merge).
    Updates: optimizer.data_parallel_group/_gloo/_idx, optimizer.buffers[].data_parallel_group,
    and chained_optimizers. Prevents deadlock when step() or buffer collectives use stale PG."""
    if optimizer is None:
        return 0
    try:
        dp_group, dp_gloo = _get_dp_groups_from_parallel_state()
    except ImportError:
        return 0
    updated = 0

    # 1) Optimizer's own PG (used in step() for param all-gather / reduce-scatter)
    if getattr(optimizer, "data_parallel_group", None) is not None and dp_group is not None:
        optimizer.data_parallel_group = dp_group
        optimizer.data_parallel_group_idx = dp_group.rank()
        updated += 1
    if dp_gloo is not None and getattr(optimizer, "data_parallel_group_gloo", None) is not None:
        optimizer.data_parallel_group_gloo = dp_gloo

    # 2) Buffers held by optimizer (may be stale after DDP replace e.g. HeterogeneousDDP)
    for buffer in getattr(optimizer, "buffers", []) or []:
        if buffer is None:
            continue
        if getattr(buffer, "data_parallel_group", None) is not None and dp_group is not None:
            buffer.data_parallel_group = dp_group
            if hasattr(buffer, "data_parallel_world_size"):
                buffer.data_parallel_world_size = dp_group.size()

    # 3) Chained optimizers (e.g. multiple DistributedOptimizer instances)
    for chained in getattr(optimizer, "chained_optimizers", []) or []:
        updated += update_optimizer_process_groups(chained)
    # 4) Inner optimizer if it is itself a DistributedOptimizer (nested wrapper)
    inner = getattr(optimizer, "optimizer", None)
    if inner is not None and inner is not optimizer and getattr(inner, "data_parallel_group", None) is not None:
        updated += update_optimizer_process_groups(inner)

    return updated

