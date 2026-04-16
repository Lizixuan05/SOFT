"""Model rebuild utilities for state migration.

This module provides functions to rebuild a model with new topology after
state migration. It handles:
1. Building a new model skeleton under the new topology
2. Filling parameters from migration results and old model
3. Optionally rebuilding optimizer/scheduler
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Set, Tuple, TYPE_CHECKING

import torch
import torch.nn as nn

from .types import (
    BUFFER_SUFFIX_WHITELIST,
    MigrationResult,
    iter_model_tensors,
    load_migrated_state_zero_copy,
    make_global_fqn,
    parse_global_fqn,
)


def _old_params_map_fallback_key(
    fqn: str,
    new_mapping: LayerMapping,
    old_params_map: Dict[str, nn.Parameter],
) -> Optional[str]:
    """Resolve old_params_map key when old_mapping used wrong offset (e.g. 0 on all ranks).
    When old_mapping has layer_idxs=[0,1,...,7] (local as global), map new global layer index
    to local index and look up decoder.layers.<local>.suffix in old_params_map."""
    parsed = parse_global_fqn(fqn)
    if not parsed or not new_mapping.layers:
        return None
    prefix, global_layer, suffix = parsed
    new_layer_idxs = sorted(new_mapping.layers.keys())
    if global_layer not in new_layer_idxs:
        return None
    local_idx = new_layer_idxs.index(global_layer)
    # Infer old prefix from any layer key in old_params_map
    for k in old_params_map:
        p = parse_global_fqn(k)
        if p:
            old_prefix = p[0]
            break
    else:
        return None
    fallback = make_global_fqn(old_prefix, local_idx, suffix)
    return fallback if fallback in old_params_map else None
from .layer_mapping import unwrap_model_for_migration, _find_layer_container

if TYPE_CHECKING:
    from megatron.core.dynamic_topology import TopologyRuntime

logger = logging.getLogger(__name__)

_OPT_MIGRATION_STREAM: Optional[torch.cuda.Stream] = None


def _get_opt_migration_stream() -> Optional[torch.cuda.Stream]:
    """Reuse a single CUDA stream for optimizer state transfers."""

    global _OPT_MIGRATION_STREAM
    if not torch.cuda.is_available():
        return None
    if _OPT_MIGRATION_STREAM is None:
        _OPT_MIGRATION_STREAM = torch.cuda.Stream(priority=-1)
    return _OPT_MIGRATION_STREAM


def _wait_for_migration_stream(copy_stream: Optional[torch.cuda.Stream]) -> None:
    if copy_stream is None or not torch.cuda.is_available():
        return
    torch.cuda.current_stream().wait_stream(copy_stream)


def _maybe_release_staging(
    migration_result: Optional[MigrationResult], key: str, release: bool
) -> None:
    if release and migration_result is not None:
        migration_result.tensors.pop(key, None)


def _graft_or_transfer_tensor(
    src: torch.Tensor,
    target_device: torch.device,
    target_shape: Optional[torch.Size] = None,
    copy_stream: Optional[torch.cuda.Stream] = None,
    target_dtype: Optional[torch.dtype] = None,
) -> Optional[torch.Tensor]:
    """Prefer zero-copy/view when possible, otherwise migrate asynchronously.

    Returns None when shape/dtype checks fail so callers can gracefully skip
    unsafe state insertions instead of silently cloning incorrect tensors.
    """

    tensor = src

    if target_dtype is not None and tensor.dtype != target_dtype:
        logger.warning(
            "[StateMigration] dtype mismatch during graft/transfer: "
            f"src={tensor.dtype}, target={target_dtype}"
        )
        return None

    if target_shape is not None:
        if tensor.numel() != target_shape.numel():
            logger.warning(
                "[StateMigration] numel mismatch during graft/transfer: "
                f"src={tensor.numel()}, target={target_shape.numel()}"
            )
            return None
        if tensor.shape != target_shape:
            tensor = tensor.view(target_shape)

    if tensor.device == target_device:
        return tensor

    if copy_stream is not None and target_device.type == "cuda":
        with torch.cuda.stream(copy_stream):
            migrated = tensor.to(target_device, non_blocking=True)
            if target_shape is not None and migrated.shape != target_shape:
                migrated = migrated.view(target_shape)
        return migrated

    migrated = tensor.to(target_device)
    if target_shape is not None and migrated.shape != target_shape:
        migrated = migrated.view(target_shape)
    return migrated


def _debug_state_check_enabled() -> bool:
    try:
        from megatron.training import get_args

        return getattr(get_args(), "debug_state_check", False)
    except Exception:
        return False


def _optimizer_rebuild_strict_enabled() -> bool:
    """Enable strict optimizer-state rebuild checks (fail-fast on missing states)."""
    v = os.getenv("MEGATRON_FT_OPT_REBUILD_STRICT")
    if v is not None:
        return v.strip().lower() in ("1", "true", "yes", "on")
    return _debug_state_check_enabled()




def build_param_to_state_map(optimizer_instance):
    """
    Build a registry mapping model params to the optimizer state entry.

    Returns a dict: {model_param: (state_dict, state_key_param)}.
    Handles standard optimizers, Megatron Float16Optimizer (master weights),
    and chained/wrapped optimizers.
    """
    mapping = {}
    logger.debug(f"[StateMigration][Debug] Building registry for optimizer: {type(optimizer_instance)}")

    def visit(label, opt_like):
        if opt_like is None:
            return
        logger.debug(f"[StateMigration][Debug] Visiting {label}: {type(opt_like)}")

        # Recursively handle chained structures
        if hasattr(opt_like, "chained_optimizers"):
            for i, sub in enumerate(opt_like.chained_optimizers):
                visit(f"{label}.chained[{i}]", sub)
            return
        if hasattr(opt_like, "optimizers"):  # legacy attribute name
            for i, sub in enumerate(opt_like.optimizers):
                visit(f"{label}.optimizers[{i}]", sub)
            return
        if isinstance(opt_like, list):
            for i, sub in enumerate(opt_like):
                visit(f"{label}[{i}]", sub)
            return

        # Unwrap common wrappers exposing .module.optimizer (DDP/LocalDDP style)
        candidate = opt_like
        while hasattr(candidate, "module") and hasattr(candidate.module, "optimizer"):
            candidate = candidate.module.optimizer
            logger.debug(f"[StateMigration][Debug] Unwrapped via module -> {type(candidate)}")

        # Case A: Megatron Float16Optimizer-style wrapper (maintains float16_groups)
        is_f16 = hasattr(candidate, "float16_groups") and hasattr(candidate, "optimizer")
        logger.debug(f"[StateMigration][Debug] Is Float16Optimizer? {is_f16}")
        if is_f16:
            float16_groups = getattr(candidate, "float16_groups", [])
            internal_opt = candidate.optimizer
            logger.debug(f"[StateMigration][Debug] float16_groups len: {len(float16_groups)}")
            if len(float16_groups) > 0:
                logger.debug(f"[StateMigration][Debug] Group 0 len: {len(float16_groups[0])}")
            if not hasattr(internal_opt, "state"):
                logger.debug("[StateMigration][Debug] Internal optimizer missing state; skip")
                return
            for f16_group, fp32_group in zip(float16_groups, internal_opt.param_groups):
                for f16_p, fp32_p in zip(f16_group, fp32_group["params"]):
                    # Ensure state entry exists so we can stash master weight for migration
                    if fp32_p not in internal_opt.state:
                        internal_opt.state[fp32_p] = {}
                    if "__fp32_master_weight" not in internal_opt.state[fp32_p]:
                        # Store FP32 master directly in the state dict to bypass BF16 truncation
                        internal_opt.state[fp32_p]["__fp32_master_weight"] = fp32_p.data
                    mapping[f16_p] = (internal_opt.state, fp32_p)
            return

        # Case B: Plain optimizer (including transformer_engine fused_adam)
        if hasattr(candidate, "state") and hasattr(candidate, "param_groups"):
            for group in candidate.param_groups:
                for p in group["params"]:
                    mapping[p] = (candidate.state, p)
            return

        # Fallback: if an .optimizer attribute exists, recurse into it
        if hasattr(candidate, "optimizer"):
            visit(f"{label}.optimizer", candidate.optimizer)
            return

        logger.debug(f"[StateMigration][Debug] Skipped {label}: no state/param_groups discovered")

    visit("root", optimizer_instance)

    logger.debug(f"[StateMigration][Debug] Registry build complete. Total entries: {len(mapping)}")
    return mapping


def _ensure_exp_avg_init(new_optimizer) -> int:
    """Ensure all optimizer params have exp_avg/exp_avg_sq to avoid KeyError in FusedAdam.step().
    Returns count of params that were initialized."""
    registry = build_param_to_state_map(new_optimizer)
    init_count = 0
    with torch.no_grad():
        for _model_param, (state_dict, master_param) in registry.items():
            if master_param not in state_dict:
                state_dict[master_param] = {}
            state = state_dict[master_param]
            need_init = []
            if "exp_avg" not in state:
                need_init.append("exp_avg")
            if "exp_avg_sq" not in state:
                need_init.append("exp_avg_sq")
            if need_init:
                for key in need_init:
                    state[key] = torch.zeros_like(
                        master_param.data,
                        device=master_param.device,
                        dtype=master_param.dtype,
                    )
                init_count += 1
    return init_count


class LayerMapping:
    """Mapping of layer parameters for a model.
    
    This class provides a structured view of model parameters organized by
    layer index, making it easier to migrate parameters between topologies.
    """
    
    def __init__(
        self,
        fqn_prefix: str,
        layers: Dict[int, Dict[str, nn.Parameter]],
        non_layer_params: Dict[str, nn.Parameter],
        local2global_cache: Optional[Dict[str, str]] = None,
    ):
        """
        Args:
            fqn_prefix: The prefix path to layers (e.g., "decoder.layers")
            layers: Dict mapping layer_id -> {suffix -> Parameter}
            non_layer_params: Parameters not belonging to any layer
        """
        self.fqn_prefix = fqn_prefix
        self.layers = layers
        self.non_layer_params = non_layer_params
        self.local2global_cache: Dict[str, str] = local2global_cache or {}
    
    def get_global_fqn(self, layer_id: int, suffix: str) -> str:
        """Get the global FQN for a layer parameter."""
        return make_global_fqn(self.fqn_prefix, layer_id, suffix)


def build_layer_mapping(model: nn.Module, layer_offset: int = 0) -> LayerMapping:
    """Build a LayerMapping from a model.
    
    Args:
        model: The model to analyze
        layer_offset: Global layer offset for this PP stage
        
    Returns:
        LayerMapping with layer parameters organized by global layer index
    """
    base_model = unwrap_model_for_migration(model)
    
    # Find layer container
    _, used_path, num_local_layers = _find_layer_container(base_model)
    
    # Build mapping
    layers: Dict[int, Dict[str, nn.Parameter]] = {}
    non_layer_params: Dict[str, nn.Parameter] = {}
    local2global_cache: Dict[str, str] = {}
    
    # Infer the param prefix
    param_prefix = None
    for name, _ in base_model.named_parameters():
        if used_path in name:
            idx = name.find(used_path)
            param_prefix = name[:idx + len(used_path)]
            break
    
    if param_prefix is None:
        param_prefix = used_path
    
    for name, param in base_model.named_parameters():
        if not name.startswith(param_prefix + "."):
            non_layer_params[name] = param
            local2global_cache[name] = name
            continue
        
        # Parse layer index from name
        suffix = name[len(param_prefix) + 1:]
        parts = suffix.split(".")
        
        try:
            local_layer_idx = int(parts[0])
            global_layer_idx = local_layer_idx + layer_offset
            param_suffix = ".".join(parts[1:])
            
            if global_layer_idx not in layers:
                layers[global_layer_idx] = {}
            layers[global_layer_idx][param_suffix] = param
            local2global_cache[name] = make_global_fqn(param_prefix, global_layer_idx, param_suffix)

        except ValueError:
            # Not a layer parameter
            non_layer_params[name] = param
            local2global_cache[name] = name

    return LayerMapping(
        fqn_prefix=param_prefix,
        layers=layers,
        non_layer_params=non_layer_params,
        local2global_cache=local2global_cache,
    )


def get_layer_offset_for_runtime(runtime: 'TopologyRuntime') -> int:
    """Get the layer offset for a topology runtime.

    For heterogeneous PP (pipeline_replicas), returns this rank's stage layer_range[0].
    Otherwise uses global pp_rank and pp_size with even split.
    """
    try:
        from megatron.training import get_args

        args = get_args()
        snapshot = runtime.snapshot
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        num_layers = getattr(args, 'num_layers', 0)

        if getattr(snapshot, "is_heterogeneous_pp", False) and getattr(snapshot, "pipeline_replicas", None):
            for replica in snapshot.pipeline_replicas:
                for stage in replica.stages:
                    if rank in stage.global_ranks:
                        return min(stage.layer_range[0], num_layers)
            return 0

        pp_rank = snapshot.rank_to_stage.get(rank, 0) if snapshot.rank_to_stage else 0
        pp_size = snapshot.mpu_pipeline_model_parallel_world_size or 1
        if pp_size <= 1 or num_layers == 0:
            return 0
        layers_per_stage = num_layers // pp_size
        return pp_rank * layers_per_stage

    except Exception as e:
        logger.warning(f"Could not compute layer offset: {e}")
        return 0


def build_model_under_runtime(
    runtime: 'TopologyRuntime',
    model_provider_func=None,
    wrap_with_ddp: bool = True,
) -> nn.Module:
    """Build a new model skeleton under a specific topology runtime.
    
    This creates a fresh model with the correct number of layers for the
    given topology, without loading any parameters.
    
    Args:
        runtime: The topology runtime to build under
        model_provider_func: Model provider function. If None, uses the one from pretrain.
        wrap_with_ddp: If True, wrap with DistributedDataParallel. For zero-copy
            loading with assign=True, this should be False (wrap DDP after load).
        
    Returns:
        New model with correct topology structure
    """
    from megatron.training import get_model, get_args
    from megatron.core import parallel_state
    
    # If no model_provider_func provided, we need to get it from somewhere
    # The standard approach is to pass it from the caller
    if model_provider_func is None:
        raise ValueError(
            "model_provider_func is required for build_model_under_runtime. "
            "Pass the same model_provider function used in pretrain()."
        )
    
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    args = get_args()
    snapshot = runtime.snapshot
    
    # Fix A: The model uses args.pipeline_model_parallel_size to determine layers per stage.
    # For heterogeneous PP, this MUST be this-rank replica pp_size (not global max pp_size),
    # otherwise model chunks are built with incorrect local layer counts.
    expected_pp_size = snapshot.mpu_pipeline_model_parallel_world_size
    expected_pp_rank = snapshot.mpu_pipeline_model_parallel_rank
    expected_layer_range = None
    if getattr(snapshot, "is_heterogeneous_pp", False) and getattr(snapshot, "pipeline_replicas", None):
        for replica in snapshot.pipeline_replicas:
            for stage in replica.stages:
                if rank in stage.global_ranks:
                    expected_pp_size = replica.pp_size
                    expected_pp_rank = stage.stage_id
                    expected_layer_range = tuple(stage.layer_range)
                    break
            if expected_layer_range is not None:
                break
    old_pp_size = args.pipeline_model_parallel_size
    old_transformer_pp_size = getattr(args, 'transformer_pipeline_model_parallel_size', old_pp_size)
    
    # Fix A: Temporarily modify args to use new PP size
    # This is necessary because TransformerConfig reads from args, not parallel_state
    if expected_pp_size is not None and expected_pp_size != old_pp_size:
        args.pipeline_model_parallel_size = expected_pp_size
        args.transformer_pipeline_model_parallel_size = expected_pp_size
    
    # Force apply the snapshot's global state
    if hasattr(runtime, '_apply_snapshot_to_global_state'):
        runtime._apply_snapshot_to_global_state()
    # Repair path: layout-only snapshot has no PGs; model constructor uses ProcessGroupCollection.use_mpu_process_groups()
    # which requires get_data_parallel_group(). Patch only PG globals (do not overwrite layout).
    from megatron.core import parallel_state
    if parallel_state.get_data_parallel_group(check_initialized=False) is None:
        from megatron.core.dynamic_topology.post_commit_steps import patch_pg_only_for_repair_rebuild
        patch_pg_only_for_repair_rebuild()
    try:
        # Build the model with correct PP size
        # For zero-copy (assign=True), we must NOT wrap with DDP here
        # because DDP sets up main_grad buffers which will be invalidated by assign=True
        model_list = get_model(model_provider_func, wrap_with_ddp=wrap_with_ddp)

        if isinstance(model_list, (list, tuple)):
            model = model_list[0]
        else:
            model = model_list
            
        return model
        
    finally:
        # Fix A: Restore original args values
        # Note: We don't restore because the new topology is now active
        # and subsequent operations should use the new PP size
        pass


def wrap_model_with_ddp(model: nn.Module) -> nn.Module:
    """Wrap a model (or list of models) with DistributedDataParallel.
    
    This should be called AFTER load_state_dict(assign=True) to properly
    initialize main_grad buffers for the new parameters.
    
    Args:
        model: Model or list of models to wrap
        
    Returns:
        DDP-wrapped model
    """
    from megatron.training import get_args
    from megatron.core import parallel_state as mpu
    from megatron.core.distributed import DistributedDataParallel as DDP
    from megatron.core.distributed import DistributedDataParallelConfig
    from megatron.core.transformer.transformer_config import TransformerConfig
    import dataclasses
    
    args = get_args()
    
    # Ensure model is a list
    if not isinstance(model, list):
        model = [model]
    
    # Get config from first model chunk
    def get_model_config(model_chunk):
        if hasattr(model_chunk, 'config'):
            return model_chunk.config
        # Unwrap to find config
        unwrapped = model_chunk
        while hasattr(unwrapped, 'module'):
            unwrapped = unwrapped.module
            if hasattr(unwrapped, 'config'):
                return unwrapped.config
        return None
    
    config = get_model_config(model[0])
    if config is None:
        logger.warning("Could not find model config, using default TransformerConfig")
        config = TransformerConfig()
    
    # Build DDP config
    kwargs = {}
    for f in dataclasses.fields(DistributedDataParallelConfig):
        if hasattr(args, f.name):
            kwargs[f.name] = getattr(args, f.name)
    kwargs['grad_reduce_in_fp32'] = getattr(args, 'accumulate_allreduce_grads_in_fp32', False)
    kwargs['check_for_nan_in_grad'] = getattr(args, 'check_for_nan_in_loss_and_grad', False)
    kwargs['check_for_large_grads'] = getattr(args, 'check_for_large_grads', True)
    
    # Handle bucket size
    num_parameters = sum(p.numel() for p in model[0].parameters())
    if getattr(args, 'ddp_num_buckets', None) is not None:
        kwargs['bucket_size'] = num_parameters // args.ddp_num_buckets
    else:
        kwargs['bucket_size'] = getattr(args, 'ddp_bucket_size', None)
    kwargs['pad_buckets_for_high_nccl_busbw'] = getattr(args, 'ddp_pad_buckets_for_high_nccl_busbw', False)
    kwargs['reduce_scatter_with_fp32_accumulation'] = getattr(args, 'ddp_reduce_scatter_with_fp32_accumulation', False)
    kwargs['average_in_collective'] = getattr(args, 'ddp_average_in_collective', False)
    
    ddp_config = DistributedDataParallelConfig(**kwargs)
    
    # Set bucket_size default if not provided
    if ddp_config.bucket_size is None:
        ddp_config.bucket_size = max(
            40000000, 
            1000000 * mpu.get_data_parallel_world_size(with_context_parallel=True, check_initialized=False)
        )
    # Set bucket_size to infinity if overlap_grad_reduce is False
    if not ddp_config.overlap_grad_reduce:
        ddp_config.bucket_size = None
    
    # Wrap with DDP
    with torch.cuda.stream(torch.cuda.Stream()):
        model = [
            DDP(
                config=config,
                ddp_config=ddp_config,
                module=model_chunk,
                disable_bucketing=(model_chunk_idx > 0)
                    or getattr(args, 'overlap_param_gather_with_optimizer_step', False),
            )
            for (model_chunk_idx, model_chunk) in enumerate(model)
        ]
    
    # Return single model if only one chunk
    if len(model) == 1:
        return model[0]
    return model


def rebuild_model_after_migration(
    old_model: nn.Module,
    migration_result: MigrationResult,
    runtime: 'TopologyRuntime',
    model_provider_func,
    return_mapping: bool = False,
    old_layer_offset: Optional[int] = None,
) -> nn.Module | Tuple[nn.Module, LayerMapping] | Tuple[nn.Module, LayerMapping, LayerMapping]:
    """Rebuild model with zero-copy (assign=True) under new topology. DDP is wrapped after load.
    Returns (model, new_mapping, old_mapping) when return_mapping=True."""
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    # IMPORTANT: Build old_mapping BEFORE switching runtime globals to the new snapshot.
    # build_model_under_runtime() applies runtime snapshot into parallel_state, and if we
    # compute old_offset after that, old model local layers get tagged with new offsets
    # (e.g., [4,5,6] instead of [3,4,5]), causing false optimizer-state misses on boundary layers.
    if old_layer_offset is not None:
        old_offset = old_layer_offset
    else:
        old_offset = _get_layer_offset_from_model_if_available(old_model)
    old_mapping = build_layer_mapping(old_model, layer_offset=old_offset)

    new_model = build_model_under_runtime(
        runtime, model_provider_func, wrap_with_ddp=False
    )
    new_offset = get_layer_offset_for_runtime(runtime)
    new_mapping = build_layer_mapping(new_model, layer_offset=new_offset)
    old_params: Dict[str, torch.Tensor] = {}
    for layer_id, param_map in old_mapping.layers.items():
        for suffix, param in param_map.items():
            fqn = make_global_fqn(old_mapping.fqn_prefix, layer_id, suffix)
            old_params[fqn] = param.data
    for name, param in old_mapping.non_layer_params.items():
        old_params[name] = param.data
    rebuilt_model = _rebuild_model_zero_copy(
        new_model, migration_result, old_params, new_mapping, rank
    )
    if return_mapping:
        return rebuilt_model, new_mapping, old_mapping
    return rebuilt_model


def _rebuild_model_zero_copy(
    new_model: nn.Module,
    migration_result: MigrationResult,
    old_params: Dict[str, torch.Tensor],
    new_mapping: LayerMapping,
    rank: int,
) -> nn.Module:
    """Rebuild model using zero-copy loading with assign=True.
    
    This function:
    1. Merges staging tensors from migration_result with old_params
    2. Uses load_state_dict(assign=True) for zero-copy loading
    3. Verifies the zero-copy succeeded
    """
    base_model = unwrap_model_for_migration(new_model)

    load_sd: Dict[str, torch.Tensor] = {}
    staging_sources: Dict[str, torch.Tensor] = {}
    dtype_mismatch: List[str] = []
    shape_mismatch: List[str] = []
    filled_from_migration = 0
    filled_from_old = 0

    for key, target_tensor in iter_model_tensors(base_model, BUFFER_SUFFIX_WHITELIST):
        global_fqn = new_mapping.local2global_cache.get(key) or _local_key_to_global_fqn(
            key, new_mapping
        )

        src = None
        if global_fqn and migration_result.has(global_fqn):
            src = migration_result.get(global_fqn)
            filled_from_migration += 1
        elif global_fqn and global_fqn in old_params:
            src = old_params[global_fqn]
            filled_from_old += 1
        elif key in old_params:
            src = old_params[key]
            filled_from_old += 1

        if src is None:
            continue

        staging_sources[key] = src

        if src.dtype != target_tensor.dtype:
            dtype_mismatch.append(key)
            load_sd[key] = src.to(target_tensor.dtype)
            continue

        if src.numel() != target_tensor.numel():
            shape_mismatch.append(key)
            continue

        load_sd[key] = src.view(target_tensor.shape) if src.shape != target_tensor.shape else src
    
    if dtype_mismatch:
        logger.warning(
            f"[Rank {rank}] dtype mismatch for {len(dtype_mismatch)} keys (used copy with cast)"
        )
    if shape_mismatch:
        logger.warning(
            f"[Rank {rank}] shape mismatch for {len(shape_mismatch)} keys (skipped)"
        )
    
    # Zero-copy load: parameters take over staging storage
    with torch.no_grad():
        base_model.load_state_dict(load_sd, strict=False, assign=True)
    # Verify zero-copy success (debug-only)
    success = True
    mismatched: List[str] = []
    debug_state_check = _debug_state_check_enabled()

    if debug_state_check:
        success, mismatched = MigrationResult.verify_zero_copy(staging_sources, base_model)
        if not success and len(mismatched) > 5:
            logger.warning(
                f"[Rank {rank}] Zero-copy incomplete for {len(mismatched)} keys "
                f"(dtype cast or weight tying)"
            )
    
    logger.debug(
        f"[Rank {rank}] Model rebuild (zero-copy) complete: "
        f"migration={filled_from_migration}, old_model={filled_from_old}, "
        f"zero_copy_verified={success}"
    )
    
    # =========================================================================
    # CRITICAL: Wrap with DDP AFTER assign=True loading
    # DDP initializes main_grad buffers for each parameter. If we wrap before
    # assign=True, the main_grad buffers would point to old/invalid storage.
    # =========================================================================
    new_model = wrap_model_with_ddp(new_model)
    return new_model


def _local_key_to_global_fqn(local_key: str, mapping: LayerMapping) -> Optional[str]:
    """Convert a local state_dict key to global FQN using layer mapping."""
    if local_key in mapping.local2global_cache:
        return mapping.local2global_cache[local_key]

    # Check if this is a layer parameter
    if mapping.fqn_prefix and local_key.startswith(mapping.fqn_prefix + "."):
        suffix = local_key[len(mapping.fqn_prefix) + 1:]
        parts = suffix.split(".")
        try:
            local_layer_idx = int(parts[0])
            param_suffix = ".".join(parts[1:])
            # Find the global layer index from the mapping
            for global_idx, param_map in mapping.layers.items():
                if param_suffix in param_map:
                    # Check if this is the right local index
                    return make_global_fqn(mapping.fqn_prefix, global_idx, param_suffix)
        except (ValueError, IndexError):
            pass
    
    # For non-layer params, return as-is
    return local_key


def rebuild_model_and_optimizer_zero_copy(
    old_model: nn.Module,
    migration_result: MigrationResult,
    runtime: 'TopologyRuntime',
    model_provider_func,
    old_optimizer=None,
    old_scheduler=None,
    args=None,
    old_layer_offset: Optional[int] = None,
) -> Tuple[nn.Module, Any, Any]:
    """Complete zero-copy rebuild: model + optimizer + scheduler.
    
    This is the recommended high-level API for Phase C that ensures:
    1. Model is built WITHOUT DDP first
    2. Model parameters directly reference staging tensors (zero-copy via assign=True)
    3. Model is wrapped with DDP AFTER assign=True (so main_grad buffers are correct)
    4. Optimizer is created AFTER DDP wrap (required by PyTorch assign=True)
    5. Optimizer states are migrated from migration_result
    6. Scheduler step is preserved
    
    The returned model is already DDP-wrapped. Do NOT wrap again.
    
    Usage:
        new_model, new_optimizer, new_scheduler = rebuild_model_and_optimizer_zero_copy(
            old_model=old_model,
            migration_result=migration_result,
            runtime=next_runtime,
            model_provider_func=model_provider_func,
            old_optimizer=optimizer,
            old_scheduler=scheduler,
            args=args,
        )
        # Model is already DDP-wrapped, ready to use
    
    Args:
        old_model: Model before topology change
        migration_result: Result from StateMigrationExecutor
        runtime: The new topology runtime
        model_provider_func: Model provider function
        old_optimizer: Old optimizer (for config and scheduler step)
        old_scheduler: Old scheduler (for step preservation)
        args: Training args
        
    Returns:
        (new_model, new_optimizer, new_scheduler) - model is DDP-wrapped
    """
    from megatron.training import get_args
    from megatron.core.dynamic_topology.rebuild import rebuild_optimizer_and_scheduler

    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    if args is None:
        args = get_args()
    
    # =========================================================================
    # Step 1: Build new model and load with zero-copy
    # =========================================================================
    model_build_result = rebuild_model_after_migration(
        old_model=old_model,
        migration_result=migration_result,
        runtime=runtime,
        model_provider_func=model_provider_func,
        return_mapping=True,
        old_layer_offset=old_layer_offset,
    )

    if isinstance(model_build_result, tuple):
        if len(model_build_result) == 3:
            new_model, new_mapping, old_mapping_from_load = model_build_result
        else:
            new_model, new_mapping = model_build_result[0], model_build_result[1]
            old_mapping_from_load = None
    else:
        new_model, new_mapping, old_mapping_from_load = model_build_result, None, None
    # =========================================================================
    # Step 2: Create optimizer AFTER model load (required by assign=True)
    # =========================================================================
    
    new_optimizer, new_scheduler = rebuild_optimizer_and_scheduler(
        model=new_model,
        old_optimizer=old_optimizer,
        old_scheduler=old_scheduler,
        args=args,
    )
    # =========================================================================
    # Step 3: Restore param_groups step (for TE FusedAdam and similar optimizers)
    # =========================================================================
    # Restore step from current global iteration instead of migrating from old optimizer
    # This is simpler and more reliable since step is a global value
    current_step = getattr(args, "curr_iteration", None)
    if current_step is not None and current_step > 0:
        _restore_param_groups_step(new_optimizer, current_step)
    
    # =========================================================================
    # Step 4: Migrate optimizer states (from old_optimizer for local params + migration_result for migrated)
    # =========================================================================
    opt_keys = migration_result.get_optimizer_keys() if migration_result else []
    enter_c4 = len(opt_keys) > 0 or old_optimizer is not None
    if enter_c4:
        if old_optimizer is not None:
            # Type B repair: copy local (stage 0) from old_optimizer, migrated (stage 1) from migration_result.
            # Use same old_mapping as model load (Phase C.1) so FQN space matches new_mapping.
            if old_mapping_from_load is not None:
                old_mapping = old_mapping_from_load
            else:
                old_offset = _get_current_layer_offset()
                old_mapping = build_layer_mapping(old_model, layer_offset=old_offset)
            old_params_map = {
                make_global_fqn(old_mapping.fqn_prefix, layer_id, suffix): param
                for layer_id, param_map in old_mapping.layers.items()
                for suffix, param in param_map.items()
            }
            old_non_layer = getattr(old_mapping, "non_layer_params", None) or {}
            old_params_map.update(old_non_layer)
            rebuild_optimizer_states_after_migration(
                new_optimizer=new_optimizer,
                old_optimizer=old_optimizer,
                new_mapping=new_mapping,
                old_params_map=old_params_map,
                old_non_layer_params=old_non_layer,
                migration_result=migration_result,
                release_staging=True,
                wait_for_stream=True,
                new_model=new_model,
            )
        else:
            _migrate_optimizer_states_from_result(
                new_optimizer=new_optimizer,
                new_model=new_model,
                migration_result=migration_result,
                new_mapping=new_mapping,
                release_staging=True,
                wait_for_stream=False,
            )
    
    logger.debug(
        f"[Rank {rank}] Phase C complete: model + optimizer rebuilt with zero-copy"
    )
    
    return new_model, new_optimizer, new_scheduler


def _migrate_optimizer_states_from_result(
    new_optimizer,
    new_model: nn.Module,
    migration_result: MigrationResult,
    new_mapping: Optional[LayerMapping] = None,
    release_staging: bool = False,
    wait_for_stream: bool = True,
) -> Optional[torch.cuda.Stream]:
    """Migrate optimizer states (exp_avg, exp_avg_sq, step, fp32 master) from migration result.

    This function handles the mapping from FQN-keyed staging to optimizer's
    internal state structure.

    IMPORTANT: migration_result uses GLOBAL FQNs (e.g., "decoder.layers.4.weight"),
    but new_model.named_parameters() returns LOCAL names (e.g., "decoder.layers.0.weight").
    We need to convert local names to global FQNs using layer mapping.

    Args:
        wait_for_stream: If False, defer synchronization so callers can overlap
            H2D/D2D copies with subsequent CPU work. Returns the copy stream
            so the caller can synchronize later.

    Returns:
        Optional[torch.cuda.Stream]: Stream used for async copies when
            ``wait_for_stream`` is False.
    """
    from .layer_mapping import unwrap_model_for_migration
    
    base_model = unwrap_model_for_migration(new_model)
    
    # Build or reuse layer mapping to convert local names to global FQNs
    if new_mapping is None:
        new_offset = _get_current_layer_offset()
        new_mapping = build_layer_mapping(new_model, layer_offset=new_offset)
    
    # Build param FQN -> optimizer state mapping
    param_registry = build_param_to_state_map(new_optimizer)
    
    migrated_count = 0
    missing_count = 0
    missing_keys = []  # always collect for debug logging

    copy_stream = _get_opt_migration_stream()

    with torch.no_grad():
        for name, param in base_model.named_parameters():
            if param not in param_registry:
                continue
            
            state_dict, master_param = param_registry[param]
            if master_param not in state_dict:
                state_dict[master_param] = {}
            state = state_dict[master_param]
            
            # Convert local name to global FQN for lookup in migration_result
            # migration_result uses global FQNs (e.g., "decoder.layers.4.weight")
            global_fqn = new_mapping.local2global_cache.get(name) or _local_key_to_global_fqn(
                name, new_mapping
            )
            if global_fqn is None:
                global_fqn = name
            
            # FP32 master weight
            master_key = f"{global_fqn}.__fp32_master_weight"
            if migration_result.has(master_key):
                master_tensor = migration_result.get(master_key)
                if master_param.shape == master_tensor.shape:
                    master_param.data.copy_(master_tensor)
                    state["__fp32_master_weight"] = master_param.data
                    migrated_count += 1
                    _maybe_release_staging(migration_result, master_key, release_staging)

            # Step
            step_key = f"{global_fqn}.step"
            if migration_result.has(step_key):
                step_val = migration_result.get(step_key)
                if isinstance(step_val, torch.Tensor):
                    grafted = _graft_or_transfer_tensor(
                        step_val,
                        master_param.device,
                        copy_stream=copy_stream,
                        target_dtype=step_val.dtype,
                    )
                    if grafted is not None:
                        state["step"] = grafted
                else:
                    state["step"] = step_val
                _maybe_release_staging(migration_result, step_key, release_staging)

            # Momentum states
            for state_name in ("exp_avg", "exp_avg_sq"):
                state_key = f"{global_fqn}.{state_name}"
                if migration_result.has(state_key):
                    tensor = migration_result.get(state_key)
                    if tensor.shape == master_param.shape:
                        grafted = _graft_or_transfer_tensor(
                            tensor,
                            master_param.device,
                            target_shape=master_param.shape,
                            copy_stream=copy_stream,
                            target_dtype=master_param.dtype,
                        )
                        if grafted is not None:
                            state[state_name] = grafted
                    elif tensor.numel() == master_param.numel():
                        grafted = _graft_or_transfer_tensor(
                            tensor,
                            master_param.device,
                            target_shape=master_param.shape,
                            copy_stream=copy_stream,
                            target_dtype=master_param.dtype,
                        )
                        if grafted is not None:
                            state[state_name] = grafted
                    migrated_count += 1
                    _maybe_release_staging(migration_result, state_key, release_staging)
                else:
                    # Track missing states for debugging
                    missing_count += 1
                    missing_keys.append(state_key)

    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    if missing_count > 0:
        sample = missing_keys[:10]
        logger.warning(
            f"[Rank {rank}] Missing {missing_count} optimizer state keys. "
            f"Sample missing keys: {sample}{'...' if len(missing_keys) > 10 else ''}"
        )
        opt_keys_list = [k for k in getattr(migration_result, "tensors", {}).keys() if migration_result._is_optimizer_state_key(k)]
        logger.warning(
            f"[Rank {rank}] migration_result has %s optimizer keys; sample: %s",
            len(opt_keys_list),
            opt_keys_list[:5] if opt_keys_list else [],
        )
    logger.debug(
        f"[Rank {rank}] Migrated {migrated_count} optimizer state entries, "
        f"missing {missing_count} states"
    )

    # Ensure all tracked params have exp_avg/exp_avg_sq to avoid KeyError in FusedAdam.step()
    _ensure_exp_avg_init(new_optimizer)

    if wait_for_stream:
        _wait_for_migration_stream(copy_stream)

    return copy_stream


def _restore_param_groups_step(new_optimizer, current_step: int) -> None:
    """Restore step in new optimizer's param_groups from current global iteration.
    
    For optimizers like TransformerEngine FusedAdam, step is stored at param_groups
    level rather than per-parameter state. This function sets step directly from
    the current global iteration, avoiding the need to migrate from old optimizer.
    
    Args:
        new_optimizer: New optimizer instance (may be MegatronOptimizer wrapper)
        current_step: Current global training iteration (from args.curr_iteration)
    """
    if current_step is None or current_step <= 0:
        return
    
    try:
        # Set step in new optimizer's param_groups
        if hasattr(new_optimizer, 'param_groups'):
            # Use property if available (works for MegatronOptimizer)
            new_param_groups = new_optimizer.param_groups
        elif hasattr(new_optimizer, 'optimizer') and hasattr(new_optimizer.optimizer, 'param_groups'):
            # Fallback: access internal optimizer directly
            new_param_groups = new_optimizer.optimizer.param_groups
        else:
            return
        
        for group in new_param_groups:
            if len(group.get('params', [])) > 0:
                group['step'] = int(current_step)
    except Exception as e:
        logger.warning(
            f"[StateMigration] Failed to restore param_groups step: {e}. "
            "This is non-critical for optimizers that manage step internally."
        )


def rebuild_optimizer_states_after_migration(
    new_optimizer,
    old_optimizer,
    new_mapping: LayerMapping,
    old_params_map: Dict[str, nn.Parameter],
    old_non_layer_params: Optional[Dict[str, nn.Parameter]] = None,
    migration_result: Optional[MigrationResult] = None,
    release_staging: bool = False,
    wait_for_stream: bool = True,
    new_model: Optional[nn.Module] = None,
) -> Optional[torch.cuda.Stream]:
    """Copy optimizer state (step/momentum/variance) using FQN mapping.

    [Fixes]:
    1. Handles FP32 Master Weights mapping (BF16 Model Param -> FP32 Master Param).
    2. Fixes 'Boolean value of Tensor' RuntimeError.

    Args:
        wait_for_stream: If False, defer the final synchronization to an outer
            barrier so optimizer state copies can overlap with host-side work.

    Returns:
        Optional[torch.cuda.Stream]: The migration stream when deferring sync.
    """
    # 1. Build Lookup Tables
    #    Target: New Model Param -> (New State Dict, New Master Param Key)
    #    Source: Old Model Param -> (Old State Dict, Old Master Param Key)
    new_param_registry = build_param_to_state_map(new_optimizer)
    old_param_registry = build_param_to_state_map(old_optimizer) if old_optimizer else {}
    # Fallback index for unwrap inconsistency: (shape, storage_id) -> (state_dict, master_param)
    # When old_params_map param is not in registry (different nn.Parameter wrapper), look up by storage.
    _old_registry_by_storage: Dict[Tuple[Tuple[int, ...], int], Tuple[Any, Any]] = {}
    for _reg_p, (_sd, _mk) in old_param_registry.items():
        if getattr(_reg_p, "data", None) is not None and hasattr(_reg_p.data, "untyped_storage"):
            _key = (tuple(_reg_p.shape), id(_reg_p.data.untyped_storage()))
            _old_registry_by_storage[_key] = (_sd, _mk)
    migrated_count = 0
    missing_count = 0
    missing_fqns: List[str] = []

    copy_stream = _get_opt_migration_stream()

    with torch.no_grad():
        # Helper function to migrate a single parameter
        def process_single_param(fqn, target_model_param):
            nonlocal migrated_count, missing_count

            # [Check 1] Does this new param exist in the optimizer?
            # If not in registry, it means the optimizer doesn't track this param (e.g. frozen)
            if target_model_param not in new_param_registry:
                return

            # Get the destination container
            target_state_dict, target_master_param = new_param_registry[target_model_param]

            # Ensure state entry exists
            if target_master_param not in target_state_dict:
                target_state_dict[target_master_param] = {}
            new_state = target_state_dict[target_master_param]

            # [Check 2] Find Old Model Param
            old_model_param = None
            if fqn in old_params_map:
                old_model_param = old_params_map[fqn]
            else:
                # Fallback: old_mapping may have been built with offset=0 on all ranks (e.g. after
                # second fault), so keys are decoder.layers.0.* .. decoder.layers.7.*. Map new
                # global layer index to local index and look up by old key.
                fallback_key = _old_params_map_fallback_key(fqn, new_mapping, old_params_map)
                if fallback_key is not None:
                    old_model_param = old_params_map[fallback_key]

            # [Check 3] Retrieve Old State using Old Registry
            # We must look up via the registry to handle Master Weights correctly
            src_state = None
            if old_model_param is not None and old_model_param in old_param_registry:
                old_state_dict, old_master_param = old_param_registry[old_model_param]
                if old_master_param in old_state_dict:
                    src_state = old_state_dict[old_master_param]
            elif old_model_param is not None and _old_registry_by_storage:
                # Storage fallback: same buffer, different nn.Parameter wrapper (unwrap inconsistency)
                _p = old_model_param
                if getattr(_p, "data", None) is not None and hasattr(_p.data, "untyped_storage"):
                    _key = (tuple(_p.shape), id(_p.data.untyped_storage()))
                    if _key in _old_registry_by_storage:
                        _old_state_dict, _old_master_param = _old_registry_by_storage[_key]
                        if _old_master_param in _old_state_dict:
                            src_state = _old_state_dict[_old_master_param]
                            logger.debug(
                                "[OPT-REBUILD][Rank %s] storage fallback for fqn=%s (same buffer, different param wrapper)",
                                torch.distributed.get_rank() if torch.distributed.is_initialized() else 0, fqn,
                            )

            # Remote fallback: tensors carried in migration_result
            src_state_tensor_m = src_state["exp_avg"] if src_state and "exp_avg" in src_state else None
            src_state_tensor_v = src_state["exp_avg_sq"] if src_state and "exp_avg_sq" in src_state else None

            if src_state_tensor_m is None and migration_result is not None:
                remote_key_m = f"{fqn}.exp_avg"
                if migration_result.has(remote_key_m):
                    src_state_tensor_m = migration_result.get(remote_key_m)
                    _maybe_release_staging(migration_result, remote_key_m, release_staging)

            if src_state_tensor_v is None and migration_result is not None:
                remote_key_v = f"{fqn}.exp_avg_sq"
                if migration_result.has(remote_key_v):
                    src_state_tensor_v = migration_result.get(remote_key_v)
                    _maybe_release_staging(migration_result, remote_key_v, release_staging)

            # Extract FP32 master weight if present (inserted during state build)
            migrated_master_data = src_state.get("__fp32_master_weight") if src_state else None
            if migrated_master_data is None and migration_result is not None:
                remote_master_key = f"{fqn}.__fp32_master_weight"
                if migration_result.has(remote_master_key):
                    migrated_master_data = migration_result.get(remote_master_key)
                    _maybe_release_staging(migration_result, remote_master_key, release_staging)

            # Step can also be migrated from remote fallback
            step_val = None
            if src_state is not None and "step" in src_state:
                step_val = src_state["step"]
            if step_val is None and migration_result is not None:
                remote_step_key = f"{fqn}.step"
                if migration_result.has(remote_step_key):
                    step_val = migration_result.get(remote_step_key)
                    _maybe_release_staging(migration_result, remote_step_key, release_staging)

            # Early exit if nothing to migrate (diagnostic: should not happen if old_params_map + migration_result cover all)
            if (
                src_state is None
                and src_state_tensor_m is None
                and src_state_tensor_v is None
                and migrated_master_data is None
                and step_val is None
            ):
                missing_count += 1
                missing_fqns.append(fqn)
                in_old = fqn in old_params_map
                in_reg = (old_params_map.get(fqn) in old_param_registry) if in_old else False
                logger.debug(
                    "[Rank %s] OPT missing: fqn=%s in_old_params_map=%s in_old_registry=%s",
                    torch.distributed.get_rank() if torch.distributed.is_initialized() else 0,
                    fqn, in_old, in_reg,
                )
                return

            # --- Execution: Migrate State ---

            # 0. FP32 Master Weight (highest priority)
            if migrated_master_data is not None and isinstance(migrated_master_data, torch.Tensor):
                if target_master_param.data.shape == migrated_master_data.shape:
                    target_master_param.data.copy_(migrated_master_data.to(target_master_param.device))
                    # Keep a copy in optimizer state for future migrations/checkpointing
                    new_state["__fp32_master_weight"] = target_master_param.data

                    # Optional: sync BF16 model param for visibility (precision loss expected)
                    target_model_param.data.copy_(target_master_param.data.to(target_model_param.dtype))

                    if (
                        torch.distributed.is_available()
                        and torch.distributed.is_initialized()
                        and torch.distributed.get_rank() == 0
                        and "input_layernorm.weight" in fqn
                    ):
                        std_val = target_master_param.data.std().item()
                        logger.debug(
                            f"[OptFix] Restored FP32 Master for {fqn} | Std: {std_val:.8f} (Success!)"
                        )
                else:
                    logger.warning(f"[OptFix] Shape mismatch for FP32 master weight: {fqn}")

            # 1. Step (Scalar/Tensor) - only available from local state dict
            if step_val is not None:
                if isinstance(step_val, torch.Tensor):
                    grafted_step = _graft_or_transfer_tensor(
                        step_val,
                        target_master_param.device,
                        copy_stream=copy_stream,
                        target_dtype=step_val.dtype,
                    )
                    if grafted_step is not None:
                        new_state["step"] = grafted_step
                else:
                    new_state["step"] = step_val

            # 2. Momentum & Variance (Tensors)
            for key, tensor_val in (("exp_avg", src_state_tensor_m), ("exp_avg_sq", src_state_tensor_v)):
                if tensor_val is None:
                    continue

                if not isinstance(tensor_val, torch.Tensor):
                    new_state[key] = tensor_val
                    continue

                # Robust Shape Check:
                if tensor_val.shape != target_master_param.shape and tensor_val.shape != target_model_param.shape:
                    logger.warning(f"[StateMigration] Shape mismatch for {fqn} {key}. Skipping.")
                    continue

                grafted = _graft_or_transfer_tensor(
                    tensor_val,
                    target_master_param.device,
                    target_shape=target_master_param.shape,
                    copy_stream=copy_stream,
                    target_dtype=target_master_param.dtype,
                )
                if grafted is not None:
                    new_state[key] = grafted

            migrated_count += 1

        # Build param id -> FQN so optimizer registry keys (param refs) resolve to FQN.
        # Prefer new_model when provided: optimizer was built from that model, so param ids match.
        # Otherwise use new_mapping (skeleton refs); ids may not match after DDP/rebuild.
        # Normalize local names: DDP/Float16Module yield names like "module.module.embedding...";
        # new_mapping and old_params_map use skeleton names without "module." prefix.
        def _strip_module_prefix(local_name: str) -> str:
            s = local_name
            while s.startswith("module."):
                s = s[len("module.") :]
            return s

        param_id_to_fqn: Dict[int, str] = {}
        if new_model is not None:
            chunks = list(new_model) if isinstance(new_model, (list, tuple)) else [new_model]
            for chunk in chunks:
                for name, p in chunk.named_parameters():
                    local_key = _strip_module_prefix(name)
                    fqn = new_mapping.local2global_cache.get(local_key) or _local_key_to_global_fqn(local_key, new_mapping)
                    if fqn is not None:
                        param_id_to_fqn[id(p)] = fqn
        if not param_id_to_fqn:
            for layer_id, param_map in new_mapping.layers.items():
                for suffix, p in param_map.items():
                    param_id_to_fqn[id(p)] = make_global_fqn(new_mapping.fqn_prefix, layer_id, suffix)
            for name, p in new_mapping.non_layer_params.items():
                param_id_to_fqn[id(p)] = name

        # Ensure old_params_map has non-layer entries for process_single_param
        old_non_layer_params = old_non_layer_params or {}
        for name, old_param in old_non_layer_params.items():
            if name not in old_params_map:
                old_params_map[name] = old_param

        # Iterate over params the optimizer actually tracks (registry keys), resolve FQN by id
        for opt_param in new_param_registry:
            fqn = param_id_to_fqn.get(id(opt_param))
            if fqn is None:
                missing_count += 1
                continue
            process_single_param(fqn, opt_param)

    total_tracked = len(new_param_registry)
    if missing_count > 0:
        if _optimizer_rebuild_strict_enabled():
            raise RuntimeError(
                f"[OPT-REBUILD][STRICT] {missing_count} params missing optimizer state "
                f"(tracked={total_tracked}). Aborting to avoid silent optimizer corruption."
            )

    # Ensure all tracked params have exp_avg/exp_avg_sq to avoid KeyError in FusedAdam.step()
    _ensure_exp_avg_init(new_optimizer)

    if wait_for_stream:
        _wait_for_migration_stream(copy_stream)

    return copy_stream


def _get_current_layer_offset() -> int:
    """Get layer offset for current parallel state."""
    try:
        from megatron.core import parallel_state
        from megatron.training import get_args
        
        pp_rank = parallel_state.get_pipeline_model_parallel_rank()
        pp_size = parallel_state.get_pipeline_model_parallel_world_size()
        
        if pp_size <= 1:
            return 0
        
        args = get_args()
        num_layers = getattr(args, 'num_layers', 0)
        if num_layers == 0:
            return 0
        
        layers_per_stage = num_layers // pp_size
        return pp_rank * layers_per_stage
        
    except Exception:
        return 0


def _get_layer_offset_from_model_if_available(model: nn.Module) -> int:
    """Infer layer offset from model-layer metadata when possible.

    In FT Stage2, parallel_state may already point to the *new* topology while
    ``old_model`` still belongs to the pre-failure layout. Deriving old offset
    from current parallel_state can therefore be wrong. Prefer per-layer
    ``layer_number`` (global index + 1) embedded in TransformerLayer modules.
    """
    try:
        base_model = unwrap_model_for_migration(model)
        layer_container, _, _ = _find_layer_container(base_model)
        first_layer = layer_container[0] if len(layer_container) > 0 else None
        layer_number = getattr(first_layer, "layer_number", None)
        if isinstance(layer_number, int) and layer_number > 0:
            return layer_number - 1
    except Exception:
        # Fall through to parallel-state fallback.
        pass
    return _get_current_layer_offset()


