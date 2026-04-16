# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.

"""General utilities."""
import json
import logging
import os
import sys
import warnings
from typing import Optional
from contextlib import contextmanager
from datetime import datetime
from collections import defaultdict

import torch

from megatron.core.msc_utils import MultiStorageClientFeature, open_file

try:
    from transformer_engine.pytorch.optimizers import multi_tensor_applier, multi_tensor_l2norm
except ImportError:
    try:
        from amp_C import multi_tensor_l2norm
        from apex.multi_tensor_apply import multi_tensor_applier
    except ImportError:
        warnings.warn(
            f'Transformer Engine and Apex are not installed. '
            'Falling back to local implementations of '
            'multi_tensor_applier and multi_tensor_l2norm'
        )

        from megatron.core.utils import (
            local_multi_tensor_l2_norm as multi_tensor_l2norm,
            local_multi_tensor_applier as multi_tensor_applier,
        )

from megatron.training import get_args, get_timers, get_adlr_autoresume
from megatron.core import parallel_state, mpu
from megatron.core.datasets.utils import get_blend_from_list
from megatron.core.tensor_parallel import param_is_not_tensor_parallel_duplicate
from megatron.core.utils import (
    get_batch_on_this_cp_rank,
    get_data_parallel_group_if_dtensor,
    to_local_if_dtensor,
    unwrap_model,
)
from megatron.legacy.model.module import param_is_not_shared

logger = logging.getLogger(__name__)


def _get_active_model_parallel_group(pg_collection: Optional[object]) -> Optional[object]:
    """Return a usable model-parallel group from the active topology snapshot.
    
    This function includes defensive checks to handle destroyed or invalid PGs,
    preventing crashes during topology hotswap.
    """
    mp_group = None
    
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0

    # Step 1: Try to get pg_collection if not provided
    if pg_collection is None:
        try:
            from megatron.core.dynamic_topology.runtime_utils import get_current_pg_collection
            pg_collection = get_current_pg_collection()
        except Exception as e:
            pg_collection = None

    # Step 2: Try to get mp_group from pg_collection
    if pg_collection is not None:
        if not getattr(pg_collection, "is_training_rank", True):
            return None
        mp_group = getattr(pg_collection, "mp", None)

    # Step 3: Fallback to legacy global mpu if no mp_group from collection
    if mp_group is None:
        try:
            mp_group = mpu.get_model_parallel_group(check_initialized=False)
        except Exception as e:
            mp_group = None

    # Step 4: DEFENSIVE CHECK - verify the PG is still valid (not destroyed)
    # This prevents TypeError/RuntimeError when using a destroyed PG
    if mp_group is not None:
        try:
            # Try to access the PG's size - this will fail if PG is destroyed
            size = mp_group.size()
        except Exception as e:
            # PG is invalid/destroyed, treat as None
            mp_group = None

    return mp_group


def calc_params_l2_norm(model, force_create_fp32_copy=False):
    """Calculate l2 norm of parameters"""
    args = get_args()
    if not isinstance(model, list):
        model = [model]

    if getattr(args, 'use_megatron_fsdp', False):
        # All Megatron FSDP parameters are expected to be PyTorch DTensor.
        # params_data is a dict of device_mesh -> list of local tensors.
        params = []
        for model_chunk in model:
            model_chunk.stop_communication()
            for name, param in model_chunk.named_parameters():
                if not hasattr(param, "_local_tensor"):
                    raise RuntimeError(
                        f"Megatron FSDP requires parameters are PyTorch DTensor. "
                        f"Parameter {name} is not a DTensor."
                    )
                params.append(param)

        return calc_dtensor_params_l2_norm(params)

    # Seperate moe and dense params
    params_data = []
    moe_params_data = []
    sharded_params_data = []
    data_parallel_group = None

    for model_chunk in model:
        for param in model_chunk.parameters():
            data_parallel_group = get_data_parallel_group_if_dtensor(param, data_parallel_group)
            is_not_tp_duplicate = param_is_not_tensor_parallel_duplicate(param)
            if not is_not_tp_duplicate:
                continue
            assert is_not_tp_duplicate
            if not getattr(param, 'allreduce', True):
                # TODO: Implement memory optimization for MoE parameters.
                assert param_is_not_shared(param)
                param = to_local_if_dtensor(param)
                moe_params_data.append(param.data.float() if args.bf16 else param.data)
            else:
                if param_is_not_shared(param):
                    param = to_local_if_dtensor(param)
                    if args.bf16:
                        if not force_create_fp32_copy and hasattr(param, 'main_param'):
                            if getattr(param, 'main_param_sharded', False):
                                if param.main_param is not None:
                                    sharded_params_data.append(param.main_param)
                            else:
                                params_data.append(param.main_param)
                        else:
                            # Fallback to original logic of making a fp32 copy of the
                            # parameter if `.main_param` attribute is not available.
                            params_data.append(param.data.float())
                    else:
                        params_data.append(param.data)

    # Calculate norm.
    dummy_overflow_buf = torch.tensor([0], dtype=torch.int, device='cuda')
    if len(params_data) > 0:
        norm, _ = multi_tensor_applier(
            multi_tensor_l2norm, dummy_overflow_buf, [params_data], False  # no per-parameter norm.
        )
        norm_2 = norm * norm
    else:
        norm_2 = torch.zeros((1,), dtype=torch.float32, device='cuda')

    if data_parallel_group is not None:
        torch.distributed.all_reduce(
            norm_2, op=torch.distributed.ReduceOp.SUM, group=data_parallel_group
        )

    # Add norm contribution from params with sharded main_params. These norms need to be
    # accumulated across the DP group since the main parameters are sharded because
    # of distributed optimizer.
    if len(sharded_params_data) > 0:
        dummy_overflow_buf = torch.tensor([0], dtype=torch.int, device='cuda')
        sharded_norm, _ = multi_tensor_applier(
            multi_tensor_l2norm,
            dummy_overflow_buf,
            [sharded_params_data],
            False,  # no per-parameter norm.
        )
        sharded_norm_2 = sharded_norm * sharded_norm
    else:
        sharded_norm_2 = torch.zeros((1,), dtype=torch.float32, device='cuda')
    # Sum over all DP groups, including CP since distributed optimizer state is
    # sharded jointly over DP+CP.
    torch.distributed.all_reduce(
        sharded_norm_2,
        op=torch.distributed.ReduceOp.SUM,
        group=mpu.get_data_parallel_group(with_context_parallel=True)
    )
    norm_2 += sharded_norm_2

    # Add norm contribution from expert layers in MoEs.
    if len(moe_params_data) > 0:
        moe_norm, _ = multi_tensor_applier(
            multi_tensor_l2norm,
            dummy_overflow_buf,
            [moe_params_data],
            False,  # no per-parameter norm.
        )
        moe_norm_2 = moe_norm * moe_norm

    # Account for MoE norm even if current rank doesn't have any expert params to prevent
    # hang in models with un-even numbers of MoE layers.
    # See details in https://gitlab-master.nvidia.com/ADLR/megatron-lm/-/issues/409
    else:
        moe_norm_2 = torch.zeros_like(norm_2)

    # Reduce norm across model parallel groups (dense and expert).
    # Dense params should sum across all model-parallel GPUs (tensor + pipeline).
    dense_reduce_group = mpu.get_model_parallel_group()
    ranks_in_dense_reduce_group = torch.distributed.get_process_group_ranks(dense_reduce_group)
    # Expert params should sum across all model-parallel GPUs (expert + tensor + pipeline).
    expert_reduce_group = mpu.get_expert_tensor_model_pipeline_parallel_group()
    ranks_in_expert_reduce_group = torch.distributed.get_process_group_ranks(expert_reduce_group)

    # If dense and expert reduce groups are the same, sum then reduce.
    if ranks_in_dense_reduce_group == ranks_in_expert_reduce_group:
        norm_2 += moe_norm_2
        torch.distributed.all_reduce(
            norm_2, op=torch.distributed.ReduceOp.SUM, group=dense_reduce_group
        )
    # If dense and expert reduce groups are different, reduce then sum.
    else:
        torch.distributed.all_reduce(
            norm_2, op=torch.distributed.ReduceOp.SUM, group=dense_reduce_group
        )
        torch.distributed.all_reduce(
            moe_norm_2, op=torch.distributed.ReduceOp.SUM, group=expert_reduce_group
        )
        norm_2 += moe_norm_2

    return norm_2.item() ** 0.5


def calc_dtensor_params_l2_norm(params):
    """Calculate l2 norm of DTensor parameters."""
    params_data = defaultdict(list)
    for param in params:
        params_data[param._spec].append(param._local_tensor)

    total_norm_2 = torch.zeros((1,), dtype=torch.float32, device='cuda')
    dummy_overflow_buf = torch.zeros((1,), dtype=torch.int, device='cuda')
    for dtensor_spec, local_tensors in params_data.items():
        local_tensors = [t for t in local_tensors if t.numel() > 0]
        if len(local_tensors) == 0:
            norm = torch.zeros((1,), dtype=torch.float32, device='cuda')
        else:
            norm, _ = multi_tensor_applier(
                multi_tensor_l2norm, dummy_overflow_buf, [local_tensors], False  # no per-parameter norm.
            )
        norm_2 = norm * norm
        for pg, placement in zip(
            dtensor_spec.device_mesh.get_all_groups(),
            dtensor_spec.placements,
        ):
            if placement.is_shard():
                torch.distributed.all_reduce(
                    norm_2, op=torch.distributed.ReduceOp.SUM, group=pg
                )
            elif placement.is_replicate():
                # Replicated parameters are already summed across all ranks.
                pass
            else:
                raise RuntimeError(
                    f"Unsupported placement {placement} for Megatron FSDP."
                )
        total_norm_2 += norm_2

    return total_norm_2.item() ** 0.5


def average_losses_across_data_parallel_group(losses):
    """Reduce a tensor of losses across all GPUs."""
    averaged_losses = torch.cat([loss.clone().detach().view(1) for loss in losses])
    torch.distributed.all_reduce(averaged_losses, group=mpu.get_data_parallel_group())
    averaged_losses = averaged_losses / mpu.get_data_parallel_group().size()

    return averaged_losses


def reduce_max_stat_across_model_parallel_group(
    stat: float, pg_collection: Optional[object] = None
) -> float:
    """
    Ranks without an optimizer will have no grad_norm or num_zeros_in_grad stats.
    We need to ensure the logging and writer rank has those values.
    This function reduces a stat tensor across the model parallel group.

    We use an all_reduce max since the values have already been summed across optimizer ranks where possible.
    When mp_group is None (e.g. after FT merge or destroyed PG), fall back to root_training_group so all
    training ranks participate in a collective and avoid deadlock.
    """
    if pg_collection is not None and not getattr(pg_collection, "is_training_rank", True):
        return stat

    # Prefer root_training_group when available so post-merge we use current topology (avoids stale mp_group deadlock).
    reduce_group = getattr(pg_collection, "root_training_group", None) if pg_collection is not None else None
    if reduce_group is None and pg_collection is not None:
        try:
            from megatron.core.dynamic_topology.training_pg import try_get_training_pg
            reduce_group = try_get_training_pg()
        except Exception:
            reduce_group = None
    if reduce_group is None:
        reduce_group = _get_active_model_parallel_group(pg_collection)
    # Training ranks must never skip the collective (would deadlock other ranks in all_reduce).
    if reduce_group is None and pg_collection is not None and getattr(pg_collection, "is_training_rank", True):
        try:
            from megatron.core.dynamic_topology.training_pg import try_get_training_pg
            reduce_group = try_get_training_pg()
        except Exception:
            pass
        if reduce_group is None:
            logger.error(
                "reduce_max_stat: reduce_group is None for training rank (root_training_group and try_get_training_pg unset); would deadlock."
            )
            raise RuntimeError(
                "reduce_max_stat_across_model_parallel_group: no valid group for training rank; cannot skip collective."
            )
    if reduce_group is None:
        return stat

    try:
        group_size = reduce_group.size()
        # Training rank must not skip collective when group_size<=1 (other ranks wait in all_reduce -> deadlock).
        if group_size <= 1 and pg_collection is not None and getattr(pg_collection, "is_training_rank", True):
            try:
                from megatron.core.dynamic_topology.training_pg import try_get_training_pg
                fallback = getattr(pg_collection, "root_training_group", None) or try_get_training_pg()
                if fallback is not None and fallback.size() > 1:
                    reduce_group = fallback
                    group_size = reduce_group.size()
                    logger.debug("reduce_max_stat: training rank using fallback group size=%s", group_size)
            except Exception:
                pass
        if group_size <= 1:
            return stat
    except Exception as e:
        logger.debug("reduce_max_stat group_size check failed: %s", e)
        return stat

    if stat is None:
        stat = -1.0
    stat_tensor = torch.tensor([stat], dtype=torch.float32, device=torch.cuda.current_device())
    torch.distributed.all_reduce(stat_tensor, op=torch.distributed.ReduceOp.MAX, group=reduce_group)
    if stat_tensor.item() == -1.0:
        result = None
    else:
        result = stat_tensor.item()
    return result


def logical_and_across_model_parallel_group(
    input: bool, pg_collection: Optional[object] = None
) -> bool:
    """Gather a bool value across the model parallel group using logical AND (MIN).
    
    If no valid model_parallel_group is available (e.g., destroyed after hotswap),
    fall back to root_training_group so all ranks participate and avoid deadlock.
    """
    if pg_collection is not None and not getattr(pg_collection, "is_training_rank", True):
        return False

    mp_group = getattr(pg_collection, "root_training_group", None) if pg_collection is not None else None
    if mp_group is None and pg_collection is not None:
        try:
            from megatron.core.dynamic_topology.training_pg import try_get_training_pg
            mp_group = try_get_training_pg()
        except Exception:
            mp_group = None
    if mp_group is None:
        mp_group = _get_active_model_parallel_group(pg_collection)
    # Training ranks must never skip the collective (would deadlock other ranks).
    if mp_group is None and pg_collection is not None and getattr(pg_collection, "is_training_rank", True):
        try:
            from megatron.core.dynamic_topology.training_pg import try_get_training_pg
            mp_group = try_get_training_pg()
        except Exception:
            pass
        if mp_group is None:
            logger.error(
                "logical_and_across_model_parallel_group: mp_group is None for training rank; would deadlock."
            )
            raise RuntimeError(
                "logical_and_across_model_parallel_group: no valid group for training rank; cannot skip collective."
            )
    if mp_group is None:
        return bool(input)

    try:
        group_size = mp_group.size()
        # Training rank must not skip collective when group_size<=1 (other ranks wait -> deadlock).
        if group_size <= 1 and pg_collection is not None and getattr(pg_collection, "is_training_rank", True):
            try:
                from megatron.core.dynamic_topology.training_pg import try_get_training_pg
                fallback = getattr(pg_collection, "root_training_group", None) or try_get_training_pg()
                if fallback is not None and fallback.size() > 1:
                    mp_group = fallback
                    group_size = mp_group.size()
                    logger.debug("logical_and: training rank using fallback group size=%s", group_size)
            except Exception:
                pass
        if group_size <= 1:
            return bool(input)
    except Exception as e:
        # PG became invalid between _get_active check and here
        return bool(input)

    # Perform the all_reduce with MIN (logical AND)
    input_tensor = torch.tensor(
        [1 if input else 0], dtype=torch.int, device=torch.cuda.current_device()
    )
    try:
        torch.distributed.all_reduce(
            input_tensor, op=torch.distributed.ReduceOp.MIN, group=mp_group
        )
    except Exception as e:
        # If all_reduce fails (destroyed PG), return local value as fallback
        return bool(input)

    result = bool(input_tensor.item())
    return result


def report_memory(name):
    """Simple GPU memory report."""
    mega_bytes = 1024.0 * 1024.0
    string = name + ' memory (MB)'
    string += ' | allocated: {}'.format(torch.cuda.memory_allocated() / mega_bytes)
    string += ' | max allocated: {}'.format(torch.cuda.max_memory_allocated() / mega_bytes)
    string += ' | reserved: {}'.format(torch.cuda.memory_reserved() / mega_bytes)
    string += ' | max reserved: {}'.format(torch.cuda.max_memory_reserved() / mega_bytes)
    try:
        dp_rank = mpu.get_data_parallel_rank(check_initialized=False)
        if dp_rank == 0:
            print("[Rank {}] {}".format(torch.distributed.get_rank(), string), flush=True)
    except (AssertionError, AttributeError, RuntimeError):
        pass


def print_params_min_max_norm(optimizer, iteration):
    """Print min, max, and norm of all parameters."""
    index = 0
    rank = torch.distributed.get_rank()
    string = 'iteration, rank, index, tensor-model-parallel, min, max, norm\n'
    optimizer_ = optimizer.optimizer
    for param_group in optimizer_.param_groups:
        for param in param_group['params']:
            index += 1
            min_ = param.data.min()
            max_ = param.data.max()
            norm = torch.linalg.norm(param.data)
            string += '{:7d}, {:4d}, {:4d}, {:2d}, '.format(
                iteration, rank, index, int(param.tensor_model_parallel)
            )
            string += '{:.6E}, {:.6E}, {:.6E}\n'.format(min_, max_, norm)
    print(string, flush=True)


def check_adlr_autoresume_termination(iteration, model, optimizer, opt_param_scheduler):
    """Check for autoresume signal and exit if it is received."""
    from megatron.training.checkpointing import save_checkpoint

    args = get_args()
    autoresume = get_adlr_autoresume()
    # Add barrier to ensure consistnecy.
    torch.distributed.barrier()
    if autoresume.termination_requested():
        if args.save:
            save_checkpoint(iteration, model, optimizer, opt_param_scheduler)
        print_rank_0(">>> autoresume termination request found!")
        if torch.distributed.get_rank() == 0:
            autoresume.request_resume()
        print_rank_0(">>> training terminated. Returning")
        sys.exit(0)


def get_ltor_masks_and_position_ids(data,
                                    eod_token,
                                    pad_token,
                                    reset_position_ids,
                                    reset_attention_mask,
                                    eod_mask_loss,
                                    pad_mask_loss):
    """Build masks and position id for left to right model."""

    # Extract batch size and sequence length.
    micro_batch_size, seq_length = data.size()

    # Attention mask (lower triangular).
    if reset_attention_mask:
        att_mask_batch = micro_batch_size
    else:
        att_mask_batch = 1
    attention_mask = torch.tril(
        torch.ones((att_mask_batch, seq_length, seq_length), device=data.device)
    ).view(att_mask_batch, 1, seq_length, seq_length)

    # Loss mask.
    loss_mask = torch.ones(data.size(), dtype=torch.float, device=data.device)
    if eod_mask_loss:
        loss_mask[data == eod_token] = 0.0
    if pad_mask_loss:
        loss_mask[data == pad_token] = 0.0

    # Position ids.
    position_ids = torch.arange(seq_length, dtype=torch.long, device=data.device)
    position_ids = position_ids.unsqueeze(0).expand_as(data)
    # We need to clone as the ids will be modifed based on batch index.
    if reset_position_ids:
        position_ids = position_ids.clone()

    if reset_position_ids or reset_attention_mask:
        # Loop through the batches:
        for b in range(micro_batch_size):

            # Find indecies where EOD token is.
            eod_index = position_ids[b, data[b] == eod_token] & position_ids[b, data[b] == pad_token]
            # Detach indecies from positions if going to modify positions.
            if reset_position_ids:
                eod_index = eod_index.clone()

            # Loop through EOD indecies:
            prev_index = 0
            for j in range(eod_index.size()[0]):
                i = eod_index[j]
                # Mask attention loss.
                if reset_attention_mask:
                    attention_mask[b, 0, (i + 1) :, : (i + 1)] = 0
                # Reset positions.
                if reset_position_ids:
                    position_ids[b, (i + 1) :] -= i + 1 - prev_index
                    prev_index = i + 1

    # Convert attention mask to binary:
    attention_mask = attention_mask < 0.5

    return attention_mask, loss_mask, position_ids


def print_rank_0(message, rank=None):
    """If distributed is initialized or rank is specified, print only on rank 0."""
    if rank is not None:
        if rank == 0:
            print(message, flush=True)
    elif torch.distributed.is_initialized():
        if torch.distributed.get_rank() == 0:
            print(message, flush=True)
    else:
        print(message, flush=True)


def warn_rank_0(message, rank=None):
    """If distributed is initialized or rank is specified, warn only on rank 0."""
    if rank is not None:
        if rank == 0:
            warnings.warn(message)
    elif torch.distributed.is_initialized():
        if torch.distributed.get_rank() == 0:
            warnings.warn(message)
    else:
        warnings.warn(message)


def is_rank0():
    """Returns true if called in the rank0, false otherwise"""
    return torch.distributed.is_initialized() and torch.distributed.get_rank() == 0


def is_last_rank():
    # For dynamic topology: use training world size instead of global world size
    try:
        from megatron.core.dynamic_topology import get_training_world_size, get_training_rank
        training_ws = get_training_world_size()
        training_rank = get_training_rank()
        if training_ws is not None and training_rank is not None:
            return training_rank == (training_ws - 1)
    except (ImportError, RuntimeError):
        pass
    # Fallback to global world for non-dynamic topology
    return torch.distributed.get_rank() == (torch.distributed.get_world_size() - 1)


def print_rank_last(message):
    """If distributed is initialized, print only on last rank."""
    if torch.distributed.is_initialized():
        if is_last_rank():
            print(message, flush=True)
    else:
        print(message, flush=True)


def is_first_or_last_pipeline_stage(vp_stage):
    """Return True if on first or last pipeline stage, taking into account virtual
    pipeline parallelism."""
    ignore_virtual = True
    if vp_stage is not None:
        ignore_virtual = False
    return (
        parallel_state.is_pipeline_first_stage_dynamic(
            ignore_virtual=ignore_virtual, vp_stage=vp_stage
        )
        or parallel_state.is_pipeline_last_stage_dynamic(
            ignore_virtual=ignore_virtual, vp_stage=vp_stage
        )
    )


def get_device_arch_version():
    """Returns GPU arch version (8: Ampere, 9: Hopper, 10: Blackwell, ...)"""
    return torch.cuda.get_device_properties(torch.device("cuda:0")).major


def append_to_progress_log(string, barrier=True):
    """Append given string to progress log."""
    args = get_args()
    if args.save is None:
        return
    progress_log_filename = os.path.join(args.save, "progress.txt")
    if barrier:
        torch.distributed.barrier()
    if torch.distributed.get_rank() == 0:
        with open_file(progress_log_filename, 'a') as f:
            job_id = os.getenv('SLURM_JOB_ID', '')
            num_gpus = args.world_size
            f.write(
                f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\tJob ID: {job_id}\t"
                f"# GPUs: {num_gpus}\t{string}\n"
            )


def get_blend_and_blend_per_split(args):
    """Get blend and blend_per_split from passed-in arguments."""
    use_data_path = args.data_path is not None or args.data_args_path is not None
    use_per_split_data_path = (
        any(
            elt is not None
            for elt in [args.train_data_path, args.valid_data_path, args.test_data_path]
        )
        or args.per_split_data_args_path is not None
    )

    blend = None
    blend_per_split = None
    if use_data_path:
        if args.data_args_path is not None:
            assert args.data_path is None
            with open_file(args.data_args_path, 'r') as f:
                blend = get_blend_from_list(f.read().split())
        else:
            assert args.data_path is not None
            blend = get_blend_from_list(args.data_path)
    elif use_per_split_data_path:
        if args.per_split_data_args_path is not None:
            with open_file(args.per_split_data_args_path, 'r') as f:
                per_split_data_args = json.load(f)
                # Each element in blend_per_split should be a list of files (and optional
                # weights), so split string if needed.
                for split in ["train", "valid", "test"]:
                    if isinstance(per_split_data_args[split], str):
                        per_split_data_args[split] = per_split_data_args[split].split()

                blend_per_split = [
                    get_blend_from_list(per_split_data_args["train"]),
                    get_blend_from_list(per_split_data_args["valid"]),
                    get_blend_from_list(per_split_data_args["test"]),
                ]
        else:
            blend_per_split = [
                get_blend_from_list(args.train_data_path),
                get_blend_from_list(args.valid_data_path),
                get_blend_from_list(args.test_data_path),
            ]
    else:
        blend, blend_per_split = None, None

    return blend, blend_per_split


def get_batch_on_this_tp_rank(data_iterator, vp_stage=None):

    args = get_args()

    # Safely get tensor parallel group and rank
    # If tensor parallel group is not initialized (None), assume TP size = 1
    try:
        tp_group = mpu.get_tensor_model_parallel_group(check_initialized=False)
        if tp_group is None:
            # Tensor parallel not used (TP size = 1), all ranks are TP rank 0
            tp_rank = 0
            use_tp = False
            tp_src_rank = None
        else:
            # Use tp_group.rank() directly to avoid assertion errors
            tp_rank = tp_group.rank()
            use_tp = True
            # Get src rank from global ranks if available, otherwise use rank 0
            try:
                tp_src_rank = mpu.get_tensor_model_parallel_src_rank()
            except (AssertionError, AttributeError):
                # Fallback: use rank 0 as src rank
                tp_src_rank = 0
    except (AssertionError, AttributeError):
        # Fallback: assume TP size = 1
        tp_rank = 0
        use_tp = False
        tp_group = None
        tp_src_rank = None

    should_broadcast = use_tp and tp_group is not None and tp_src_rank is not None
    if should_broadcast:
        try:
            _ = tp_group.size()
        except Exception:
            should_broadcast = False

    def _broadcast(item):
        if item is not None and should_broadcast:
            try:
                torch.distributed.broadcast(
                    item,
                    tp_src_rank,
                    group=tp_group,
                )
            except (AssertionError, AttributeError, RuntimeError, ValueError, TypeError):
                # If broadcast fails, skip it (TP size = 1 case or other errors)
                pass


    if tp_rank == 0:
        # DEBUG: Log before getting data from iterator
        import logging
        assert data_iterator is not None, (
            "data_iterator is None on TP rank 0. After fault-tolerance MERGE_COMMIT, "
            "ensure train_data_iterator is set on all training ranks (e.g. dataloader rebuild on repair ranks)."
        )
        data = next(data_iterator)
        
        batch = {
            'tokens': data["tokens"].cuda(non_blocking=True),
            'labels': data["labels"].cuda(non_blocking=True),
            'loss_mask': data["loss_mask"].cuda(non_blocking=True),
            'attention_mask': (
                None
                if "attention_mask" not in data
                else data["attention_mask"].cuda(non_blocking=True)
            ),
            'position_ids': data["position_ids"].cuda(non_blocking=True),
        }

        # Optional per-rank debug counter to confirm all training ranks advance
        # their DataLoader in lockstep across microbatches.
        if getattr(args, 'dynamic_topology_debug', False):
            local_idx = getattr(data_iterator, "_debug_local_batch_idx", 0)
            data_iterator._debug_local_batch_idx = local_idx + 1
            logger.info(
                f"[BATCH][TP0] rank={torch.distributed.get_rank()} "
                f"vp_stage={vp_stage} local_batch_idx={local_idx}"
            )

        _broadcast(batch['tokens'])
        _broadcast(batch['labels'])
        _broadcast(batch['loss_mask'])
        _broadcast(batch['attention_mask'])
        _broadcast(batch['position_ids'])

    else:

        tokens = torch.empty(
            (args.micro_batch_size, args.seq_length),
            dtype=torch.int64,
            device=torch.cuda.current_device(),
        )
        labels = torch.empty(
            (args.micro_batch_size, args.seq_length),
            dtype=torch.int64,
            device=torch.cuda.current_device(),
        )
        loss_mask = torch.empty(
            (args.micro_batch_size, args.seq_length),
            dtype=torch.float32,
            device=torch.cuda.current_device(),
        )
        if args.create_attention_mask_in_dataloader:
            attention_mask = torch.empty(
                (args.micro_batch_size, 1, args.seq_length, args.seq_length),
                dtype=torch.bool,
                device=torch.cuda.current_device(),
            )
        else:
            attention_mask = None
        position_ids = torch.empty(
            (args.micro_batch_size, args.seq_length),
            dtype=torch.int64,
            device=torch.cuda.current_device(),
        )

        _broadcast(tokens)
        _broadcast(labels)
        _broadcast(loss_mask)
        _broadcast(attention_mask)
        _broadcast(position_ids)

        batch = {
            'tokens': tokens,
            'labels': labels,
            'loss_mask': loss_mask,
            'attention_mask': attention_mask,
            'position_ids': position_ids,
        }

    # NOTE: For TP>1 or DP>1 deployments, ensure every rank executes this
    # function in the same order so broadcasts remain symmetric across the
    # tensor-parallel group when dynamic pipeline stages change.
    return batch


def update_use_dist_ckpt(args):
    args.use_dist_ckpt = args.ckpt_format != "torch"


def to_empty_if_meta_device(module: torch.nn.Module, *, device: torch.device, recurse=True):
    """Move tensors to device if not meta device; otherwise materialize with empty_like().

    Officially, torch suggests to_empty() for meta device materialization. Under the hood,
    torch.empty_like() is applied to all parameters or buffers (see _apply). This may
    accidently overwrite buffers with precomputed values during construction. Given the
    goal is to only materialize those tensors on meta device, this function checks the
    device first and only move the tensor to the destination if it is not on meta device.
   
    Args:
        module: The target module to apply this transformation.
        device: The desired device of the parameters
            and buffers in this module.
        recurse: Whether parameters and buffers of submodules should
            be recursively moved to the specified device.
    """

    def _empty_like_if_meta(tensor: torch.Tensor, *, device: torch.device):
        if tensor.device == torch.device("meta"):
            return torch.empty_like(tensor, device=device)
        else:
            return tensor.to(device)

    return module._apply(
        lambda t: _empty_like_if_meta(t, device=device), recurse=recurse
    )


def get_nvtx_range():
    """Create an NVTX range context manager."""
    try:
        from torch.cuda import nvtx

        @contextmanager
        def nvtx_range(msg, time=False):
            if time:
                timers = get_timers()
                timers(msg, log_level=0).start()
            try:
                nvtx.range_push(msg)
                yield
            finally:
                nvtx.range_pop()
                if time:
                    timers(msg, log_level=0).stop()

        return nvtx_range
    except:
        @contextmanager
        def dummy_range(msg):
            yield
        return dummy_range
