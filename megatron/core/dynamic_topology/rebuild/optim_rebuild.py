"""Optimizer and scheduler rebuild after topology transition (no state migration)."""

from __future__ import annotations

import dataclasses
import logging
from typing import Any, Tuple

import torch

from megatron.core.optimizer import MegatronOptimizer, OptimizerConfig, get_megatron_optimizer
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from megatron.training import get_timers
from megatron.core.utils import log_single_rank

logger = logging.getLogger(__name__)


def _build_optimizer_config(args: Any, old_optimizer: MegatronOptimizer | None) -> OptimizerConfig:
    """OptimizerConfig from old optimizer or from args."""
    if old_optimizer is not None:
        opt_config = getattr(old_optimizer, "config", None)
        if opt_config is not None:
            return opt_config
    kwargs = {f.name: getattr(args, f.name) for f in dataclasses.fields(OptimizerConfig) if hasattr(args, f.name)}
    opt_config = OptimizerConfig(**kwargs)
    opt_config.timers = get_timers()
    return opt_config


def _normalize_model_chunks(model) -> list:
    """Return model as list of chunks (single module -> [model])."""
    return list(model) if isinstance(model, (list, tuple)) else [model]


def maybe_force_align_optimizer_step(optimizer, current_global_step: int) -> None:
    """Align optimizer step when safe; skip TE/FusedAdam and precision-aware optimizers."""
    try:
        from transformer_engine.pytorch.optimizers import FusedAdam
    except ImportError:
        FusedAdam = None
    if FusedAdam is not None and isinstance(optimizer, FusedAdam):
        log_single_rank(logger, logging.DEBUG, "[Hot-Swap] Skipping step alignment for TE FusedAdam")
        return
    if getattr(optimizer, "is_te_optimizer", False):
        log_single_rank(logger, logging.DEBUG, "[Hot-Swap] Skipping step alignment for precision-aware optimizer")
        return
    force_align_optimizer_step(optimizer, current_global_step)


def force_align_optimizer_step(optimizer, current_global_step: int) -> None:
    """Align per-param step to current_global_step (tensor or scalar); ensures state exists."""
    log_single_rank(logger, logging.DEBUG, f"[Hot-Swap] Aligning optimizer step to {current_global_step}...")
    step_val = int(current_global_step)
    for group in optimizer.param_groups:
        for p in group["params"]:
            if p.grad is None and not p.requires_grad:
                continue
            if p not in optimizer.state:
                optimizer.state[p] = {}
            state = optimizer.state[p]
            if "step" in state and isinstance(state["step"], torch.Tensor):
                state["step"].fill_(step_val)
            else:
                state["step"] = torch.tensor(step_val, dtype=torch.float32, device=p.device)
    log_single_rank(logger, logging.DEBUG, f"[Hot-Swap] Optimizer step aligned to {current_global_step}")


def rebuild_optimizer_and_scheduler(
    *,
    model,
    old_optimizer: MegatronOptimizer | None,
    old_scheduler: OptimizerParamScheduler | None,
    args,
) -> Tuple[MegatronOptimizer, OptimizerParamScheduler]:
    """Create new optimizer + scheduler for new topology; no old state migration (partitioning may differ)."""
    opt_config = _build_optimizer_config(args, old_optimizer)
    model_chunks = _normalize_model_chunks(model)
    log_single_rank(
        logger, logging.DEBUG,
        f"[rebuild] get_megatron_optimizer: len={len(model_chunks)}, types={[type(m).__name__ for m in model_chunks]}",
    )
    new_optimizer = get_megatron_optimizer(
        opt_config,
        model_chunks,
        use_gloo_process_groups=getattr(args, "enable_gloo_process_groups", True),
        dump_param_to_param_group_map=getattr(args, "dump_param_to_param_group_map", None),
    )
    init_step = getattr(old_scheduler, "num_steps", 0) if old_scheduler else 0
    from megatron.training.training import get_optimizer_param_scheduler
    new_scheduler = get_optimizer_param_scheduler(new_optimizer)
    if new_scheduler and init_step > 0:
        new_scheduler.step(increment=init_step)
        log_single_rank(logger, logging.DEBUG, f"[rebuild] Scheduler at step={init_step}")
    current_step = getattr(args, "curr_iteration", None)
    if current_step is not None and current_step > 0:
        maybe_force_align_optimizer_step(new_optimizer, current_step)
    else:
        log_single_rank(logger, logging.WARNING, "[Hot-Swap] curr_iteration not found, skipping step alignment")
    return new_optimizer, new_scheduler
