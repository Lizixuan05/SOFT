"""State registry keyed by ParamKey (global FQN + StateKind)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Dict

import torch

from .layer_mapping import _get_layer_offset_from_model, unwrap_model_for_migration
from .rebuild import build_param_to_state_map
from .types import ParamKey, StateKind

logger = logging.getLogger(__name__)

_LAYER_FQN_PATTERN = re.compile(
    r"^((?:decoder\.layers|language_model\.encoder\.layers|transformer\.layers|layers)\.)(\d+)(\..*)"
)


def _normalize_param_name(local_name: str, layer_offset: int) -> str:
    match = _LAYER_FQN_PATTERN.match(local_name)
    if not match:
        return local_name

    prefix, local_idx, suffix = match.group(1), int(match.group(2)), match.group(3)
    global_idx = local_idx + layer_offset
    return f"{prefix}{global_idx}{suffix}"


@dataclass
class StateRegistry:
    """Registry keyed by ParamKey -> tensor."""

    tensors: Dict[ParamKey, torch.Tensor]
    param_lookup: Dict[str, torch.nn.Parameter]

    def get(self, key: ParamKey):
        return self.tensors.get(key)

    def has(self, key: ParamKey) -> bool:
        return key in self.tensors

    def all_metadata(self) -> Dict[str, tuple]:
        """Return {fqn: (numel, shape, dtype_str)} for every entry."""
        meta: Dict[str, tuple] = {}
        for k, t in self.tensors.items():
            meta[k.fqn] = (t.numel(), tuple(t.shape), str(t.dtype))
        return meta


def build_state_registry(model, optimizer=None) -> StateRegistry:
    """Build registry of tensors keyed by ParamKey (global FQN + StateKind)."""
    base_model = unwrap_model_for_migration(model) if model is not None else None
    if base_model is None:
        return StateRegistry(tensors={}, param_lookup={})

    layer_offset = _get_layer_offset_from_model(base_model)
    param_lookup: Dict[str, torch.nn.Parameter] = {}
    registry: Dict[ParamKey, torch.Tensor] = {}

    state_map = build_param_to_state_map(optimizer) if optimizer is not None else {}
    params_without_opt_state: list[str] = []

    for name, param in base_model.named_parameters():
        global_name = _normalize_param_name(name, layer_offset)
        param_lookup[global_name] = param
        registry[ParamKey(global_name, StateKind.PARAM)] = param

        if param not in state_map:
            params_without_opt_state.append(global_name)
            continue

        state_dict, master_param = state_map[param]
        state_entry = state_dict.get(master_param, {})

        master_tensor = state_entry.get("__fp32_master_weight")
        if isinstance(master_tensor, torch.Tensor):
            if master_tensor.device != param.device:
                master_tensor = master_tensor.to(param.device)
            registry[ParamKey(f"{global_name}.__fp32_master_weight", StateKind.FP32_MASTER)] = (
                master_tensor
            )

        step_val = state_entry.get("step")
        if step_val is not None:
            step_tensor = step_val if isinstance(step_val, torch.Tensor) else torch.tensor(step_val, device=param.device)
            if step_tensor.device != param.device:
                step_tensor = step_tensor.to(param.device)
            registry[ParamKey(f"{global_name}.step", StateKind.STEP)] = step_tensor

        for suffix, kind in (("exp_avg", StateKind.MOMENTUM_1), ("exp_avg_sq", StateKind.MOMENTUM_2)):
            tensor = state_entry.get(suffix)
            if isinstance(tensor, torch.Tensor):
                if tensor.device != param.device:
                    tensor = tensor.to(param.device)
                registry[ParamKey(f"{global_name}.{suffix}", kind)] = tensor

    if params_without_opt_state:
        logger.debug(
            "[StateRegistry] %s params have no optimizer state (param not in state_map); "
            "these will not get exp_avg/exp_avg_sq in plan -> migration_result. Sample: %s",
            len(params_without_opt_state),
            params_without_opt_state[:10],
        )

    return StateRegistry(tensors=registry, param_lookup=param_lookup)

